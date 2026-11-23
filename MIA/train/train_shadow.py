"""Stage 2影子推荐器训练入口。

攻击者把目标Top-K视作带排名权重的伪交互，并只使用observed社交边训练影子推荐器。
输出影子用户/物品embedding，供Stage 3构造384维用户表示。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.runtime_env import configure_runtime_environment

configure_runtime_environment()

from data.bundle import save_bundle
from data.io import (
    read_json,
    read_interactions_csv,
    read_pairs_csv,
    read_social_edges_csv,
    read_topk_csv,
    write_interactions_csv,
    write_json,
)
from train.ours_shadow import OursShadowEarlyStopping, shadow_contract, split_rank_weighted_topk, SHADOW_ARTIFACTS
from data.splits import split_social_edges
from train.recommender_common import get_stage_backbone_name, load_dataset_bundle, train_recommender
from train.target_graph import sha256_file
from utils.checkpoint import load_checkpoint
from utils.artifacts import get_data_dir, get_split_dir, get_stage_dir
from utils.config import load_config
from utils.logging import get_logger, log_config
from utils.seed import set_seed


def ensure_splits(config: dict, dataset_bundle, artifact_dir: str | None) -> str:
    """复用已有社交划分；若首次运行则按固定seed创建一次共享划分。"""

    split_dir = get_split_dir(config, artifact_dir)
    manifest_path = Path(split_dir) / "split_manifest.json"
    if manifest_path.exists():
        return split_dir
    social_edges = read_social_edges_csv(dataset_bundle.social_edges_path)
    split_social_edges(
        edges=social_edges,
        num_users=dataset_bundle.num_users,
        output_dir=split_dir,
        rho=config["splits"]["rho"],
        val_ratio=config["splits"]["val_ratio"],
        seed=config["seed"],
    )
    return split_dir


def main() -> None:
    """构造排名加权影子交互图并训练与目标骨干对应的影子推荐器。"""

    # 1. 加载Stage 1公开Top-K，并转换为带排名权重的用户—物品边。
    parser = argparse.ArgumentParser(description="Train the shadow recommender on output-driven shadow graphs.")
    parser.add_argument("--config", required=True, help="Path to the experiment config.")
    parser.add_argument("--artifact_dir", default=None, help="Optional artifact root override.")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    data_dir = get_data_dir(config, args.artifact_dir)
    dataset_bundle = load_dataset_bundle(str(Path(data_dir) / "prepared" / "dataset_bundle.json"))
    split_dir = ensure_splits(config, dataset_bundle, args.artifact_dir)

    topk_dir = get_stage_dir(config, "target_topk", args.artifact_dir)
    stage2_dir = get_stage_dir(config, "stage2_shadow", args.artifact_dir)
    logger = get_logger("train_shadow", str(Path(stage2_dir) / "train.log"))
    log_config(logger, config)

    topk_path = Path(topk_dir) / "topk_target.csv"
    source_topk_sha256 = sha256_file(topk_path)
    config["shadow"]["source_topk_sha256"] = source_topk_sha256
    logger.info("Loading target top-K recommendations from %s", topk_path)
    topk = read_topk_csv(str(topk_path))
    logger.info("Building rank-aware weighted shadow interactions for %s users", len(topk))
    if set(topk) != set(range(dataset_bundle.num_users)) or any(
        item < 0 or item >= dataset_bundle.num_items for items in topk.values() for item in items
    ):
        raise ValueError("Ours target Top-K must cover all users with valid item IDs")
    # 完整Top-K确定原排名权重；训练图只使用前K−2项，留出项不进入传播或正样本。
    shadow_splits = split_rank_weighted_topk(topk, int(config["target"]["topk"]), float(config["shadow"]["beta"]))
    weighted_interactions = shadow_splits["train"]
    contract = shadow_contract(config, topk_path, Path(split_dir) / "observed_edges.csv")
    shadow_ui_path = str(Path(stage2_dir) / "shadow_interactions.csv")
    write_interactions_csv(shadow_ui_path, weighted_interactions)
    for name in ("validation", "holdout"):
        write_interactions_csv(Path(stage2_dir) / f"shadow_{name}_interactions.csv", shadow_splits[name])
    logger.info("Saved %s shadow interactions to %s", len(weighted_interactions), shadow_ui_path)

    # 2. 只使用攻击者可观察的社交边训练影子推荐器。
    observed_edges = read_pairs_csv(str(Path(split_dir) / "observed_edges.csv"))
    logger.info("Starting shadow recommender training with %s observed social edges", len(observed_edges))
    logger.info("Using %s backbone for stage2_shadow", get_stage_backbone_name(config, "shadow"))
    stage2_checkpoint_path = Path(stage2_dir) / "model.ckpt"
    if config["experiment"]["resume"] and stage2_checkpoint_path.is_file():
        checkpoint = load_checkpoint(str(stage2_checkpoint_path), map_location="cpu")
        if checkpoint.get("source_topk_sha256") != source_topk_sha256:
            raise ValueError(
                "Stage 2 checkpoint was trained from a different target Top-K; "
                "use a new run_tag instead of resuming it."
            )
    embedding_bundle = train_recommender(
        config=config,
        dataset_bundle=dataset_bundle,
        interactions=weighted_interactions,
        social_edges=observed_edges,
        output_dir=stage2_dir,
        stage_cfg_key="shadow",
        resume=config["experiment"]["resume"],
        logger=logger,
        early_stopping_factory=lambda checkpoint: OursShadowEarlyStopping(
            config=config, topk=topk, num_items=dataset_bundle.num_items,
            contract=contract, existing_checkpoint=checkpoint,
        ),
        negative_sampling_history={user: set(items) for user, items in topk.items()},
    )
    # 把Top-K来源写入bundle、检查点和元数据，使Stage 2之后无法混用旧缓存。
    embedding_bundle.source_topk_sha256 = source_topk_sha256
    save_bundle(str(Path(stage2_dir) / "embedding_bundle.json"), embedding_bundle)
    # 公共训练器已保存来源和最佳参数，不二次重写检查点，以保持下游哈希稳定。
    metadata_path = Path(embedding_bundle.metadata_path)
    metadata = read_json(metadata_path) if metadata_path.is_file() else {}
    metadata["source_topk_sha256"] = source_topk_sha256
    metadata["artifact_sha256"] = {name: sha256_file(Path(stage2_dir) / name) for name in SHADOW_ARTIFACTS}
    write_json(metadata_path, metadata)
    history = metadata["shadow_validation_history"]
    with (Path(stage2_dir) / "shadow_validation_history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    logger.info("Saved shadow artifacts to %s", stage2_dir)
    logger.info("Embedding bundle: %s", embedding_bundle.to_dict())


if __name__ == "__main__":
    main()
