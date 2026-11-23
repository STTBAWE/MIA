"""Stage 1补充步骤：生成攻击者能够观察的目标推荐 Top-K 列表。

这里对全部物品评分并屏蔽训练历史，输出Top-K供Stage 2构造影子交互图。该全量排序
不是推荐质量评估；HR/NDCG由独立的1+999协议计算。item_replacement 发布后处理防御先保留
仅防御方可见的Top-L，再生成公开Top-K。所有方法最终都把防御后列表写入
同一个公共Top-K路径，攻击流程无需感知防御内部实现。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.runtime_env import configure_runtime_environment

configure_runtime_environment()

import torch

from defend.item_replacement import publish_item_replacement, IMPLEMENTATION
from data.io import read_interactions_csv, read_topk_csv, write_json, write_topk_csv
from train.recommender_common import load_dataset_bundle, load_recommender_for_inference
from train.target_graph import (
    load_target_social_graph,
    sha256_file,
    validate_attacker_observed_graph,
    validate_target_checkpoint_graph,
)
from train.topk_common import (
    generate_topk_predictions,
)
from utils.artifacts import (
    get_data_dir,
    get_split_dir,
    get_stage_dir,
    get_target_stage_dir,
)
from utils.config import load_config
from utils.logging import get_logger, log_config
from utils.seed import set_seed


def main() -> None:
    """加载最佳目标推荐器，生成并保存每位用户的全物品Top-K。"""

    # 1. 读取目标模型训练时可见的交互历史和完整私有社交图。
    parser = argparse.ArgumentParser(description="Generate target top-K recommendation lists.")
    parser.add_argument("--config", required=True, help="Path to the experiment config.")
    parser.add_argument("--artifact_dir", default=None, help="Optional artifact root override.")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])

    data_dir = get_data_dir(config, args.artifact_dir)
    dataset_bundle = load_dataset_bundle(str(Path(data_dir) / "prepared" / "dataset_bundle.json"))
    train_interactions_path = dataset_bundle.train_interactions_path or dataset_bundle.interactions_path
    interactions = read_interactions_csv(train_interactions_path)
    target_graph = load_target_social_graph(config, dataset_bundle)
    # 冻结目标源时只读外部Stage 1；当前run仍独立保存新的Top-K和攻击产物。
    target_dir = get_target_stage_dir(config, args.artifact_dir)
    topk_dir = get_stage_dir(config, "target_topk", args.artifact_dir)
    logger = get_logger("generate_topk", str(Path(topk_dir) / "topk.log"))
    log_config(logger, config)
    logger.info("Generating all-rank top-K with train-history masking from %s", train_interactions_path)

    # 2. 恢复最佳目标推荐器，对全物品打分并屏蔽训练历史。
    checkpoint_path = str(Path(target_dir) / "model.ckpt")
    validate_target_checkpoint_graph(checkpoint_path, target_graph)
    attacker_observed_graph_sha256 = sha256_file(
        Path(get_split_dir(config, args.artifact_dir)) / "observed_edges.csv"
    )
    validate_attacker_observed_graph(checkpoint_path, attacker_observed_graph_sha256)
    model, user_to_item, item_to_user, social_matrix, device = load_recommender_for_inference(
        config=config,
        dataset_bundle=dataset_bundle,
        checkpoint_path=checkpoint_path,
        interactions=interactions,
        social_edges=target_graph.edges,
        stage_cfg_key="target",
    )
    # 标准 Top50 保持原推荐器生成路径，item_replacement 仅扩展候选后进行发布处理。
    defense_mode = config.get("defense", {}).get("mode", "nodef")
    predictions = generate_topk_predictions(
        model=model, user_to_item=user_to_item, item_to_user=item_to_user,
        social_matrix=social_matrix, dataset_bundle=dataset_bundle, interactions=interactions,
        topk=int(config["target"]["topk"]), device=device,
        user_batch_size=config["target"].get("topk_user_batch_size",256))
    extra_metadata = {}
    if defense_mode == "item_replacement":
        # 有标准冻结来源时原样保留其 Top50 前缀，避免重复 GPU 评分的微差改变对照。
        source_run = config.get("experiment", {}).get("target_source_run_dir")
        if source_run:
            source_run = Path(source_run)
            prefix_path = source_run / "common/target_topk/topk_target.csv"
            source_config = load_config(str(source_run / "config.resolved.yaml"))
            if not source_config.get("defense", {}).get("enabled", False) and prefix_path.is_file():
                prefix = read_topk_csv(str(prefix_path))
                if set(prefix) != set(predictions) or any(len(v) != 50 or len(set(v)) != 50 for v in prefix.values()):
                    raise ValueError("Frozen No Defense Top50 is incomplete")
                predictions = prefix
        write_topk_csv(Path(topk_dir)/"topk_original.csv", predictions)
        torch.save(predictions, Path(topk_dir)/"topk_original.pt")
        predictions = publish_item_replacement(config, dataset_bundle, Path(topk_dir)/"item_replacement")
        extra_metadata = dict(defense_mode=defense_mode, defense_implementation=IMPLEMENTATION)
    # 4. 标准 CSV/PT 始终只保存最终对外发布的 K 个物品；它们是后续攻击唯一输入。
    output_csv = str(Path(topk_dir) / "topk_target.csv")
    output_tensor = str(Path(topk_dir) / "topk_target.pt")
    write_topk_csv(output_csv, predictions)
    torch.save(predictions, output_tensor)
    write_json(
        str(Path(topk_dir) / "metadata.json"),
        {
            **target_graph.metadata(),
            "attacker_observed_graph_sha256": attacker_observed_graph_sha256,
            "target_checkpoint_sha256": sha256_file(checkpoint_path),
            "target_source_protocol": config.get("experiment", {}).get(
                "target_source_protocol", "current_run_stage1_v1"
            ),
            "target_source_contract_sha256": config.get("experiment", {}).get(
                "target_source_contract_sha256", ""
            ),
            "target_source_ranking_contract_sha256": config.get(
                "experiment", {}
            ).get("target_source_ranking_contract_sha256", ""),
            "topk": int(config["target"]["topk"]),
            "topk_sha256": sha256_file(output_csv),
            "topk_tensor_sha256": sha256_file(output_tensor),
            **extra_metadata,
        },
    )
    logger.info("Saved target top-K lists to %s", output_csv)


if __name__ == "__main__":
    main()
