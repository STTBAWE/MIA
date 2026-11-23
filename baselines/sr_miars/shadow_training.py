"""SR-MIARS 独立无权影子训练；只读取公开 Top-K 和 observed 社交图。"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from pathlib import Path

from data.bundle import DatasetBundle, load_bundle, save_bundle
from data.io import read_json, read_pairs_csv, read_topk_csv, write_interactions_csv, write_json, write_pairs_csv
from train.early_stopping import EarlyStoppingSettings
from train.recommender_common import train_recommender
from train.shadow_early_stopping import (
    PublishedTopKShadowEarlyStopping, file_sha256, require_contract, split_shadow_topk,
)
from utils.checkpoint import load_checkpoint
from utils.logging import get_logger, log_config
from utils.seed import set_seed

SHADOW_PROTOCOL = "sr_miars_unweighted_shadow_v1"
SHADOW_SCORING = "main_fused_user_item_dot_v1"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SHADOW_ARTIFACTS = (
    "model.ckpt", "user_embeddings.pt", "item_embeddings.pt",
    "social_user_embeddings.pt", "behavior_user_embeddings.pt", "embedding_bundle.json",
    "shadow_interactions.csv", "shadow_validation_interactions.csv", "shadow_holdout_interactions.csv",
    "shadow_observed_edges.csv", "shadow_validation_history.csv",
)


def shadow_parameters(config: dict) -> dict:
    """读取方法内独立参数，绝不依赖全局 shadow.beta 或 Ours 配置。"""

    raw = config.get("attack_methods", {}).get("sr_miars", {}).get("shadow")
    if not isinstance(raw, dict):
        raise ValueError("SR-MIARS requires its independent shadow configuration")
    cfg = copy.deepcopy(raw)
    if "beta" in cfg:
        raise ValueError("SR-MIARS shadow is unweighted; remove shadow.beta from its independent settings")
    for key in ("epochs", "batch_size"):
        value = cfg.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"sr_miars.shadow.{key} must be a positive integer")
    rate = cfg.get("lr")
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("sr_miars.shadow.lr must be finite and positive")
    early = cfg.get("early_stopping")
    if not isinstance(early, dict) or not isinstance(early.get("enabled"), bool):
        raise ValueError("SR-MIARS shadow requires explicit early-stopping settings")
    for key, minimum in (("eval_interval", 1), ("stopping_step", 0)):
        value = early.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"Invalid SR-MIARS shadow early-stopping setting: {key}")
    if int(config["target"]["topk"]) < 3:
        raise ValueError("SR-MIARS shadow leave-two-out requires Top-K >= 3")
    return cfg


def shadow_settings(config: dict) -> EarlyStoppingSettings:
    """只复用公共验证/逐轮计数机制，验证表示仍是主融合用户与最终物品的点积。"""

    cfg = shadow_parameters(config)
    early = cfg["early_stopping"]
    return EarlyStoppingSettings(enabled=early["enabled"], eval_interval=early["eval_interval"],
        patience=early["stopping_step"], min_epochs=1, num_negatives=999,
        monitor="hr5_plus_hr10", batch_size=2 * cfg["batch_size"], min_delta=0.0)


def shadow_paths(config: dict) -> dict[str, Path]:
    """所有影子文件归本方法，不访问 attacks/ours 或 attacks/smia。"""

    run = Path(config["experiment"]["output_dir"])
    shared = Path(config["experiment"]["shared_dir"])
    return {"directory": run / "attacks/sr_miars/stage2_shadow",
            "topk": run / "common/target_topk/topk_target.csv",
            "observed": shared / "splits/observed_edges.csv",
            "bundle": shared / "data/prepared/dataset_bundle.json"}


def shadow_contract(config: dict) -> dict:
    """绑定无权划分、observed 图、独立超参数和源码；不读取任何隐藏社交标签。"""

    paths = shadow_paths(config)
    parameters = shadow_parameters(config)
    splits = split_shadow_topk(read_topk_csv(paths["topk"]), int(config["target"]["topk"]))
    split_sha = hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()
    source_code = {name: file_sha256(PROJECT_ROOT / name) for name in (
        "baselines/sr_miars/shadow_training.py", "MIA/train/recommender_common.py",
        "MIA/train/shadow_early_stopping.py", "MIA/models/design.py",
        "MIA/models/diffnetpp.py", "MIA/utils/sparse.py")}
    payload = {"protocol": SHADOW_PROTOCOL, "scoring": SHADOW_SCORING,
        "seed": int(config["seed"]), "shared_signature": config["experiment"].get("shared_signature"),
        "model": config["model"], "diffnetpp_model": config.get("diffnetpp_model"),
        "shadow_backbone": config["recommender"]["shadow_backbone"], "shadow": parameters,
        "split_sha256": split_sha, "topk_sha256": file_sha256(paths["topk"]),
        "observed_sha256": file_sha256(paths["observed"]), "bundle_sha256": file_sha256(paths["bundle"]),
        "source_code_sha256": source_code}
    return {"shadow_training_protocol": SHADOW_PROTOCOL, "shadow_validation_scoring": SHADOW_SCORING,
        "shadow_training_signature": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
        "shadow_split_sha256": split_sha, "shadow_ui_edge_weight": 1.0,
        "source_topk_sha256": payload["topk_sha256"], "source_observed_sha256": payload["observed_sha256"]}


class SRMIARSShadowEarlyStopping(PublishedTopKShadowEarlyStopping):
    """独立状态前缀防止误恢复其他攻击影子，保留公共引擎的最佳模型和随机状态。"""

    def __init__(self, *, config: dict, topk: dict, num_items: int,
                 contract: dict, existing_checkpoint: dict | None = None) -> None:
        super().__init__(settings=shadow_settings(config), seed=int(config["seed"]), topk=topk,
            num_items=num_items, contract=contract, scoring="main_fused", state_prefix="sr_miars",
            existing_checkpoint=existing_checkpoint)


def audit_shadow(config: dict, *, require_completion: bool = True) -> dict:
    """只接受独立影子完成证据，并逐文件校验最佳表示、图划分及模型。"""

    paths = shadow_paths(config)
    directory = paths["directory"]
    contract = shadow_contract(config)
    metadata_path = directory / "metadata.json"
    metadata = read_json(metadata_path)
    require_contract(metadata, contract, metadata_path)
    hashes = {name: file_sha256(directory / name) for name in SHADOW_ARTIFACTS}
    require_contract(metadata.get("artifact_sha256", {}), hashes, directory)
    metadata_sha = file_sha256(metadata_path)
    if require_completion:
        completion_path = directory / "completion.json"
        require_contract(read_json(completion_path),
            {**contract, "source_shadow_metadata_sha256": metadata_sha}, completion_path)
    return {**contract, "source_shadow_checkpoint_sha256": hashes["model.ckpt"],
        "source_shadow_embeddings_sha256": hashlib.sha256(json.dumps(
            {name: value for name, value in hashes.items() if name.endswith("_embeddings.pt")},
            sort_keys=True).encode()).hexdigest(), "source_shadow_metadata_sha256": metadata_sha}


def train_shadow(config: dict) -> None:
    """无权前 K−2 项训练 UI，只用 observed UU；不加载其他方法的模型或表示。"""

    paths = shadow_paths(config)
    directory = paths["directory"]
    contract = shadow_contract(config)
    resume = bool(config["experiment"].get("resume", False))
    if (directory / "completion.json").is_file():
        if not resume:
            raise FileExistsError("SR-MIARS shadow exists; use --resume or a new run_tag")
        audit_shadow(config)
        return
    checkpoint_path = directory / "model.ckpt"
    if checkpoint_path.is_file():
        if not resume:
            raise FileExistsError("SR-MIARS shadow checkpoint exists; use --resume or a new run_tag")
        # 先核验身份，再写任何划分文件，避免覆盖不兼容历史运行。
        require_contract(load_checkpoint(str(checkpoint_path), map_location="cpu"), contract, checkpoint_path)
    bundle = load_bundle(str(paths["bundle"]), DatasetBundle)
    topk = read_topk_csv(paths["topk"])
    if set(topk) != set(range(bundle.num_users)) or any(
        not 0 <= item < bundle.num_items for items in topk.values() for item in items
    ):
        raise ValueError("SR-MIARS published Top-K must cover every user with valid item IDs")
    splits = split_shadow_topk(topk, int(config["target"]["topk"]))
    observed = read_pairs_csv(paths["observed"])
    if any(u == v or not 0 <= u < bundle.num_users or not 0 <= v < bundle.num_users for u, v in observed):
        raise ValueError("SR-MIARS observed graph contains invalid users or self-relations")
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        filename = "shadow_interactions.csv" if name == "train" else f"shadow_{name}_interactions.csv"
        write_interactions_csv(directory / filename, rows)
    write_pairs_csv(directory / "shadow_observed_edges.csv", observed)
    logger = get_logger("sr_miars_shadow", str(directory / "train.log"))
    # 只在副本中使用公共训练器要求的 shadow 键，Ours 配置及随机状态不被共享。
    training_config = copy.deepcopy(config)
    training_config["shadow"] = shadow_parameters(config)
    training_config["shadow"]["source_topk_sha256"] = contract["source_topk_sha256"]
    set_seed(int(config["seed"]))
    log_config(logger, training_config)
    logger.info("Independent SR-MIARS shadow: %s unit-weight UI edges, %s observed UU edges",
                len(splits["train"]), len(observed))
    embedding_bundle = train_recommender(config=training_config, dataset_bundle=bundle,
        interactions=splits["train"], social_edges=observed, output_dir=str(directory),
        stage_cfg_key="shadow", resume=resume, logger=logger,
        early_stopping_factory=lambda checkpoint: SRMIARSShadowEarlyStopping(config=config,
            topk=topk, num_items=bundle.num_items, contract=contract, existing_checkpoint=checkpoint),
        negative_sampling_history={user: set(items) for user, items in topk.items()})
    embedding_bundle.source_topk_sha256 = contract["source_topk_sha256"]
    save_bundle(str(directory / "embedding_bundle.json"), embedding_bundle)
    metadata_path = Path(embedding_bundle.metadata_path)
    metadata = read_json(metadata_path)
    metadata.update(shadow_ui_weighting="unit", shadow_parameters=shadow_parameters(config),
        num_training_ui_edges=len(topk) * (int(config["target"]["topk"]) - 2),
        num_observed_uu_edges=len(observed), independent_shadow=True)
    history = metadata["shadow_validation_history"]
    with (directory / "shadow_validation_history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    metadata["artifact_sha256"] = {name: file_sha256(directory / name) for name in SHADOW_ARTIFACTS}
    # 完成证据最后提交；中断时可以从独立检查点恢复并重新导出最佳表示。
    write_json(metadata_path, metadata)
    audit_shadow(config, require_completion=False)
    # 公共训练器较早写出 bundle/metadata；只有此原子标记才能证明全部导出完成。
    # 若此前中断，统一入口会继续进入训练函数，恢复最佳参数并补齐导出。
    temporary = directory / "completion.json.tmp"
    write_json(temporary, {**contract, "source_shadow_metadata_sha256": file_sha256(metadata_path)})
    temporary.replace(directory / "completion.json")
    logger.info("Saved independent best shadow artifacts to %s", directory)
