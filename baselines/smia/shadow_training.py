"""SMIA作者协议的影子数据、验证早停及来源审计。

这里的验证对象是公开Top-K中的留出物品，不是目标推荐器的真实验证数据。
作者每三轮重新验证，却每轮更新早停计数；本模块有意保留这一行为。
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from data.io import read_topk_csv
from train.early_stopping import EarlyStoppingSettings
from train.shadow_early_stopping import (
    PublishedTopKShadowEarlyStopping, file_sha256, require_contract, split_shadow_topk,
)


SHADOW_TRAINING_PROTOCOL = "smia_author_shadow_early_stopping_v1"


def shadow_settings(config: dict) -> EarlyStoppingSettings:
    """解析SMIA独立配置，不继承目标推荐器或攻击分类器的早停参数。"""

    smia = config["attack_methods"]["smia"]
    cfg = smia.get("shadow_early_stopping")
    if not isinstance(cfg, dict):
        raise ValueError("Missing SMIA shadow_early_stopping; use a new run_tag and the current config")
    interval, stopping_step = int(cfg["eval_interval"]), int(cfg["stopping_step"])
    if interval < 1 or stopping_step < 0 or int(smia["shadow_epochs"]) < 1:
        raise ValueError("Invalid SMIA shadow epoch/early-stopping settings")
    if int(smia["shadow_batch_size"]) < 1 or not math.isfinite(float(smia["shadow_lr"])) or float(smia["shadow_lr"]) <= 0:
        raise ValueError("SMIA shadow batch size and learning rate must be positive")
    if config["recommender"].get("shadow_backbone", "design") != "design":
        raise ValueError("Author-aligned SMIA shadow validation requires DESIGN auxiliary branches")
    return EarlyStoppingSettings(
        enabled=bool(cfg["enabled"]), eval_interval=interval, patience=stopping_step,
        min_epochs=1, num_negatives=999, monitor="hr5_plus_hr10",
        batch_size=2 * int(smia["shadow_batch_size"]), min_delta=0.0,
    )


def shadow_contract(config: dict) -> dict[str, str]:
    """从当前公开Top-K、observed图和训练配置计算不可混用的影子协议签名。"""

    settings = shadow_settings(config)
    run = Path(config["experiment"]["output_dir"])
    topk_path = run / "common" / "target_topk" / "topk_target.csv"
    topk = read_topk_csv(topk_path)
    splits = split_shadow_topk(topk, int(config["target"]["topk"]))
    split_sha = hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()
    smia = config["attack_methods"]["smia"]
    payload = {
        "protocol": SHADOW_TRAINING_PROTOCOL, "seed": int(config["seed"]),
        "shared_signature": config["experiment"].get("shared_signature"),
        "model": config["model"], "shadow_backbone": config["recommender"].get("shadow_backbone", "design"),
        "epochs": int(smia["shadow_epochs"]), "batch_size": int(smia["shadow_batch_size"]),
        "lr": float(smia["shadow_lr"]), "enabled": settings.enabled,
        "eval_interval": settings.eval_interval, "stopping_step": settings.patience,
        "split_sha256": split_sha, "topk_sha256": file_sha256(topk_path),
        "observed_sha256": file_sha256(Path(config["experiment"]["shared_dir"]) / "splits" / "observed_edges.csv"),
    }
    return {
        "shadow_training_protocol": SHADOW_TRAINING_PROTOCOL,
        "shadow_training_signature": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
        "shadow_split_sha256": split_sha,
    }


def audit_shadow_artifacts(config: dict, stage: str) -> dict[str, str]:
    """按阶段验证影子数据→最佳模型导出→特征→攻击指标的完整来源链。

    返回当前阶段下游应保存的来源字段；正式流水线resume与单阶段入口共用本审计。
    哈希只读公开Top-K、observed图和SMIA自身产物，不读取隐藏社交标签。
    """

    root = Path(config["experiment"]["output_dir"]) / "attacks" / "smia"
    contract = shadow_contract(config)
    data_dir = root / "stage2_shadow_data"
    data = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    require_contract(data, contract, data_dir)
    artifacts = data.get("shadow_data_sha256", {})
    for name in ("shadow_interactions.csv", "shadow_train_interactions.csv", "shadow_validation_interactions.csv", "shadow_holdout_interactions.csv", "shadow_social_edges.csv", "attack_train_pairs.csv"):
        require_contract(artifacts, {name: file_sha256(data_dir / name)}, data_dir / name)
    if stage == "smia_shadow_data":
        return contract
    model_dir = root / "stage2_shadow"
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    require_contract(metadata, contract, model_dir)
    # 所有Embedding都由载回的同一个最佳模型导出；逐文件审计防止只替换其中一张表。
    for name in ("model.ckpt", "user_embeddings.pt", "item_embeddings.pt", "social_user_embeddings.pt", "behavior_user_embeddings.pt", "smia_raw_auxiliary_embeddings.pt"):
        require_contract(metadata.get("artifact_sha256", {}), {name: file_sha256(model_dir / name)}, model_dir / name)
    contract.update({
        "source_shadow_checkpoint_sha256": file_sha256(model_dir / "model.ckpt"),
        "source_shadow_embeddings_sha256": file_sha256(model_dir / "smia_raw_auxiliary_embeddings.pt"),
    })
    if stage == "smia_shadow":
        return contract
    feature_dir = root / "stage3_features"
    features = json.loads((feature_dir / "metadata.json").read_text(encoding="utf-8"))
    require_contract(features, contract, feature_dir)
    feature_sha = file_sha256(feature_dir / "user_features.pt")
    require_contract(features, {"feature_sha256": feature_sha}, feature_dir)
    contract["source_feature_sha256"] = feature_sha
    if stage == "smia_features":
        return contract
    name = "training_metadata.json" if stage == "smia_attack" else "attack_metrics.json"
    metrics_path = root / "stage4_attack" / name
    require_contract(json.loads(metrics_path.read_text(encoding="utf-8")), contract, metrics_path)
    return contract


class SMIAShadowEarlyStopping(PublishedTopKShadowEarlyStopping):
    """SMIA适配器：保留作者双辅助分支打分及原检查点键，避免协议发生漂移。"""

    def __init__(self, *, config: dict, topk: dict[int, list[int]], num_items: int, contract: dict, existing_checkpoint: dict | None = None) -> None:
        """仅注入SMIA配置；采样、早停计数和随机状态恢复统一复用公共引擎。"""

        super().__init__(
            settings=shadow_settings(config), seed=int(config["seed"]),
            topk=topk, num_items=num_items, contract=contract,
            scoring="smia_auxiliary", state_prefix="smia",
            existing_checkpoint=existing_checkpoint,
        )
