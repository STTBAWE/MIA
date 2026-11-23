"""最终攻击评估：只加载Stage 4由验证集选出的一个攻击器。

本文件不会继续训练或重新选择学习率。它分别在验证集、balanced测试集以及
x10/x100不平衡测试集上计算指标，并把所选学习率、epoch和训练步写入结果，
供主运行器汇总。Stage 4的候选训练曲线保留在同目录 ``metadata.json`` 中。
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

from attacks.checkpoints import validate_attack_checkpoint
from attacks.features import build_observed_neighbor_context, get_attack_input_dim
from attacks.inference import score_pair_set
from data.bundle import (
    USER_REPR_CACHE_SCHEMA_VERSION,
    UserReprCache,
    load_bundle,
)
from data.io import read_json, read_pairs_csv, write_json
from models.mlp import AttackMLP
from train.target_graph import sha256_file
from train.ours_shadow import audit_representation
from utils.artifacts import get_split_dir, get_stage_dir
from utils.checkpoint import load_checkpoint
from utils.config import load_config
from utils.logging import get_logger, log_config
from utils.metrics import binary_classification_metrics
from utils.seed import set_seed


def main() -> None:
    """加载冻结表示和最终攻击器，完成一次不参与模型选择的测试评估。"""

    parser = argparse.ArgumentParser(description="Evaluate the frozen-representation attack.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--artifact_dir", default=None)
    parser.add_argument("--stage3_dir", default=None)
    parser.add_argument("--stage4_dir", default=None)
    args = parser.parse_args()
    # 1. 加载配置、Stage 3表示和observed图；表示在本阶段保持冻结。
    config = load_config(args.config)
    set_seed(config["seed"])
    stage3_dir = args.stage3_dir or get_stage_dir(config, "stage3_encoder", args.artifact_dir)
    stage4_dir = args.stage4_dir or get_stage_dir(config, "stage4_attack", args.artifact_dir)
    Path(stage4_dir).mkdir(parents=True, exist_ok=True)
    split_dir = get_split_dir(config, args.artifact_dir)
    logger = get_logger("evaluate_attack", str(Path(stage4_dir) / "evaluate.log"))
    log_config(logger, config)

    cache = load_bundle(str(Path(stage3_dir) / "user_repr_cache.json"), UserReprCache)
    source_root = config.get("ablation", {}).get("source_experiment_root")
    if source_root:
        current_topk_path = (
            Path(source_root).parent.parent / "common" / "target_topk" / "topk_target.csv"
        )
    elif args.stage3_dir:
        # Stage 3来自其他run_tag时，使用同一来源运行的公共Top-K完成哈希校验。
        source_stage3_dir = Path(args.stage3_dir).resolve()
        current_topk_path = (
            source_stage3_dir.parents[2] / "common" / "target_topk" / "topk_target.csv"
        )
    else:
        current_topk_path = (
            Path(get_stage_dir(config, "target_topk", args.artifact_dir)) / "topk_target.csv"
        )
    if cache.source_topk_sha256 != sha256_file(current_topk_path):
        raise ValueError("Stage 3 cache and current target Top-K SHA256 do not match")
    # 最终测试仅接受与当前影子最佳模型和冻结用户表示完全同源的攻击器。
    source_contract = audit_representation(
        config, Path(stage3_dir), current_topk_path, Path(split_dir) / "observed_edges.csv",
    )
    user_representations = torch.load(cache.user_representation_path, map_location="cpu").float()
    if user_representations.ndim != 2 or user_representations.shape[1] != cache.representation_dim:
        raise ValueError("Stage 3 representation dimension does not match its cache")
    observed_edges = read_pairs_csv(Path(split_dir) / "observed_edges.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_mode = config["attack"].get("feature_mode", "legacy")
    input_dim = get_attack_input_dim(cache.representation_dim, feature_mode)
    model = AttackMLP(
        input_dim=input_dim,
        hidden_dims=config["attack"]["hidden_dims"],
        dropout=float(config["attack"]["dropout"]),
    ).to(device)
    # 2. 根目录attack.ckpt已经由验证集从三个学习率中选出。
    checkpoint = load_checkpoint(Path(stage4_dir) / "attack.ckpt", map_location=str(device))
    validate_attack_checkpoint(
        checkpoint,
        feature_mode=feature_mode,
        input_dim=input_dim,
        representation_dim=cache.representation_dim,
        encoder_method=cache.encoder_method,
        source_topk_sha256=cache.source_topk_sha256,
        source_contract_expected=source_contract,
    )
    model.load_state_dict(checkpoint["model_state"])
    user_representations = user_representations.to(device).detach()
    neighbor_context = (
        build_observed_neighbor_context(user_representations, observed_edges)
        if feature_mode in {"neighbor_aug", "neighbor_only"}
        else None
    )
    score_common = {
        "model": model,
        "user_representations": user_representations,
        "device": device,
        "batch_size": int(config["attack"]["batch_size"]),
        "feature_mode": feature_mode,
        "neighbor_context": neighbor_context,
    }
    selected_threshold = float(checkpoint["selected_decision_threshold"])

    def evaluate_with_frozen_threshold(
        positive_pairs: list[tuple[int, int]],
        negative_pairs: list[tuple[int, int]],
    ) -> tuple[dict[str, float], dict[str, float]]:
        """单次推理同时计算验证阈值和固定0.5下的指标。"""

        probabilities, labels = score_pair_set(
            positive_pairs=positive_pairs,
            negative_pairs=negative_pairs,
            **score_common,
        )
        metrics = binary_classification_metrics(probabilities, labels, threshold=selected_threshold)
        metrics_at_half = binary_classification_metrics(probabilities, labels, threshold=0.5)
        metrics["f1_at_0_5"] = metrics_at_half["f1"]
        return metrics, metrics_at_half

    # 3. 验证集用于复核保存阈值；下面三个测试集从不反向影响模型选择。
    val_metrics, val_at_half = evaluate_with_frozen_threshold(
        read_pairs_csv(Path(split_dir) / "val_pos.csv"),
        read_pairs_csv(Path(split_dir) / "val_neg.csv"),
    )
    test_pos = read_pairs_csv(Path(split_dir) / "test_pos.csv")
    test_balanced, test_balanced_at_half = evaluate_with_frozen_threshold(
        test_pos,
        read_pairs_csv(Path(split_dir) / "test_neg_balanced.csv"),
    )
    test_x10, test_x10_at_half = evaluate_with_frozen_threshold(
        test_pos,
        read_pairs_csv(Path(split_dir) / "test_neg_x10.csv"),
    )
    test_x100, test_x100_at_half = evaluate_with_frozen_threshold(
        test_pos,
        read_pairs_csv(Path(split_dir) / "test_neg_x100.csv"),
    )
    selected_encoder_epoch = None
    if cache.encoder_checkpoint_path is not None:
        encoder_checkpoint_path = Path(cache.encoder_checkpoint_path)
        if not encoder_checkpoint_path.exists():
            raise FileNotFoundError(
                f"Encoder checkpoint recorded by Stage 3 does not exist: {encoder_checkpoint_path}"
            )
        selected_encoder_epoch = load_checkpoint(
            encoder_checkpoint_path, map_location="cpu"
        ).get("epoch")
    stage4_metadata_path = Path(stage4_dir) / "metadata.json"
    stage4_metadata = read_json(stage4_metadata_path) if stage4_metadata_path.exists() else {}
    selected_candidate = stage4_metadata.get("selected_candidate", {})
    output = {
        **source_contract,
        "encoder_method": cache.encoder_method,
        "cache_schema_version": USER_REPR_CACHE_SCHEMA_VERSION,
        "representation_dim": cache.representation_dim,
        "input_dim": input_dim,
        "feature_mode": feature_mode,
        "selected_encoder_epoch": selected_encoder_epoch,
        "selected_attack_epoch": checkpoint.get("selected_attack_epoch", checkpoint["epoch"]),
        "selected_attack_lr": checkpoint.get("selected_attack_lr", checkpoint["learning_rate"]),
        "selected_attack_global_step": checkpoint.get(
            "selected_attack_global_step", checkpoint["global_step"]
        ),
        "selected_attack_epoch_fraction": checkpoint.get(
            "selected_attack_epoch_fraction", checkpoint["epoch_fraction"]
        ),
        "attack_selection_protocol": checkpoint.get(
            "attack_selection_protocol", checkpoint["selection_protocol"]
        ),
        "attack_candidate_summaries": checkpoint.get(
            "attack_candidate_summaries", stage4_metadata.get("candidate_summaries", [])
        ),
        "selected_attack_candidate": selected_candidate,
        "selected_decision_threshold": selected_threshold,
        "threshold_selection_protocol": checkpoint["threshold_selection_protocol"],
        "source_topk_sha256": cache.source_topk_sha256,
        "train_negative_path": stage4_metadata.get("train_negative_path"),
        "train_negative_sha256": stage4_metadata.get("train_negative_sha256"),
        "validation": val_metrics,
        "validation_at_0_5": val_at_half,
        "test_balanced": test_balanced,
        "test_balanced_at_0_5": test_balanced_at_half,
        "test_x10": test_x10,
        "test_x10_at_0_5": test_x10_at_half,
        "test_x100": test_x100,
        "test_x100_at_0_5": test_x100_at_half,
    }
    # 4. 保存论文汇总所需指标和完整模型选择证据。
    write_json(Path(stage4_dir) / "attack_metrics.json", output)
    logger.info("Validation metrics: %s", val_metrics)
    logger.info("Balanced test metrics: %s", test_balanced)
    logger.info("Imbalanced x10 metrics: %s", test_x10)
    logger.info("Imbalanced x100 metrics: %s", test_x100)


if __name__ == "__main__":
    main()
