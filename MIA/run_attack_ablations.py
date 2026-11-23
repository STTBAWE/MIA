"""Our-MIA 消融实验的独立运行与汇总入口。

所属阶段：在完整攻击实验之后复用公共 Stage 1/2，并按消融需要复用或重建 Stage 3。
输入：正式运行配置、影子嵌入、目标 Top-K、统一社交划分和可选正式 Stage 3 表示。
核心处理：按配置移除指定的表示分支、编码步骤或配对特征，
再使用与正式方法完全相同的 Stage 4 训练和验证选择协议。
输出：每项消融独立的表示缓存、攻击检查点、指标、日志及增量 diagnostics.csv。
下游使用：消融表、机制分析与正式方法归因；不同消融禁止混用缓存。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

MIA_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = MIA_ROOT.parent
if str(MIA_ROOT) not in sys.path:
    sys.path.insert(0, str(MIA_ROOT))

from data.bundle import (
    FIXED_RANK_NO_TRANSFORMER_METHOD,
    RANK_TRANSFORMER_ENCODER_METHOD,
    RANK_TRANSFORMER_NO_SHADOW_USER_METHOD,
    SHADOW_USER_ONLY_METHOD,
    SINGLE_TOKEN_RANK_TRANSFORMER_METHOD,
    UNIFORM_RANK_TRANSFORMER_ENCODER_METHOD,
    USER_REPR_CACHE_SCHEMA_VERSION,
    UserReprCache,
    load_bundle,
    save_bundle,
)
from attacks.checkpoints import ATTACK_SELECTION_PROTOCOL
from data.io import read_json, write_json
from run_mia_pipeline import (
    BACKBONES,
    DATASETS,
    DEFENSES,
    build_experiment_config,
    configs_match_for_resume,
    format_command,
    resolve_project_path,
)
from utils.artifacts import get_data_dir
from utils.config import dump_config_text, load_config
from utils.metrics import F1_THRESHOLD_SELECTION_PROTOCOL
from train.ours_shadow import audit_shadow


ABLATIONS = (
    "no_neighbor_aug",
    "no_residual_transformer",
    "shadow_user_only",
    "no_shadow_user",
)
ABLATION_METHODS = {
    "no_neighbor_aug": RANK_TRANSFORMER_ENCODER_METHOD,
    "no_residual_transformer": FIXED_RANK_NO_TRANSFORMER_METHOD,
    "shadow_user_only": SHADOW_USER_ONLY_METHOD,
    "no_shadow_user": RANK_TRANSFORMER_NO_SHADOW_USER_METHOD,
    "uniform_rank_weight": UNIFORM_RANK_TRANSFORMER_ENCODER_METHOD,
    "no_rank_segments": SINGLE_TOKEN_RANK_TRANSFORMER_METHOD,
    "neighbor_only": RANK_TRANSFORMER_ENCODER_METHOD,
}
# 单 token 消融复用池化和 InfoNCE 训练，邻居独立消融直接复用完整编码器。
TRAIN_ENCODER_ABLATIONS = {"no_shadow_user", "uniform_rank_weight", "no_rank_segments"}
REUSE_ENCODER_ABLATIONS = {"no_neighbor_aug", "neighbor_only"}


def _target_topk_dir(source_ours_root: Path) -> Path:
    """由 ``run/attacks/ours`` 定位两种攻击共享的Top-K目录。"""

    return source_ours_root.parents[1] / "common" / "target_topk"


FEATURE_MODES = {
    "no_neighbor_aug": "legacy",
    "no_residual_transformer": "neighbor_aug",
    "shadow_user_only": "neighbor_aug",
    "no_shadow_user": "neighbor_aug",
    "uniform_rank_weight": "neighbor_aug",
    "no_rank_segments": "neighbor_aug",
    "neighbor_only": "neighbor_only",
}
SUMMARY_FIELDS = [
    "source_run_tag",
    "dataset",
    "backbone",
    "defense",
    "seed",
    "ablation",
    "status",
    "encoder_method",
    "feature_mode",
    "representation_dim",
    "input_dim",
    "selected_encoder_epoch",
    "selected_attack_epoch",
    "selected_attack_lr",
    "selected_attack_global_step",
    "selected_attack_epoch_fraction",
    "attack_selection_protocol",
    "selected_decision_threshold",
    "threshold_selection_protocol",
    "validation_auc",
    "validation_f1",
    "validation_f1_at_0_5",
    "balanced_auc",
    "balanced_f1",
    "balanced_f1_at_0_5",
    "x10_auc",
    "x10_f1",
    "x10_f1_at_0_5",
    "x100_auc",
    "x100_f1",
    "x100_f1_at_0_5",
    "source_topk_sha256",
    "train_negative_sha256",
    "metrics_path",
]


def parse_args() -> argparse.Namespace:
    """解析正式实验来源、消融集合、运行模式和产物根目录。"""

    parser = argparse.ArgumentParser(description="Run Ours attack ablations from completed experiments.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, required=True)
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=["design"])
    parser.add_argument("--defenses", nargs="+", choices=DEFENSES, default=["nodef"])
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    # 默认保留原四项；补充消融与等权池化对照通过参数单独选择。
    parser.add_argument("--ablations", nargs="+", choices=tuple(ABLATION_METHODS), default=list(ABLATIONS))
    parser.add_argument("--python", default=sys.executable or "python")
    parser.add_argument("--output_root", default="outputs")
    parser.add_argument("--run_tag", default="main", help="Formal run tag used as the source.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--collect_only", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    """分块计算文件 SHA256，避免一次性把大型样本文件读入内存。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path, description: str) -> None:
    """要求上游产物存在，否则给出包含用途的明确错误。"""

    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def validate_source_paths(config: dict[str, Any], source_root: Path, ablation: str) -> None:
    """按消融类型检查公共划分及其实际复用的正式产物。

    只改分类输入的消融复用正式 Stage 3，重新编码列表的消融需要影子物品嵌入。
    """

    shared_data = Path(get_data_dir(config))
    shared_splits = Path(config["experiment"]["shared_dir"]) / "splits"
    required = {
        shared_data / "prepared" / "dataset_bundle.json": "prepared dataset bundle",
        shared_splits / "observed_edges.csv": "observed social edges",
        shared_splits / "val_pos.csv": "validation positives",
        shared_splits / "val_neg.csv": "validation negatives",
        shared_splits / "test_pos.csv": "test positives",
        shared_splits / "test_neg_balanced.csv": "balanced test negatives",
        shared_splits / "test_neg_x10.csv": "x10 test negatives",
        shared_splits / "test_neg_x100.csv": "x100 test negatives",
        source_root / "stage2_shadow" / "user_embeddings.pt": "shadow user embeddings",
    }
    if ablation in REUSE_ENCODER_ABLATIONS:
        required[source_root / "stage3_encoder" / "user_repr_cache.json"] = "formal Stage 3 cache"
    if ablation in TRAIN_ENCODER_ABLATIONS or ablation == "no_residual_transformer":
        required[_target_topk_dir(source_root) / "topk_target.csv"] = "target Top-K"
        required[source_root / "stage2_shadow" / "item_embeddings.pt"] = "shadow item embeddings"
    for path, description in required.items():
        require_file(path, description)


def _validated_shadow_users(config: dict[str, Any], source_root: Path) -> tuple[Any, torch.Tensor]:
    """读取 Stage 2 影子用户嵌入并校验 ``[U,D]`` 形状与有限性。"""

    import torch

    from train.recommender_common import load_dataset_bundle

    dataset_bundle = load_dataset_bundle(
        str(Path(get_data_dir(config)) / "prepared" / "dataset_bundle.json")
    )
    embedding_dim = int(config["model"]["embedding_dim"])
    users = torch.load(source_root / "stage2_shadow" / "user_embeddings.pt", map_location="cpu").float()
    if tuple(users.shape) != (dataset_bundle.num_users, embedding_dim):
        raise ValueError("Shadow user embedding shape does not match dataset/config")
    if not torch.isfinite(users).all():
        raise FloatingPointError("Shadow user embeddings contain NaN or Inf")
    return dataset_bundle, users.contiguous()


def save_deterministic_representation(
    representation: torch.Tensor,
    stage3_dir: Path,
    *,
    method: str,
    ablation: str,
    config: dict[str, Any],
    source_root: Path,
    extra_metadata: dict[str, Any] | None = None,
) -> UserReprCache:
    """保存无训练参数消融的冻结表示及带方法签名的缓存清单。

    Args:
        representation: 待保存用户矩阵，形状 ``[U,D_ablation]``。
        stage3_dir: 当前消融独立的 Stage 3 目录。
        method: 必须写入缓存并由 Stage 4 校验的编码方法标识。
        ablation: 消融名称。
        config: 完整实验配置。
        source_root: 被复用的正式 Our-MIA 产物目录。
        extra_metadata: 可选机制诊断字段。

    Returns:
        已写入磁盘的 ``UserReprCache`` 描述对象。

    Raises:
        ValueError: 表示不是二维有限张量。
    """

    import torch

    from attacks.diagnostics import representation_diagnostics
    from train.target_graph import sha256_file

    # 1. 将表示规范为 CPU float 连续矩阵，并拒绝 NaN/Inf。
    representation = representation.float().cpu().contiguous()
    if representation.ndim != 2 or not torch.isfinite(representation).all():
        raise ValueError("Ablation representation must be a finite rank-2 tensor")
    stage3_dir.mkdir(parents=True, exist_ok=True)
    representation_path = stage3_dir / "user_representations.pt"
    metadata_path = stage3_dir / "metadata.json"
    source_topk_sha256 = sha256_file(_target_topk_dir(source_root) / "topk_target.csv")
    # 2. 保存独立表示张量和解释该消融来源/维度的元数据。
    torch.save(representation, representation_path)
    # 与正式 Stage 4 共用来源协议；只省略编码器训练，不省略影子和表示校验。
    contract = audit_shadow(config, source_root / "stage2_shadow",
        _target_topk_dir(source_root) / "topk_target.csv",
        Path(config["experiment"]["shared_dir"]) / "splits/observed_edges.csv")
    metadata = {
        **contract,
        "ablation": ablation,
        "encoder_method": method,
        "cache_schema_version": USER_REPR_CACHE_SCHEMA_VERSION,
        "training_strategy": "deterministic_no_train_ablation_v1",
        "selected_epoch": None,
        "representation_dim": int(representation.shape[1]),
        "source_experiment_root": str(source_root),
        "source_topk_sha256": source_topk_sha256,
        "user_representation_sha256": sha256_file(representation_path),
        "encoder_checkpoint_sha256": "",
        "final_diagnostics": representation_diagnostics(representation, seed=int(config["seed"])),
    }
    # 3. 合并该消融特有的排名池化或来源诊断。
    if extra_metadata:
        metadata.update(extra_metadata)
    write_json(metadata_path, metadata)
    # 4. 写入正式 Stage 4 可读取、但方法标识严格隔离的缓存清单。
    cache = UserReprCache(
        schema_version=USER_REPR_CACHE_SCHEMA_VERSION,
        encoder_method=method,
        encoder_checkpoint_path=None,
        user_representation_path=str(representation_path),
        representation_dim=int(representation.shape[1]),
        metadata_path=str(metadata_path),
        source_topk_sha256=source_topk_sha256,
    )
    save_bundle(str(stage3_dir / "user_repr_cache.json"), cache)
    return cache


def build_no_transformer(config: dict[str, Any], source_root: Path, stage3_dir: Path) -> None:
    """生成“影子用户 + 原始五段排名池化”表示，不构造或训练 Transformer。

    五段 token 仍使用正式方法的固定连续分段与对数权重，因此该变体只删除
    Transformer 的残差学习，最终维度仍为 ``D + 5D = 384``（默认 D=64）。

    Args:
        config: 完整正式实验配置。
        source_root: 被复用的正式 Our-MIA 分支目录。
        stage3_dir: 当前消融的独立 Stage 3 输出目录。
    """

    # 1. 加载并校验影子用户/物品嵌入及共享目标 Top-K。
    import torch

    from data.io import read_topk_csv
    from train.train_encoder_contrastive import build_ranked_item_tensors, precompute_rank_tokens

    dataset_bundle, shadow_users = _validated_shadow_users(config, source_root)
    embedding_dim = int(config["model"]["embedding_dim"])
    num_segments = int(config["encoder"]["num_rank_segments"])
    topk_length = int(config["target"]["topk"])
    shadow_items = torch.load(source_root / "stage2_shadow" / "item_embeddings.pt", map_location="cpu").float()
    if tuple(shadow_items.shape) != (dataset_bundle.num_items, embedding_dim):
        raise ValueError("Shadow item embedding shape does not match dataset/config")
    topk = read_topk_csv(_target_topk_dir(source_root) / "topk_target.csv")
    # 2. 把变长字典整理成固定 ``[U,K]`` ID 与有效位掩码。
    ranked_ids, ranked_mask = build_ranked_item_tensors(
        topk, dataset_bundle.num_users, dataset_bundle.num_items, topk_length
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 3. 只做固定五段对数池化，明确跳过 Transformer 和 InfoNCE。
    tokens, token_mask = precompute_rank_tokens(
        ranked_ids,
        ranked_mask,
        shadow_items.to(device),
        num_rank_segments=num_segments,
        batch_size=int(config["encoder"]["batch_size"]),
        device=device,
        rank_weighting="log",
    )
    # 4. 拼接 ``[U,D]`` 影子用户与 ``[U,5D]`` 原始排名 token 并冻结保存。
    representation = torch.cat([shadow_users, tokens.flatten(start_dim=1)], dim=-1)
    save_deterministic_representation(
        representation,
        stage3_dir,
        method=FIXED_RANK_NO_TRANSFORMER_METHOD,
        ablation="no_residual_transformer",
        config=config,
        source_root=source_root,
        extra_metadata={
            "rank_pooling": "fixed_contiguous_global_log_discount",
            "average_valid_rank_segments": float(token_mask.sum(dim=1).float().mean().item()),
            "transformer_delta_ratio": 0.0,
        },
    )


def build_shadow_only(config: dict[str, Any], source_root: Path, stage3_dir: Path) -> None:
    """直接保存 ``[U,D]`` 影子用户嵌入，完全移除 Top-K 与 Stage 3 编码器。"""

    _, shadow_users = _validated_shadow_users(config, source_root)
    save_deterministic_representation(
        shadow_users,
        stage3_dir,
        method=SHADOW_USER_ONLY_METHOD,
        ablation="shadow_user_only",
        config=config,
        source_root=source_root,
        extra_metadata={"representation_source": "frozen_stage2_shadow_user_embeddings"},
    )


def validate_cache(stage3_dir: Path, expected_method: str) -> UserReprCache:
    """验证表示缓存方法、二维形状和记录维度，防止消融间错误复用。"""

    import torch

    cache = load_bundle(str(stage3_dir / "user_repr_cache.json"), UserReprCache)
    if cache.encoder_method != expected_method:
        raise ValueError(
            f"Ablation cache mismatch: got {cache.encoder_method!r}, expected {expected_method!r}"
        )
    representation = torch.load(cache.user_representation_path, map_location="cpu")
    if representation.ndim != 2 or representation.shape[1] != cache.representation_dim:
        raise ValueError("Invalid ablation representation cache")
    return cache


def reuse_formal_stage3(source_root: Path, stage3_dir: Path, ablation: str) -> None:
    """为分类输入消融引用正式 Stage 3 表示，不复制或改写原张量。"""

    source_cache = validate_cache(source_root / "stage3_encoder", RANK_TRANSFORMER_ENCODER_METHOD)
    stage3_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = stage3_dir / "metadata.json"
    write_json(
        metadata_path,
        {
            # 复用正式表示时同时保留其完整来源链及内容哈希。
            **read_json(Path(source_cache.metadata_path)),
            "ablation": ablation,
            "encoder_method": RANK_TRANSFORMER_ENCODER_METHOD,
            "representation_reused_without_copy": True,
            "source_stage3_cache": str(source_root / "stage3_encoder" / "user_repr_cache.json"),
            "source_topk_sha256": source_cache.source_topk_sha256,
        },
    )
    save_bundle(
        str(stage3_dir / "user_repr_cache.json"),
        UserReprCache(
            schema_version=USER_REPR_CACHE_SCHEMA_VERSION,
            encoder_method=RANK_TRANSFORMER_ENCODER_METHOD,
            encoder_checkpoint_path=source_cache.encoder_checkpoint_path,
            user_representation_path=source_cache.user_representation_path,
            representation_dim=source_cache.representation_dim,
            metadata_path=str(metadata_path),
            source_topk_sha256=source_cache.source_topk_sha256,
        ),
    )


def run_step(command: list[str], log_path: Path) -> None:
    """执行一个消融子阶段，同时把合并后的标准输出写入独立日志。

    Args:
        command: 不经 shell 拼接的子进程参数列表。
        log_path: 当前消融子阶段的 UTF-8 日志路径。

    Raises:
        RuntimeError: 子进程非零退出；日志路径随错误一并给出。
    """

    # 1. 显示子命令并创建该消融的独立日志目录。
    print(f"[RUN] {format_command(command)}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    child_env = os.environ.copy()
    child_env.setdefault("PYTHONUTF8", "1")
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    # 2. 合并 stdout/stderr，逐行同步到终端和 UTF-8 日志。
    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        process = subprocess.Popen(
            command,
            cwd=str(MIA_ROOT),
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            try:
                sys.stdout.write(line)
            except UnicodeEncodeError:
                encoding = sys.stdout.encoding or "utf-8"
                sys.stdout.write(
                    line.encode(encoding, errors="replace").decode(encoding, errors="replace")
                )
            sys.stdout.flush()
            log_file.write(line)
        return_code = process.wait()
    # 3. 子阶段失败时保留完整日志并阻止后续指标被误当成有效结果。
    if return_code != 0:
        raise RuntimeError(f"Ablation command failed; see {log_path}")


def metric(metrics: dict[str, Any], section: str, key: str) -> str:
    """读取并格式化 ``[0,1]`` 内的 AUC/F1；缺失字段返回空字符串。"""

    value = metrics.get(section, {}).get(key, "")
    if value == "":
        return ""
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"Invalid attack metric {section}.{key}={value}")
    return f"{value:.8f}"


def f1_at_half(metrics: dict[str, Any], section: str) -> str:
    """读取固定0.5阈值F1，兼容内嵌字段与独立回归指标节。"""

    value = metrics.get(section, {}).get("f1_at_0_5", "")
    if value == "":
        value = metrics.get(f"{section}_at_0_5", {}).get("f1", "")
    if value == "":
        return ""
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"Invalid attack metric {section}.f1_at_0_5={value}")
    return f"{value:.8f}"


def collect_row(
    config: dict[str, Any],
    *,
    source_tag: str,
    ablation: str,
    status: str,
    metrics_path: Path,
) -> dict[str, Any]:
    """把一项完整模型或消融指标规范化为 diagnostics.csv 的单行。

    读取指标时同时核对编码方法与 Stage 4 feature mode，避免看似完成但实际
    混用了其他消融缓存的结果进入论文汇总。

    Args:
        config: 当前实验完整配置。
        source_tag: 被比较正式运行的 run_tag。
        ablation: ``full_reference`` 或当前消融名称。
        status: 当前产物状态。
        metrics_path: 对应 Stage 4 指标路径。

    Returns:
        可直接写入消融 diagnostics.csv 的规范化行。
    """

    # 1. 读取可选指标，并推导该行必须满足的方法/特征模式。
    metrics = read_json(metrics_path) if metrics_path.exists() else {}
    expected_method = (
        RANK_TRANSFORMER_ENCODER_METHOD if ablation == "full_reference" else ABLATION_METHODS[ablation]
    )
    expected_feature = "neighbor_aug" if ablation == "full_reference" else FEATURE_MODES[ablation]
    # 2. 已有指标必须与消融定义一致，否则拒绝汇总混合缓存。
    if metrics:
        if metrics.get("encoder_method") != expected_method:
            raise ValueError(f"Mixed encoder cache recorded at {metrics_path}")
        if metrics.get("feature_mode") != expected_feature:
            raise ValueError(f"Mixed feature mode recorded at {metrics_path}")
        if metrics.get("attack_selection_protocol") != ATTACK_SELECTION_PROTOCOL:
            raise ValueError(f"Obsolete Stage 4 selection protocol at {metrics_path}")
        if metrics.get("threshold_selection_protocol") != F1_THRESHOLD_SELECTION_PROTOCOL:
            raise ValueError(f"Missing validation-only F1 threshold protocol at {metrics_path}")
        source_run_dir = (
            metrics_path.parents[3]
            if ablation == "full_reference"
            else Path(config["ablation"]["source_experiment_root"]).parents[1]
        )
        source_topk_path = source_run_dir / "common" / "target_topk" / "topk_target.csv"
        require_file(source_topk_path, "source target Top-K")
        if metrics.get("source_topk_sha256") != sha256_file(source_topk_path):
            raise ValueError(f"Attack metrics belong to a different target Top-K: {metrics_path}")
    train_neg = metrics_path.parent / "train_neg.csv"
    defense_name = str(config["experiment"].get("defense_name", ""))
    # 3. 规范化验证、三种测试比例、模型选择位置和负样本哈希。
    return {
        "source_run_tag": source_tag,
        "dataset": config["dataset"]["name"],
        "backbone": config["recommender"]["target_backbone"],
        "defense": defense_name,
        "seed": config["seed"],
        "ablation": ablation,
        "status": status,
        "encoder_method": metrics.get("encoder_method", ""),
        "feature_mode": metrics.get("feature_mode", ""),
        "representation_dim": metrics.get("representation_dim", ""),
        "input_dim": metrics.get("input_dim", ""),
        "selected_encoder_epoch": metrics.get("selected_encoder_epoch", ""),
        "selected_attack_epoch": metrics.get("selected_attack_epoch", ""),
        "selected_attack_lr": metrics.get("selected_attack_lr", ""),
        "selected_attack_global_step": metrics.get("selected_attack_global_step", ""),
        "selected_attack_epoch_fraction": metrics.get("selected_attack_epoch_fraction", ""),
        "attack_selection_protocol": metrics.get("attack_selection_protocol", ""),
        "selected_decision_threshold": metrics.get("selected_decision_threshold", ""),
        "threshold_selection_protocol": metrics.get("threshold_selection_protocol", ""),
        "validation_auc": metric(metrics, "validation", "auc"),
        "validation_f1": metric(metrics, "validation", "f1"),
        "validation_f1_at_0_5": f1_at_half(metrics, "validation"),
        "balanced_auc": metric(metrics, "test_balanced", "auc"),
        "balanced_f1": metric(metrics, "test_balanced", "f1"),
        "balanced_f1_at_0_5": f1_at_half(metrics, "test_balanced"),
        "x10_auc": metric(metrics, "test_x10", "auc"),
        "x10_f1": metric(metrics, "test_x10", "f1"),
        "x10_f1_at_0_5": f1_at_half(metrics, "test_x10"),
        "x100_auc": metric(metrics, "test_x100", "auc"),
        "x100_f1": metric(metrics, "test_x100", "f1"),
        "x100_f1_at_0_5": f1_at_half(metrics, "test_x100"),
        "source_topk_sha256": metrics.get("source_topk_sha256", ""),
        "train_negative_sha256": (
            str(metrics.get("train_negative_sha256") or "")
            or (sha256_file(train_neg) if train_neg.exists() else "")
        ),
        "metrics_path": str(metrics_path),
    }


def summary_key(row: dict[str, Any]) -> tuple[str, str, str, str, str, str]:
    """返回唯一实验键，用于局部重跑时增量更新而不丢失旧行。"""

    return tuple(str(row[key]) for key in (
        "source_run_tag", "dataset", "backbone", "defense", "seed", "ablation"
    ))


def upsert_summary(path: Path, new_rows: list[dict[str, Any]]) -> None:
    """按实验键更新汇总表，保留本次运行范围之外的历史消融结果。"""

    rows: dict[tuple[str, ...], dict[str, Any]] = {}
    if path.exists():
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                rows[summary_key(row)] = row
    for row in new_rows:
        rows[summary_key(row)] = row
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))


def main() -> None:
    """遍历正式实验与所选消融，执行所需阶段并维护统一汇总表。

    核心逻辑：
    1. 定位正式运行及公共上游产物；
    2. 为每项消融建立隔离配置和输出目录；
    3. 复用或确定性生成对应 Stage 3 表示；
    4. 复用正式 Stage 4 公平选择协议训练、评估攻击器；
    5. 将完整模型参考行和消融行增量写入汇总表。
    """

    # 1. 解析运行范围并确定独立消融汇总位置。
    args = parse_args()
    output_root = resolve_project_path(args.output_root)
    # 消融宽表是诊断表，避免与固定12列的正式 summary.csv 混淆。
    summary_path = output_root / "attack_ablations" / "diagnostics.csv"
    rows: list[dict[str, Any]] = []

    # 2. 遍历正式实验键；每个键先记录 full_reference，再处理所选消融。
    for dataset in args.datasets:
        for backbone in args.backbones:
            for defense in args.defenses:
                for seed in args.seeds:
                    source_run_dir = (
                        output_root
                        / "runs"
                        / args.run_tag
                        / dataset
                        / f"{backbone}_{defense}"
                        / f"seed{seed}"
                    )
                    source_root = source_run_dir / "attacks" / "ours"
                    source_config_path = source_run_dir / "config.resolved.yaml"
                    if source_config_path.exists():
                        source_config = load_config(str(source_config_path))
                    else:
                        source_config = build_experiment_config(
                            dataset,
                            backbone,
                            defense,
                            seed,
                            args.resume,
                            output_root=output_root,
                            run_tag=args.run_tag,
                        )
                    # 服务器产物拉回本地后，resolved config中的绝对目录仍指向旧机器。
                    # 运行身份由当前output_root、实验键和共享签名确定，因此在内存中
                    # 重定位编排目录；文件内容及源码配置不被改写。
                    source_config["experiment"]["output_dir"] = str(source_run_dir)
                    source_signature = str(source_config["experiment"]["shared_signature"])
                    source_config["experiment"]["shared_dir"] = str(
                        output_root
                        / "shared"
                        / dataset
                        / f"seed{seed}"
                        / source_signature
                    )
                    source_config["experiment"]["defense_name"] = defense
                    full_metrics = source_root / "stage4_attack" / "attack_metrics.json"
                    rows.append(
                        collect_row(
                            source_config,
                            source_tag=args.run_tag,
                            ablation="full_reference",
                            status="reference" if full_metrics.exists() else "missing_reference",
                            metrics_path=full_metrics,
                        )
                    )

                    # 3. 每项消融使用独立目录，配置中显式写入方法与特征模式签名。
                    for ablation in args.ablations:
                        variant_root = (
                            output_root
                            / "attack_ablations"
                            / args.run_tag
                            / dataset
                            / f"{backbone}_{defense}"
                            / f"seed{seed}"
                            / ablation
                        )
                        stage3_dir = variant_root / "stage3_encoder"
                        stage4_dir = variant_root / "stage4_attack"
                        metrics_path = stage4_dir / "attack_metrics.json"
                        config = json.loads(json.dumps(source_config))
                        config["experiment"].update(
                            {
                                "resume": bool(args.resume),
                                "output_dir": str(variant_root),
                                "source_run_dir": str(source_run_dir),
                                "defense_name": defense,
                            }
                        )
                        config["attack"]["feature_mode"] = FEATURE_MODES[ablation]
                        config["encoder"]["rank_weighting"] = (
                            "uniform" if ablation == "uniform_rank_weight" else "log"
                        )
                        if ablation == "no_rank_segments":
                            config["encoder"]["num_rank_segments"] = 1
                        config["ablation"] = {
                            "name": ablation,
                            "encoder_method": ABLATION_METHODS[ablation],
                            # 所有消融子入口统一接收 run/attacks/ours，而非 run 根目录。
                            "source_experiment_root": str(source_root),
                        }
                        print(f"\n=== {dataset}/{backbone}/{defense}/seed{seed}/{ablation} ===")
                        print(f"[SOURCE] {source_root}")
                        print(f"[OUTPUT] {variant_root}")

                        # 4. 完成结果可直接收集；执行模式下才生成表示并重跑 Stage 4。
                        if metrics_path.exists():
                            status = "skipped_complete"
                        elif args.collect_only:
                            status = "missing_metrics"
                        elif not args.execute:
                            print("[DRY-RUN] No files will be written.")
                            status = "dry_run"
                        else:
                            validate_source_paths(config, source_root, ablation)
                            config_path = variant_root / "config.resolved.yaml"
                            if variant_root.exists() and any(variant_root.iterdir()):
                                if not args.resume:
                                    raise FileExistsError(
                                        f"Partial ablation output exists at {variant_root}; use --resume."
                                    )
                                if not config_path.exists():
                                    raise FileNotFoundError(
                                        f"Cannot resume ablation without config.resolved.yaml: {variant_root}"
                                    )
                                existing_config = load_config(str(config_path))
                                if not configs_match_for_resume(existing_config, config):
                                    raise ValueError(
                                        "Ablation resume config differs from the existing resolved config."
                                    )
                            variant_root.mkdir(parents=True, exist_ok=True)
                            config_path.write_text(dump_config_text(config), encoding="utf-8")
                            # 4.1 编码输入变化时重训 InfoNCE；仅删配对通道时复用表示。
                            if ablation in TRAIN_ENCODER_ABLATIONS:
                                run_step(
                                    [
                                        args.python,
                                        "train/train_encoder_contrastive.py",
                                        "--config",
                                        str(config_path),
                                        "--stage3_dir",
                                        str(stage3_dir),
                                    ],
                                    variant_root / "logs" / "encoder.log",
                                )
                            elif ablation in REUSE_ENCODER_ABLATIONS:
                                reuse_formal_stage3(source_root, stage3_dir, ablation)
                            elif ablation == "no_residual_transformer":
                                build_no_transformer(config, source_root, stage3_dir)
                            elif ablation == "shadow_user_only":
                                build_shadow_only(config, source_root, stage3_dir)
                            validate_cache(stage3_dir, ABLATION_METHODS[ablation])
                            # 4.2 消融共用正式攻击训练与最终评估入口。
                            run_step(
                                [
                                    args.python,
                                    "train/train_attack.py",
                                    "--config",
                                    str(config_path),
                                    "--stage3_dir",
                                    str(stage3_dir),
                                    "--stage4_dir",
                                    str(stage4_dir),
                                ],
                                variant_root / "logs" / "attack.log",
                            )
                            run_step(
                                [
                                    args.python,
                                    "eval/evaluate_attack.py",
                                    "--config",
                                    str(config_path),
                                    "--stage3_dir",
                                    str(stage3_dir),
                                    "--stage4_dir",
                                    str(stage4_dir),
                                ],
                                variant_root / "logs" / "eval.log",
                            )
                            require_file(metrics_path, "completed attack metrics")
                            status = "ok"

                        # 5. 校验产物签名后更新本轮内存行，并及时落盘以承受中途中断。
                        rows.append(
                            collect_row(
                                config,
                                source_tag=args.run_tag,
                                ablation=ablation,
                                status=status,
                                metrics_path=metrics_path,
                            )
                        )
                        if args.collect_only or args.execute:
                            upsert_summary(summary_path, rows)

    if args.collect_only or args.execute:
        upsert_summary(summary_path, rows)
        print(f"\nablation diagnostics csv: {summary_path}")
    else:
        print("\n[DRY-RUN] No ablation artifacts were changed.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
