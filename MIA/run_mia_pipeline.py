"""统一实验平台的内部编排引擎。

主运行器按公共→数据集→推荐骨干→防御→可选override合并配置，为每个实验建立独立
输出目录，同时让相同dataset/seed共享预处理、社交划分和候选集合。它按顺序调度
preprocess、Stage 1目标推荐器和Top-K由五种攻击共享；Stage 2起分别调度Our-MIA与
SMIA，En_MIARS/En_MINER复用SMIA影子，SR-MIARS独立训练无权影子。
用户应从根目录的 ``run_experiment.py`` 启动。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MIA_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = MIA_ROOT.parent
CONFIG_ROOT = PROJECT_ROOT / "configs"
if str(MIA_ROOT) not in sys.path:
    sys.path.insert(0, str(MIA_ROOT))

from utils.runtime_env import configure_runtime_environment

configure_runtime_environment()

from utils.config import compose_configs, dump_config_text
from defend.item_replacement import validate_item_replacement_config, audit_item_replacement_artifacts
from train.target_graph import TARGET_SOCIAL_GRAPH_PROTOCOL, load_target_social_graph
from utils.checkpoint import load_checkpoint
from utils.sampled_ranking import DEFENSE_REAPPLIED_SAMPLED_RANKING_PROTOCOL
from utils.summary import build_standard_summary_row, upsert_summary
from baselines.smia.shadow_training import audit_shadow_artifacts, shadow_settings
from baselines.social_attacks import METHODS as SOCIAL_ATTACKS
from train.ours_shadow import (
    audit_shadow as audit_ours_shadow,
    audit_representation as audit_ours_representation,
    shadow_settings as ours_shadow_settings,
)


# Delicious标签与Gowalla签到均用独立读取器去重、二值化，不能把第三列当作评分。
DATASETS = ("flickr", "ciao", "epinions", "yelp", "lastfm", "ciaodvd", "douban_movie", "delicious", "douban_book", "gowalla")
BACKBONES = ("design", "diffnetpp")
DEFENSES = ("nodef", "sal", "item_replacement", "jaccard_graph", "nonfriend_mean", "similar_nonfriend")
ATTACKS = ("ours", "smia", *SOCIAL_ATTACKS, "sr_miars")
SHARED_INPUTS_SCHEMA = "shared_inputs_v2"
COMMON_STAGES = (
    "preprocess",
    "split",
    "target",
    "topk",
    "rec_eval",
)
OURS_STAGES = ("ours_shadow", "ours_encoder", "ours_attack", "ours_eval")
SMIA_STAGES = ("smia_shadow_data", "smia_shadow", "smia_features", "smia_attack", "smia_eval")
# 新 baseline 共用 SMIA 前两个影子阶段，只新增各自的特征、分类器和测试。
SOCIAL_ATTACK_STAGES = tuple(f"{name}_{stage}" for name in SOCIAL_ATTACKS
                             for stage in ("features", "attack", "eval"))
# SR-MIARS 使用独立无权影子，不隐式运行 Ours 或 SMIA 的影子阶段。
SR_MIARS_STAGES = tuple(f"sr_miars_{stage}" for stage in ("shadow", "features", "attack", "eval"))
STAGE_ALIASES = {
    "preprocess": "preprocess",
    "split": "split",
    "social_split": "split",
    "target": "target",
    "train_target": "target",
    "topk": "topk",
    "generate_topk": "topk",
    "rec_eval": "rec_eval",
    "recommender_eval": "rec_eval",
    "shadow": "ours_shadow",
    "train_shadow": "ours_shadow",
    "encoder": "ours_encoder",
    "train_encoder": "ours_encoder",
    "attack": "ours_attack",
    "train_attack": "ours_attack",
    "eval": "ours_eval",
    "evaluate": "ours_eval",
    **{stage: stage for stage in OURS_STAGES + SMIA_STAGES + SOCIAL_ATTACK_STAGES + SR_MIARS_STAGES},
}
_VERIFIED_SHARED_MANIFESTS: set[tuple[Any, ...]] = set()


def parse_args() -> argparse.Namespace:
    """解析数据集、骨干、防御、seed、阶段和输出隔离参数。"""

    parser = argparse.ArgumentParser(description="Run the reproducible MIA pipeline matrix.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, required=True)
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=["design"])
    parser.add_argument("--defenses", nargs="+", choices=DEFENSES, default=["nodef"])
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, default=["ours"])
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--topk", type=int, default=None, help="Shared target Top-K; default comes from common config (50).")
    parser.add_argument("--data_root", default=None, help="Raw dataset root; defaults to ../raw dataset.")
    parser.add_argument("--python", default=sys.executable or "python")
    parser.add_argument("--output_root", default="outputs")
    parser.add_argument("--run_tag", default="main")
    parser.add_argument(
        "--target_source_run_dir",
        default=None,
        help=(
            "Read an already completed run's immutable Stage 1 target model instead of "
            "training a new target recommender. Intended for controlled post-processing studies."
        ),
    )
    parser.add_argument(
        "--stage3_source_run_tag",
        default=None,
        help="Reuse a compatible Stage 3 cache from another run tag when rerunning attack/eval.",
    )
    parser.add_argument("--override_config", default=None)
    parser.add_argument("--sr_miars_optimizer", choices=("adam", "sgd"), default=None,
                        help="Override only the SR-MIARS classifier optimizer; Adam uses lr=0.001, SGD uses lr=0.05.")
    parser.add_argument("--sr_miars_lr", type=float, default=None,
                        help="Override the SR-MIARS classifier learning rate after optimizer selection.")
    parser.add_argument("--stages", nargs="+", default=["all"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--collect_only", action="store_true")
    return parser.parse_args()


def resolve_project_path(value: str | Path) -> Path:
    """把相对路径统一解析到统一项目根目录。"""

    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def normalize_stages(raw_stages: list[str], attacks: list[str]) -> list[str]:
    """把阶段别名规范为固定执行顺序中的正式名称并去重。"""

    if len(raw_stages) == 1 and raw_stages[0].lower() == "all":
        stages = list(COMMON_STAGES)
        if "ours" in attacks:
            stages.extend(OURS_STAGES)
        if "smia" in attacks:
            stages.extend(SMIA_STAGES)
        elif any(name in attacks for name in SOCIAL_ATTACKS):
            stages.extend(SMIA_STAGES[:2])
        for name in SOCIAL_ATTACKS:
            if name in attacks:
                stages.extend(f"{name}_{stage}" for stage in ("features", "attack", "eval"))
        if "sr_miars" in attacks:
            stages.extend(SR_MIARS_STAGES)
        return stages
    stages: list[str] = []
    for raw_stage in raw_stages:
        key = raw_stage.lower()
        if key not in STAGE_ALIASES:
            raise ValueError(f"Unsupported stage {raw_stage!r}")
        stage = STAGE_ALIASES[key]
        if stage not in stages:
            stages.append(stage)
    return stages


def config_layers(dataset: str, backbone: str, defense: str, attacks: list[str]) -> list[Path]:
    """按公共、数据集、骨干、防御和攻击顺序返回配置层。"""

    layers = [
        CONFIG_ROOT / "common.yaml",
        CONFIG_ROOT / "datasets" / f"{dataset}.yaml",
        CONFIG_ROOT / "backbones" / f"{backbone}.yaml",
        CONFIG_ROOT / "defenses" / f"{defense}.yaml",
    ]
    # 隐式加载影子训练配置，但不把 SMIA 分类器添加到用户请求的攻击列表。
    dependencies = ["smia"] if any(name in attacks for name in SOCIAL_ATTACKS) and "smia" not in attacks else []
    layers.extend(CONFIG_ROOT / "attacks" / f"{attack}.yaml" for attack in dependencies + attacks)
    return layers


def sha256_file(path: Path) -> str:
    """分块计算大型输入/产物文件SHA256。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _raw_input_paths(config: dict[str, Any]) -> list[Path]:
    """解析当前数据集配置声明的原始交互与社交关系文件路径。"""

    raw_cfg = config.get("raw_dataset", {})
    values: list[str] = []
    if raw_cfg.get("interactions_path"):
        values.append(str(raw_cfg["interactions_path"]))
    values.extend(str(value) for value in raw_cfg.get("interactions_paths", []))
    if raw_cfg.get("social_edges_path"):
        values.append(str(raw_cfg["social_edges_path"]))
    return [Path(value).resolve() for value in values]


def shared_signature(config: dict[str, Any]) -> str:
    """按数据内容和解析语义生成跨机器稳定的共享数据签名。

    原始文件绝对路径只是部署细节，不能决定实验身份。v2以字段角色、文件名和
    SHA256表示输入，同时保留MAT列号、过滤规则、划分和seed等真正影响结果的配置。
    """

    # 1. 把会随机器变化的绝对路径替换为稳定文件名，其余解析字段原样保留。
    raw_config_identity = json.loads(json.dumps(config["raw_dataset"]))
    raw_hashes: dict[str, dict[str, str]] = {}
    interaction_path = raw_config_identity.get("interactions_path")
    if interaction_path:
        path = Path(str(interaction_path))
        if not path.is_file():
            raise FileNotFoundError(f"Raw dataset file not found: {path}")
        raw_config_identity["interactions_path"] = path.name
        raw_hashes["interactions_path"] = {
            "filename": path.name,
            "sha256": sha256_file(path),
        }
    interaction_paths = raw_config_identity.get("interactions_paths", [])
    if interaction_paths:
        stable_names: list[str] = []
        for index, value in enumerate(interaction_paths):
            path = Path(str(value))
            if not path.is_file():
                raise FileNotFoundError(f"Raw dataset file not found: {path}")
            stable_names.append(path.name)
            raw_hashes[f"interactions_paths[{index}]"] = {
                "filename": path.name,
                "sha256": sha256_file(path),
            }
        raw_config_identity["interactions_paths"] = stable_names
    social_path_value = raw_config_identity.get("social_edges_path")
    if social_path_value:
        path = Path(str(social_path_value))
        if not path.is_file():
            raise FileNotFoundError(f"Raw dataset file not found: {path}")
        raw_config_identity["social_edges_path"] = path.name
        raw_hashes["social_edges_path"] = {
            "filename": path.name,
            "sha256": sha256_file(path),
        }
    # 2. 防御与攻击参数不影响公共数据，只绑定预处理、划分和候选协议。
    payload = {
        "schema": SHARED_INPUTS_SCHEMA,
        "dataset": config["dataset"],
        "raw_dataset": raw_config_identity,
        "raw_sha256": raw_hashes,
        "preprocessing": config["preprocessing"],
        "splits": config["splits"],
        "ranking_num_negatives": config["recommender_eval"]["num_negatives"],
        "seed": int(config["seed"]),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def make_experiment_name(dataset: str, backbone: str, defense: str, seed: int) -> str:
    """生成兼容旧日志格式的稳定实验名称。"""

    return f"{dataset}_{backbone}_{defense}_seed{seed}"


def validate_composed_config(
    config: dict[str, Any],
    dataset: str,
    backbone: str,
    defense: str,
    run_tag: str,
    attacks: list[str],
) -> None:
    """在启动实验前校验数据集、骨干、防御和关键方法配置的一致性。

    Args:
        config: 按固定层次合并后的完整配置。
        dataset: CLI 请求的数据集名称。
        backbone: CLI 请求的目标推荐骨干。
        defense: CLI 请求的防御名称。
        run_tag: 当前运行标签。
        attacks: 本次启用的攻击分支。

    Raises:
        ValueError: 身份、Top-K、攻击选择协议或防御参数不满足正式约束。
    """

    # 1. 校验实验身份字段，禁止 override 偷换数据集或目标骨干。
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_tag):
        raise ValueError("run_tag may contain only letters, digits, dot, underscore and hyphen")
    if config["dataset"]["name"] != dataset:
        raise ValueError("An override config may not change dataset.name")
    if config["recommender"]["target_backbone"] != backbone:
        raise ValueError("An override config may not change the target backbone")
    # 仅 Jaccard baseline 可使用重构图协议，其余方法仍须使用真实完整图。
    graph_protocol = TARGET_SOCIAL_GRAPH_PROTOCOL
    if defense == "jaccard_graph":
        from defend.jaccard_graph import GRAPH_PROTOCOL

        graph_protocol = GRAPH_PROTOCOL
    if config.get("target", {}).get("social_graph_protocol") != graph_protocol:
        raise ValueError(
            "target.social_graph_protocol must be "
            f"{graph_protocol!r}"
        )
    # 2. 校验共享 Top-K；Our-MIA 固定五段，因此 K 必须为 5 的正倍数。
    segments = int(config["encoder"]["num_rank_segments"])
    topk = int(config["target"]["topk"])
    if topk <= 0:
        raise ValueError("target.topk must be a positive integer")
    if "ours" in attacks and (segments != 5 or topk < segments or topk % segments != 0):
        raise ValueError("The formal attack requires target.topk divisible by five")
    for attack_name in attacks:
        if attack_name not in config.get("attack_methods", {}):
            raise ValueError(f"Missing attack configuration for {attack_name!r}")
    if (
        any(name in attacks for name in ("smia", *SOCIAL_ATTACKS))
        and config["attack_methods"]["smia"].get("implementation")
        != "smia_unified_fair_v2"
    ):
        raise ValueError("SMIA must use implementation='smia_unified_fair_v2'")
    if "ours" in attacks:
        # Ours公开Top-K留出采用独立控制器，不能借用目标推荐验证数据。
        ours_shadow_settings(config)
    if any(name in attacks for name in ("smia", *SOCIAL_ATTACKS)):
        # SMIA的作者影子留出与目标推荐验证独立，不能只打开公共早停开关。
        if topk < 3:
            raise ValueError("SMIA author-aligned shadow validation requires target.topk >= 3")
        shadow_settings(config)
    for name in SOCIAL_ATTACKS:
        if name in attacks:
            from baselines.social_attacks.pipeline import settings
            settings(config, name)
    if "sr_miars" in attacks:
        from baselines.sr_miars.pipeline import settings as sr_miars_settings
        sr_miars_settings(config)
    # 3. 校验 Stage 4 多学习率和第一轮细粒度验证协议。
    attack_cfg = config.get("attack", {})
    learning_rates = attack_cfg.get("lr_candidates")
    if not isinstance(learning_rates, list) or not learning_rates:
        raise ValueError("attack.lr_candidates must be a non-empty list")
    normalized_lrs = [float(value) for value in learning_rates]
    if any(not math.isfinite(value) or value <= 0.0 for value in normalized_lrs):
        raise ValueError("attack.lr_candidates must contain only finite positive values")
    if len(set(normalized_lrs)) != len(normalized_lrs):
        raise ValueError("attack.lr_candidates must not contain duplicates")
    fractions = attack_cfg.get("first_epoch_validation_fractions")
    if not isinstance(fractions, list) or not fractions:
        raise ValueError("attack.first_epoch_validation_fractions must be a non-empty list")
    if any(
        not math.isfinite(float(value)) or float(value) <= 0.0 or float(value) > 1.0
        for value in fractions
    ):
        raise ValueError("first-epoch validation fractions must be in (0, 1]")
    # 4. 校验防御开关和规范方法名称，nodef 提前结束防御参数检查。
    if defense == "nodef":
        if config["defense"].get("enabled"):
            raise ValueError("nodef must keep defense.enabled=false")
        return
    if not config["defense"].get("enabled"):
        raise ValueError(f"{defense} requires defense.enabled=true")
    if defense not in {"sal", "item_replacement", "jaccard_graph", "nonfriend_mean", "similar_nonfriend"}:
        raise ValueError(f"Unsupported defense: {defense}")
    if config["defense"].get("mode") != defense:
        raise ValueError(f"Defense mode mismatch for {defense}")
    if defense == "item_replacement":
        validate_item_replacement_config(config)
    elif defense == "jaccard_graph":
        from defend.jaccard_graph import validate_config

        validate_config(config)
    elif defense == "nonfriend_mean":
        from defend.nonfriend_mean import validate_config

        validate_config(config)
    elif defense == "similar_nonfriend":
        from defend.similar_nonfriend import validate_config

        validate_config(config)


def build_experiment_config(
    dataset: str,
    backbone: str,
    defense: str,
    seed: int,
    resume: bool,
    *,
    attacks: list[str] | None = None,
    topk: int | None = None,
    data_root: str | Path | None = None,
    output_root: str | Path = "outputs",
    run_tag: str = "main",
    override_config: str | Path | None = None,
    sr_miars_optimizer: str | None = None,
    sr_miars_lr: float | None = None,
) -> dict[str, Any]:
    """合并配置并注入实验名、共享目录、输出目录、run_tag 与 resume 状态。

    Args:
        dataset/backbone/defense/seed: 当前实验矩阵键。
        resume: 是否允许继续兼容产物。
        attacks: 需要运行的攻击分支，默认仅 Our-MIA。
        topk: 可选 CLI Top-K 覆盖值。
        data_root/output_root: 原始数据和统一产物根目录。
        run_tag: 隔离不同调参或评估口径的标签。
        override_config: 最后合并的小型覆盖配置。
        sr_miars_optimizer/sr_miars_lr: 仅覆盖 SR-MIARS 攻击 MLP，命令行优先于配置。

    Returns:
        已解析绝对路径、共享签名和实验身份的完整配置字典。
    """

    # 1. 按“公共→数据集→骨干→防御→攻击→override”顺序合并配置。
    selected_attacks = list(attacks or ["ours"])
    layers: list[str | Path] = list(config_layers(dataset, backbone, defense, selected_attacks))
    if override_config:
        layers.append(resolve_project_path(override_config))
    config = compose_configs(layers)
    if sr_miars_optimizer is not None or sr_miars_lr is not None:
        if "sr_miars" not in selected_attacks:
            raise ValueError("--sr_miars_optimizer/--sr_miars_lr require --attacks sr_miars")
        method = config["attack_methods"]["sr_miars"]
        if sr_miars_optimizer is not None:
            if sr_miars_optimizer not in {"adam", "sgd"}:
                raise ValueError("sr_miars_optimizer must be 'adam' or 'sgd'")
            method.update(optimizer=sr_miars_optimizer,
                          attack_lr=0.001 if sr_miars_optimizer == "adam" else 0.05)
        if sr_miars_lr is not None:
            method["attack_lr"] = sr_miars_lr
    # 2. CLI Top-K 具有最高优先级；原始数据相对路径统一锚定 data_root。
    if topk is not None:
        config.setdefault("target", {})["topk"] = int(topk)
    raw_root = resolve_project_path(data_root or config.get("data_root", "../raw dataset"))
    config["data_root"] = str(raw_root)
    raw_cfg = config.setdefault("raw_dataset", {})
    for field_name in ("interactions_path", "social_edges_path"):
        value = raw_cfg.get(field_name)
        if value and not Path(str(value)).is_absolute():
            raw_cfg[field_name] = str((raw_root / str(value)).resolve())
    if raw_cfg.get("interactions_paths"):
        raw_cfg["interactions_paths"] = [
            str(Path(str(value)).resolve())
            if Path(str(value)).is_absolute()
            else str((raw_root / str(value)).resolve())
            for value in raw_cfg["interactions_paths"]
        ]
    # 3. 注入 seed 后执行全量方法约束校验。
    config["seed"] = int(seed)
    validate_composed_config(config, dataset, backbone, defense, run_tag, selected_attacks)
    output_root_path = resolve_project_path(output_root)
    # 4. 构造当前实验专属运行目录并写入可复现身份字段。
    run_dir = output_root_path / "runs" / run_tag / dataset / f"{backbone}_{defense}" / f"seed{seed}"
    config.setdefault("experiment", {})
    config["experiment"].update(
        {
            "name": make_experiment_name(dataset, backbone, defense, seed),
            "run_tag": run_tag,
            "defense_name": defense,
            "attacks": selected_attacks,
            "resume": bool(resume),
            "output_dir": str(run_dir),
        }
    )
    # 5. 共享签名只绑定数据、划分、候选和 seed，使不同防御可安全复用公共输入。
    signature = shared_signature(config)
    shared_dir = output_root_path / "shared" / dataset / f"seed{seed}" / signature
    config["experiment"]["shared_dir"] = str(shared_dir)
    config["experiment"]["shared_signature"] = signature
    return config


def stage3_dependency_signature(config: dict[str, Any]) -> str:
    """计算Stage 1–3依赖签名，允许攻击配置升级后安全复用上游表示。

    ``attack``只影响Stage 4，``experiment``只描述输出位置，``baseline``不进入主管线；
    其余配置（含数据、模型、防御、Top-K和编码器）都必须与来源运行逐项一致。
    """

    payload = {
        key: value
        for key, value in config.items()
        if key not in {"attack", "attack_methods", "baseline", "experiment"}
    }
    payload["ours_attack_method"] = config.get("attack_methods", {}).get("ours")
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def attach_stage3_source(
    config: dict[str, Any],
    *,
    output_root: Path,
    source_run_tag: str,
) -> Path:
    """定位并校验另一个run tag的Stage 3缓存，然后写入当前实验清单。

    Args:
        config: 当前新运行的完整配置。
        output_root: 统一产物根目录。
        source_run_tag: 已完成并提供 Stage 3 的来源标签。

    Returns:
        已验证兼容的来源 Stage 3 目录。

    Raises:
        FileNotFoundError: 来源解析配置或用户表示缓存不存在。
        ValueError: 来源与当前运行的Stage 1–3依赖配置不同。
    """

    # 1. 校验来源 tag，且禁止把当前运行自身声明为外部来源。
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", source_run_tag):
        raise ValueError("stage3_source_run_tag contains unsupported characters")
    if source_run_tag == config["experiment"]["run_tag"]:
        raise ValueError("stage3_source_run_tag must differ from the new run_tag")
    # 2. 依据相同实验键定位来源配置和正式 Stage 3 缓存。
    source_run_dir = (
        output_root
        / "runs"
        / source_run_tag
        / config["dataset"]["name"]
        / f"{config['recommender']['target_backbone']}_{config['experiment']['defense_name']}"
        / f"seed{config['seed']}"
    )
    source_config_path = source_run_dir / "config.resolved.yaml"
    source_stage3_dir = source_run_dir / "attacks" / "ours" / "stage3_encoder"
    source_cache_path = source_stage3_dir / "user_repr_cache.json"
    if not source_config_path.is_file():
        raise FileNotFoundError(f"Stage 3 source config not found: {source_config_path}")
    if not source_cache_path.is_file():
        raise FileNotFoundError(f"Stage 3 source cache not found: {source_cache_path}")
    # 3. 比较 Stage 1-3 依赖签名；仅 Stage 4 参数可以不同。
    source_config = compose_configs([source_config_path])
    if stage3_dependency_signature(source_config) != stage3_dependency_signature(config):
        raise ValueError(
            "The requested Stage 3 source was trained with different upstream settings; "
            "rerun Stage 1-3 or choose a compatible source run tag."
        )
    # 相同Top-K和配置还不够，必须验证来源缓存确实由新版影子最佳模型导出。
    audit_ours_representation(
        config, source_stage3_dir, source_run_dir / "common" / "target_topk" / "topk_target.csv",
        Path(config["experiment"]["shared_dir"]) / "splits" / "observed_edges.csv",
    )
    # 4. 将已验证来源写入当前解析配置，供攻击/评估子进程显式使用。
    config["experiment"]["stage3_source_run_tag"] = source_run_tag
    config["experiment"]["stage3_source_dir"] = str(source_stage3_dir)
    config["experiment"]["stage3_dependency_signature"] = stage3_dependency_signature(config)
    return source_stage3_dir


def _target_training_signature(config: dict[str, Any]) -> str:
    """计算只覆盖目标推荐器训练依赖的稳定签名。

    Top-K长度、发布后处理防御和攻击器都不参与Stage 1训练，因此不进入签名；共享
    数据签名、模型结构、训练超参和早停协议则必须完全一致。该边界使候选函数可以
    在同一成熟推荐器上公平比较，同时禁止跨数据划分或骨干误用权重。
    """

    target_cfg = {
        key: value
        for key, value in config.get("target", {}).items()
        if key not in {"topk", "topk_user_batch_size"}
    }
    payload = {
        "dataset": config.get("dataset", {}).get("name"),
        "seed": int(config["seed"]),
        "shared_signature": config.get("experiment", {}).get("shared_signature"),
        "target_backbone": config.get("recommender", {}).get("target_backbone"),
        "model": config.get("model", {}),
        "target": target_cfg,
        "early_stopping": config.get("early_stopping", {}),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def attach_target_source(config: dict[str, Any], source_run_dir: str | Path) -> Path:
    """校验并绑定一个只读目标推荐器来源。

    当前功能只服务不改目标训练的发布后处理防御。来源Stage 1的检查点、融合/分支
    Embedding和元数据逐文件绑定SHA256。若来源本身已保存兼容的Branch Risk
    Full Top-L三路分数则直接复用；标准No Defense来源没有该私有产物时，
    当前运行会从同一冻结检查点重新、确定性地生成Top-L。
    """

    defense_cfg = config.get("defense", {})
    if bool(defense_cfg.get("target_training", False)):
        raise ValueError(
            "--target_source_run_dir cannot be used by a target-training defense such as "
            "SAL."
        )
    source_run = resolve_project_path(source_run_dir)
    if source_run == Path(config["experiment"]["output_dir"]).resolve():
        raise ValueError("Frozen target source must be a different completed run directory")
    source_config_path = source_run / "config.resolved.yaml"
    source_target_dir = source_run / "common" / "stage1_target"
    if not source_config_path.is_file():
        raise FileNotFoundError(f"Frozen target source config is missing: {source_config_path}")
    source_config = compose_configs([source_config_path])
    if bool(source_config.get("defense", {}).get("target_training", False)):
        raise ValueError("Frozen target source must come from standard target training")
    if _target_training_signature(source_config) != _target_training_signature(config):
        raise ValueError(
            "Frozen target source has different data, seed, backbone, model, or target-training "
            "settings. Choose a compatible source instead of mixing target recommenders."
        )

    required_names = (
        "model.ckpt",
        "metadata.json",
        "embedding_bundle.json",
        "user_embeddings.pt",
        "item_embeddings.pt",
        "social_user_embeddings.pt",
        "behavior_user_embeddings.pt",
    )
    if "smia" in config.get("experiment", {}).get("attacks", []):
        required_names += ("smia_raw_auxiliary_embeddings.pt",)
    missing = [name for name in required_names if not (source_target_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Frozen target source is incomplete at {source_target_dir}; missing={missing}"
        )
    source_metadata = json.loads(
        (source_target_dir / "metadata.json").read_text(encoding="utf-8")
    )
    if bool(source_metadata.get("defense_enabled", False)):
        raise ValueError("Frozen target source metadata indicates target-training defense weights")

    file_hashes = {
        name: sha256_file(source_target_dir / name)
        for name in required_names
    }
    contract = {
        "protocol": "frozen_standard_target_source_v1",
        "target_training_signature": _target_training_signature(config),
        "source_dataset": source_config.get("dataset", {}).get("name"),
        "source_backbone": source_config.get("recommender", {}).get("target_backbone"),
        "source_seed": int(source_config["seed"]),
        "source_run_tag": source_config.get("experiment", {}).get("run_tag", ""),
        "file_sha256": file_hashes,
    }
    contract_sha256 = hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    experiment = config.setdefault("experiment", {})
    experiment["target_source_run_dir"] = str(source_run)
    experiment["target_source_dir"] = str(source_target_dir)
    experiment["target_source_protocol"] = contract["protocol"]
    experiment["target_source_contract"] = contract
    experiment["target_source_contract_sha256"] = contract_sha256

    return source_target_dir


def stage_script(dataset: str, stage: str) -> str:
    """把标准阶段映射到对应Python入口文件。"""

    if stage == "preprocess":
        relative = (
            "data/preprocess_flickr.py"
            if dataset in {"flickr", "yelp", "lastfm", "ciaodvd", "douban_movie", "delicious", "douban_book", "gowalla"}
            else "data/preprocess.py"
        )
        return str(MIA_ROOT / relative)
    if stage == "split":
        return str(MIA_ROOT / "data" / "prepare_social_split.py")
    if stage.startswith("smia_"):
        return str(PROJECT_ROOT / "baselines" / "smia" / "pipeline.py")
    if any(stage.startswith(f"{name}_") for name in SOCIAL_ATTACKS):
        return str(PROJECT_ROOT / "baselines" / "social_attacks" / "pipeline.py")
    if stage in SR_MIARS_STAGES:
        return str(PROJECT_ROOT / "baselines" / "sr_miars" / "pipeline.py")
    relative = {
        "target": "train/train_target.py",
        "topk": "train/generate_topk.py",
        "rec_eval": "eval/evaluate_recommender.py",
        "ours_shadow": "train/train_shadow.py",
        "ours_encoder": "train/train_encoder_contrastive.py",
        "ours_attack": "train/train_attack.py",
        "ours_eval": "eval/evaluate_attack.py",
    }[stage]
    return str(MIA_ROOT / relative)


def build_command(
    python_bin: str,
    dataset: str,
    stage: str,
    config_path: Path,
    *,
    stage3_source_dir: Path | None = None,
) -> list[str]:
    """构造不经shell拼接的阶段子进程命令参数。"""

    command = [python_bin, stage_script(dataset, stage), "--config", str(config_path)]
    if stage.startswith("smia_") or any(stage.startswith(f"{name}_") for name in SOCIAL_ATTACKS) or stage in SR_MIARS_STAGES:
        command.extend(["--stage", stage])
    if stage3_source_dir is not None and stage in {"ours_attack", "ours_eval"}:
        command.extend(["--stage3_dir", str(stage3_source_dir)])
    return command


def format_command(command: list[str]) -> str:
    """把子进程参数格式化为适合日志展示的命令字符串。"""

    return " ".join(f'"{part}"' if " " in part else part for part in command)


def run_step(command: list[str], log_path: Path) -> int:
    """执行一个阶段并把 stdout/stderr 同时写入阶段运行日志。

    Args:
        command: 不经 shell 拼接的子进程参数列表。
        log_path: 当前阶段 UTF-8 日志路径。

    Returns:
        子进程退出码，由调用方决定是否终止整条流水线。
    """

    # 1. 展示可复制命令并创建独立阶段日志目录。
    print(f"[RUN] {format_command(command)}")
    print(f"[LOG] {log_path}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    child_env = os.environ.copy()
    # Windows终端常为GBK；强制子进程UTF-8，父进程再对当前控制台做安全降级。
    child_env.setdefault("PYTHONUTF8", "1")
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    # 2. 不经 shell 启动子进程，将 stderr 合并到 stdout 以保持时间顺序。
    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        process = subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        # 3. 同步转发到终端和 UTF-8 日志；控制台无法编码时安全替换字符。
        for line in process.stdout:
            try:
                sys.stdout.write(line)
            except UnicodeEncodeError:
                console_encoding = sys.stdout.encoding or "utf-8"
                safe_line = line.encode(console_encoding, errors="replace").decode(
                    console_encoding, errors="replace"
                )
                sys.stdout.write(safe_line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
        return process.wait()


def _git_commit() -> str:
    """读取当前 Git 提交哈希；不在仓库中时返回空字符串。"""

    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def environment_manifest() -> dict[str, Any]:
    """记录Python、平台、Torch和CUDA版本，支持实验复现。"""

    payload: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
    }
    try:
        import torch

        payload.update(
            {
                "torch": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_version": torch.version.cuda,
            }
        )
    except ModuleNotFoundError:
        payload["torch"] = None
    return payload


def write_resolved_config(config: dict[str, Any], path: Path) -> str:
    """保存完整解析配置并返回其SHA256。"""

    text = dump_config_text(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resume_comparison_payload(config: dict[str, Any]) -> dict[str, Any]:
    """移除可由当前机器重新推导的路径，保留完整实验语义用于resume比较。

    服务器和本地的 ``data_root/output_dir/shared_dir`` 必然不同，但原始文件内容已由
    ``shared_signature``约束。这里只规范化部署路径，不忽略模型、防御、攻击、seed、
    Top-K、数据解析规则或跨run的Stage 3来源标签。
    """

    payload = json.loads(json.dumps(config))
    payload.pop("data_root", None)
    experiment = payload.setdefault("experiment", {})
    for key in (
        "resume",
        "output_dir",
        "shared_dir",
        "stage3_source_dir",
        "target_source_run_dir",
        "target_source_dir",
    ):
        experiment.pop(key, None)
    # 冻结排序契约中的绝对路径只是机器部署信息；对应内容由SHA256继续约束。
    ranking_source = experiment.get("target_source_ranking")
    if isinstance(ranking_source, dict):
        ranking_source.pop("topl_path", None)
        ranking_source.pop("score_channels_path", None)
    raw_config = payload.get("raw_dataset", {})
    if raw_config.get("interactions_path"):
        raw_config["interactions_path"] = Path(str(raw_config["interactions_path"])).name
    if raw_config.get("interactions_paths"):
        raw_config["interactions_paths"] = [
            Path(str(value)).name for value in raw_config["interactions_paths"]
        ]
    if raw_config.get("social_edges_path"):
        raw_config["social_edges_path"] = Path(str(raw_config["social_edges_path"])).name
    ground_truth = payload.get("recommender_eval", {}).get("ground_truth_path")
    if ground_truth:
        payload["recommender_eval"]["ground_truth_path"] = Path(str(ground_truth)).name
    return payload


def configs_match_for_resume(existing: dict[str, Any], requested: dict[str, Any]) -> bool:
    """比较两份配置的实验语义，允许同一产物在不同机器路径下继续。"""

    return _resume_comparison_payload(existing) == _resume_comparison_payload(requested)


def _topk_only_resume_change(
    existing: dict[str, Any], requested: dict[str, Any]
) -> tuple[bool, int, int]:
    """判断两次配置是否只有共享Top-K发生变化。

    ``experiment.resume``是运行状态而不是实验定义，因此始终忽略。只有Top-K确实改变、
    且其余字段逐项一致时才返回True，防止借此绕过防御、模型或数据配置校验。
    """

    existing_copy = _resume_comparison_payload(existing)
    requested_copy = _resume_comparison_payload(requested)
    old_topk = int(existing_copy["target"]["topk"])
    new_topk = int(requested_copy["target"]["topk"])
    existing_copy["target"]["topk"] = new_topk
    return old_topk != new_topk and existing_copy == requested_copy, old_topk, new_topk


def _required_topk_downstream_stages(attacks: list[str]) -> set[str]:
    """返回改变Top-K后必须重新执行的全部依赖阶段。"""

    # 推荐评估同时记录全目录列表诊断和1+999防御重放，因此K或列表变化后必须
    # 重算；不能保留候选窗口或替换数量与当前配置不一致的旧JSON。
    required = {"topk", "rec_eval"}
    if "ours" in attacks:
        required.update(OURS_STAGES)
    if "smia" in attacks:
        required.update(SMIA_STAGES)
    elif any(name in attacks for name in SOCIAL_ATTACKS):
        required.update(SMIA_STAGES[:2])
    for name in SOCIAL_ATTACKS:
        if name in attacks:
            required.update(f"{name}_{stage}" for stage in ("features", "attack", "eval"))
    if "sr_miars" in attacks:
        required.update(SR_MIARS_STAGES)
    return required


def archive_topk_dependent_artifacts(run_dir: Path, old_topk: int, new_topk: int) -> Path:
    """非破坏性归档旧Top-K和全部攻击分支，保留Stage 1目标模型。

    目标推荐器训练不依赖Top-K，因此 ``common/stage1_target/model.ckpt`` 可以继续使用；
    Top-K文件、两种攻击的Stage 2--4以及相应编排日志都依赖旧值，统一移动到
    ``superseded/`` 后再重新生成，避免resume静默读取不兼容缓存。

    Args:
        run_dir: 当前实验运行目录。
        old_topk: 已有产物使用的 Top-K。
        new_topk: 新配置要求的 Top-K。

    Returns:
        保存旧 Top-K、攻击分支、日志与配置证据的归档目录。
    """

    # 1. 在当前运行目录内部生成唯一归档路径，并验证不会越界移动文件。
    resolved_run = run_dir.resolve()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_dir = (run_dir / "superseded" / f"topk{old_topk}_to_topk{new_topk}_{timestamp}").resolve()
    if not archive_dir.is_relative_to(resolved_run):
        raise RuntimeError(f"Unsafe Top-K archive path: {archive_dir}")
    suffix = 1
    while archive_dir.exists():
        archive_dir = (
            run_dir
            / "superseded"
            / f"topk{old_topk}_to_topk{new_topk}_{timestamp}_{suffix}"
        ).resolve()
        suffix += 1
    archive_dir.mkdir(parents=True, exist_ok=False)

    # 2. 复制旧配置/清单作为证据；Stage 1 目标模型留在原处继续复用。
    for name in ("config.resolved.yaml", "run_manifest.json"):
        source = run_dir / name
        if source.is_file():
            shutil.copy2(source, archive_dir / name)

    # 3. 两种攻击的 Stage 2-4 均依赖 Top-K，整体移动到 superseded。
    attacks_dir = run_dir / "attacks"
    if attacks_dir.exists():
        shutil.move(str(attacks_dir), str(archive_dir / "attacks"))

    # 4. 移动旧 Top-K 及其发布列表效用评估；Stage 1 目标模型继续保留。
    topk_dir = run_dir / "common" / "target_topk"
    if topk_dir.exists():
        archived_topk_dir = archive_dir / "common" / "target_topk"
        archived_topk_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(topk_dir), str(archived_topk_dir))

    recommender_eval_dir = run_dir / "common" / "recommender_eval"
    if recommender_eval_dir.exists():
        archived_eval_dir = archive_dir / "common" / "recommender_eval"
        archived_eval_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(recommender_eval_dir), str(archived_eval_dir))

    # 5. 仅归档 Top-K 及下游阶段日志，返回证据目录供运行器报告。
    logs_dir = run_dir / "logs"
    archived_logs = archive_dir / "logs"
    dependent_logs = {f"{stage}.log" for stage in OURS_STAGES + SMIA_STAGES + SOCIAL_ATTACK_STAGES + SR_MIARS_STAGES}
    dependent_logs.add("topk.log")
    dependent_logs.add("rec_eval.log")
    for name in sorted(dependent_logs):
        source = logs_dir / name
        if source.exists():
            archived_logs.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(archived_logs / name))
    return archive_dir


def write_shared_manifest(shared_dir: Path, signature: str) -> None:
    """为共享数据文件写入大小和SHA256清单。"""

    shared_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = shared_dir / "manifest.json"
    previous_files: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("signature") == signature:
            previous_files = previous.get("files", {})
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(shared_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            relative_path = path.relative_to(shared_dir).as_posix()
            stat = path.stat()
            previous_entry = previous_files.get(relative_path, {})
            unchanged = (
                previous_entry.get("size_bytes") == stat.st_size
                and previous_entry.get("mtime_ns") == stat.st_mtime_ns
                and bool(previous_entry.get("sha256"))
            )
            files[relative_path] = {
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": previous_entry["sha256"] if unchanged else sha256_file(path),
            }
    manifest_path.write_text(
        json.dumps(
            {"schema": SHARED_INPUTS_SCHEMA, "signature": signature, "files": files},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def verify_shared_manifest(shared_dir: Path, signature: str) -> None:
    """首次复用共享目录时逐文件核对签名、大小和 SHA256。

    Args:
        shared_dir: 当前数据集、seed、数据签名对应的共享目录。
        signature: 由原始数据、预处理、划分和候选配置计算的期望签名。

    Raises:
        ValueError: manifest 协议或签名不一致。
        RuntimeError: 文件集合、大小或 SHA256 与清单不一致。
    """
    # 1. 尚未生成共享目录时无需校验；后续 preprocess 会创建清单。
    if not shared_dir.exists():
        return
    manifest_path = shared_dir / "manifest.json"
    actual_paths = {
        path.relative_to(shared_dir).as_posix(): path
        for path in shared_dir.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    # 2. 有文件却无 manifest 视为来源不明，空目录则允许首次运行。
    if not manifest_path.exists():
        if actual_paths:
            raise RuntimeError(f"Shared directory has files but no manifest: {shared_dir}")
        return
    # 3. 校验清单协议、数据签名和文件集合完全一致。
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema") != SHARED_INPUTS_SCHEMA or payload.get("signature") != signature:
        raise ValueError(f"Shared manifest signature mismatch: {manifest_path}")
    expected = payload.get("files", {})
    if set(actual_paths) != set(expected):
        missing = sorted(set(expected).difference(actual_paths))
        unexpected = sorted(set(actual_paths).difference(expected))
        raise RuntimeError(
            f"Shared file set mismatch at {shared_dir}; missing={missing}, unexpected={unexpected}"
        )
    manifest_stat = manifest_path.stat()
    cache_key = (
        str(shared_dir.resolve()),
        signature,
        manifest_stat.st_size,
        manifest_stat.st_mtime_ns,
        tuple(
            (relative_path, path.stat().st_size, path.stat().st_mtime_ns)
            for relative_path, path in sorted(actual_paths.items())
        ),
    )
    # 4. 同一进程内未变更的目录跳过重复哈希，降低多攻击矩阵开销。
    if cache_key in _VERIFIED_SHARED_MANIFESTS:
        return
    # 5. 首次复用逐文件核对大小与 SHA256，防止共享输入被静默修改。
    for relative_path, path in actual_paths.items():
        entry = expected[relative_path]
        if path.stat().st_size != int(entry["size_bytes"]):
            raise RuntimeError(f"Shared file size mismatch: {path}")
        if sha256_file(path) != entry["sha256"]:
            raise RuntimeError(f"Shared file SHA256 mismatch: {path}")
    _VERIFIED_SHARED_MANIFESTS.add(cache_key)


def _file_audit(path: Path) -> dict[str, Any] | None:
    """返回单个已存在产物的路径、大小和SHA256，不存在时返回None。"""

    if not path.is_file():
        return None
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _target_stage_dir(config: dict[str, Any]) -> Path:
    """返回当前实验实际使用的Stage 1目录，支持只读冻结来源。"""

    source = config.get("experiment", {}).get("target_source_dir")
    if source:
        return Path(str(source))
    return Path(config["experiment"]["output_dir"]) / "common" / "stage1_target"


def _validate_frozen_target_contract(config: dict[str, Any]) -> None:
    """重新哈希冻结Stage 1及可选Top-L，拒绝来源在运行中被修改。"""

    experiment = config.get("experiment", {})
    contract = experiment.get("target_source_contract")
    if not contract:
        return
    if contract.get("protocol") != "frozen_standard_target_source_v1":
        raise ValueError("Unsupported frozen target source protocol")
    target_dir = _target_stage_dir(config)
    mismatched = {}
    for name, expected_sha in contract.get("file_sha256", {}).items():
        path = target_dir / str(name)
        actual_sha = sha256_file(path) if path.is_file() else None
        if actual_sha != expected_sha:
            mismatched[str(path)] = {"actual": actual_sha, "expected": expected_sha}
    ranking = experiment.get("target_source_ranking")
    if isinstance(ranking, dict):
        for path_key, sha_key in (
            ("topl_path", "topl_sha256"),
            ("score_channels_path", "score_channels_sha256"),
        ):
            path = Path(str(ranking[path_key]))
            actual_sha = sha256_file(path) if path.is_file() else None
            if actual_sha != ranking[sha_key]:
                mismatched[str(path)] = {
                    "actual": actual_sha,
                    "expected": ranking[sha_key],
                }
    if mismatched:
        raise ValueError(f"Frozen target source content changed: {mismatched}")


def _run_artifact_audit(config: dict[str, Any]) -> dict[str, Any]:
    """收集跨攻击公平性审计所需的公共与分支产物哈希。"""

    run_dir = Path(config["experiment"]["output_dir"])
    shared_dir = Path(config["experiment"]["shared_dir"])
    target_dir = _target_stage_dir(config)
    topk_dir = run_dir / "common" / "target_topk"
    candidates_dir = shared_dir / "candidates"
    negative_ratio = int(config.get("attack", {}).get("train_negative_ratio", 1))
    paths = {'prepared_dataset_bundle': shared_dir / 'data' / 'prepared' / 'dataset_bundle.json', 'target_private_social_edges': shared_dir / 'data' / 'prepared' / 'social_edges.csv', 'social_split_manifest': shared_dir / 'splits' / 'split_manifest.json', 'attacker_observed_social_edges': shared_dir / 'splits' / 'observed_edges.csv', 'validation_positive_edges': shared_dir / 'splits' / 'val_pos.csv', 'validation_negative_edges': shared_dir / 'splits' / 'val_neg.csv', 'test_positive_edges': shared_dir / 'splits' / 'test_pos.csv', 'test_negative_balanced': shared_dir / 'splits' / 'test_neg_balanced.csv', 'test_negative_x10': shared_dir / 'splits' / 'test_neg_x10.csv', 'test_negative_x100': shared_dir / 'splits' / 'test_neg_x100.csv', 'target_checkpoint': target_dir / 'model.ckpt', 'target_metadata': target_dir / 'metadata.json', 'target_topk': topk_dir / 'topk_target.csv', 'target_topk_original': topk_dir / 'topk_original.csv', 'target_topl_internal': topk_dir / 'topl_internal.csv', 'ours_attack_train_negatives': candidates_dir / f'attack_train_negatives_ratio{negative_ratio}.csv', 'smia_attack_train_pairs': run_dir / 'attacks' / 'smia' / 'stage2_shadow_data' / 'attack_train_pairs.csv'}
    mode = config.get("defense", {}).get("mode")
    if "sr_miars" in config.get("experiment", {}).get("attacks", []):
        # 新 baseline 固定 1:1 负例，即使 Ours 被单独 override 为其他比例也独立记录。
        paths["sr_miars_attack_train_negatives"] = candidates_dir / "attack_train_negatives_ratio1.csv"
        for label, relative in (("checkpoint", "model.ckpt"), ("items", "item_embeddings.pt"),
                                ("metadata", "metadata.json"), ("ui", "shadow_interactions.csv"),
                                ("observed", "shadow_observed_edges.csv")):
            paths[f"sr_miars_shadow_{label}"] = run_dir / "attacks/sr_miars/stage2_shadow" / relative
    for name in (*SOCIAL_ATTACKS, "sr_miars"):
        if name in config.get("experiment", {}).get("attacks", []):
            # 独立记录特征和模型哈希，不能把同目录下其他攻击的完成文件当作本方法。
            for label, relative in (("features", "stage3_features/metadata.json"),
                                    ("feature_inputs", "stage3_features/feature_inputs.pt"),
                                    ("best", "stage4_attack/best.ckpt"),
                                    ("training", "stage4_attack/training_metadata.json"),
                                    ("metrics", "stage4_attack/attack_metrics.json")):
                paths[f"{name}_{label}"] = run_dir / "attacks" / name / relative
    if mode in {"jaccard_graph", "nonfriend_mean", "similar_nonfriend"}:
        # 明确区分真实标签图与实际训练图，不能把重构图当作攻击真值。
        paths["target_training_social_edges"] = (
            target_dir / "jaccard_graph/social_edges.csv" if mode == "jaccard_graph"
            else paths["target_private_social_edges"])
        paths["target_baseline_manifest"] = target_dir / mode / "manifest.json"
        if mode == "nonfriend_mean":
            paths["target_nonfriend_samples"] = target_dir / mode / "nonfriends.pt"
        if mode == "similar_nonfriend":
            # 固定集合与逐轮诊断归属当前目标训练，不写入共享真值或攻击划分。
            paths["target_similar_nonfriends"] = target_dir / mode / "similar_nonfriends.pt"
            paths["target_alignment_diagnostics"] = target_dir / mode / "training_diagnostics.json"
    return {
        name: audit
        for name, path in paths.items()
        if (audit := _file_audit(path)) is not None
    }


def update_manifest(
    path: Path,
    *,
    config: dict[str, Any],
    config_sha256: str,
    command: list[str],
    stage_status: dict[str, str],
) -> None:
    """更新当前运行的命令、Git、环境和各阶段状态清单。

    Args:
        path: ``run_manifest.json`` 输出路径。
        config: 当前完整解析配置。
        config_sha256: 已写入配置文件的 SHA256。
        command: 用户可复现的根入口命令。
        stage_status: 每个公共/攻击阶段的当前状态。
    """

    # 1. 审计原始数据与当前已经产生的公共/攻击产物。
    raw_inputs = {
        str(path): _file_audit(path)
        for path in _raw_input_paths(config)
        if path.is_file()
    }
    artifacts = _run_artifact_audit(config)
    # 2. 提取所有攻击必须共享的目标模型、Top-K 和隐藏评估边哈希。
    fairness_keys = (
        "target_private_social_edges",
        "target_training_social_edges",
        "attacker_observed_social_edges",
        "target_checkpoint",
        "target_topk",
        "validation_positive_edges",
        "validation_negative_edges",
        "test_positive_edges",
        "test_negative_balanced",
        "test_negative_x10",
        "test_negative_x100",
    )
    common_hashes = {
        name: artifacts[name]["sha256"]
        for name in fairness_keys
        if name in artifacts
    }
    target_metadata_path = _target_stage_dir(config) / "metadata.json"
    target_metadata = (
        json.loads(target_metadata_path.read_text(encoding="utf-8"))
        if target_metadata_path.is_file()
        else {}
    )
    # 3. 记录命令、环境、配置和每个阶段状态，构成完整复现清单。
    payload = {
        "schema": "unified_mia_smia_manifest_v2",
        "experiment": config["experiment"]["name"],
        "run_tag": config["experiment"]["run_tag"],
        "attacks": list(config["experiment"]["attacks"]),
        "topk": int(config["target"]["topk"]),
        "data_root": config["data_root"],
        "shared_signature": config["experiment"]["shared_signature"],
        "config_sha256": config_sha256,
        "command": command,
        "environment": environment_manifest(),
        "raw_inputs": raw_inputs,
        "artifacts": artifacts,
        "target_graph_contract": {
            "target_social_graph_protocol": config["target"]["social_graph_protocol"],
            "target_social_graph_sha256": common_hashes.get(
                "target_training_social_edges" if config["defense"]["mode"] == "jaccard_graph"
                else "target_private_social_edges", ""),
            "attacker_observed_graph_sha256": common_hashes.get(
                "attacker_observed_social_edges", ""
            ),
            "num_target_social_edges": target_metadata.get("num_target_social_edges", ""),
            **({"target_defense_contract": target_metadata.get("target_defense_contract", {})}
               if config["defense"]["mode"] in {"jaccard_graph", "nonfriend_mean", "similar_nonfriend"} else {}),
        },
        "target_source_contract": config.get("experiment", {}).get(
            "target_source_contract", {}
        ),
        # 各攻击在manifest中显式引用同一组公共哈希，便于汇总前自动审计公平性。
        "fairness_contract": {
            "schema": "shared_target_topk_hidden_edges_v2",
            "per_attack": {
                attack_name: dict(common_hashes)
                for attack_name in config["experiment"]["attacks"]
            },
        },
        "stage_status": stage_status,
    }
    # 4. 原子逻辑由调用方阶段边界控制；此处稳定排序写入当前快照。
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def collect_summary_row(
    config: dict[str, Any], status: str, attack_name: str
) -> dict[str, Any]:
    """从原始指标组装一行12列结果；不完整实验返回空字典。

    Args:
        config: 当前实验完整配置。
        status: 该攻击分支的完成状态；保留参数以兼容既有调度接口。
        attack_name: 已注册的攻击方法标识。

    Returns:
        含六个身份字段、四项推荐指标和两项攻击指标的完整行；若任一核心指标
        缺失则返回空字典，统一写入器会将其排除。
    """

    # 1. 定位公共推荐指标和指定攻击分支的最终指标。
    del status
    run_dir = Path(config["experiment"]["output_dir"])
    attack_path = run_dir / "attacks" / attack_name / "stage4_attack" / "attack_metrics.json"
    rec_path = run_dir / "common" / "recommender_eval" / "recommender_metrics.json"
    # 2. 仅重跑 Stage 4 时可从兼容来源 run 读取同一推荐评估结果。
    if not rec_path.exists() and config["experiment"].get("stage3_source_dir"):
        source_run_dir = Path(config["experiment"]["stage3_source_dir"]).parents[2]
        rec_path = source_run_dir / "common" / "recommender_eval" / "recommender_metrics.json"
    # 3. 缺少任一原始结果时不生成行；Summary 只展示完整实验。
    if not attack_path.is_file() or not rec_path.is_file():
        return {}
    attack = json.loads(attack_path.read_text(encoding="utf-8")) if attack_path.exists() else {}
    rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}
    # 4. 公共写入模块统一选择原始或发布后1+999口径，并排除不完整行。
    row = build_standard_summary_row(
        config=config,
        recommender_metrics=rec,
        attack_metrics=attack,
        attack_name=attack_name,
    )
    return row or {}


def _run_has_outputs(run_dir: Path) -> bool:
    """判断运行目录是否已有任何配置、日志或模型产物。"""

    return run_dir.is_dir() and any(run_dir.iterdir())


def _completed_attack_status(config: dict[str, Any], attack_name: str, stages: list[str]) -> str:
    """根据最终评估文件判断汇总行是完成、部分完成还是缺失指标。"""

    run_dir = Path(config["experiment"]["output_dir"])
    metrics_path = run_dir / "attacks" / attack_name / "stage4_attack" / "attack_metrics.json"
    if metrics_path.is_file():
        return "ok"
    expected_eval = f"{attack_name}_eval"
    return "missing_metrics" if expected_eval in stages else "partial"


def _stage_completion_file(config: dict[str, Any], stage: str) -> Path:
    """返回能够证明某阶段完整结束的哨兵文件。"""

    run_dir = Path(config["experiment"]["output_dir"])
    shared_dir = Path(config["experiment"]["shared_dir"])
    sentinels = {
        "preprocess": shared_dir / "data" / "prepared" / "dataset_bundle.json",
        "split": shared_dir / "splits" / "split_manifest.json",
        "target": _target_stage_dir(config) / "embedding_bundle.json",
        "topk": run_dir / "common" / "target_topk" / "topk_target.csv",
        "rec_eval": run_dir / "common" / "recommender_eval" / "recommender_metrics.json",
        "ours_shadow": run_dir / "attacks" / "ours" / "stage2_shadow" / "embedding_bundle.json",
        "ours_encoder": run_dir / "attacks" / "ours" / "stage3_encoder" / "user_repr_cache.json",
        "ours_attack": run_dir / "attacks" / "ours" / "stage4_attack" / "attack.ckpt",
        "ours_eval": run_dir / "attacks" / "ours" / "stage4_attack" / "attack_metrics.json",
        "smia_shadow_data": run_dir / "attacks" / "smia" / "stage2_shadow_data" / "metadata.json",
        "smia_shadow": run_dir / "attacks" / "smia" / "stage2_shadow" / "embedding_bundle.json",
        "smia_features": run_dir / "attacks" / "smia" / "stage3_features" / "metadata.json",
        "smia_attack": run_dir / "attacks" / "smia" / "stage4_attack" / "training_metadata.json",
        "smia_eval": run_dir / "attacks" / "smia" / "stage4_attack" / "attack_metrics.json",
    }
    for name in (*SOCIAL_ATTACKS, "sr_miars"):
        root = run_dir / "attacks" / name
        sentinels.update({f"{name}_features": root / "stage3_features/metadata.json",
                          f"{name}_attack": root / "stage4_attack/training_metadata.json",
                          f"{name}_eval": root / "stage4_attack/attack_metrics.json"})
    # bundle 在公共训练器导出中途已生成，必须等独立原子完成标记才能跳过阶段。
    sentinels["sr_miars_shadow"] = run_dir / "attacks/sr_miars/stage2_shadow/completion.json"
    return sentinels[stage]


def _read_artifact_json(path: Path, stage: str) -> dict[str, Any]:
    """读取已完成阶段的JSON证据，并把损坏文件视为不可续跑产物。"""

    if not path.is_file():
        raise FileNotFoundError(
            f"Cannot resume completed stage {stage!r}: audit file is missing: {path}"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Cannot resume completed stage {stage!r}: invalid JSON audit file: {path}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError(
            f"Cannot resume completed stage {stage!r}: expected a JSON object: {path}"
        )
    return payload


def _require_artifact_fields(
    payload: dict[str, Any],
    expected: dict[str, Any],
    *,
    stage: str,
    path: Path,
) -> None:
    """逐项核对完成产物的方法版本、数据哈希和选择协议。"""

    mismatched = {
        key: {"actual": payload.get(key), "expected": value}
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatched:
        raise ValueError(
            f"Cannot resume completed stage {stage!r}: obsolete or incompatible artifact "
            f"at {path}; mismatched={mismatched}. Use a new run_tag and rerun this stage."
        )


def _count_csv_records(path: Path) -> int:
    """使用CSV表头规则统计数据行，供目标私有图边数审计。"""

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def _target_graph_contract_from_files(config: dict[str, Any]) -> dict[str, Any]:
    """核对真实图、实际训练图及目标防御身份，攻击者 observed 图始终独立。"""

    shared_dir = Path(config["experiment"]["shared_dir"])
    private_graph = shared_dir / "data" / "prepared" / "social_edges.csv"
    observed_graph = shared_dir / "splits" / "observed_edges.csv"
    for path in (private_graph, observed_graph):
        if not path.is_file():
            raise FileNotFoundError(f"Social-graph audit input is missing: {path}")
    if config.get("defense", {}).get("mode") in {"jaccard_graph", "nonfriend_mean", "similar_nonfriend"}:
        from data.bundle import DatasetBundle, load_bundle

        bundle = load_bundle(str(shared_dir / "data/prepared/dataset_bundle.json"), DatasetBundle)
        graph = load_target_social_graph(config, bundle)
        return {**graph.metadata(), "attacker_observed_graph_sha256": sha256_file(observed_graph)}
    return {
        "target_social_graph_protocol": TARGET_SOCIAL_GRAPH_PROTOCOL,
        "target_social_graph_sha256": sha256_file(private_graph),
        "num_target_social_edges": _count_csv_records(private_graph),
        "attacker_observed_graph_sha256": sha256_file(observed_graph),
    }


def _validate_target_checkpoint_for_resume(
    config: dict[str, Any], target_contract: dict[str, Any]
) -> Path:
    """读取目标检查点并核对完整私有图契约，返回检查点路径。

    ``metadata.json`` 只是便于查看的旁路证据；真正被Top-K和攻击分支加载的是
    ``model.ckpt``。因此resume审计不能只信任metadata，必须同时检查模型文件内部
    保存的图协议和哈希，避免“元数据是新的、权重却来自旧图”的混合产物。
    """

    checkpoint_path = _target_stage_dir(config) / "model.ckpt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Target checkpoint is missing during resume audit: {checkpoint_path}"
        )
    checkpoint = load_checkpoint(str(checkpoint_path), map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Target checkpoint is not a mapping: {checkpoint_path}")
    if checkpoint.get("target_defense_contract") != target_contract.get("target_defense_contract"):
        raise ValueError("Target checkpoint belongs to a different training baseline/configuration")
    _require_artifact_fields(
        checkpoint,
        target_contract,
        stage="target",
        path=checkpoint_path,
    )
    return checkpoint_path


def _ours_source_topk_path(
    config: dict[str, Any], stage3_source_dir: Path | None
) -> Path:
    """定位Our-MIA当前Stage 3实际绑定的目标Top-K。"""

    if stage3_source_dir is not None:
        return stage3_source_dir.resolve().parents[2] / "common" / "target_topk" / "topk_target.csv"
    return (
        Path(config["experiment"]["output_dir"])
        / "common"
        / "target_topk"
        / "topk_target.csv"
    )


def validate_completed_stage_for_resume(
    config: dict[str, Any],
    stage: str,
    *,
    stage3_source_dir: Path | None = None,
) -> None:
    """在统一入口跳过完成阶段前验证其新协议身份。

    主要职责：堵住“哨兵文件存在便直接跳过”的旧入口漏洞。目标阶段重新核对完整
    私有图，所有下游阶段重新核对Top-K SHA；攻击阶段还必须声明当前模型选择和
    验证阈值协议。这样各子脚本即使没有被再次启动，旧统一版产物也不能静默混入
    ``semantic_fix_v2``。

    Args:
        config: 当前运行的完整解析配置。
        stage: 即将因 ``--resume`` 被跳过的阶段名称。
        stage3_source_dir: 可选的跨run-tag Our-MIA Stage 3来源。

    Raises:
        FileNotFoundError: 完成产物缺少必要审计文件或当前依赖。
        ValueError: 方法版本、图、Top-K、缓存schema或阈值协议不一致。
    """

    # 1. 预处理与划分由共享manifest逐文件校验，无需重复解释阶段语义。
    if stage in {"preprocess", "split"}:
        return
    run_dir = Path(config["experiment"]["output_dir"])
    target_contract = _target_graph_contract_from_files(config)
    if config.get("defense", {}).get("mode") in {"jaccard_graph", "nonfriend_mean", "similar_nonfriend"} and stage not in {"target", "topk"}:
        # 新 baseline 的所有下游缓存都以实际目标模型的图/损失身份为前提。
        _validate_target_checkpoint_for_resume(config, target_contract)

    # 2. 三个公共阶段必须共同引用同一完整目标图；Top-K还绑定K值与CSV本身。
    if stage == "target":
        path = _target_stage_dir(config) / "metadata.json"
        _require_artifact_fields(
            _read_artifact_json(path, stage), target_contract, stage=stage, path=path
        )
        _validate_target_checkpoint_for_resume(config, target_contract)
        return
    if stage == "topk":
        _validate_frozen_target_contract(config)
        checkpoint = _validate_target_checkpoint_for_resume(config, target_contract)
        topk_dir = run_dir / "common/target_topk"
        path = topk_dir / "metadata.json"
        expected = {**target_contract, "topk": int(config["target"]["topk"]),
                    "topk_sha256": sha256_file(topk_dir/"topk_target.csv"),
                    "target_checkpoint_sha256": sha256_file(checkpoint)}
        if config["experiment"].get("target_source_contract"):
            expected.update(target_source_protocol=config["experiment"]["target_source_protocol"],
                target_source_contract_sha256=config["experiment"]["target_source_contract_sha256"])
        _require_artifact_fields(_read_artifact_json(path, stage), expected, stage=stage, path=path)
        if config.get("defense", {}).get("mode") == "item_replacement":
            from data.bundle import DatasetBundle, load_bundle
            bundle = load_bundle(str(Path(config["experiment"]["shared_dir"])/"data/prepared/dataset_bundle.json"), DatasetBundle)
            audit_item_replacement_artifacts(config, bundle, topk_dir/"item_replacement", "global")
            # 发布 CSV 必须等于已绑定的核心输出，避免只校验元数据而漏掉列表篡改。
            import torch
            from data.io import read_topk_csv
            saved = torch.load(topk_dir/"item_replacement/global/lists.pt", map_location="cpu", weights_only=False)
            if read_topk_csv(str(topk_dir/"topk_target.csv")) != dict(zip(saved["user_ids"].tolist(), saved["items"].tolist())):
                raise ValueError("item_replacement publication differs from frozen core output")
        return
    if stage == "rec_eval":
        path = run_dir/"common/recommender_eval/recommender_metrics.json"
        metadata = _read_artifact_json(path, stage)
        _require_artifact_fields(metadata, target_contract, stage=stage, path=path)
        if config.get("defense", {}).get("mode") == "item_replacement":
            from data.bundle import DatasetBundle, load_bundle
            bundle = load_bundle(str(Path(config["experiment"]["shared_dir"])/"data/prepared/dataset_bundle.json"), DatasetBundle)
            topk_dir = run_dir/"common/target_topk"
            audit_item_replacement_artifacts(config, bundle, topk_dir/"item_replacement", "global")
            audit_item_replacement_artifacts(config, bundle, path.parent/"item_replacement", "sampled_test")
            _require_artifact_fields(metadata, {
                "published_topk_sha256": sha256_file(topk_dir/"topk_target.csv"),
                "original_topk_sha256": sha256_file(topk_dir/"topk_original.csv"),
                "defense_reapplied_sampled_ranking_protocol": DEFENSE_REAPPLIED_SAMPLED_RANKING_PROTOCOL,
            }, stage=stage, path=path)
            if not metadata.get("defense_reapplied_sampled_ranking"):
                raise ValueError("item_replacement requires defended 1+999 recommendation metrics")
            binding = _read_artifact_json(path.parent/"item_replacement/source_binding.json", stage)
            if binding["candidate_sha256"] != metadata["candidate_sha256"]:
                raise ValueError("item_replacement sampled candidate binding mismatch")
        return

    if stage in SR_MIARS_STAGES:
        from baselines.sr_miars.pipeline import audit_artifacts as audit_sr_miars
        audit_sr_miars(config, stage.rsplit("_", 1)[1])
        return
    for name in SOCIAL_ATTACKS:
        if stage.startswith(f"{name}_"):
            from baselines.social_attacks.pipeline import audit_artifacts
            audit_artifacts(config, name, stage.rsplit("_", 1)[1])
            return

    # 3. Our-MIA的Stage 2--4必须逐级绑定产生表示的同一Top-K。
    ours_topk_path = _ours_source_topk_path(config, stage3_source_dir)
    current_ours_topk_sha = sha256_file(ours_topk_path)
    ours_contract = {}
    if stage.startswith("ours_"):
        # 同Top-K下更换影子模型也会改变表示，因此逐级绑定影子/编码器/用户表示。
        observed_path = Path(config["experiment"]["shared_dir"]) / "splits" / "observed_edges.csv"
        if stage == "ours_shadow":
            audit_ours_shadow(config, run_dir / "attacks" / "ours" / "stage2_shadow", ours_topk_path, observed_path)
        else:
            source_stage3 = stage3_source_dir or run_dir / "attacks" / "ours" / "stage3_encoder"
            ours_contract = audit_ours_representation(config, source_stage3, ours_topk_path, observed_path)
    if stage == "ours_shadow":
        path = run_dir / "attacks" / "ours" / "stage2_shadow" / "embedding_bundle.json"
        _require_artifact_fields(
            _read_artifact_json(path, stage),
            {"source_topk_sha256": current_ours_topk_sha},
            stage=stage,
            path=path,
        )
        return
    if stage == "ours_encoder":
        path = (
            (stage3_source_dir / "user_repr_cache.json")
            if stage3_source_dir is not None
            else run_dir / "attacks" / "ours" / "stage3_encoder" / "user_repr_cache.json"
        )
        _require_artifact_fields(
            _read_artifact_json(path, stage),
            {
                "schema_version": 4,
                "encoder_method": "fixed_rank5_residual_transformer",
                "source_topk_sha256": current_ours_topk_sha,
            },
            stage=stage,
            path=path,
        )
        return
    if stage in {"ours_attack", "ours_eval"}:
        path = run_dir / "attacks" / "ours" / "stage4_attack" / (
            "metadata.json" if stage == "ours_attack" else "attack_metrics.json"
        )
        expected = {
            **ours_contract,
            "source_topk_sha256": current_ours_topk_sha,
            "threshold_selection_protocol": "validation_f1_max_v1",
        }
        if stage == "ours_attack":
            expected.update(
                {
                    "training_strategy": "separate_frozen_repr_bce_multilr_stepval_v2",
                    "selection_protocol": "validation_auc_only_multilr_subepoch_calibrated_f1_v2",
                }
            )
        else:
            expected["attack_selection_protocol"] = (
                "validation_auc_only_multilr_subepoch_calibrated_f1_v2"
            )
        _require_artifact_fields(
            _read_artifact_json(path, stage), expected, stage=stage, path=path
        )
        return

    # 4. 先逐级审计新版影子选择协议，拒绝复用旧固定轮数模型或其派生特征/攻击。
    audit_shadow_artifacts(config, stage)
    smia_topk_path = run_dir / "common" / "target_topk" / "topk_target.csv"
    current_smia_topk_sha = sha256_file(smia_topk_path)
    smia_root = run_dir / "attacks" / "smia"
    if stage == "smia_shadow_data":
        path = smia_root / "stage2_shadow_data" / "metadata.json"
        expected = {
            "implementation": "smia_unified_fair_v2",
            "topk": int(config["target"]["topk"]),
            "topk_sha256": current_smia_topk_sha,
        }
    elif stage == "smia_shadow":
        path = smia_root / "stage2_shadow" / "embedding_bundle.json"
        expected = {"source_topk_sha256": current_smia_topk_sha}
    elif stage == "smia_features":
        path = smia_root / "stage3_features" / "metadata.json"
        expected = {
            "implementation": "smia_unified_fair_v2",
            "source_topk_sha256": current_smia_topk_sha,
            "feature_source": "design_raw_auxiliary_embedding_parameters_v1",
        }
    elif stage in {"smia_attack", "smia_eval"}:
        path = smia_root / "stage4_attack" / (
            "training_metadata.json" if stage == "smia_attack" else "attack_metrics.json"
        )
        expected = {
            "implementation": "smia_unified_fair_v2",
            "source_topk_sha256": current_smia_topk_sha,
            "threshold_selection_protocol": "validation_f1_max_v1",
        }
        if stage == "smia_eval":
            expected["attack_selection_protocol"] = "validation_auc_only_v2"
    else:
        raise ValueError(f"No resume audit contract is defined for stage {stage!r}")
    _require_artifact_fields(
        _read_artifact_json(path, stage), expected, stage=stage, path=path
    )


def main() -> None:
    """遍历实验矩阵，校验共享输入并按请求阶段顺序执行。"""

    # 1. 展开数据集×骨干×防御×seed实验矩阵并解析执行阶段。
    args = parse_args()
    stages = normalize_stages(args.stages, args.attacks)
    if "ours_shadow" in stages and "ours" not in args.attacks:
        raise ValueError("Ours shadow requires --attacks ours")
    if any(stage in OURS_STAGES[1:] for stage in stages) and "ours" not in args.attacks:
        raise ValueError("Our-MIA encoder/classifier stages require --attacks ours")
    needs_smia_shadow = any(name in args.attacks for name in ("smia", *SOCIAL_ATTACKS))
    if any(stage in SMIA_STAGES[:2] for stage in stages) and not needs_smia_shadow:
        raise ValueError("SMIA shadow stages require SMIA or a shared-social baseline")
    if any(stage in SMIA_STAGES[2:] for stage in stages) and "smia" not in args.attacks:
        raise ValueError("SMIA classifier stages require --attacks smia")
    for name in (*SOCIAL_ATTACKS, "sr_miars"):
        if any(stage.startswith(f"{name}_") for stage in stages) and name not in args.attacks:
            raise ValueError(f"{name} stages require --attacks {name}")
    if args.stage3_source_run_tag and not set(stages).issubset({"ours_attack", "ours_eval"}):
        raise ValueError(
            "--stage3_source_run_tag is only valid when --stages contains attack and/or eval"
        )
    output_root = resolve_project_path(args.output_root)
    invocation = list(sys.argv)
    collected: list[dict[str, Any]] = []

    for dataset in args.datasets:
        for backbone in args.backbones:
            for defense in args.defenses:
                for seed in args.seeds:
                    config = build_experiment_config(
                        dataset,
                        backbone,
                        defense,
                        seed,
                        args.resume,
                        attacks=args.attacks,
                        topk=args.topk,
                        data_root=args.data_root,
                        output_root=output_root,
                        run_tag=args.run_tag,
                        override_config=args.override_config,
                        sr_miars_optimizer=args.sr_miars_optimizer,
                        sr_miars_lr=args.sr_miars_lr,
                    )
                    target_source_dir = None
                    if args.target_source_run_dir:
                        target_source_dir = attach_target_source(
                            config,
                            args.target_source_run_dir,
                        )
                    stage3_source_dir = None
                    if args.stage3_source_run_tag:
                        stage3_source_dir = attach_stage3_source(
                            config,
                            output_root=output_root,
                            source_run_tag=args.stage3_source_run_tag,
                        )
                    run_dir = Path(config["experiment"]["output_dir"])
                    config_path = run_dir / "config.resolved.yaml"
                    manifest_path = run_dir / "run_manifest.json"
                    print(f"\n=== {config['experiment']['name']} [{args.run_tag}] ===")
                    print(f"[OUTPUT] {run_dir}")
                    print(f"[SHARED] {config['experiment']['shared_dir']}")
                    verify_shared_manifest(
                        Path(config["experiment"]["shared_dir"]),
                        config["experiment"]["shared_signature"],
                    )

                    if args.collect_only:
                        for attack_name in args.attacks:
                            eval_stage = f"{attack_name}_eval"
                            complete = _stage_completion_file(config, eval_stage).exists()
                            if complete:
                                # 汇总也必须遵守与resume相同的协议审计，禁止旧v1指标
                                # 仅凭同名JSON存在就被标成可用于论文的成功结果。
                                validate_completed_stage_for_resume(
                                    config,
                                    eval_stage,
                                    stage3_source_dir=stage3_source_dir,
                                )
                            collected.append(
                                collect_summary_row(
                                    config,
                                    "ok" if complete else "missing_metrics",
                                    attack_name,
                                )
                            )
                        continue

                    has_outputs = _run_has_outputs(run_dir)
                    topk_change = False
                    previous_stage_status: dict[str, str] = {}
                    if args.execute and has_outputs:
                        if not args.resume:
                            raise FileExistsError(
                                f"Run outputs already exist at {run_dir}. Use --resume or a new --run_tag."
                            )
                        if not config_path.exists():
                            raise FileNotFoundError(
                                f"Cannot resume outputs without config.resolved.yaml: {run_dir}"
                            )
                        existing_config = compose_configs([config_path])
                        if not configs_match_for_resume(existing_config, config):
                            topk_change, old_topk, new_topk = _topk_only_resume_change(
                                existing_config, config
                            )
                            if not topk_change:
                                raise ValueError(
                                    "Resume config differs from the existing resolved config; "
                                    "use a new --run_tag for a changed experiment."
                                )
                            required = _required_topk_downstream_stages(args.attacks)
                            missing = sorted(required.difference(stages))
                            if missing:
                                raise ValueError(
                                    "Changing Top-K reuses Stage 1 but must rerun Top-K, published-list "
                                    "recommendation evaluation and every selected attack downstream "
                                    f"stage; missing stages: {missing}"
                                )
                            archive_dir = archive_topk_dependent_artifacts(
                                run_dir, old_topk, new_topk
                            )
                            print(
                                f"[TOPK] {old_topk} -> {new_topk}; kept Stage 1 and archived "
                                f"dependent artifacts at {archive_dir}"
                            )
                        elif manifest_path.is_file():
                            previous_manifest = json.loads(
                                manifest_path.read_text(encoding="utf-8")
                            )
                            previous_stage_status = dict(
                                previous_manifest.get("stage_status", {})
                            )

                    if not args.execute:
                        print("[DRY-RUN] No files will be written. Resolved layers:")
                        for layer in config_layers(dataset, backbone, defense, args.attacks):
                            print(f"  - {layer}")
                        if args.override_config:
                            print(f"  - {resolve_project_path(args.override_config)}")
                        if stage3_source_dir is not None:
                            print(f"  - Stage 3 source: {stage3_source_dir}")
                        if target_source_dir is not None:
                            print(f"  - Frozen target source: {target_source_dir}")
                        for stage in stages:
                            if stage == "target" and target_source_dir is not None:
                                print(
                                    "[SKIP] target training is replaced by the verified frozen "
                                    f"source: {target_source_dir}"
                                )
                                continue
                            command = build_command(
                                args.python,
                                dataset,
                                stage,
                                config_path,
                                stage3_source_dir=stage3_source_dir,
                            )
                            print(f"[RUN] {format_command(command)}")
                        for attack_name in args.attacks:
                            collected.append(collect_summary_row(config, "dry_run", attack_name))
                        continue

                    config_sha = write_resolved_config(config, config_path)
                    stage_status: dict[str, str] = {} if topk_change else previous_stage_status
                    update_manifest(
                        manifest_path,
                        config=config,
                        config_sha256=config_sha,
                        command=invocation,
                        stage_status=stage_status,
                    )
                    for stage in stages:
                        if stage == "target" and target_source_dir is not None:
                            _validate_frozen_target_contract(config)
                            print(
                                "[SKIP] target training is replaced by the verified frozen "
                                f"source: {target_source_dir}"
                            )
                            stage_status[stage] = "frozen_source"
                            update_manifest(
                                manifest_path,
                                config=config,
                                config_sha256=config_sha,
                                command=invocation,
                                stage_status=stage_status,
                            )
                            continue
                        completion_file = _stage_completion_file(config, stage)
                        if stage in {"preprocess", "split"} and completion_file.exists():
                            print(f"[SKIP] shared stage cache already exists: {completion_file}")
                            stage_status[stage] = "shared_cache"
                            update_manifest(
                                manifest_path,
                                config=config,
                                config_sha256=config_sha,
                                command=invocation,
                                stage_status=stage_status,
                            )
                            continue
                        if args.resume and completion_file.exists():
                            validate_completed_stage_for_resume(
                                config,
                                stage,
                                stage3_source_dir=stage3_source_dir,
                            )
                            print(f"[SKIP] completed stage already exists: {completion_file}")
                            stage_status[stage] = "resume_complete"
                            update_manifest(
                                manifest_path,
                                config=config,
                                config_sha256=config_sha,
                                command=invocation,
                                stage_status=stage_status,
                            )
                            continue
                        command = build_command(
                            args.python,
                            dataset,
                            stage,
                            config_path,
                            stage3_source_dir=stage3_source_dir,
                        )
                        return_code = run_step(command, run_dir / "logs" / f"{stage}.log")
                        stage_status[stage] = "ok" if return_code == 0 else f"failed:{return_code}"
                        if return_code == 0 and stage in {
                            "preprocess",
                            "split",
                            "rec_eval",
                            "ours_shadow",
                            "ours_attack",
                            "smia_shadow_data",
                            # 特征准备会首次生成与 Ours 共用的确定性训练负例。
                            "sr_miars_features",
                        }:
                            write_shared_manifest(
                                Path(config["experiment"]["shared_dir"]),
                                config["experiment"]["shared_signature"],
                            )
                        update_manifest(
                            manifest_path,
                            config=config,
                            config_sha256=config_sha,
                            command=invocation,
                            stage_status=stage_status,
                        )
                        if return_code != 0:
                            for attack_name in args.attacks:
                                collected.append(
                                    collect_summary_row(
                                        config,
                                        f"failed:{stage}:{return_code}",
                                        attack_name,
                                    )
                                )
                            upsert_summary(output_root / "summary.csv", collected)
                            raise RuntimeError(f"Stage {stage} failed; see {run_dir / 'logs' / f'{stage}.log'}")
                    update_manifest(
                        manifest_path,
                        config=config,
                        config_sha256=config_sha,
                        command=invocation,
                        stage_status=stage_status,
                    )
                    for attack_name in args.attacks:
                        collected.append(
                            collect_summary_row(
                                config,
                                _completed_attack_status(config, attack_name, stages),
                                attack_name,
                            )
                        )
                    upsert_summary(output_root / "summary.csv", collected)

    if args.collect_only or args.execute:
        upsert_summary(output_root / "summary.csv", collected)
        print(f"\nsummary csv: {output_root / 'summary.csv'}")
    else:
        print("\n[DRY-RUN] No summary file was changed.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
