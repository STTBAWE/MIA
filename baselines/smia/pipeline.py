"""SMIA基线的Stage 2--4执行入口。

公共预处理、社交划分、目标推荐器和Top-K由统一运行器生成。本模块从相同Top-K出发，
按SMIA方式构造影子图、训练影子推荐器、提取统计特征并训练原结构Discriminator。
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

if sys.platform.startswith("win"):
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MIA_ROOT = PROJECT_ROOT / "MIA"
for module_root in (PROJECT_ROOT, MIA_ROOT):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from baselines.smia import SMIA_IMPLEMENTATION
from baselines.smia.features import PairFeatureDataset, build_user_features
from baselines.smia.model import SMIADiscriminator
from baselines.smia.shadow_training import (
    SMIAShadowEarlyStopping,
    audit_shadow_artifacts,
    require_contract,
    shadow_contract,
    split_shadow_topk,
)
from attacks.sampling import generate_uniform_non_edges
from data.bundle import DatasetBundle, EmbeddingBundle, load_bundle, save_bundle
from data.io import (
    read_interactions_csv,
    read_pairs_csv,
    read_social_edges_csv,
    read_topk_csv,
    write_interactions_csv,
    write_social_edges_csv,
)
from data.splits import split_social_edges
from train.recommender_common import train_recommender
from utils.config import load_config
from utils.logging import get_logger, log_config
from utils.metrics import (
    F1_THRESHOLD_SELECTION_PROTOCOL,
    binary_classification_metrics,
    select_f1_threshold,
)
from utils.seed import set_seed


def _torch_load(path: Path) -> Any:
    """兼容不同PyTorch版本读取纯张量或检查点。"""

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _sha256(path: Path) -> str:
    """分块计算产物SHA256，避免一次性把大文件读入内存。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """创建父目录并以稳定键顺序保存UTF-8 JSON。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _paths(config: dict[str, Any]) -> dict[str, Path]:
    """根据统一运行目录解析SMIA各阶段输入输出位置。

    Args:
        config: 已合并并注入 ``experiment.output_dir`` 的完整配置。

    Returns:
        公共数据、目标模型、Top-K及SMIA Stage 2--4目录映射。
    """

    run_root = Path(config["experiment"]["output_dir"])
    smia_root = run_root / "attacks" / "smia"
    return {
        "run": run_root,
        "shared": Path(config["experiment"]["shared_dir"]),
        "target": run_root / "common" / "stage1_target",
        "topk": run_root / "common" / "target_topk",
        "shadow_data": smia_root / "stage2_shadow_data",
        "shadow": smia_root / "stage2_shadow",
        "features": smia_root / "stage3_features",
        "attack": smia_root / "stage4_attack",
    }


def _dataset_bundle(config: dict[str, Any]) -> DatasetBundle:
    """读取两种攻击共享的预处理数据描述文件。"""

    path = _paths(config)["shared"] / "data" / "prepared" / "dataset_bundle.json"
    return load_bundle(str(path), DatasetBundle)  # type: ignore[return-value]


def _ensure_social_split(config: dict[str, Any], bundle: DatasetBundle) -> Path:
    """复用公共社交划分；仅在独立调用SMIA脚本且划分缺失时补建。

    Args:
        config: 包含共享目录、rho、验证比例和seed的完整配置。
        bundle: 预处理数据清单，用于定位完整社交边。

    Returns:
        包含observed、validation和test文件的公共划分目录。
    """

    split_dir = _paths(config)["shared"] / "splits"
    manifest = split_dir / "split_manifest.json"
    if not manifest.exists():
        split_social_edges(
            edges=read_social_edges_csv(bundle.social_edges_path),
            num_users=bundle.num_users,
            output_dir=str(split_dir),
            rho=float(config["splits"]["rho"]),
            val_ratio=float(config["splits"]["val_ratio"]),
            seed=int(config["seed"]),
        )
    return split_dir


def _write_labeled_pairs(
    path: Path,
    positives: list[tuple[int, int]],
    negatives: list[tuple[int, int]],
    seed: int,
) -> None:
    """合并正负用户对、局部打乱并保存带标签CSV。

    Args:
        path: 输出文件路径。
        positives: 标签为1的observed社交边。
        negatives: 标签为0的影子训练非边。
        seed: 只控制本文件行顺序的随机种子。
    """

    rows = [(left, right, 1) for left, right in positives]
    rows.extend((left, right, 0) for left, right in negatives)
    random.Random(seed).shuffle(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id_u", "user_id_v", "label"])
        writer.writerows(rows)


def _read_labeled_pairs(path: Path) -> tuple[list[tuple[int, int]], list[int]]:
    """读取SMIA训练CSV并拆成用户对与标签两个等长列表。"""

    pairs: list[tuple[int, int]] = []
    labels: list[int] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pairs.append((int(row["user_id_u"]), int(row["user_id_v"])))
            labels.append(int(row["label"]))
    return pairs, labels


def _split_pairs(split_dir: Path, prefix: str) -> tuple[list[tuple[int, int]], list[int]]:
    """读取指定验证/测试协议的正负边并生成对应0/1标签。

    Args:
        split_dir: 公共社交划分目录。
        prefix: ``validation``、``balanced``、``x10``或``x100``。

    Returns:
        正边在前、负边在后的用户对列表和标签列表。
    """

    positive_path = split_dir / ("val_pos.csv" if prefix == "validation" else "test_pos.csv")
    negative_name = {
        "validation": "val_neg.csv",
        "balanced": "test_neg_balanced.csv",
        "x10": "test_neg_x10.csv",
        "x100": "test_neg_x100.csv",
    }[prefix]
    positives = read_pairs_csv(positive_path)
    negatives = read_pairs_csv(split_dir / negative_name)
    return positives + negatives, [1] * len(positives) + [0] * len(negatives)


def build_shadow_data(config: dict[str, Any]) -> None:
    """从公共 Top-K 和 observed 社交图构造 SMIA 自己的影子数据。

    1. 复用统一预处理和社交划分；2. 把目标 Top-K 转成影子交互；3. 只从
    observed 图采样攻击训练非边；4. 保存可审计哈希。隐藏验证/测试边不参与构造。

    Args:
        config: 含公共目录、目标 Top-K、SMIA 参数和 seed 的完整配置。

    Returns:
        无；影子交互、社交边、攻击训练对和元数据写入 SMIA Stage 2 目录。
    """

    # 1. 定位公共数据、社交划分和两种攻击共享的目标 Top-K。
    paths = _paths(config)
    stage_dir = paths["shadow_data"]
    stage_dir.mkdir(parents=True, exist_ok=True)
    bundle = _dataset_bundle(config)
    split_dir = _ensure_social_split(config, bundle)
    topk_path = paths["topk"] / "topk_target.csv"
    topk = read_topk_csv(topk_path)
    configured_topk = int(config["target"]["topk"])
    if any(len(items) != configured_topk for items in topk.values()):
        raise ValueError("Target Top-K file does not match target.topk")

    observed_edges = read_pairs_csv(split_dir / "observed_edges.csv")
    # 公共splits.rho已经定义攻击者可见比例；不能再乘一次SMIA shadow_ratio。
    # SMIA与Our-MIA使用相同observed正边，但各自构造影子交互和训练攻击器。
    shadow_edges = observed_edges

    # 2. 保留完整公开Top-K，并按作者顺序划分影子训练、验证和仅留出的交互。
    if set(topk) != set(range(bundle.num_users)) or any(
        item < 0 or item >= bundle.num_items for items in topk.values() for item in items
    ):
        raise ValueError("SMIA target Top-K must cover all users with valid item IDs")
    shadow_splits = split_shadow_topk(topk, configured_topk)
    interactions = [
        (user_id, item_id, 1.0)
        for user_id in sorted(topk)
        for item_id in topk[user_id]
    ]
    interaction_path = stage_dir / "shadow_interactions.csv"
    social_path = stage_dir / "shadow_social_edges.csv"
    train_pairs_path = stage_dir / "attack_train_pairs.csv"
    write_interactions_csv(interaction_path, interactions)
    for split_name, rows in shadow_splits.items():
        write_interactions_csv(stage_dir / f"shadow_{split_name}_interactions.csv", rows)
    write_social_edges_csv(social_path, shadow_edges)
    # 3. 攻击训练负例只排除 observed 边，不读取隐藏边标签。
    negatives = generate_uniform_non_edges(
        num_users=bundle.num_users,
        observed_edges=shadow_edges,
        target_count=len(shadow_edges),
        seed=int(config["seed"]) + 1_573_003,
    )
    _write_labeled_pairs(train_pairs_path, shadow_edges, negatives, int(config["seed"]))
    # 4. 记录共享输入哈希和独立影子样本哈希，供公平性审计。
    _write_json(
        stage_dir / "metadata.json",
        {
            **shadow_contract(config),
            "implementation": SMIA_IMPLEMENTATION,
            "topk": configured_topk,
            "topk_sha256": _sha256(topk_path),
            "observed_ratio": float(config["splits"]["rho"]),
            "shadow_edge_source": "shared_observed_edges",
            "num_shadow_edges": len(shadow_edges),
            "num_shadow_interactions": len(interactions),
            "num_shadow_train_interactions": len(shadow_splits["train"]),
            "num_shadow_validation_interactions": len(shadow_splits["validation"]),
            "num_shadow_holdout_interactions": len(shadow_splits["holdout"]),
            "shadow_data_sha256": {
                path.name: _sha256(path)
                for path in [interaction_path, social_path, train_pairs_path, *[
                    stage_dir / f"shadow_{name}_interactions.csv" for name in shadow_splits
                ]]
            },
            "train_pairs_sha256": _sha256(train_pairs_path),
            "negative_sampling": "shadow_graph_only_uniform_v1",
        },
    )


def train_shadow(config: dict[str, Any]) -> None:
    """使用统一推荐器类和 SMIA 自己的影子图训练影子推荐器。

    复用现有DESIGN类与训练损失；独立的作者早停器只验证公开Top-K的留出项，
    不借用目标推荐验证集。最佳检查点决定之后所有Embedding和SMIA特征。

    Args:
        config: 已解析的统一实验配置。

    Returns:
        无；推荐器检查点和分支 embedding 写入 SMIA 影子目录。
    """

    # 1. 读取 SMIA 影子交互与 observed 社交图。
    paths = _paths(config)
    paths["shadow"].mkdir(parents=True, exist_ok=True)
    bundle = _dataset_bundle(config)
    contract = audit_shadow_artifacts(config, "smia_shadow_data")
    topk = read_topk_csv(paths["topk"] / "topk_target.csv")
    interactions = read_interactions_csv(paths["shadow_data"] / "shadow_train_interactions.csv")
    social_edges = read_social_edges_csv(paths["shadow_data"] / "shadow_social_edges.csv")
    smia_cfg = config["attack_methods"]["smia"]
    # 2. 在配置副本中注入 SMIA 原方法的影子训练超参数。
    shadow_config = copy.deepcopy(config)
    shadow_config["shadow"] = {
        "epochs": int(smia_cfg["shadow_epochs"]),
        "batch_size": int(smia_cfg["shadow_batch_size"]),
        "lr": float(smia_cfg["shadow_lr"]),
        "beta": 0.0,
        "source_topk_sha256": _sha256(paths["topk"] / "topk_target.csv"),
    }
    # 关闭公共目标早停，但通过专用工厂开启作者影子早停，两者不能混用验证数据。
    shadow_config["early_stopping"] = {
        **shadow_config.get("early_stopping", {}),
        "enabled": False,
    }
    logger = get_logger("smia_shadow", str(paths["shadow"] / "train.log"))
    log_config(logger, shadow_config)
    # 3. 调用公共推荐器训练接口，产物仍隔离在 SMIA 分支目录。
    embedding_bundle = train_recommender(
        config=shadow_config,
        dataset_bundle=bundle,
        interactions=interactions,
        social_edges=social_edges,
        output_dir=str(paths["shadow"]),
        stage_cfg_key="shadow",
        resume=bool(config["experiment"].get("resume", False)),
        logger=logger,
        early_stopping_factory=lambda checkpoint: SMIAShadowEarlyStopping(
            config=config, topk=topk, num_items=bundle.num_items,
            contract=contract, existing_checkpoint=checkpoint,
        ),
        negative_sampling_history={user: set(items) for user, items in topk.items()},
    )
    # Stage 3必须与产生该影子模型的目标Top-K绑定。
    topk_path = paths["topk"] / "topk_target.csv"
    source_topk_sha256 = _sha256(topk_path)
    embedding_bundle.source_topk_sha256 = source_topk_sha256
    save_bundle(str(paths["shadow"] / "embedding_bundle.json"), embedding_bundle)
    metadata_path = Path(embedding_bundle.metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    metadata["source_topk_sha256"] = source_topk_sha256
    # 公共训练器已保存同源Top-K和最佳参数；不再二次改写检查点，以便稳定绑定下游。
    metadata["artifact_sha256"] = {
        path.name: _sha256(path)
        for path in [Path(embedding_bundle.checkpoint_path), *[
            paths["shadow"] / name for name in (
                "user_embeddings.pt", "item_embeddings.pt", "social_user_embeddings.pt",
                "behavior_user_embeddings.pt", "smia_raw_auxiliary_embeddings.pt",
            )
        ]]
    }
    _write_json(metadata_path, metadata)
    # 每轮记录同时标注是否真正重新验证，避免把复用指标误读为一次新评价。
    history = metadata["shadow_validation_history"]
    with (paths["shadow"] / "shadow_validation_history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def extract_features(config: dict[str, Any]) -> None:
    """读取影子推荐器分支表示并生成冻结的 SMIA 用户特征。

    拼接 ``行为表示、社交表示、Top-K物品均值、Top-K物品方差``，得到
    ``[U,4D]`` 用户特征；该张量在攻击器训练时固定，不接收梯度。

    Args:
        config: 含 SMIA 影子目录与共享目标 Top-K 路径的完整配置。

    Returns:
        无；冻结用户特征和元数据写入 SMIA Stage 3 目录。
    """

    # 1. 加载影子DESIGN的四张原始辅助参数表和共享Top-K。
    paths = _paths(config)
    paths["features"].mkdir(parents=True, exist_ok=True)
    source_contract = audit_shadow_artifacts(config, "smia_shadow")
    bundle = load_bundle(str(paths["shadow"] / "embedding_bundle.json"), EmbeddingBundle)
    if not bundle.smia_feature_embedding_path:
        raise ValueError(
            "Shadow bundle lacks the raw DESIGN auxiliary embeddings required by "
            f"{SMIA_IMPLEMENTATION}; rerun the SMIA shadow stage."
        )
    raw_embeddings = _torch_load(Path(bundle.smia_feature_embedding_path))
    required_keys = {
        "behavior_user_embedding",
        "social_user_embedding",
        "behavior_item_embedding",
        "social_item_embedding",
    }
    if not isinstance(raw_embeddings, dict) or required_keys.difference(raw_embeddings):
        raise ValueError("SMIA raw auxiliary embedding artifact is incomplete or incompatible")
    behavior = raw_embeddings["behavior_user_embedding"].float()
    social = raw_embeddings["social_user_embedding"].float()
    items = 0.5 * (
        raw_embeddings["behavior_item_embedding"].float()
        + raw_embeddings["social_item_embedding"].float()
    )
    topk_path = paths["topk"] / "topk_target.csv"
    source_topk_sha256 = _sha256(topk_path)
    if bundle.source_topk_sha256 != source_topk_sha256:
        raise ValueError("SMIA shadow model and target Top-K SHA256 do not match")
    # 2. 按 SMIA 定义构造 ``[U,4D]`` 冻结用户特征。
    user_features = build_user_features(behavior, social, items, read_topk_csv(topk_path))
    feature_path = paths["features"] / "user_features.pt"
    torch.save(user_features, feature_path)
    # 3. 保存张量及维度/哈希，供攻击阶段校验输入来源。
    _write_json(
        paths["features"] / "metadata.json",
        {
            **source_contract,
            "implementation": SMIA_IMPLEMENTATION,
            "topk": int(config["target"]["topk"]),
            "num_users": int(user_features.shape[0]),
            "embedding_dim": int(behavior.shape[1]),
            "user_feature_dim": int(user_features.shape[1]),
            "pair_feature_dim": int(user_features.shape[1] * 4),
            "feature_sha256": _sha256(feature_path),
            "source_topk_sha256": source_topk_sha256,
            "feature_source": "design_raw_auxiliary_embedding_parameters_v1",
            "variance": "sample_unbiased_true_k1_zero",
        },
    )


def _evaluate(
    model: nn.Module,
    dataset: PairFeatureDataset,
    batch_size: int,
    device: torch.device,
    threshold: float,
) -> dict[str, float]:
    """批量计算连续关系概率，并按固定阈值返回 AUC/F1 等指标。

    Args:
        model: 已训练的 SMIA Discriminator。
        dataset: 已固定用户特征的关系样本集。
        batch_size: 推理批大小。
        device: 模型所在 CPU/GPU。
        threshold: 将连续概率转换为 F1 标签的阈值；AUC 不使用该阈值。

    Returns:
        ``accuracy/auc/f1/precision/recall`` 指标字典。
    """

    probabilities, labels = _score_dataset(model, dataset, batch_size, device)
    return binary_classification_metrics(probabilities, labels, threshold=threshold)


def _score_dataset(
    model: nn.Module,
    dataset: PairFeatureDataset,
    batch_size: int,
    device: torch.device,
) -> tuple[list[float], list[int]]:
    """对SMIA关系集合只前向一次，返回连续概率和真值标签。"""

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probabilities: list[float] = []
    labels: list[int] = []
    model.eval()
    with torch.no_grad():
        for features, batch_labels in loader:
            probs = torch.sigmoid(model(features.to(device))).cpu().tolist()
            probabilities.extend(float(value) for value in probs)
            labels.extend(int(value) for value in batch_labels.tolist())
    return probabilities, labels


def train_attack(config: dict[str, Any]) -> None:
    """按原 SMIA 优化器训练 Discriminator，只用验证集选择最佳 epoch。

    训练使用 SMIA 独立影子样本；验证使用统一隐藏验证边。模型只按验证AUC选择；
    固定0.5下的F1仅作诊断，balanced/x10/x100测试集在本函数中从不读取。

    Args:
        config: 含判别器优化参数、统一验证划分和独立输出目录的完整配置。

    Returns:
        无；best/last 检查点和验证训练曲线写入 Stage 4。
    """

    # 1. 加载冻结用户特征、影子训练用户对和统一验证集。
    paths = _paths(config)
    paths["attack"].mkdir(parents=True, exist_ok=True)
    user_features = _torch_load(paths["features"] / "user_features.pt").float()
    feature_metadata = json.loads(
        (paths["features"] / "metadata.json").read_text(encoding="utf-8")
    )
    source_contract = audit_shadow_artifacts(config, "smia_features")
    source_topk_sha256 = str(feature_metadata.get("source_topk_sha256", ""))
    if not source_topk_sha256 or source_topk_sha256 != _sha256(
        paths["topk"] / "topk_target.csv"
    ):
        raise ValueError("SMIA features and current target Top-K SHA256 do not match")
    train_pairs, train_labels = _read_labeled_pairs(paths["shadow_data"] / "attack_train_pairs.csv")
    split_dir = paths["shared"] / "splits"
    val_pairs, val_labels = _split_pairs(split_dir, "validation")
    train_dataset = PairFeatureDataset(user_features, train_pairs, train_labels)
    val_dataset = PairFeatureDataset(user_features, val_pairs, val_labels)
    smia_cfg = config["attack_methods"]["smia"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(config["seed"])
    set_seed(seed)
    # 2. 依据固定 seed 创建判别器、SGD 优化器与确定性 batch 生成器。
    model = SMIADiscriminator(
        input_dim=int(user_features.shape[1] * 4),
        dropout=float(smia_cfg["dropout"]),
    ).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(smia_cfg["attack_lr"]),
        momentum=float(smia_cfg["momentum"]),
        weight_decay=0.0,
    )
    criterion = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(seed + 1_573_007)
    loader = DataLoader(
        train_dataset,
        batch_size=int(smia_cfg["attack_batch_size"]),
        shuffle=True,
        generator=generator,
    )
    best_auc = float("-inf")
    best_f1 = float("-inf")
    best_epoch = -1
    bad_count = 0
    history: list[dict[str, Any]] = []
    best_path = paths["attack"] / "best.ckpt"
    last_path = paths["attack"] / "last.ckpt"
    eval_interval = int(smia_cfg["eval_interval"])
    patience = int(smia_cfg["patience"])
    threshold = float(smia_cfg["decision_threshold"])
    start_epoch = 0

    # 断点续跑恢复模型、优化器、早停状态和所有随机数状态，避免重启后改变batch或Dropout序列。
    # 3. resume 同时恢复模型、优化器、早停记录和随机状态。
    if bool(config["experiment"].get("resume", False)) and last_path.is_file():
        checkpoint = _torch_load(last_path)
        required = {
            "implementation",
            "epoch",
            "model_state",
            "optimizer_state",
            "input_dim",
            "best_auc",
            "best_f1",
            "best_epoch",
            "bad_count",
            "history",
            "loader_generator_state",
            "torch_rng_state",
            "source_topk_sha256",
        }
        missing = required.difference(checkpoint)
        if checkpoint.get("implementation") != SMIA_IMPLEMENTATION or missing:
            raise ValueError(
                "SMIA last checkpoint is incompatible with resumable training; "
                f"missing={sorted(missing)}"
            )
        if int(checkpoint["input_dim"]) != int(user_features.shape[1] * 4):
            raise ValueError("SMIA resume input dimension mismatch")
        if checkpoint["source_topk_sha256"] != source_topk_sha256:
            raise ValueError("SMIA attack checkpoint belongs to a different target Top-K")
        require_contract(checkpoint, source_contract, last_path)
        if int(checkpoint["best_epoch"]) >= 0:
            require_contract(_torch_load(best_path), source_contract, best_path)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        best_auc = float(checkpoint["best_auc"])
        best_f1 = float(checkpoint["best_f1"])
        best_epoch = int(checkpoint["best_epoch"])
        bad_count = int(checkpoint["bad_count"])
        history = list(checkpoint["history"])
        start_epoch = int(checkpoint["epoch"]) + 1
        generator.set_state(checkpoint["loader_generator_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if torch.cuda.is_available() and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        print(f"[smia/attack] resume from epoch={start_epoch}")

    # 4. 逐轮训练；仅验证集可以刷新 best.ckpt 并控制 patience。
    for epoch in range(start_epoch, int(smia_cfg["attack_epochs"])):
        model.train()
        loss_total = 0.0
        batches = 0
        for features, labels in loader:
            logits = model(features.to(device))
            loss = criterion(logits, labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_total += float(loss.item())
            batches += 1
        should_stop = False
        if (epoch + 1) % eval_interval == 0:
            metrics = _evaluate(
                model,
                val_dataset,
                batch_size=max(1024, int(smia_cfg["attack_batch_size"])),
                device=device,
                threshold=threshold,
            )
            # checkpoint只由验证AUC选择；固定0.5下的F1仅作训练曲线诊断。
            improved = metrics["auc"] > best_auc
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss": loss_total / max(1, batches),
                    "validation": metrics,
                    "improved": improved,
                }
            )
            print(
                f"[smia/attack] epoch={epoch + 1} "
                f"loss={loss_total / max(1, batches):.6f} "
                f"val_auc={metrics['auc']:.6f} val_f1={metrics['f1']:.6f} improved={improved}"
            )
            if improved:
                best_auc = metrics["auc"]
                best_f1 = metrics["f1"]
                best_epoch = epoch
                bad_count = 0
                torch.save(
                    {
                        **source_contract,
                        "implementation": SMIA_IMPLEMENTATION,
                        "epoch": epoch,
                        "model_state": model.state_dict(),
                        "input_dim": int(user_features.shape[1] * 4),
                        "validation": metrics,
                        "source_topk_sha256": source_topk_sha256,
                    },
                    best_path,
                )
            else:
                bad_count += 1
                should_stop = bad_count >= patience

        torch.save(
            {
                **source_contract,
                "implementation": SMIA_IMPLEMENTATION,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "input_dim": int(user_features.shape[1] * 4),
                "best_auc": best_auc,
                "best_f1": best_f1,
                "best_epoch": best_epoch,
                "bad_count": bad_count,
                "history": history,
                "loader_generator_state": generator.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                ),
                "source_topk_sha256": source_topk_sha256,
            },
            last_path,
        )
        if should_stop:
            break
    if best_epoch < 0:
        raise RuntimeError("SMIA attack did not produce a validation checkpoint")
    # 5. checkpoint已由验证AUC选定；现在只在该模型的验证概率上确定F1阈值。
    selected_checkpoint = _torch_load(best_path)
    require_contract(selected_checkpoint, source_contract, best_path)
    model.load_state_dict(selected_checkpoint["model_state"])
    validation_probabilities, validation_labels = _score_dataset(
        model,
        val_dataset,
        batch_size=max(1024, int(smia_cfg["attack_batch_size"])),
        device=device,
    )
    selected_threshold = select_f1_threshold(validation_probabilities, validation_labels)
    validation_metrics = binary_classification_metrics(
        validation_probabilities,
        validation_labels,
        threshold=selected_threshold,
    )
    validation_at_half = binary_classification_metrics(
        validation_probabilities,
        validation_labels,
        threshold=0.5,
    )
    validation_metrics["f1_at_0_5"] = validation_at_half["f1"]
    selected_checkpoint.update(
        {
            "validation": validation_metrics,
            "validation_at_0_5": validation_at_half,
            "selected_decision_threshold": selected_threshold,
            "threshold_selection_protocol": F1_THRESHOLD_SELECTION_PROTOCOL,
            "source_topk_sha256": source_topk_sha256,
        }
    )
    torch.save(selected_checkpoint, best_path)
    # 6. 保存验证集选择结果和完整曲线，测试指标留给独立评估阶段。
    _write_json(
        paths["attack"] / "training_metadata.json",
        {
            **source_contract,
            "implementation": SMIA_IMPLEMENTATION,
            "selected_epoch": best_epoch + 1,
            "selected_lr": float(smia_cfg["attack_lr"]),
            "validation": validation_metrics,
            "validation_at_0_5": validation_at_half,
            "selected_decision_threshold": selected_threshold,
            "threshold_selection_protocol": F1_THRESHOLD_SELECTION_PROTOCOL,
            "source_topk_sha256": source_topk_sha256,
            "history": history,
        },
    )


def evaluate_attack(config: dict[str, Any]) -> None:
    """加载验证集选出的唯一 SMIA 攻击器并评估三种测试比例。

    balanced、x10、x100 只改变负样本数量；三者使用相同测试正边，AUC 始终
    基于连续 sigmoid 概率，F1 使用冻结的验证集最优阈值并同时报告固定0.5回归值。

    Args:
        config: 含统一测试划分、阈值和 SMIA Stage 4 目录的完整配置。

    Returns:
        无；最终攻击指标写入 ``attack_metrics.json``。
    """

    # 1. 恢复验证集选出的 best.ckpt 与冻结用户特征。
    paths = _paths(config)
    user_features = _torch_load(paths["features"] / "user_features.pt").float()
    feature_metadata = json.loads(
        (paths["features"] / "metadata.json").read_text(encoding="utf-8")
    )
    checkpoint = _torch_load(paths["attack"] / "best.ckpt")
    source_contract = audit_shadow_artifacts(config, "smia_features")
    require_contract(checkpoint, source_contract, paths["attack"] / "best.ckpt")
    if checkpoint.get("implementation") != SMIA_IMPLEMENTATION:
        raise ValueError("Incompatible SMIA attack checkpoint")
    current_topk_sha256 = _sha256(paths["topk"] / "topk_target.csv")
    if (
        checkpoint.get("source_topk_sha256") != current_topk_sha256
        or feature_metadata.get("source_topk_sha256") != current_topk_sha256
    ):
        raise ValueError("SMIA checkpoint/features do not match the current target Top-K")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SMIADiscriminator(
        input_dim=int(checkpoint["input_dim"]),
        dropout=float(config["attack_methods"]["smia"]["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    split_dir = paths["shared"] / "splits"
    threshold = float(checkpoint["selected_decision_threshold"])
    batch_size = max(1024, int(config["attack_methods"]["smia"]["attack_batch_size"]))
    test_metrics: dict[str, dict[str, float]] = {}
    # 2. 分别评估三种负样本比例，测试结果不反馈到模型选择。
    for name in ("balanced", "x10", "x100"):
        pairs, labels = _split_pairs(split_dir, name)
        probabilities, test_labels = _score_dataset(
            model,
            PairFeatureDataset(user_features, pairs, labels),
            batch_size=batch_size,
            device=device,
        )
        metrics = binary_classification_metrics(probabilities, test_labels, threshold=threshold)
        metrics_at_half = binary_classification_metrics(probabilities, test_labels, threshold=0.5)
        metrics["f1_at_0_5"] = metrics_at_half["f1"]
        test_metrics[f"test_{name}"] = metrics
    train_pair_path = paths["shadow_data"] / "attack_train_pairs.csv"
    topk_path = paths["topk"] / "topk_target.csv"
    # 3. 汇总方法签名、共享 Top-K/训练样本哈希和最终指标。
    payload: dict[str, Any] = {
        **source_contract,
        "implementation": SMIA_IMPLEMENTATION,
        "encoder_method": "smia_raw_aux_embeddings_topk_mean_variance_v2",
        "feature_mode": "pair_concat_absdiff_product",
        "representation_dim": int(user_features.shape[1]),
        "input_dim": int(checkpoint["input_dim"]),
        "selected_attack_lr": float(config["attack_methods"]["smia"]["attack_lr"]),
        "selected_attack_epoch": int(checkpoint["epoch"]) + 1,
        "attack_selection_protocol": "validation_auc_only_v2",
        "validation": checkpoint["validation"],
        "validation_at_0_5": checkpoint["validation_at_0_5"],
        "selected_decision_threshold": threshold,
        "threshold_selection_protocol": checkpoint["threshold_selection_protocol"],
        "train_negative_sha256": _sha256(train_pair_path),
        "topk": int(config["target"]["topk"]),
        "topk_sha256": _sha256(topk_path),
        "source_topk_sha256": current_topk_sha256,
    }
    payload.update(test_metrics)
    _write_json(paths["attack"] / "attack_metrics.json", payload)


def main() -> None:
    """解析统一运行器传入的配置和单一 SMIA 阶段并执行对应动作。"""

    # 1. 读取完整配置路径及当前要执行的 SMIA 子阶段。
    parser = argparse.ArgumentParser(description="Run one refactored SMIA stage")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--stage",
        required=True,
        choices=("smia_shadow_data", "smia_shadow", "smia_features", "smia_attack", "smia_eval"),
    )
    args = parser.parse_args()
    # 2. 恢复统一随机种子，避免独立子进程改变可复现性。
    config = load_config(args.config)
    set_seed(int(config["seed"]))
    # 3. 将稳定阶段名映射到唯一实现函数并立即执行。
    action = {
        "smia_shadow_data": build_shadow_data,
        "smia_shadow": train_shadow,
        "smia_features": extract_features,
        "smia_attack": train_attack,
        "smia_eval": evaluate_attack,
    }[args.stage]
    action(config)


if __name__ == "__main__":
    main()
