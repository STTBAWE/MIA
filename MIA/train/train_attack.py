"""Stage 4：在冻结的用户表示上训练并选择最强关系推断攻击器。

输入：Stage 3 的用户表示缓存、observed/validation社交边以及共享训练负样本。
核心流程：为三个学习率创建完全相同的AttackMLP，验证初始化模型和第一轮内部
多个训练位置，再依据验证AUC选择最终攻击器。测试边不会在本文件中读取。
输出：每个学习率的独立检查点、根目录最终 ``attack.ckpt`` 和选择元数据；
下游 ``eval/evaluate_attack.py`` 只加载最终胜出模型进行一次测试评估。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.runtime_env import configure_runtime_environment

configure_runtime_environment()

import torch
from torch.utils.data import DataLoader

from attacks.checkpoints import (
    ATTACK_SELECTION_PROTOCOL,
    ATTACK_TRAINING_STRATEGY,
    build_selected_attack_checkpoint,
    validate_attack_checkpoint,
)
from attacks.features import build_attack_features, build_observed_neighbor_context, get_attack_input_dim
from attacks.inference import evaluate_pair_set, score_pair_set
from attacks.sampling import UNIFORM_NEGATIVE_SAMPLING_METHOD, generate_uniform_non_edges, negative_pair_exclusion
from data.bundle import USER_REPR_CACHE_SCHEMA_VERSION, UserReprCache, load_bundle
from data.dataset import PairDataset
from data.io import read_json, read_pairs_csv, write_json, write_pairs_csv
from models.mlp import AttackMLP
from train.recommender_common import load_dataset_bundle
from train.ours_shadow import audit_representation, source_contract
from train.target_graph import sha256_file as sha256_target_file
from utils.artifacts import get_candidate_dir, get_data_dir, get_split_dir, get_stage_dir
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.config import load_config
from utils.logging import get_logger, log_config
from utils.metrics import (
    F1_THRESHOLD_SELECTION_PROTOCOL,
    binary_classification_metrics,
    select_f1_threshold,
)
from utils.model_selection import (
    AucEarlyStopper,
    AucEarlyStoppingSettings,
    build_first_epoch_validation_schedule,
    choose_best_attack_candidate,
    is_better_attack_validation_record,
)
from utils.progress import progress
from utils.seed import set_seed


def sha256_file(path: Path) -> str:
    """分块计算文件SHA256，避免一次性读入大型共享负样本文件。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collate_pair_batch(batch):
    """把 ``PairDataset`` 样本整理成左右用户ID和二分类标签三个列表。"""

    left_users = [pair[0][0] for pair in batch]
    right_users = [pair[0][1] for pair in batch]
    labels = [pair[1] for pair in batch]
    return left_users, right_users, labels


def _attack_config_signature(
    config: dict,
    *,
    encoder_method: str,
    representation_dim: int,
    input_dim: int,
    source_topk_sha256: str,
) -> str:
    """生成Stage 4配置签名，用于阻止不同审计协议之间错误resume。"""

    payload = {
        "seed": int(config["seed"]),
        "attack": config["attack"],
        "source_representation_contract": source_contract(config),
        "encoder_method": encoder_method,
        "representation_dim": int(representation_dim),
        "input_dim": int(input_dim),
        "source_topk_sha256": source_topk_sha256,
        "training_strategy": ATTACK_TRAINING_STRATEGY,
        "selection_protocol": ATTACK_SELECTION_PROTOCOL,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _candidate_dir_name(candidate_index: int, learning_rate: float) -> str:
    """构造稳定且可读的学习率候选目录名。"""

    lr_text = f"{learning_rate:.12g}".replace("-", "m").replace("+", "p").replace(".", "p")
    return f"candidate_{candidate_index:02d}_lr_{lr_text}"


def _checkpoint_payload(
    *,
    epoch: int,
    batch_in_epoch: int,
    total_batches: int,
    global_step: int,
    model: AttackMLP,
    optimizer: torch.optim.Optimizer,
    stopper: AucEarlyStopper,
    best_record: dict,
    feature_mode: str,
    input_dim: int,
    representation_dim: int,
    encoder_method: str,
    learning_rate: float,
    candidate_index: int,
    attack_config_signature: str,
    source_topk_sha256: str,
    config: dict,
) -> dict:
    """组装可恢复训练且可追溯到具体 batch 位置的攻击器检查点。

    Args:
        epoch/batch_in_epoch/total_batches/global_step: 当前候选的精确训练位置。
        model/optimizer/stopper: 待保存的模型、优化器和早停状态。
        best_record: 当前学习率内部的最佳验证记录。
        feature_mode/input_dim/representation_dim/encoder_method: 输入结构签名。
        learning_rate/candidate_index: 候选身份。
        attack_config_signature: Stage 4 完整协议签名。
        config: 完整实验配置快照。

    Returns:
        可由同一候选安全 resume 的检查点字典。
    """

    # 1. 将批次位置转换为真实 epoch 完成比例，初始化检查点保持为 0。
    epoch_fraction = 0.0 if total_batches <= 0 else batch_in_epoch / total_batches
    # 2. 同时保存模型/优化器/早停状态和方法签名，使任意验证点可恢复审计。
    return {
        **source_contract(config),
        "epoch": int(epoch),
        "batch_in_epoch": int(batch_in_epoch),
        "total_batches": int(total_batches),
        "epoch_fraction": float(epoch_fraction),
        "global_step": int(global_step),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "early_stopping_state": stopper.state_dict(),
        "best_val_auc": float(best_record["validation"]["auc"]),
        "best_val_f1": float(best_record["validation"]["f1"]),
        "feature_mode": feature_mode,
        "input_dim": int(input_dim),
        "representation_dim": int(representation_dim),
        "encoder_method": encoder_method,
        "cache_schema_version": USER_REPR_CACHE_SCHEMA_VERSION,
        "training_strategy": ATTACK_TRAINING_STRATEGY,
        "selection_protocol": ATTACK_SELECTION_PROTOCOL,
        "negative_sampling_method": UNIFORM_NEGATIVE_SAMPLING_METHOD,
        "learning_rate": float(learning_rate),
        "candidate_index": int(candidate_index),
        "attack_config_signature": attack_config_signature,
        "source_topk_sha256": source_topk_sha256,
        "config": config,
    }


def _evaluate_validation(
    *,
    model: AttackMLP,
    user_representations: torch.Tensor,
    val_pos: list[tuple[int, int]],
    val_neg: list[tuple[int, int]],
    device: torch.device,
    config: dict,
    feature_mode: str,
    neighbor_context,
) -> dict:
    """只在验证边上评价一个候选，并恢复调用前的训练/推理状态。

    主要职责：为Stage 4候选提供完全隔离于测试集的模型选择指标。
    核心逻辑：记录调用前模式→执行验证→恢复模式。第一轮会在若干batch之间插入
    验证，因此恢复``train``是保证Dropout继续生效和候选公平性的必要条件。

    Args:
        model: 当前学习率候选的AttackMLP。
        user_representations: 已冻结的Stage 3用户表示。
        val_pos/val_neg: 仅用于选择模型的验证正负用户对。
        feature_mode/neighbor_context: 用户对特征模式及observed邻居上下文。

    Returns:
        包含AUC、F1、准确率、精确率和召回率的验证指标字典。

    注意：本函数故意没有测试集输入接口，保证模型选择无法读取最终测试标签。
    """

    # 1. 记录原模式，因为第一轮训练中途插入验证后还要继续使用 Dropout。
    was_training = model.training
    # 2. 仅把验证边交给统一推理函数；接口中不存在任何测试集参数。
    metrics = evaluate_pair_set(
        model=model,
        user_representations=user_representations,
        positive_pairs=val_pos,
        negative_pairs=val_neg,
        device=device,
        batch_size=int(config["attack"]["batch_size"]),
        threshold=float(config["attack"]["decision_threshold"]),
        feature_mode=feature_mode,
        neighbor_context=neighbor_context,
    )
    # 3. 恢复调用前模式，避免细粒度验证改变后续训练随机序列。
    if was_training:
        model.train()
    return metrics


def _write_candidate_metadata(
    path: Path,
    *,
    cache: UserReprCache,
    feature_mode: str,
    input_dim: int,
    observed_edges: list[tuple[int, int]],
    train_neg: list[tuple[int, int]],
    shared_negative_path: Path,
    train_negative_sha256: str,
    learning_rate: float,
    candidate_index: int,
    attack_config_signature: str,
    stopper: AucEarlyStopper,
    validation_history: list[dict],
    epoch_history: list[dict],
    completed: bool,
    stop_reason: str | None,
    source_contract_expected: dict,
) -> None:
    """持续写入单个学习率候选的训练曲线和恢复状态描述。

    Args:
        path: 候选 ``metadata.json`` 路径。
        cache: Stage 3 用户表示缓存清单。
        feature_mode/input_dim: Stage 4 特征模式及实际维度。
        observed_edges/train_neg: 训练正负关系对。
        shared_negative_path/train_negative_sha256: 共享确定性负样本证据。
        learning_rate/candidate_index/attack_config_signature: 候选身份与协议。
        stopper: 当前早停器状态。
        validation_history/epoch_history: 完整验证点和 epoch 曲线。
        completed/stop_reason: 候选终止状态。
    """

    # 1. 汇总该学习率候选的输入方法、负采样、早停和训练位置。
    # 2. 每次验证/epoch 后覆盖当前快照，使中断后仍有完整选择证据。
    write_json(
        path,
        {
            **source_contract_expected,
            "encoder_method": cache.encoder_method,
            "cache_schema_version": USER_REPR_CACHE_SCHEMA_VERSION,
            "training_strategy": ATTACK_TRAINING_STRATEGY,
            "selection_protocol": ATTACK_SELECTION_PROTOCOL,
            "negative_sampling_method": UNIFORM_NEGATIVE_SAMPLING_METHOD,
            "held_out_labels_used_for_negative_sampling": False,
            "representation_dim": cache.representation_dim,
            "source_topk_sha256": cache.source_topk_sha256,
            "input_dim": input_dim,
            "feature_mode": feature_mode,
            "num_train_pos": len(observed_edges),
            "num_train_neg": len(train_neg),
            "train_negative_path": str(shared_negative_path),
            "train_negative_sha256": train_negative_sha256,
            "learning_rate": float(learning_rate),
            "candidate_index": int(candidate_index),
            "attack_config_signature": attack_config_signature,
            "early_stopping": stopper.state_dict(),
            "validation_history": validation_history,
            "epochs": epoch_history,
            "completed": bool(completed),
            "stop_reason": stop_reason,
        },
    )


def _train_candidate(
    *,
    candidate_index: int,
    learning_rate: float,
    candidate_dir: Path,
    initial_model_state: dict,
    user_representations: torch.Tensor,
    neighbor_context,
    train_dataset: PairDataset,
    observed_edges: list[tuple[int, int]],
    train_neg: list[tuple[int, int]],
    val_pos: list[tuple[int, int]],
    val_neg: list[tuple[int, int]],
    cache: UserReprCache,
    feature_mode: str,
    input_dim: int,
    device: torch.device,
    shared_negative_path: Path,
    train_negative_sha256: str,
    attack_config_signature: str,
    config: dict,
    logger,
) -> dict:
    """训练一个学习率候选，并返回其最佳验证结果摘要。

    主要职责：独立训练、早停和保存一个学习率对应的AttackMLP。
    核心逻辑：恢复共同初始化→验证epoch 0→第一轮细粒度验证→完整epoch早停→
    恢复最佳检查点。模型保存严格按真实验证AUC，patience重置才使用``min_delta``。

    三个候选都会加载同一份``initial_model_state``。每轮还会重置Torch随机种子，
    因而DataLoader顺序和Dropout掩码保持一致，学习率是候选间唯一训练差异。

    Args:
        candidate_index/learning_rate/candidate_dir: 候选身份、学习率和独立产物目录。
        initial_model_state: 三个候选共同使用的逐元素相同初始化。
        user_representations/train_dataset: 冻结表示和确定性Stage 4训练集。
        val_pos/val_neg: 唯一参与模型选择的验证用户对。
        cache/feature_mode/input_dim: 表示缓存及攻击输入契约。
        config/logger: 完整解析配置和运行日志器。

    Returns:
        候选最佳验证AUC及对应F1、epoch、batch比例、全局step、停止原因及检查点路径。

    Raises:
        ValueError: resume检查点与当前候选协议不兼容。
        RuntimeError: 训练集为空或没有产生任何可选验证检查点。
    """

    candidate_dir.mkdir(parents=True, exist_ok=True)
    best_path = candidate_dir / "attack.ckpt"
    last_path = candidate_dir / "attack_last.ckpt"
    metadata_path = candidate_dir / "metadata.json"
    resume = bool(config["experiment"].get("resume", False))

    # 已完成候选可直接复用，但仍逐项校验，避免目录名相同而配置已变化。
    if resume and metadata_path.exists() and best_path.exists():
        existing_metadata = read_json(metadata_path)
        if existing_metadata.get("completed"):
            checkpoint = load_checkpoint(best_path, map_location=str(device))
            validate_attack_checkpoint(
                checkpoint,
                feature_mode=feature_mode,
                input_dim=input_dim,
                representation_dim=cache.representation_dim,
                encoder_method=cache.encoder_method,
                learning_rate=learning_rate,
                attack_config_signature=attack_config_signature,
                source_topk_sha256=cache.source_topk_sha256,
                source_contract_expected=source_contract(config),
            )
            return {
                "candidate_index": candidate_index,
                "learning_rate": learning_rate,
                "best_val_auc": float(checkpoint["best_val_auc"]),
                "best_val_f1": float(checkpoint["best_val_f1"]),
                "best_epoch": int(checkpoint["epoch"]),
                "best_batch_in_epoch": int(checkpoint["batch_in_epoch"]),
                "best_epoch_fraction": float(checkpoint["epoch_fraction"]),
                "best_global_step": int(checkpoint["global_step"]),
                "stop_reason": existing_metadata.get("stop_reason"),
                "best_checkpoint_path": str(best_path),
            }

    # 1. 为本候选恢复完全相同的初始模型，再创建候选自己的优化器和早停器。
    set_seed(int(config["seed"]))
    model = AttackMLP(
        input_dim=input_dim,
        hidden_dims=config["attack"]["hidden_dims"],
        dropout=float(config["attack"]["dropout"]),
    ).to(device)
    model.load_state_dict(initial_model_state)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    settings = AucEarlyStoppingSettings.from_mapping(config["attack"].get("early_stopping"))
    stopper = AucEarlyStopper(settings)

    validation_history: list[dict] = []
    epoch_history: list[dict] = []
    best_record: dict | None = None
    start_epoch = 1
    global_step = 0

    # 2. resume只从完整epoch末尾的last检查点继续；中途打断则安全地重跑该候选。
    if resume and last_path.exists():
        checkpoint = load_checkpoint(last_path, map_location=str(device))
        validate_attack_checkpoint(
            checkpoint,
            feature_mode=feature_mode,
            input_dim=input_dim,
            representation_dim=cache.representation_dim,
            encoder_method=cache.encoder_method,
            learning_rate=learning_rate,
            attack_config_signature=attack_config_signature,
            source_topk_sha256=cache.source_topk_sha256,
            source_contract_expected=source_contract(config),
        )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        stopper.load_state_dict(checkpoint["early_stopping_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint.get("global_step", 0))
        if metadata_path.exists():
            metadata = read_json(metadata_path)
            validation_history = list(metadata.get("validation_history", []))
            epoch_history = list(metadata.get("epochs", []))
        if best_path.exists():
            best_checkpoint = load_checkpoint(best_path, map_location=str(device))
            validate_attack_checkpoint(
                best_checkpoint,
                feature_mode=feature_mode,
                input_dim=input_dim,
                representation_dim=cache.representation_dim,
                encoder_method=cache.encoder_method,
                learning_rate=learning_rate,
                attack_config_signature=attack_config_signature,
                source_topk_sha256=cache.source_topk_sha256,
                source_contract_expected=source_contract(config),
            )
            best_record = {
                "global_step": int(best_checkpoint.get("global_step", 0)),
                "validation": {
                    "auc": float(best_checkpoint["best_val_auc"]),
                    "f1": float(best_checkpoint["best_val_f1"]),
                }
            }

    # 3. 在任何参数更新之前评价epoch 0；它可以成为最终最佳攻击器。
    if not validation_history and bool(config["attack"].get("evaluate_initialization", True)):
        initial_metrics = _evaluate_validation(
            model=model,
            user_representations=user_representations,
            val_pos=val_pos,
            val_neg=val_neg,
            device=device,
            config=config,
            feature_mode=feature_mode,
            neighbor_context=neighbor_context,
        )
        patience_improved, _ = stopper.update(
            0, float(initial_metrics["auc"]), count_bad_evaluation=False
        )
        assert patience_improved
        best_record = {
            "epoch": 0,
            "batch_in_epoch": 0,
            "total_batches": 0,
            "epoch_fraction": 0.0,
            "global_step": 0,
            "phase": "initialization",
            "average_loss": None,
            "validation": initial_metrics,
            "validation_improved": True,
            "patience_improved": True,
        }
        validation_history.append(best_record)
        save_checkpoint(
            best_path,
            _checkpoint_payload(
                epoch=0,
                batch_in_epoch=0,
                total_batches=0,
                global_step=0,
                model=model,
                optimizer=optimizer,
                stopper=stopper,
                best_record=best_record,
                feature_mode=feature_mode,
                input_dim=input_dim,
                representation_dim=cache.representation_dim,
                encoder_method=cache.encoder_method,
                learning_rate=learning_rate,
                candidate_index=candidate_index,
                attack_config_signature=attack_config_signature,
                source_topk_sha256=cache.source_topk_sha256,
                config=config,
            ),
        )

    max_epochs = int(config["attack"]["epochs"])
    stop_reason = "early_stopping" if stopper.stopped_early else "max_epochs"
    for epoch in range(start_epoch, max_epochs + 1):
        # 每个候选在同一epoch使用相同shuffle顺序和Dropout随机流。
        set_seed(int(config["seed"]) + epoch)
        loader_generator = torch.Generator().manual_seed(int(config["seed"]) + epoch)
        train_loader = DataLoader(
            train_dataset,
            batch_size=int(config["attack"]["batch_size"]),
            shuffle=True,
            collate_fn=collate_pair_batch,
            generator=loader_generator,
        )
        total_batches = len(train_loader)
        if total_batches <= 0:
            raise RuntimeError("Stage 4 training set produced no batches")
        if epoch == 1:
            fractions = config["attack"].get(
                "first_epoch_validation_fractions", [0.1, 0.25, 0.5, 1.0]
            )
            validation_schedule = dict(
                build_first_epoch_validation_schedule(total_batches, list(fractions))
            )
        elif stopper.should_evaluate(epoch):
            validation_schedule = {total_batches: 1.0}
        else:
            validation_schedule = {}

        model.train()
        loss_total = 0.0
        batch_count = 0
        should_stop = False
        last_validation_record: dict | None = None
        train_progress = progress(
            train_loader,
            total=total_batches,
            desc=f"attack lr={learning_rate:g} epoch {epoch}/{max_epochs}",
            leave=False,
        )
        for batch_index, (left_users, right_users, labels) in enumerate(train_progress, start=1):
            left_ids = torch.tensor(left_users, dtype=torch.long, device=device)
            right_ids = torch.tensor(right_users, dtype=torch.long, device=device)
            label_tensor = torch.tensor(labels, dtype=torch.float32, device=device)
            features = build_attack_features(
                user_representations,
                left_ids,
                right_ids,
                feature_mode,
                neighbor_context,
            )
            logits = model(features)
            loss = loss_fn(logits, label_tensor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_total += float(loss.item())
            batch_count += 1
            global_step += 1
            train_progress.set_postfix(loss=f"{loss.item():.4f}")

            # 第一轮中间点也参与最佳模型选择，但只有完整epoch会累计bad_evaluations。
            if batch_index in validation_schedule:
                val_metrics = _evaluate_validation(
                    model=model,
                    user_representations=user_representations,
                    val_pos=val_pos,
                    val_neg=val_neg,
                    device=device,
                    config=config,
                    feature_mode=feature_mode,
                    neighbor_context=neighbor_context,
                )
                is_epoch_end = batch_index == total_batches
                patience_improved, should_stop = stopper.update(
                    epoch,
                    float(val_metrics["auc"]),
                    count_bad_evaluation=is_epoch_end,
                )
                # min_delta只控制早停耐心；最佳权重严格按实际验证AUC保存。
                # 否则不足1e-4但确实更高的AUC会被错误丢弃。
                record = {
                    "epoch": epoch,
                    "batch_in_epoch": batch_index,
                    "total_batches": total_batches,
                    "epoch_fraction": float(validation_schedule[batch_index]),
                    "global_step": global_step,
                    "phase": "first_epoch_substep" if epoch == 1 and not is_epoch_end else "epoch_end",
                    "average_loss": loss_total / max(1, batch_count),
                    "validation": val_metrics,
                    "patience_improved": patience_improved,
                    "counts_for_patience": is_epoch_end,
                }
                selection_improved = is_better_attack_validation_record(record, best_record)
                record["validation_improved"] = selection_improved
                validation_history.append(record)
                last_validation_record = record
                if selection_improved:
                    best_record = record
                    save_checkpoint(
                        best_path,
                        _checkpoint_payload(
                            epoch=epoch,
                            batch_in_epoch=batch_index,
                            total_batches=total_batches,
                            global_step=global_step,
                            model=model,
                            optimizer=optimizer,
                            stopper=stopper,
                            best_record=best_record,
                            feature_mode=feature_mode,
                            input_dim=input_dim,
                            representation_dim=cache.representation_dim,
                            encoder_method=cache.encoder_method,
                            learning_rate=learning_rate,
                            candidate_index=candidate_index,
                            attack_config_signature=attack_config_signature,
                            source_topk_sha256=cache.source_topk_sha256,
                            config=config,
                        ),
                    )
                logger.info(
                    "Candidate %s lr=%g | epoch=%s batch=%s/%s fraction=%.3f | "
                    "val_auc=%.6f val_f1=%.6f best=%.6f@epoch%s",
                    candidate_index,
                    learning_rate,
                    epoch,
                    batch_index,
                    total_batches,
                    validation_schedule[batch_index],
                    val_metrics["auc"],
                    val_metrics["f1"],
                    stopper.best_score,
                    stopper.best_epoch,
                )

        if best_record is None:
            raise RuntimeError("Stage 4 has no validation result; enable initialization or epoch validation")
        epoch_record = {
            "epoch": epoch,
            "average_loss": loss_total / max(1, batch_count),
            "global_step": global_step,
            "validation": None if last_validation_record is None else last_validation_record["validation"],
        }
        epoch_history = [record for record in epoch_history if record.get("epoch") != epoch]
        epoch_history.append(epoch_record)
        epoch_history.sort(key=lambda record: record["epoch"])
        save_checkpoint(
            last_path,
            _checkpoint_payload(
                epoch=epoch,
                batch_in_epoch=total_batches,
                total_batches=total_batches,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                stopper=stopper,
                best_record=best_record,
                feature_mode=feature_mode,
                input_dim=input_dim,
                representation_dim=cache.representation_dim,
                encoder_method=cache.encoder_method,
                learning_rate=learning_rate,
                candidate_index=candidate_index,
                attack_config_signature=attack_config_signature,
                source_topk_sha256=cache.source_topk_sha256,
                config=config,
            ),
        )
        _write_candidate_metadata(
            metadata_path,
            cache=cache,
            feature_mode=feature_mode,
            input_dim=input_dim,
            observed_edges=observed_edges,
            train_neg=train_neg,
            shared_negative_path=shared_negative_path,
            train_negative_sha256=train_negative_sha256,
            learning_rate=learning_rate,
            candidate_index=candidate_index,
            attack_config_signature=attack_config_signature,
            stopper=stopper,
            validation_history=validation_history,
            epoch_history=epoch_history,
            completed=False,
            stop_reason=None,
            source_contract_expected=source_contract(config),
        )
        if should_stop:
            stop_reason = "early_stopping"
            logger.info(
                "Candidate %s lr=%g stopped; best validation AUC %.6f at epoch %s",
                candidate_index,
                learning_rate,
                stopper.best_score,
                stopper.best_epoch,
            )
            break

    if not best_path.exists():
        raise RuntimeError(f"Learning-rate candidate did not produce a best checkpoint: {candidate_dir}")
    best_checkpoint = load_checkpoint(best_path, map_location=str(device))
    validate_attack_checkpoint(
        best_checkpoint,
        feature_mode=feature_mode,
        input_dim=input_dim,
        representation_dim=cache.representation_dim,
        encoder_method=cache.encoder_method,
        learning_rate=learning_rate,
        attack_config_signature=attack_config_signature,
        source_topk_sha256=cache.source_topk_sha256,
        source_contract_expected=source_contract(config),
    )
    _write_candidate_metadata(
        metadata_path,
        cache=cache,
        feature_mode=feature_mode,
        input_dim=input_dim,
        observed_edges=observed_edges,
        train_neg=train_neg,
        shared_negative_path=shared_negative_path,
        train_negative_sha256=train_negative_sha256,
        learning_rate=learning_rate,
        candidate_index=candidate_index,
        attack_config_signature=attack_config_signature,
        stopper=stopper,
        validation_history=validation_history,
        epoch_history=epoch_history,
        completed=True,
        stop_reason=stop_reason,
        source_contract_expected=source_contract(config),
    )
    return {
        "candidate_index": candidate_index,
        "learning_rate": learning_rate,
        "best_val_auc": float(best_checkpoint["best_val_auc"]),
        "best_val_f1": float(best_checkpoint["best_val_f1"]),
        "best_epoch": int(best_checkpoint["epoch"]),
        "best_batch_in_epoch": int(best_checkpoint["batch_in_epoch"]),
        "best_epoch_fraction": float(best_checkpoint["epoch_fraction"]),
        "best_global_step": int(best_checkpoint["global_step"]),
        "stop_reason": stop_reason,
        "best_checkpoint_path": str(best_path),
    }


def main() -> None:
    """执行Stage 4的共享数据准备、多学习率训练和最终验证集选择。

    主要职责：把Stage 3冻结表示转换为一个经过严格验证选择的关系攻击器。
    核心逻辑：加载表示→生成observed-only负样本→构造pair feature→以相同随机条件
    训练三个学习率→仅按验证集选胜者→复制为根检查点并记录审计元数据。

    Args:
        无；参数由命令行``--config/--stage3_dir/--stage4_dir``提供。

    Returns:
        无；结果写入Stage 4目录。

    Raises:
        ValueError: 缓存、维度、学习率或resume协议不兼容。
        FloatingPointError: Stage 3表示包含NaN或Inf。
    """

    parser = argparse.ArgumentParser(
        description="Train and select AttackMLP candidates on a frozen Stage 3 representation."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--artifact_dir", default=None)
    parser.add_argument("--stage3_dir", default=None)
    parser.add_argument("--stage4_dir", default=None)
    args = parser.parse_args()

    # 1. 解析目录和配置，只读取Stage 3、observed边及validation边。
    config = load_config(args.config)
    set_seed(config["seed"])
    data_dir = get_data_dir(config, args.artifact_dir)
    split_dir = get_split_dir(config, args.artifact_dir)
    stage3_dir = args.stage3_dir or get_stage_dir(config, "stage3_encoder", args.artifact_dir)
    stage4_dir = Path(args.stage4_dir or get_stage_dir(config, "stage4_attack", args.artifact_dir))
    stage4_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("train_attack", str(stage4_dir / "train.log"))
    log_config(logger, config)

    dataset_bundle = load_dataset_bundle(str(Path(data_dir) / "prepared" / "dataset_bundle.json"))
    cache = load_bundle(str(Path(stage3_dir) / "user_repr_cache.json"), UserReprCache)
    source_root = config.get("ablation", {}).get("source_experiment_root")
    if source_root:
        current_topk_path = (
            Path(source_root).parent.parent / "common" / "target_topk" / "topk_target.csv"
        )
    elif args.stage3_dir:
        # 跨run_tag复用Stage 3时，Top-K也必须来自该Stage 3所属运行，而非当前空目录。
        source_stage3_dir = Path(args.stage3_dir).resolve()
        current_topk_path = (
            source_stage3_dir.parents[2] / "common" / "target_topk" / "topk_target.csv"
        )
    else:
        current_topk_path = (
            Path(get_stage_dir(config, "target_topk", args.artifact_dir)) / "topk_target.csv"
        )
    current_topk_sha256 = sha256_target_file(current_topk_path)
    if cache.source_topk_sha256 != current_topk_sha256:
        raise ValueError("Stage 3 cache and current target Top-K SHA256 do not match")
    # 同Top-K不足以证明表示相同；逐级审计新版影子、编码器和用户表示。
    config["experiment"]["ours_source_contract"] = audit_representation(
        config, Path(stage3_dir), current_topk_path, Path(split_dir) / "observed_edges.csv",
    )
    user_representations = torch.load(cache.user_representation_path, map_location="cpu").float()
    expected_shape = (dataset_bundle.num_users, cache.representation_dim)
    if tuple(user_representations.shape) != expected_shape:
        raise ValueError(
            "Stage 3 representation shape does not match the dataset/cache: "
            f"got={tuple(user_representations.shape)} expected={expected_shape}"
        )
    if not torch.isfinite(user_representations).all():
        raise FloatingPointError("Stage 3 user representations contain NaN or Inf")

    observed_edges = read_pairs_csv(Path(split_dir) / "observed_edges.csv")
    val_pos = read_pairs_csv(Path(split_dir) / "val_pos.csv")
    val_neg = read_pairs_csv(Path(split_dir) / "val_neg.csv")

    # 2. 构造并校验可跨防御复用的确定性训练负样本；不排除或读取隐藏测试标签。
    negative_ratio = int(config["attack"]["train_negative_ratio"])
    excluded_pairs, _ = negative_pair_exclusion(config)
    generated_train_neg = generate_uniform_non_edges(
        num_users=dataset_bundle.num_users,
        observed_edges=observed_edges,
        target_count=len(observed_edges) * negative_ratio,
        seed=int(config["seed"]),
        excluded_pairs=excluded_pairs,
    )
    shared_negative_path = (
        Path(get_candidate_dir(config, args.artifact_dir))
        / f"attack_train_negatives_ratio{negative_ratio}.csv"
    )
    if shared_negative_path.exists():
        train_neg = read_pairs_csv(shared_negative_path)
        if train_neg != generated_train_neg:
            raise ValueError(
                f"Shared Stage 4 negatives do not match the deterministic sampler: {shared_negative_path}"
            )
    else:
        write_pairs_csv(shared_negative_path, generated_train_neg)
        train_neg = generated_train_neg
    train_negative_sha256 = sha256_file(shared_negative_path)
    train_pairs = list(observed_edges) + train_neg
    train_labels = [1] * len(observed_edges) + [0] * len(train_neg)
    train_dataset = PairDataset(train_pairs, train_labels)

    # 3. 冻结Stage 3表示，并一次性构造observed邻居上下文供所有候选共享。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    user_representations = user_representations.to(device).detach()
    user_representations.requires_grad_(False)
    feature_mode = config["attack"].get("feature_mode", "legacy")
    neighbor_context = (
        build_observed_neighbor_context(user_representations, observed_edges)
        if feature_mode in {"neighbor_aug", "neighbor_only"}
        else None
    )
    input_dim = get_attack_input_dim(cache.representation_dim, feature_mode)

    raw_learning_rates = config["attack"].get("lr_candidates")
    if not isinstance(raw_learning_rates, list) or not raw_learning_rates:
        raise ValueError("attack.lr_candidates must be a non-empty list")
    learning_rates = [float(value) for value in raw_learning_rates]
    if any(not math.isfinite(value) or value <= 0.0 for value in learning_rates):
        raise ValueError("every attack learning-rate candidate must be finite and positive")
    if len(set(learning_rates)) != len(learning_rates):
        raise ValueError("attack.lr_candidates must not contain duplicates")
    attack_config_signature = _attack_config_signature(
        config,
        encoder_method=cache.encoder_method,
        representation_dim=cache.representation_dim,
        input_dim=input_dim,
        source_topk_sha256=cache.source_topk_sha256,
    )

    # 若resume目录中已有旧协议根检查点，先明确拒绝，而不是静默混入新结果。
    root_best_path = stage4_dir / "attack.ckpt"
    if bool(config["experiment"].get("resume", False)) and root_best_path.exists():
        existing_root = load_checkpoint(root_best_path, map_location=str(device))
        validate_attack_checkpoint(
            existing_root,
            feature_mode=feature_mode,
            input_dim=input_dim,
            representation_dim=cache.representation_dim,
            encoder_method=cache.encoder_method,
            attack_config_signature=attack_config_signature,
            source_topk_sha256=cache.source_topk_sha256,
            source_contract_expected=source_contract(config),
        )

    # 4. 只初始化一次基础模型，三个候选逐元素加载同一份参数。
    set_seed(int(config["seed"]))
    initial_model = AttackMLP(
        input_dim=input_dim,
        hidden_dims=config["attack"]["hidden_dims"],
        dropout=float(config["attack"]["dropout"]),
    ).to(device)
    initial_model_state = copy.deepcopy(initial_model.state_dict())
    del initial_model

    candidate_root = stage4_dir / "lr_candidates"
    candidate_summaries: list[dict] = []
    for candidate_index, learning_rate in enumerate(learning_rates):
        candidate_dir = candidate_root / _candidate_dir_name(candidate_index, learning_rate)
        summary = _train_candidate(
            candidate_index=candidate_index,
            learning_rate=learning_rate,
            candidate_dir=candidate_dir,
            initial_model_state=initial_model_state,
            user_representations=user_representations,
            neighbor_context=neighbor_context,
            train_dataset=train_dataset,
            observed_edges=observed_edges,
            train_neg=train_neg,
            val_pos=val_pos,
            val_neg=val_neg,
            cache=cache,
            feature_mode=feature_mode,
            input_dim=input_dim,
            device=device,
            shared_negative_path=shared_negative_path,
            train_negative_sha256=train_negative_sha256,
            attack_config_signature=attack_config_signature,
            config=config,
            logger=logger,
        )
        candidate_summaries.append(summary)

    # 5. 只依据验证AUC选出最终模型；测试评估由独立eval阶段完成。
    selected = choose_best_attack_candidate(candidate_summaries)
    selected_checkpoint = load_checkpoint(selected["best_checkpoint_path"], map_location=str(device))
    validate_attack_checkpoint(
        selected_checkpoint,
        feature_mode=feature_mode,
        input_dim=input_dim,
        representation_dim=cache.representation_dim,
        encoder_method=cache.encoder_method,
        learning_rate=float(selected["learning_rate"]),
        attack_config_signature=attack_config_signature,
        source_topk_sha256=cache.source_topk_sha256,
        source_contract_expected=source_contract(config),
    )
    # 根检查点保留候选参数和恢复状态，同时增加面向汇总器的显式selected_*别名。
    final_checkpoint = build_selected_attack_checkpoint(
        selected_checkpoint,
        selected,
        candidate_summaries,
    )
    # checkpoint和学习率已由验证AUC确定；随后在同一验证概率上校准正式F1阈值。
    selected_model = AttackMLP(
        input_dim=input_dim,
        hidden_dims=config["attack"]["hidden_dims"],
        dropout=float(config["attack"]["dropout"]),
    ).to(device)
    selected_model.load_state_dict(final_checkpoint["model_state"])
    validation_probabilities, validation_labels = score_pair_set(
        selected_model,
        user_representations,
        val_pos,
        val_neg,
        device,
        batch_size=int(config["attack"]["batch_size"]),
        feature_mode=feature_mode,
        neighbor_context=neighbor_context,
    )
    selected_threshold = select_f1_threshold(validation_probabilities, validation_labels)
    validation_metrics = binary_classification_metrics(
        validation_probabilities, validation_labels, threshold=selected_threshold
    )
    validation_at_half = binary_classification_metrics(
        validation_probabilities, validation_labels, threshold=0.5
    )
    validation_metrics["f1_at_0_5"] = validation_at_half["f1"]
    final_checkpoint.update(
        {
            "source_topk_sha256": cache.source_topk_sha256,
            "validation": validation_metrics,
            "validation_at_0_5": validation_at_half,
            "selected_decision_threshold": selected_threshold,
            "threshold_selection_protocol": F1_THRESHOLD_SELECTION_PROTOCOL,
        }
    )
    save_checkpoint(root_best_path, final_checkpoint)
    write_json(
        stage4_dir / "metadata.json",
        {
            **source_contract(config),
            "encoder_method": cache.encoder_method,
            "cache_schema_version": USER_REPR_CACHE_SCHEMA_VERSION,
            "training_strategy": ATTACK_TRAINING_STRATEGY,
            "selection_protocol": ATTACK_SELECTION_PROTOCOL,
            "negative_sampling_method": UNIFORM_NEGATIVE_SAMPLING_METHOD,
            "held_out_labels_used_for_negative_sampling": False,
            "representation_dim": cache.representation_dim,
            "input_dim": input_dim,
            "feature_mode": feature_mode,
            "num_train_pos": len(observed_edges),
            "num_train_neg": len(train_neg),
            "train_negative_path": str(shared_negative_path),
            "train_negative_sha256": train_negative_sha256,
            "attack_config_signature": attack_config_signature,
            "source_topk_sha256": cache.source_topk_sha256,
            "candidate_summaries": candidate_summaries,
            "selected_candidate": selected,
            "validation": validation_metrics,
            "validation_at_0_5": validation_at_half,
            "selected_decision_threshold": selected_threshold,
            "threshold_selection_protocol": F1_THRESHOLD_SELECTION_PROTOCOL,
        },
    )
    logger.info(
        "Selected strongest attack by validation only: lr=%g epoch=%s fraction=%.3f "
        "step=%s val_auc=%.6f val_f1=%.6f",
        selected["learning_rate"],
        selected["best_epoch"],
        selected["best_epoch_fraction"],
        selected["best_global_step"],
        selected["best_val_auc"],
        selected["best_val_f1"],
    )


if __name__ == "__main__":
    main()
