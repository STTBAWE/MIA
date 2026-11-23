"""SR-MIARS：独立无权影子、完整 Top-K 物品均值和用户对拼接分类。"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for root in (PROJECT_ROOT, PROJECT_ROOT / "MIA"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from utils.runtime_env import configure_runtime_environment

configure_runtime_environment()

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from attacks.sampling import UNIFORM_NEGATIVE_SAMPLING_METHOD, generate_uniform_non_edges
from baselines.smia.pipeline import _split_pairs
from baselines.social_attacks.pipeline import (
    _dataset, _hash, _json, _load, _restore_rng, _rng_state, _save, _score, _test_hashes,
)
from baselines.sr_miars import IMPLEMENTATION
from baselines.sr_miars.features import MeanPairFeatures, aggregate_lists
from baselines.sr_miars.shadow_training import audit_shadow, shadow_parameters, train_shadow
from data.bundle import DatasetBundle, load_bundle
from data.io import read_pairs_csv, read_topk_csv, write_pairs_csv
from models.mlp import AttackMLP
from train.shadow_early_stopping import require_contract
from utils.config import load_config
from utils.metrics import F1_THRESHOLD_SELECTION_PROTOCOL, binary_classification_metrics, select_f1_threshold
from utils.seed import set_seed

SELECTION_PROTOCOL = "validation_auc_only_v2"
FEATURE_DEFINITION = "mean_items_pair_concat_v1"
OPTIMIZATION_PROTOCOL = "sr_miars_optimizer_choice_v1"


def settings(config: dict) -> dict:
    """独立均值配置不覆盖 Ours；拒绝旧 beta 字段，避免静默接受加权配置。"""

    if config.get("experiment", {}).get("sr_miars_source_run_dir"):
        raise ValueError("Legacy SR-MIARS frozen-source runs are read-only; start a new run_tag")
    cfg = dict(config.get("attack_methods", {}).get("sr_miars", {}))
    if "beta" in cfg:
        raise ValueError("SR-MIARS now uses mean pooling; remove the obsolete sr_miars.beta setting")
    if cfg.get("implementation") != IMPLEMENTATION:
        raise ValueError("Invalid SR-MIARS implementation")
    if cfg.get("optimizer") not in {"adam", "sgd"}:
        raise ValueError("sr_miars.optimizer must be 'adam' or 'sgd'")
    momentum, decay = cfg.get("momentum"), cfg.get("weight_decay")
    if isinstance(momentum, bool) or not isinstance(momentum, (int, float)) or not math.isfinite(momentum) or not 0 <= momentum < 1:
        raise ValueError("sr_miars.momentum must be finite and lie in [0,1)")
    if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not math.isfinite(decay) or decay < 0:
        raise ValueError("sr_miars.weight_decay must be finite and nonnegative")
    if int(config["target"]["topk"]) < 1:
        raise ValueError("SR-MIARS requires a positive Top-K")
    shadow_parameters(config)
    for key in ("attack_epochs", "attack_batch_size", "eval_batch_size", "patience"):
        value = cfg.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"sr_miars.{key} must be a positive integer")
    if cfg["attack_epochs"] > 200:
        raise ValueError("SR-MIARS supports at most 200 training epochs")
    rate, dropout = cfg.get("attack_lr"), cfg.get("dropout")
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("sr_miars.attack_lr must be finite and positive")
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError("sr_miars.dropout must lie in [0,1)")
    hidden = cfg.get("hidden_dims")
    if not isinstance(hidden, list) or not hidden or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in hidden):
        raise ValueError("sr_miars.hidden_dims must be a nonempty positive integer list")
    return cfg


def _paths(config: dict) -> dict[str, Path]:
    """独立影子、公开列表、特征及分类器均读取当前运行的正常阶段目录。"""

    run = Path(config["experiment"]["output_dir"])
    shared = Path(config["experiment"]["shared_dir"])
    root = run / "attacks/sr_miars"
    return {"topk": run / "common/target_topk/topk_target.csv",
            "shadow": root / "stage2_shadow",
            "items": root / "stage2_shadow/item_embeddings.pt",
            "bundle": shared / "data/prepared/dataset_bundle.json",
            "splits": shared / "splits",
            "negatives": shared / "candidates/attack_train_negatives_ratio1.csv",
            "features": root / "stage3_features", "attack": root / "stage4_attack"}


def _optimizer_contract(cfg: dict) -> dict:
    """记录实际优化设置；恢复时用同一契约拒绝跨优化器或学习率续跑。"""

    parameters = {"lr": cfg["attack_lr"], "weight_decay": cfg["weight_decay"]}
    if cfg["optimizer"] == "sgd":
        parameters["momentum"] = cfg["momentum"]
    return {"attack_optimization_protocol": OPTIMIZATION_PROTOCOL,
            "optimizer": cfg["optimizer"], "optimizer_parameters": parameters}


def _training_pairs(config: dict, *, prepare: bool = False) -> tuple[list, list]:
    """与 Ours 的 1:1 确定性负例完全一致，只排除 observed 边，不读取隐藏标签。"""

    paths = _paths(config)
    bundle = load_bundle(str(paths["bundle"]), DatasetBundle)
    observed = read_pairs_csv(paths["splits"] / "observed_edges.csv")
    negatives = generate_uniform_non_edges(num_users=bundle.num_users, observed_edges=observed,
                                          target_count=len(observed), seed=int(config["seed"]))
    if paths["negatives"].exists():
        if read_pairs_csv(paths["negatives"]) != negatives:
            raise ValueError("Shared SR-MIARS/Ours training negatives differ from the deterministic sampler")
    elif prepare:
        write_pairs_csv(paths["negatives"], negatives)
    else:
        raise FileNotFoundError(paths["negatives"])
    pairs = [(min(u, v), max(u, v)) for u, v in observed + negatives]
    return pairs, [1] * len(observed) + [0] * len(negatives)


def _contract(config: dict, *, prepare: bool = False) -> dict:
    """审计公开列表、最佳影子、聚合参数与训练/验证来源；训练不读取测试标签。"""

    paths, cfg = _paths(config), settings(config)
    source = audit_shadow(config)
    _training_pairs(config, prepare=prepare)
    contract = {**source, "method": "sr_miars", "implementation": IMPLEMENTATION,
            "feature_definition": FEATURE_DEFINITION, "pair_order": "ascending_user_id",
            "embedding_dim": int(config["model"]["embedding_dim"]),
            "input_dim": 2 * int(config["model"]["embedding_dim"]),
            "topk": int(config["target"]["topk"]), "seed": int(config["seed"]),
            "pooling": "mean", "training_parameters": cfg,
            "shadow_source": "independent_unweighted_best_final_item_embeddings",
            "source_topk_sha256": _hash(paths["topk"]),
            "source_item_embeddings_sha256": _hash(paths["items"]),
            "dataset_bundle_sha256": _hash(paths["bundle"]),
            "observed_pairs_sha256": _hash(paths["splits"] / "observed_edges.csv"),
            "train_negative_sha256": _hash(paths["negatives"]),
            "negative_sampling_method": UNIFORM_NEGATIVE_SAMPLING_METHOD,
            "train_negative_ratio": 1, "held_out_labels_used_for_negative_sampling": False,
            "validation_pairs_sha256": {name: _hash(paths["splits"] / name) for name in ("val_pos.csv", "val_neg.csv")},
            "source_code_sha256": {name: _hash(PROJECT_ROOT / name) for name in (
                "baselines/sr_miars/pipeline.py", "baselines/sr_miars/features.py",
                "baselines/sr_miars/shadow_training.py",
                "baselines/social_attacks/pipeline.py", "MIA/models/mlp.py", "MIA/attacks/features.py")}}
    return contract


def extract_features(config: dict) -> None:
    """不使用编码器或用户 embedding；聚合独立影子的完整公开 Top-K 物品表示。"""

    contract = _contract(config, prepare=True)
    paths = _paths(config)
    directory = paths["features"]
    if directory.exists() and any(directory.iterdir()):
        audit_artifacts(config, "features")
        return
    bundle = load_bundle(str(paths["bundle"]), DatasetBundle)
    items = _load(paths["items"])
    if tuple(items.shape) != (bundle.num_items, contract["embedding_dim"]):
        raise ValueError("Shadow item table shape differs from the dataset/configuration")
    representations = aggregate_lists(read_topk_csv(paths["topk"]), items, bundle.num_users,
                                      contract["topk"])
    _save(directory / "feature_inputs.pt", representations)
    _json(directory / "metadata.json", {**contract, "num_users": bundle.num_users,
          "feature_inputs_sha256": _hash(directory / "feature_inputs.pt"),
          "feature_storage": "user_level_inputs_pair_features_batched", "embeddings_frozen": True})


def audit_artifacts(config: dict, stage: str) -> dict:
    """完成检查同时验证来源和实际文件哈希，不把旧模型/其他方法当作已完成产物。"""

    if stage == "shadow":
        return audit_shadow(config)
    if stage not in {"features", "attack", "eval"}:
        raise ValueError(f"Unknown SR-MIARS stage: {stage}")
    paths, contract = _paths(config), _contract(config)
    metadata_path = paths["features"] / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    require_contract(metadata, contract, metadata_path)
    require_contract(metadata, {"feature_inputs_sha256": _hash(paths["features"] / "feature_inputs.pt")}, metadata_path)
    contract.update(feature_inputs_sha256=metadata["feature_inputs_sha256"],
                    source_feature_metadata_sha256=_hash(metadata_path))
    if stage == "features":
        return contract
    training_path = paths["attack"] / "training_metadata.json"
    training = json.loads(training_path.read_text(encoding="utf-8"))
    contract.update(attack_selection_protocol=SELECTION_PROTOCOL,
                    threshold_selection_protocol=F1_THRESHOLD_SELECTION_PROTOCOL, **_optimizer_contract(settings(config)))
    require_contract(training, contract, training_path)
    for key, name in (("best_checkpoint_sha256", "best.ckpt"), ("last_checkpoint_sha256", "last.ckpt")):
        require_contract(training, {key: _hash(paths["attack"] / name)}, paths["attack"] / name)
    if stage == "eval":
        metrics_path = paths["attack"] / "attack_metrics.json"
        require_contract(json.loads(metrics_path.read_text(encoding="utf-8")),
                         {**contract, "source_training_metadata_sha256": _hash(training_path),
                          "test_split_sha256": _test_hashes(paths["splits"])}, metrics_path)
    return contract


def train_attack(config: dict) -> None:
    """按配置选择 Adam/SGD；每轮验证 AUC 选模，最佳模型的验证预测选择 F1 阈值。"""

    contract = audit_artifacts(config, "features")
    contract.update(attack_selection_protocol=SELECTION_PROTOCOL,
                    threshold_selection_protocol=F1_THRESHOLD_SELECTION_PROTOCOL, **_optimizer_contract(settings(config)))
    paths, cfg = _paths(config), settings(config)
    directory = paths["attack"]
    directory.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    builder = MeanPairFeatures(_load(paths["features"] / "feature_inputs.pt")).to(device).eval()
    if builder.input_dim != contract["input_dim"]:
        raise ValueError("Cached feature dimension differs from configuration")
    train = _dataset(*_training_pairs(config))
    validation = _dataset(*_split_pairs(paths["splits"], "validation"))
    seed = int(config["seed"])
    set_seed(seed)
    np.random.seed(seed)
    model = AttackMLP(builder.input_dim, cfg["hidden_dims"], cfg["dropout"]).to(device)
    # 优化器选择只改变本分类器，影子继续使用公共推荐训练器的 Adam。
    if cfg["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg["attack_lr"],
                                    momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["attack_lr"], weight_decay=cfg["weight_decay"])
    criterion = nn.BCEWithLogitsLoss()
    # 独立打乱流不消耗全局 Dropout 随机流；检查点记录它以保持中断恢复一致。
    generator = torch.Generator().manual_seed(seed + 1_573_009)
    loader = DataLoader(train, batch_size=cfg["attack_batch_size"], shuffle=True, generator=generator)
    best_path, last_path = directory / "best.ckpt", directory / "last.ckpt"
    start, best_epoch, best_auc, bad_count = 0, -1, -math.inf, 0
    history, elapsed, complete = [], 0.0, False
    if bool(config["experiment"].get("resume", False)) and last_path.exists():
        saved = _load(last_path)
        require_contract(saved, contract, last_path)
        if saved["best_epoch"] >= 0:
            require_contract(_load(best_path), contract, best_path)
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        start, best_epoch, best_auc = saved["epoch"] + 1, saved["best_epoch"], saved["best_auc"]
        bad_count, history, elapsed = saved["bad_count"], saved["history"], saved["training_seconds"]
        complete = saved["complete"]
        _restore_rng(saved, generator)
    elif last_path.exists() or best_path.exists():
        raise FileExistsError("SR-MIARS checkpoints exist; use --resume or a new run_tag")
    started = time.perf_counter()
    stopped_early = complete and bad_count >= cfg["patience"]
    for epoch in range(start, start if complete else cfg["attack_epochs"]):
        model.train()
        total, examples = 0.0, 0
        for pairs, labels in loader:
            logits = model(builder(pairs.to(device)))
            loss = criterion(logits, labels.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(labels)
            examples += len(labels)
        probabilities, labels = _score(model, builder, validation, cfg["eval_batch_size"], device)
        metrics = binary_classification_metrics(probabilities, labels, threshold=0.5)
        if not math.isfinite(metrics["auc"]) or not math.isfinite(total):
            raise FloatingPointError("SR-MIARS loss/validation AUC became nonfinite")
        improved = metrics["auc"] > best_auc
        if improved:
            best_auc, best_epoch, bad_count = metrics["auc"], epoch, 0
            _save(best_path, {**contract, "epoch": epoch, "model_state": model.state_dict(), "validation": metrics})
        else:
            bad_count += 1
        row = {"epoch": epoch + 1, "loss": total / examples, "validation": metrics, "improved": improved}
        history.append(row)
        stopped_early = bad_count >= cfg["patience"]
        print(f"[sr_miars/attack] epoch={epoch+1}/{cfg['attack_epochs']} loss={row['loss']:.6f} "
              f"val_auc={metrics['auc']:.6f} best_epoch={best_epoch+1}", flush=True)
        _save(last_path, {**contract, "epoch": epoch, "model_state": model.state_dict(),
              "optimizer_state": optimizer.state_dict(), "best_auc": best_auc, "best_epoch": best_epoch,
              "bad_count": bad_count, "history": history, "training_seconds": elapsed + time.perf_counter() - started,
              "complete": stopped_early or epoch + 1 == cfg["attack_epochs"], **_rng_state(generator)})
        if stopped_early:
            break
    if best_epoch < 0:
        raise RuntimeError("SR-MIARS has no validation-selected model")
    selected = _load(best_path)
    require_contract(selected, contract, best_path)
    model.load_state_dict(selected["model_state"])
    probabilities, labels = _score(model, builder, validation, cfg["eval_batch_size"], device)
    threshold = select_f1_threshold(probabilities, labels)
    metrics = binary_classification_metrics(probabilities, labels, threshold)
    at_half = binary_classification_metrics(probabilities, labels, 0.5)
    metrics["f1_at_0_5"] = at_half["f1"]
    selected.update(validation=metrics, validation_at_0_5=at_half, selected_decision_threshold=threshold)
    _save(best_path, selected)
    _json(directory / "training_metadata.json", {**contract, "selected_epoch": best_epoch + 1,
          "epochs_trained": len(history), "selected_lr": cfg["attack_lr"], "stopped_early": stopped_early,
          "training_seconds": elapsed + time.perf_counter() - started, "history": history,
          "validation": metrics, "validation_at_0_5": at_half, "selected_decision_threshold": threshold,
          "best_checkpoint_sha256": _hash(best_path), "last_checkpoint_sha256": _hash(last_path),
          "embeddings_frozen": True, "test_used_for_selection": False})


def evaluate_attack(config: dict) -> None:
    """此时才读取测试集；三种比例共用冻结模型及验证阈值。"""

    contract = audit_artifacts(config, "attack")
    paths, cfg = _paths(config), settings(config)
    selected = _load(paths["attack"] / "best.ckpt")
    require_contract(selected, contract, paths["attack"] / "best.ckpt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    builder = MeanPairFeatures(_load(paths["features"] / "feature_inputs.pt")).to(device).eval()
    model = AttackMLP(builder.input_dim, cfg["hidden_dims"], cfg["dropout"]).to(device)
    model.load_state_dict(selected["model_state"])
    threshold, results = selected["selected_decision_threshold"], {}
    for name in ("balanced", "x10", "x100"):
        probabilities, labels = _score(model, builder, _dataset(*_split_pairs(paths["splits"], name)),
                                       cfg["eval_batch_size"], device)
        metrics = binary_classification_metrics(probabilities, labels, threshold)
        metrics["f1_at_0_5"] = binary_classification_metrics(probabilities, labels, 0.5)["f1"]
        results[f"test_{name}"] = metrics
    _json(paths["attack"] / "attack_metrics.json", {**contract, **results,
          "source_training_metadata_sha256": _hash(paths["attack"] / "training_metadata.json"),
          "test_split_sha256": _test_hashes(paths["splits"]), "validation": selected["validation"],
          "validation_at_0_5": selected["validation_at_0_5"], "selected_attack_lr": cfg["attack_lr"],
          "selected_attack_epoch": selected["epoch"] + 1, "selected_decision_threshold": threshold})


def main() -> None:
    """正式入口按阶段训练独立影子，不读取根目录旧脚本或其他攻击的检查点。"""

    parser = argparse.ArgumentParser(description="Run a mean-pooling SR-MIARS stage")
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True, choices=[f"sr_miars_{s}" for s in ("shadow", "features", "attack", "eval")])
    args = parser.parse_args()
    config = load_config(args.config)
    settings(config)
    {"shadow": train_shadow, "features": extract_features, "attack": train_attack,
     "eval": evaluate_attack}[args.stage.rsplit("_", 1)[1]](config)


if __name__ == "__main__":
    main()
