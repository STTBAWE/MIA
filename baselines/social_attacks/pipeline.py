"""En_MIARS / En_MINER 共用流程：冻结社交影子表示，仅训练独立攻击分类器。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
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
from torch.utils.data import DataLoader, TensorDataset

from baselines.smia.model import SMIADiscriminator
from baselines.smia.pipeline import _read_labeled_pairs, _split_pairs
from baselines.smia.shadow_training import audit_shadow_artifacts, require_contract
from baselines.social_attacks import IMPLEMENTATIONS, METHODS
from baselines.social_attacks.features import EPSILON, SocialPairFeatures, build_inputs
from data.io import read_topk_csv
from utils.config import load_config
from utils.metrics import F1_THRESHOLD_SELECTION_PROTOCOL, binary_classification_metrics, select_f1_threshold
from utils.seed import set_seed

SELECTION_PROTOCOL = "validation_auc_only_v2"
FEATURE_DEFINITIONS = {
    "en_miars": "social_raw_item_mean_pair_concat_v1",
    "en_miner": "social_raw_bidirectional_l1_l2_cosine_author_bray_curtis_v1",
}


def settings(config: dict, method: str) -> dict:
    """解析作者 baseline 的独立参数；学习率按数据集覆盖，不影响 SMIA 配置。"""

    if method not in METHODS:
        raise ValueError(f"Unknown social attack: {method}")
    cfg = config.get("attack_methods", {}).get(method, {})
    if cfg.get("implementation") != IMPLEMENTATIONS[method]:
        raise ValueError(f"Invalid {method} implementation")
    result = dict(cfg)
    rates = result.pop("dataset_learning_rates", {})
    if not isinstance(rates, dict):
        raise ValueError("dataset_learning_rates must be a mapping")
    result["attack_lr"] = rates.get(config["dataset"]["name"], cfg.get("attack_lr"))
    for key in ("attack_epochs", "attack_batch_size", "eval_batch_size", "eval_interval", "patience"):
        value = result.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{method}.{key} must be a positive integer")
    if not result["eval_interval"] <= result["attack_epochs"] <= 150:
        raise ValueError("Baseline epochs must cover a validation and cannot exceed 150")
    for key in ("attack_lr", "gradient_clip"):
        value = result.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{method}.{key} must be finite and positive")
    for key in ("momentum", "dropout"):
        value = result.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value < 1:
            raise ValueError(f"{method}.{key} must lie in [0,1)")
    return result


def _hash(path: Path) -> str:
    """分块读取来源和产物，避免哈希大型测试文件时额外占用内存。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path):
    """新缓存只存张量和基础类型，可安全使用 weights_only 读取。"""

    return torch.load(path, map_location="cpu", weights_only=True)


def _save(path: Path, payload) -> None:
    """阶段中断时保留上一份完整检查点，不把半写入文件作为恢复依据。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _json(path: Path, payload: dict) -> None:
    """JSON 最后原子提交，作为该阶段已经完成的证据。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    temporary.replace(path)


def _paths(config: dict, method: str) -> dict[str, Path]:
    """共享影子产物仍属于 SMIA，新分类器和特征缓存按方法隔离。"""

    run = Path(config["experiment"]["output_dir"])
    root = run / "attacks" / method
    return {"topk": run / "common/target_topk/topk_target.csv",
            "raw": run / "attacks/smia/stage2_shadow/smia_raw_auxiliary_embeddings.pt",
            "pairs": run / "attacks/smia/stage2_shadow_data/attack_train_pairs.csv",
            "splits": Path(config["experiment"]["shared_dir"]) / "splits",
            "features": root / "stage3_features", "attack": root / "stage4_attack"}


def _contract(config: dict, method: str) -> dict:
    """训练只绑定公开输入和验证数据；这里绝不读取测试标签或目标参数。"""

    cfg = settings(config, method)
    paths = _paths(config, method)
    source = audit_shadow_artifacts(config, "smia_shadow")
    dimension, k = int(config["model"]["embedding_dim"]), int(config["target"]["topk"])
    return {**source, "method": method, "implementation": IMPLEMENTATIONS[method],
            "feature_definition": FEATURE_DEFINITIONS[method], "epsilon": EPSILON,
            "input_dim": 2 * dimension if method == "en_miars" else 8 * k,
            "embedding_dim": dimension, "topk": k, "seed": int(config["seed"]),
            "training_parameters": cfg, "source_topk_sha256": _hash(paths["topk"]),
            "train_pairs_sha256": _hash(paths["pairs"]),
            "validation_pairs_sha256": {name: _hash(paths["splits"] / name) for name in ("val_pos.csv", "val_neg.csv")},
            "pair_order": "ascending_user_id", "shadow_source": "shared_smia_best_raw_social_branch",
            "shadow_selection": "unchanged_smia_dual_branch_validation_protocol",
            "feature_source_sha256": _hash(Path(__file__).with_name("features.py")),
            "pipeline_source_sha256": _hash(Path(__file__)),
            "model_source_sha256": _hash(PROJECT_ROOT / "baselines/smia/model.py")}


def extract_features(config: dict, method: str) -> None:
    """缓存均值或原始社交参数与列表，不生成全部用户对特征。"""

    contract = _contract(config, method)
    paths = _paths(config, method)
    directory = paths["features"]
    if directory.exists() and any(directory.iterdir()):
        audit_artifacts(config, method, "features")
        return
    raw = _load(paths["raw"])
    users, items = raw["social_user_embedding"], raw["social_item_embedding"]
    if users.ndim != 2 or users.shape[1] != contract["embedding_dim"]:
        raise ValueError("Social shadow embedding dimension differs from configuration")
    inputs = build_inputs(method, users, items, read_topk_csv(paths["topk"]), contract["topk"])
    builder = SocialPairFeatures(method, inputs)
    if builder.input_dim != contract["input_dim"]:
        raise ValueError("Feature dimension differs from the declared method")
    _save(directory / "feature_inputs.pt", inputs)
    _json(directory / "metadata.json", {**contract, "num_users": builder.num_users,
          "feature_inputs_sha256": _hash(directory / "feature_inputs.pt"),
          "feature_storage": "user_level_inputs_pair_features_batched", "embeddings_frozen": True})


def audit_artifacts(config: dict, method: str, stage: str) -> dict:
    """统一入口及单阶段运行都审计同一条来源链，不仅检查文件是否存在。"""

    paths = _paths(config, method)
    contract = _contract(config, method)
    metadata_path = paths["features"] / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    require_contract(metadata, contract, metadata_path)
    inputs = paths["features"] / "feature_inputs.pt"
    require_contract(metadata, {"feature_inputs_sha256": _hash(inputs)}, inputs)
    contract.update(feature_inputs_sha256=metadata["feature_inputs_sha256"],
                    source_feature_metadata_sha256=_hash(metadata_path))
    if stage == "features":
        return contract
    training_path = paths["attack"] / "training_metadata.json"
    training = json.loads(training_path.read_text(encoding="utf-8"))
    require_contract(training, {**contract, "attack_selection_protocol": SELECTION_PROTOCOL,
                              "threshold_selection_protocol": F1_THRESHOLD_SELECTION_PROTOCOL}, training_path)
    for key, name in (("best_checkpoint_sha256", "best.ckpt"), ("last_checkpoint_sha256", "last.ckpt")):
        require_contract(training, {key: _hash(paths["attack"] / name)}, paths["attack"] / name)
    if stage == "attack":
        return contract
    if stage != "eval":
        raise ValueError(f"Unknown social baseline audit stage: {stage}")
    metrics_path = paths["attack"] / "attack_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    require_contract(metrics, {**contract, "source_training_metadata_sha256": _hash(training_path),
                              "attack_selection_protocol": SELECTION_PROTOCOL,
                              "threshold_selection_protocol": F1_THRESHOLD_SELECTION_PROTOCOL,
                              "test_split_sha256": _test_hashes(paths["splits"])}, metrics_path)
    return contract


def _test_hashes(directory: Path) -> dict:
    """只在最终评价或其恢复审计中读取测试来源，训练阶段不调用。"""

    return {name: _hash(directory / name) for name in (
        "test_pos.csv", "test_neg_balanced.csv", "test_neg_x10.csv", "test_neg_x100.csv")}


def _dataset(pairs: list, labels: list) -> TensorDataset:
    """DataLoader 只携带用户 ID 和标签，大型距离特征在计算设备上按批次生成。"""

    if not pairs or len(pairs) != len(labels) or any(label not in (0, 1) for label in labels):
        raise ValueError("Attack pairs and binary labels must be nonempty and aligned")
    return TensorDataset(torch.tensor(pairs, dtype=torch.long), torch.tensor(labels, dtype=torch.float32))


@torch.no_grad()
def _score(model, builder, dataset, batch_size: int, device) -> tuple[list, list]:
    """统一返回概率和标签；固定0.5与校准阈值共享同一组预测。"""

    model.eval()
    probabilities, labels = [], []
    for pairs, target in DataLoader(dataset, batch_size=batch_size):
        probabilities.extend(model(builder(pairs.to(device))).sigmoid().cpu().tolist())
        labels.extend(target.int().tolist())
    return probabilities, labels


def _rng_state(generator: torch.Generator) -> dict:
    """NumPy 状态转为基础类型，保证检查点可用 weights_only 跨设备读取。"""

    name, keys, position, has_gauss, cached = np.random.get_state()
    return {"loader_generator_state": generator.get_state(), "python_rng_state": random.getstate(),
            "numpy_rng_state": (name, keys.tolist(), position, has_gauss, cached),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _restore_rng(saved: dict, generator: torch.Generator) -> None:
    """初始化网络和优化器之后才恢复随机流，防止续跑消耗位置发生偏移。"""

    generator.set_state(saved["loader_generator_state"])
    random.setstate(saved["python_rng_state"])
    name, keys, position, has_gauss, cached = saved["numpy_rng_state"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(saved["torch_rng_state"])
    if torch.cuda.is_available() and saved["cuda_rng_state"] is not None:
        torch.cuda.set_rng_state_all(saved["cuda_rng_state"])


def train_attack(config: dict, method: str) -> None:
    """两种 baseline 共用作者分类器训练，只以验证 AUC 选模、验证 F1 选阈值。"""

    contract = audit_artifacts(config, method, "features")
    paths, cfg = _paths(config, method), settings(config, method)
    directory = paths["attack"]
    directory.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    builder = SocialPairFeatures(method, _load(paths["features"] / "feature_inputs.pt")).to(device).eval()
    if builder.input_dim != contract["input_dim"]:
        raise ValueError("Cached feature dimension is incompatible")
    train = _dataset(*_read_labeled_pairs(paths["pairs"]))
    validation = _dataset(*_split_pairs(paths["splits"], "validation"))
    seed = int(config["seed"])
    set_seed(seed)
    np.random.seed(seed)
    model = SMIADiscriminator(builder.input_dim, cfg["dropout"]).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["attack_lr"], momentum=cfg["momentum"], weight_decay=0)
    criterion = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(seed + 1_573_007)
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
        raise FileExistsError("Baseline checkpoints exist; use --resume or a new run_tag")
    started = time.perf_counter()
    stopped_early = complete and bad_count >= cfg["patience"]
    for epoch in range(start, start if complete else cfg["attack_epochs"]):
        model.train()
        loss_total, examples = 0.0, 0
        for pairs, labels in loader:
            logits = model(builder(pairs.to(device)))
            loss = criterion(logits, labels.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
            optimizer.step()
            loss_total += float(loss.detach()) * len(labels)
            examples += len(labels)
        row = {"epoch": epoch + 1, "loss": loss_total / examples}
        if (epoch + 1) % cfg["eval_interval"] == 0:
            probabilities, labels = _score(model, builder, validation, cfg["eval_batch_size"], device)
            metrics = binary_classification_metrics(probabilities, labels, threshold=0.5)
            improved = metrics["auc"] > best_auc
            row.update(validation=metrics, improved=improved)
            if improved:
                best_auc, best_epoch, bad_count = metrics["auc"], epoch, 0
                _save(best_path, {**contract, "epoch": epoch,
                      "model_state": model.state_dict(), "validation": metrics})
            else:
                bad_count += 1
        stopped_early = bad_count >= cfg["patience"]
        history.append(row)
        print(f"[{method}/attack] epoch={epoch+1}/{cfg['attack_epochs']} loss={row['loss']:.6f} "
              f"val_auc={row.get('validation', {}).get('auc')} best_epoch={best_epoch+1}", flush=True)
        _save(last_path, {**contract, "epoch": epoch, "model_state": model.state_dict(),
              "optimizer_state": optimizer.state_dict(), "best_auc": best_auc,
              "best_epoch": best_epoch, "bad_count": bad_count, "history": history,
              "training_seconds": elapsed + time.perf_counter() - started,
              "complete": stopped_early or epoch + 1 == cfg["attack_epochs"], **_rng_state(generator)})
        if stopped_early:
            break
    if best_epoch < 0:
        raise RuntimeError("Baseline training produced no validation-selected checkpoint")
    selected = _load(best_path)
    require_contract(selected, contract, best_path)
    model.load_state_dict(selected["model_state"])
    probabilities, labels = _score(model, builder, validation, cfg["eval_batch_size"], device)
    threshold = select_f1_threshold(probabilities, labels)
    metrics = binary_classification_metrics(probabilities, labels, threshold)
    at_half = binary_classification_metrics(probabilities, labels, 0.5)
    metrics["f1_at_0_5"] = at_half["f1"]
    selected.update(validation=metrics, validation_at_0_5=at_half,
                    selected_decision_threshold=threshold,
                    threshold_selection_protocol=F1_THRESHOLD_SELECTION_PROTOCOL,
                    attack_selection_protocol=SELECTION_PROTOCOL)
    _save(best_path, selected)
    _json(directory / "training_metadata.json", {**contract,
          "selected_epoch": best_epoch + 1, "epochs_trained": len(history),
          "selected_lr": cfg["attack_lr"], "stopped_early": stopped_early,
          "training_seconds": elapsed + time.perf_counter() - started,
          "history": history, "validation": metrics, "validation_at_0_5": at_half,
          "selected_decision_threshold": threshold,
          "threshold_selection_protocol": F1_THRESHOLD_SELECTION_PROTOCOL,
          "attack_selection_protocol": SELECTION_PROTOCOL,
          "best_checkpoint_sha256": _hash(best_path), "last_checkpoint_sha256": _hash(last_path),
          "embeddings_frozen": True, "test_used_for_selection": False})


def evaluate_attack(config: dict, method: str) -> None:
    """测试仅在本阶段读取；三种比例共享验证选出的模型和阈值。"""

    contract = audit_artifacts(config, method, "attack")
    paths, cfg = _paths(config, method), settings(config, method)
    selected = _load(paths["attack"] / "best.ckpt")
    require_contract(selected, {**contract, "attack_selection_protocol": SELECTION_PROTOCOL,
                              "threshold_selection_protocol": F1_THRESHOLD_SELECTION_PROTOCOL}, paths["attack"] / "best.ckpt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    builder = SocialPairFeatures(method, _load(paths["features"] / "feature_inputs.pt")).to(device).eval()
    model = SMIADiscriminator(builder.input_dim, cfg["dropout"]).to(device)
    model.load_state_dict(selected["model_state"])
    threshold = selected["selected_decision_threshold"]
    results = {}
    for name in ("balanced", "x10", "x100"):
        probabilities, labels = _score(model, builder, _dataset(*_split_pairs(paths["splits"], name)),
                                       cfg["eval_batch_size"], device)
        metrics = binary_classification_metrics(probabilities, labels, threshold)
        metrics["f1_at_0_5"] = binary_classification_metrics(probabilities, labels, 0.5)["f1"]
        results[f"test_{name}"] = metrics
    _json(paths["attack"] / "attack_metrics.json", {**contract, **results,
          "source_training_metadata_sha256": _hash(paths["attack"] / "training_metadata.json"),
          "test_split_sha256": _test_hashes(paths["splits"]),
          "selected_attack_lr": cfg["attack_lr"], "selected_attack_epoch": selected["epoch"] + 1,
          "validation": selected["validation"], "validation_at_0_5": selected["validation_at_0_5"],
          "selected_decision_threshold": threshold,
          "attack_selection_protocol": SELECTION_PROTOCOL,
          "threshold_selection_protocol": F1_THRESHOLD_SELECTION_PROTOCOL})


def main() -> None:
    """统一流水线通过方法名前缀定位功能，不需要额外训练目标或复制影子模型。"""

    parser = argparse.ArgumentParser(description="Run an En_MIARS / En_MINER stage")
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True, choices=[f"{name}_{stage}" for name in METHODS
                                                         for stage in ("features", "attack", "eval")])
    args = parser.parse_args()
    method, stage = args.stage.rsplit("_", 1)
    config = load_config(args.config)
    settings(config, method)
    {"features": extract_features, "attack": train_attack, "eval": evaluate_attack}[stage](config, method)


if __name__ == "__main__":
    main()
