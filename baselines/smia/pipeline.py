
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


    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _sha256(path: Path) -> str:


    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:


    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _paths(config: dict[str, Any]) -> dict[str, Path]:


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


    path = _paths(config)["shared"] / "data" / "prepared" / "dataset_bundle.json"
    return load_bundle(str(path), DatasetBundle)  # type: ignore[return-value]


def _ensure_social_split(config: dict[str, Any], bundle: DatasetBundle) -> Path:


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

    rows = [(left, right, 1) for left, right in positives]
    rows.extend((left, right, 0) for left, right in negatives)
    random.Random(seed).shuffle(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id_u", "user_id_v", "label"])
        writer.writerows(rows)


def _read_labeled_pairs(path: Path) -> tuple[list[tuple[int, int]], list[int]]:


    pairs: list[tuple[int, int]] = []
    labels: list[int] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pairs.append((int(row["user_id_u"]), int(row["user_id_v"])))
            labels.append(int(row["label"]))
    return pairs, labels


def _split_pairs(split_dir: Path, prefix: str) -> tuple[list[tuple[int, int]], list[int]]:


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
    shadow_edges = observed_edges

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
    negatives = generate_uniform_non_edges(
        num_users=bundle.num_users,
        observed_edges=shadow_edges,
        target_count=len(shadow_edges),
        seed=int(config["seed"]) + 1_573_003,
    )
    _write_labeled_pairs(train_pairs_path, shadow_edges, negatives, int(config["seed"]))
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


    paths = _paths(config)
    paths["shadow"].mkdir(parents=True, exist_ok=True)
    bundle = _dataset_bundle(config)
    contract = audit_shadow_artifacts(config, "smia_shadow_data")
    topk = read_topk_csv(paths["topk"] / "topk_target.csv")
    interactions = read_interactions_csv(paths["shadow_data"] / "shadow_train_interactions.csv")
    social_edges = read_social_edges_csv(paths["shadow_data"] / "shadow_social_edges.csv")
    smia_cfg = config["attack_methods"]["smia"]
    shadow_config = copy.deepcopy(config)
    shadow_config["shadow"] = {
        "epochs": int(smia_cfg["shadow_epochs"]),
        "batch_size": int(smia_cfg["shadow_batch_size"]),
        "lr": float(smia_cfg["shadow_lr"]),
        "beta": 0.0,
        "source_topk_sha256": _sha256(paths["topk"] / "topk_target.csv"),
    }
    shadow_config["early_stopping"] = {
        **shadow_config.get("early_stopping", {}),
        "enabled": False,
    }
    logger = get_logger("smia_shadow", str(paths["shadow"] / "train.log"))
    log_config(logger, shadow_config)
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
    topk_path = paths["topk"] / "topk_target.csv"
    source_topk_sha256 = _sha256(topk_path)
    embedding_bundle.source_topk_sha256 = source_topk_sha256
    save_bundle(str(paths["shadow"] / "embedding_bundle.json"), embedding_bundle)
    metadata_path = Path(embedding_bundle.metadata_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    metadata["source_topk_sha256"] = source_topk_sha256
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
    history = metadata["shadow_validation_history"]
    with (paths["shadow"] / "shadow_validation_history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def extract_features(config: dict[str, Any]) -> None:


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
    user_features = build_user_features(behavior, social, items, read_topk_csv(topk_path))
    feature_path = paths["features"] / "user_features.pt"
    torch.save(user_features, feature_path)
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


    probabilities, labels = _score_dataset(model, dataset, batch_size, device)
    return binary_classification_metrics(probabilities, labels, threshold=threshold)


def _score_dataset(
    model: nn.Module,
    dataset: PairFeatureDataset,
    batch_size: int,
    device: torch.device,
) -> tuple[list[float], list[int]]:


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

    parser = argparse.ArgumentParser(description="Run one refactored SMIA stage")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--stage",
        required=True,
        choices=("smia_shadow_data", "smia_shadow", "smia_features", "smia_attack", "smia_eval"),
    )
    args = parser.parse_args()
    config = load_config(args.config)
    set_seed(int(config["seed"]))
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
