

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

from baselines.social_attacks import pipeline as common

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from baselines.smia.model import SMIADiscriminator
from baselines.smia.pipeline import _read_labeled_pairs, _split_pairs
from baselines.smia.shadow_training import audit_shadow_artifacts, require_contract
from baselines.social_attacks.features import SocialPairFeatures, build_inputs
from data.io import read_topk_csv
from utils.config import load_config
from utils.seed import set_seed


METHOD = "en_miars"
IMPLEMENTATION = "en_miars_smia_author_selection_v2"
THRESHOLD = 0.5
PROTOCOL = {
    "attack_selection_protocol": "author_balanced_test_auc_v1",
    "selection_split": "test_balanced",
    "threshold_selection_protocol": "fixed_probability_strict_gt_0_5_v1",
    "selected_decision_threshold": THRESHOLD,
    "test_used_for_selection": True,
}


def settings(config: dict) -> dict:


    cfg = config.get("attack_methods", {}).get(METHOD, {})
    if cfg.get("implementation") != IMPLEMENTATION:
        raise ValueError(f"{METHOD} requires implementation={IMPLEMENTATION!r}")
    legacy = {**cfg, "implementation": common.IMPLEMENTATIONS[METHOD]}
    result = common.settings({**config, "attack_methods": {METHOD: legacy}}, METHOD)
    if result["eval_interval"] != 2 or result["patience"] != 30:
        raise ValueError("En_MIARS author selection requires eval_interval=2 and patience=30")
    return {**result, "implementation": IMPLEMENTATION}


def author_metrics(probabilities: list[float], labels: list[int]) -> dict[str, float]:


    predictions = np.asarray(probabilities) > THRESHOLD
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0,
    )
    return {
        "auc": float(roc_auc_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f1_at_0_5": float(f1),
    }


def selection_step(auc: float, best_auc: float, bad_count: int) -> tuple[bool, int]:


    if not math.isfinite(auc) or not 0.0 <= auc <= 1.0:
        raise ValueError(f"Invalid En_MIARS selection AUC: {auc}")
    return auc > best_auc, 0 if auc >= best_auc else bad_count + 1


def _feature_contract(config: dict) -> dict:
    paths = common._paths(config, METHOD)
    dimension = int(config["model"]["embedding_dim"])
    return {
        **audit_shadow_artifacts(config, "smia_shadow"),
        "method": METHOD,
        "implementation": IMPLEMENTATION,
        "feature_definition": common.FEATURE_DEFINITIONS[METHOD],
        "embedding_dim": dimension,
        "input_dim": 2 * dimension,
        "topk": int(config["target"]["topk"]),
        "seed": int(config["seed"]),
        "pair_order": "ascending_user_id",
        "shadow_source": "shared_smia_best_raw_social_branch",
        "source_topk_sha256": common._hash(paths["topk"]),
        "feature_source_sha256": common._hash(Path(__file__).with_name("features.py")),
    }


def extract_features(config: dict) -> None:


    settings(config)
    paths = common._paths(config, METHOD)
    directory = paths["features"]
    if directory.exists() and any(directory.iterdir()):
        audit_artifacts(config, "features")
        return
    contract = _feature_contract(config)
    raw = common._load(paths["raw"])
    inputs = build_inputs(METHOD, raw["social_user_embedding"], raw["social_item_embedding"],
                          read_topk_csv(paths["topk"]), contract["topk"])
    builder = SocialPairFeatures(METHOD, inputs)
    if builder.input_dim != contract["input_dim"]:
        raise ValueError("En_MIARS feature dimension differs from the configuration")
    inputs_path = directory / "feature_inputs.pt"
    common._save(inputs_path, inputs)
    common._json(directory / "metadata.json", {
        **contract, "num_users": builder.num_users, "feature_inputs_sha256": common._hash(inputs_path),
        "feature_storage": "user_level_inputs_pair_features_batched", "embeddings_frozen": True,
    })


def _training_contract(config: dict, features: dict) -> dict:
    paths = common._paths(config, METHOD)
    return {
        **features, **PROTOCOL,
        "training_parameters": settings(config),
        "train_pairs_sha256": common._hash(paths["pairs"]),
        "selection_pairs_sha256": {name: common._hash(paths["splits"] / name)
                                   for name in ("test_pos.csv", "test_neg_balanced.csv")},
        "pipeline_source_sha256": common._hash(Path(__file__)),
        "shared_helpers_source_sha256": common._hash(Path(common.__file__)),
        "model_source_sha256": common._hash(PROJECT_ROOT / "baselines/smia/model.py"),
    }


def audit_artifacts(config: dict, stage: str) -> dict:


    paths = common._paths(config, METHOD)
    contract = _feature_contract(config)
    feature_path = paths["features"] / "metadata.json"
    feature_record = json.loads(feature_path.read_text(encoding="utf-8"))
    features = {
        **contract,
        "feature_inputs_sha256": common._hash(paths["features"] / "feature_inputs.pt"),
    }
    require_contract(feature_record, features, feature_path)
    features["source_feature_metadata_sha256"] = common._hash(feature_path)
    if stage == "features":
        return features

    contract = _training_contract(config, features)
    training_path = paths["attack"] / "training_metadata.json"
    training = json.loads(training_path.read_text(encoding="utf-8"))
    require_contract(training, {
        **contract,
        "best_checkpoint_sha256": common._hash(paths["attack"] / "best.ckpt"),
        "last_checkpoint_sha256": common._hash(paths["attack"] / "last.ckpt"),
    }, training_path)
    if stage == "attack":
        return contract
    if stage != "eval":
        raise ValueError(f"Unknown En_MIARS audit stage: {stage}")
    metrics_path = paths["attack"] / "attack_metrics.json"
    require_contract(json.loads(metrics_path.read_text(encoding="utf-8")), {
        **contract, "source_training_metadata_sha256": common._hash(training_path),
        "test_split_sha256": common._test_hashes(paths["splits"]),
        "selected_attack_epoch": training["selected_epoch"],
        "test_balanced": training["selection_metrics"],
    }, metrics_path)
    return contract


def _restore_selection(saved: dict, cfg: dict) -> None:


    history = saved["history"]
    best_epoch, best_auc, bad_count, best_metrics = 0, -math.inf, 0, None
    if not 0 <= saved["epoch"] < cfg["attack_epochs"] or len(history) != saved["epoch"] + 1:
        raise ValueError("Invalid En_MIARS checkpoint epoch or selection history")
    for epoch, row in enumerate(history, start=1):
        recorded = row.get("selection")
        if row["epoch"] != epoch or (recorded is not None) != (epoch % cfg["eval_interval"] == 0):
            raise ValueError("Invalid En_MIARS selection schedule in checkpoint")
        if recorded is not None:
            auc = recorded["auc"]
            improved, bad_count = selection_step(auc, best_auc, bad_count)
            if improved:
                best_epoch, best_auc, best_metrics = epoch, auc, recorded
            if bad_count >= cfg["patience"] and epoch < len(history):
                raise ValueError("En_MIARS checkpoint continued beyond early stopping")
    best = saved["best"]
    selected_epoch = best["epoch"] + 1 if best is not None else 0
    metrics = best["selection_metrics"] if best is not None else None
    complete = bad_count >= cfg["patience"] or len(history) == cfg["attack_epochs"]
    if (selected_epoch, metrics, saved["bad_count"], saved["complete"]) != (
        best_epoch, best_metrics, bad_count, complete,
    ):
        raise ValueError("Inconsistent En_MIARS best epoch or early-stopping state")


def train_attack(config: dict) -> None:


    cfg = settings(config)
    paths = common._paths(config, METHOD)
    contract = _training_contract(config, audit_artifacts(config, "features"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    builder = SocialPairFeatures(METHOD, common._load(paths["features"] / "feature_inputs.pt")).to(device).eval()
    if builder.input_dim != contract["input_dim"]:
        raise ValueError("En_MIARS cached feature dimension is incompatible")
    train = common._dataset(*_read_labeled_pairs(paths["pairs"]))
    selection = common._dataset(*_split_pairs(paths["splits"], "balanced"))
    seed = int(config["seed"])
    set_seed(seed)
    np.random.seed(seed)
    model = SMIADiscriminator(builder.input_dim, cfg["dropout"]).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["attack_lr"], momentum=cfg["momentum"], weight_decay=0)
    criterion = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(seed + 1_573_007)
    loader = DataLoader(train, batch_size=cfg["attack_batch_size"], shuffle=True, generator=generator)

    directory = paths["attack"]
    best_path, last_path = directory / "best.ckpt", directory / "last.ckpt"
    start, best, bad_count, history, elapsed, complete = 0, None, 0, [], 0.0, False
    if config["experiment"].get("resume") and last_path.exists():
        saved = common._load(last_path)
        require_contract(saved, contract, last_path)
        _restore_selection(saved, cfg)
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        start, best, bad_count = saved["epoch"] + 1, saved["best"], saved["bad_count"]
        history, elapsed, complete = saved["history"], saved["training_seconds"], saved["complete"]
        common._restore_rng(saved, generator)
    elif last_path.exists() or best_path.exists():
        raise FileExistsError("En_MIARS checkpoints exist; use --resume or a new run_tag")

    started = time.perf_counter()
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
            metrics = author_metrics(*common._score(model, builder, selection, cfg["eval_batch_size"], device))
            old_auc = best["selection_metrics"]["auc"] if best is not None else -math.inf
            improved, bad_count = selection_step(metrics["auc"], old_auc, bad_count)
            row.update(selection=metrics, improved=improved)
            if improved:
                best = {"epoch": epoch, "selection_metrics": metrics,
                        "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        history.append(row)
        complete = bad_count >= cfg["patience"] or epoch + 1 == cfg["attack_epochs"]
        best_epoch = best["epoch"] + 1 if best is not None else 0
        print(f"[{METHOD}/attack] epoch={epoch+1}/{cfg['attack_epochs']} loss={row['loss']:.6f} "
              f"balanced_test_auc={row.get('selection', {}).get('auc')} best_epoch={best_epoch}", flush=True)
        common._save(last_path, {
            **contract, "epoch": epoch, "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(), "best": best, "bad_count": bad_count,
            "history": history, "training_seconds": elapsed + time.perf_counter() - started,
            "complete": complete, **common._rng_state(generator),
        })
        if complete:
            break

    if best is None:
        raise RuntimeError("En_MIARS training produced no test-selected checkpoint")
    common._save(best_path, {**contract, **best})
    common._json(directory / "training_metadata.json", {
        **contract, "selected_epoch": best["epoch"] + 1, "epochs_trained": len(history),
        "selected_lr": cfg["attack_lr"], "stopped_early": bad_count >= cfg["patience"],
        "training_seconds": elapsed + time.perf_counter() - started, "history": history,
        "selection_metrics": best["selection_metrics"], "embeddings_frozen": True,
        "best_checkpoint_sha256": common._hash(best_path), "last_checkpoint_sha256": common._hash(last_path),
    })


def evaluate_attack(config: dict) -> None:


    contract = audit_artifacts(config, "attack")
    paths, cfg = common._paths(config, METHOD), settings(config)
    best_path = paths["attack"] / "best.ckpt"
    selected = common._load(best_path)
    require_contract(selected, contract, best_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    builder = SocialPairFeatures(METHOD, common._load(paths["features"] / "feature_inputs.pt")).to(device).eval()
    model = SMIADiscriminator(builder.input_dim, cfg["dropout"]).to(device)
    model.load_state_dict(selected["model_state"])
    results = {"test_balanced": selected["selection_metrics"]}
    for name in ("x10", "x100"):
        dataset = common._dataset(*_split_pairs(paths["splits"], name))
        results[f"test_{name}"] = author_metrics(*common._score(model, builder, dataset, cfg["eval_batch_size"], device))
    common._json(paths["attack"] / "attack_metrics.json", {
        **contract, **results, "selected_attack_lr": cfg["attack_lr"],
        "selected_attack_epoch": selected["epoch"] + 1,
        "source_training_metadata_sha256": common._hash(paths["attack"] / "training_metadata.json"),
        "test_split_sha256": common._test_hashes(paths["splits"]),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    stages = {"en_miars_features": extract_features, "en_miars_attack": train_attack,
              "en_miars_eval": evaluate_attack}
    parser.add_argument("--stage", required=True, choices=stages)
    args = parser.parse_args()
    config = load_config(args.config)
    settings(config)
    stages[args.stage](config)


if __name__ == "__main__":
    main()
