
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from attacks.sampling import negative_pair_exclusion
from data.bundle import FIXED_RANK_NO_TRANSFORMER_METHOD, SHADOW_USER_ONLY_METHOD, UserReprCache, load_bundle
from data.io import read_topk_csv
from data.shadow_graph import build_rank_weights
from train.early_stopping import EarlyStoppingSettings
from train.shadow_early_stopping import (
    PublishedTopKShadowEarlyStopping, file_sha256, require_contract, split_shadow_topk,
)


OURS_SHADOW_PROTOCOL = "ours_shadow_author_style_early_stopping_v1"
OURS_SHADOW_SCORING = "main_fused_user_item_dot_v1"
SHADOW_ARTIFACTS = (
    "model.ckpt", "user_embeddings.pt", "item_embeddings.pt",
    "social_user_embeddings.pt", "behavior_user_embeddings.pt",
    "shadow_interactions.csv", "shadow_validation_interactions.csv", "shadow_holdout_interactions.csv",
)


def shadow_settings(config: dict) -> EarlyStoppingSettings:

    stage = config["shadow"]
    cfg = stage.get("early_stopping")
    if not isinstance(cfg, dict):
        raise ValueError("Missing Ours shadow early-stopping settings; use the current config and a new run_tag")
    interval, stopping_step = int(cfg["eval_interval"]), int(cfg["stopping_step"])
    if interval < 1 or stopping_step < 0 or int(stage["epochs"]) < 1 or int(stage["batch_size"]) < 1:
        raise ValueError("Invalid Ours shadow training settings")
    if not math.isfinite(float(stage["lr"])) or float(stage["lr"]) <= 0:
        raise ValueError("Ours shadow learning rate must be positive and finite")
    if not math.isfinite(float(stage["beta"])) or int(config["target"]["topk"]) < 3:
        raise ValueError("Ours shadow requires finite beta and Top-K >= 3")
    return EarlyStoppingSettings(
        enabled=bool(cfg["enabled"]), eval_interval=interval, patience=stopping_step,
        min_epochs=1, num_negatives=999, monitor="hr5_plus_hr10",
        batch_size=2 * int(stage["batch_size"]), min_delta=0.0,
    )


def split_rank_weighted_topk(topk: dict[int, list[int]], k: int, beta: float) -> dict:

    splits = split_shadow_topk(topk, k)
    weights = build_rank_weights(k, beta)
    splits["train"] = [
        (user, item, weight)
        for user in sorted(topk)
        for item, weight in zip(topk[user][:-2], weights[:-2], strict=True)
    ]
    return splits


def shadow_contract(config: dict, topk_path: Path, observed_path: Path) -> dict[str, str]:

    shadow_settings(config)
    splits = split_rank_weighted_topk(read_topk_csv(topk_path), int(config["target"]["topk"]), float(config["shadow"]["beta"]))
    split_sha = hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()
    payload = {
        "protocol": OURS_SHADOW_PROTOCOL, "scoring": OURS_SHADOW_SCORING,
        "seed": int(config["seed"]), "shared_signature": config["experiment"].get("shared_signature"),
        "model": config["model"], "diffnetpp_model": config.get("diffnetpp_model"),
        "shadow_backbone": config["recommender"]["shadow_backbone"],
        "shadow": config["shadow"], "split_sha256": split_sha,
        "topk_sha256": file_sha256(topk_path), "observed_sha256": file_sha256(observed_path),
    }
    payload["shadow"] = {key: value for key, value in config["shadow"].items() if key != "source_topk_sha256"}
    return {
        "shadow_training_protocol": OURS_SHADOW_PROTOCOL,
        "shadow_validation_scoring": OURS_SHADOW_SCORING,
        "shadow_training_signature": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
        "shadow_split_sha256": split_sha,
    }


class OursShadowEarlyStopping(PublishedTopKShadowEarlyStopping):

    def __init__(self, *, config: dict, topk: dict, num_items: int, contract: dict, existing_checkpoint: dict | None = None) -> None:

        super().__init__(
            settings=shadow_settings(config), seed=int(config["seed"]), topk=topk,
            num_items=num_items, contract=contract, scoring="main_fused", state_prefix="ours",
            existing_checkpoint=existing_checkpoint,
        )


def audit_shadow(config: dict, stage2_dir: Path, topk_path: Path, observed_path: Path) -> dict:

    contract = shadow_contract(config, topk_path, observed_path)
    metadata = json.loads((stage2_dir / "metadata.json").read_text(encoding="utf-8"))
    require_contract(metadata, contract, stage2_dir)
    hashes = {name: file_sha256(stage2_dir / name) for name in SHADOW_ARTIFACTS}
    require_contract(metadata.get("artifact_sha256", {}), hashes, stage2_dir)
    embedding_hashes = {name: value for name, value in hashes.items() if name.endswith("_embeddings.pt")}
    return {
        **contract, "source_shadow_checkpoint_sha256": hashes["model.ckpt"],
        "source_shadow_embeddings_sha256": hashlib.sha256(json.dumps(embedding_hashes, sort_keys=True).encode()).hexdigest(),
    }


def audit_representation(config: dict, stage3_dir: Path, topk_path: Path, observed_path: Path) -> dict:

    ablation = config.get("ablation", {})
    shadow_root = Path(ablation["source_experiment_root"]) if ablation else stage3_dir.parent
    contract = audit_shadow(config, shadow_root / "stage2_shadow", topk_path, observed_path)
    cache = load_bundle(str(stage3_dir / "user_repr_cache.json"), UserReprCache)
    if ablation and cache.encoder_method != ablation["encoder_method"]:
        raise ValueError("Ablation representation method does not match its configuration")
    require_contract({"topk": cache.source_topk_sha256}, {"topk": file_sha256(topk_path)}, stage3_dir)
    metadata = json.loads(Path(cache.metadata_path).read_text(encoding="utf-8"))
    require_contract(metadata, contract, cache.metadata_path)
    representation_sha = file_sha256(cache.user_representation_path)
    if cache.encoder_checkpoint_path is None:
        if not ablation or cache.encoder_method not in {FIXED_RANK_NO_TRANSFORMER_METHOD, SHADOW_USER_ONLY_METHOD}:
            raise ValueError("This representation requires an encoder checkpoint")
        encoder_sha = ""
    else:
        encoder_sha = file_sha256(cache.encoder_checkpoint_path)
    require_contract(metadata, {
        "user_representation_sha256": representation_sha, "encoder_checkpoint_sha256": encoder_sha,
    }, cache.metadata_path)
    return {
        **contract, "source_user_representation_sha256": representation_sha,
        "source_encoder_checkpoint_sha256": encoder_sha,
        **negative_pair_exclusion(config)[1],
    }


def source_contract(config: dict) -> dict:

    return config["experiment"].get("ours_source_contract", {})
