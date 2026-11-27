from __future__ import annotations
import hashlib
import random
from pathlib import Path
from typing import Any

SMIA_TRAINING_BASELINES = ("er", "dp_sgd")


def is_target_defense_enabled(config: dict, stage_cfg_key: str) -> bool:

    defense_cfg = config.get("defense", {})
    return (
        stage_cfg_key == "target"
        and bool(defense_cfg.get("enabled", False))
        and bool(defense_cfg.get("target_training", True))
    )

def get_defense_mode(config: dict) -> str:

    mode = str(config.get("defense", {}).get("mode", "nodef")).lower()
    if mode not in {"nodef", "sal", "item_replacement", *SMIA_TRAINING_BASELINES}:
        raise ValueError(f"Unsupported defense: {mode}")
    return mode


def file_sha256(path: str | Path) -> str:

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def get_defense_value(defense_cfg: dict, key: str, default: Any, *aliases: str) -> Any:

    for candidate in (key, *aliases):
        if candidate in defense_cfg:
            return defense_cfg[candidate]
    return default

def sample_negative_items(
    batch_users: list[int],
    interaction_history: dict[int, set[int]],
    num_items: int,
    rng: random.Random,
) -> list[int]:

    negative_items: list[int] = []
    all_items = list(range(num_items))
    for user_id in batch_users:
        seen_items = interaction_history[user_id]
        if len(seen_items) >= num_items:
            raise ValueError("A user has interacted with every item; negative sampling is impossible.")
        candidate = rng.choice(all_items)
        while candidate in seen_items:
            candidate = rng.choice(all_items)
        negative_items.append(candidate)
    return negative_items

