"""训练期防御共用的配置、文件身份及负采样工具。"""
from __future__ import annotations
import hashlib
import random
from pathlib import Path
from typing import Any

def is_target_defense_enabled(config: dict, stage_cfg_key: str) -> bool:
    """判断当前防御是否改变 Stage 1 的目标训练。

    SAL 使用专用训练器。
    item_replacement 关闭 target_training，影子阶段始终不施加目标防御。
    """

    defense_cfg = config.get("defense", {})
    return (
        stage_cfg_key == "target"
        and bool(defense_cfg.get("enabled", False))
        and bool(defense_cfg.get("target_training", True))
    )

def get_defense_mode(config: dict) -> str:
    """读取规范化防御模式名称。"""

    mode = str(config.get("defense", {}).get("mode", "nodef")).lower()
    if mode not in {"nodef", "sal", "item_replacement"}:
        raise ValueError(f"Unsupported defense: {mode}")
    return mode


def file_sha256(path: str | Path) -> str:
    """分块计算来源和缓存的哈希，避免把大型张量全部读入内存。"""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def get_defense_value(defense_cfg: dict, key: str, default: Any, *aliases: str) -> Any:
    """读取防御配置值，并保留 SAL 既有参数别名行为。"""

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
    """为推荐三元组采样训练未交互物品，不读取验证或测试正例。"""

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

