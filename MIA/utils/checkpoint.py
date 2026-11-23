"""PyTorch检查点读写及推荐器结构/防御兼容性校验。

检查点除参数外记录骨干、实现版本、防御模式和关键参数签名。resume时必须完全匹配，
防止旧门控VB、旧DESIGN或其他实验的参数被静默加载。
"""

from __future__ import annotations

from pathlib import Path


def save_checkpoint(path: str, payload: dict) -> None:
    """创建父目录并保存包含模型/优化器状态的PyTorch字典。"""

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    import torch

    torch.save(payload, path)


def load_checkpoint(path: str, map_location: str = "cpu") -> dict:
    """在指定设备读取检查点字典。"""

    import torch

    return torch.load(path, map_location=map_location)


def checkpoint_exists(path: str) -> bool:
    """判断检查点文件是否存在。"""

    return Path(path).exists()


def validate_recommender_checkpoint(
    checkpoint: dict,
    expected_backbone: str,
    expected_implementation: str | None = None,
    expected_defense_mode: str | None = None,
    expected_defense_implementation: str | None = None,
    expected_defense_config_signature: str | None = None,
) -> None:
    """逐项验证骨干、模型实现和可选防御签名是否匹配当前运行。

    Args:
        checkpoint: 已加载的推荐器检查点字典。
        expected_backbone: 当前配置要求的 DESIGN 或 DiffNet++。
        expected_implementation: 可选模型实现版本。
        expected_defense_mode: 可选防御模式。
        expected_defense_implementation: 可选防御实现版本。
        expected_defense_config_signature: 可选防御关键参数签名。

    Raises:
        ValueError: 任一指定的结构或防御身份与检查点不一致。
    """

    # 1. 骨干决定参数结构，必须首先完全一致。
    checkpoint_backbone = str(checkpoint.get("backbone", "design")).lower()
    if checkpoint_backbone != expected_backbone:
        raise ValueError(
            "Recommender checkpoint is incompatible with the current backbone configuration: "
            f"checkpoint backbone={checkpoint_backbone!r}, expected backbone={expected_backbone!r}."
        )
    # 2. 可选实现版本用于拒绝结构名称相同但数学逻辑已变更的旧模型。
    if expected_implementation is not None and checkpoint.get("model_implementation") != expected_implementation:
        raise ValueError(
            "Recommender checkpoint uses an obsolete or incompatible model implementation: "
            f"checkpoint implementation={checkpoint.get('model_implementation')!r}, "
            f"expected implementation={expected_implementation!r}. Rerun this recommender stage."
        )
    # 3. 防御模式和实现标识共同阻止 nodef、旧门控 VB 等检查点混用。
    if expected_defense_mode is not None and checkpoint.get("defense_mode") != expected_defense_mode:
        raise ValueError(
            "Recommender checkpoint uses an incompatible defense mode: "
            f"checkpoint mode={checkpoint.get('defense_mode')!r}, "
            f"expected mode={expected_defense_mode!r}. Rerun this recommender stage."
        )
    # 4. 机制对照还绑定关键配置签名，保证不同参数组 resume 相互隔离。
    if (
        expected_defense_implementation is not None
        and checkpoint.get("defense_implementation") != expected_defense_implementation
    ):
        raise ValueError(
            "Recommender checkpoint uses an obsolete or incompatible defense implementation: "
            f"checkpoint implementation={checkpoint.get('defense_implementation')!r}, "
            f"expected implementation={expected_defense_implementation!r}. "
            "Rerun this recommender stage."
        )
    if (
        expected_defense_config_signature is not None
        and checkpoint.get("defense_config_signature") != expected_defense_config_signature
    ):
        raise ValueError(
            "Recommender checkpoint uses an incompatible defense configuration: "
            f"checkpoint signature={checkpoint.get('defense_config_signature')!r}, "
            f"expected signature={expected_defense_config_signature!r}. "
            "Use the matching run_tag or rerun this recommender stage."
        )
