
from __future__ import annotations

from pathlib import Path


def save_checkpoint(path: str, payload: dict) -> None:

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    import torch

    torch.save(payload, path)


def load_checkpoint(path: str, map_location: str = "cpu") -> dict:

    import torch

    return torch.load(path, map_location=map_location)


def checkpoint_exists(path: str) -> bool:

    return Path(path).exists()


def validate_recommender_checkpoint(
    checkpoint: dict,
    expected_backbone: str,
    expected_implementation: str | None = None,
    expected_defense_mode: str | None = None,
    expected_defense_implementation: str | None = None,
    expected_defense_config_signature: str | None = None,
) -> None:


    checkpoint_backbone = str(checkpoint.get("backbone", "design")).lower()
    if checkpoint_backbone != expected_backbone:
        raise ValueError(
            "Recommender checkpoint is incompatible with the current backbone configuration: "
            f"checkpoint backbone={checkpoint_backbone!r}, expected backbone={expected_backbone!r}."
        )
    if expected_implementation is not None and checkpoint.get("model_implementation") != expected_implementation:
        raise ValueError(
            "Recommender checkpoint uses an obsolete or incompatible model implementation: "
            f"checkpoint implementation={checkpoint.get('model_implementation')!r}, "
            f"expected implementation={expected_implementation!r}. Rerun this recommender stage."
        )
    if expected_defense_mode is not None and checkpoint.get("defense_mode") != expected_defense_mode:
        raise ValueError(
            "Recommender checkpoint uses an incompatible defense mode: "
            f"checkpoint mode={checkpoint.get('defense_mode')!r}, "
            f"expected mode={expected_defense_mode!r}. Rerun this recommender stage."
        )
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
