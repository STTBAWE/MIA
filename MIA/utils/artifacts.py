
from __future__ import annotations

from pathlib import Path


def ensure_dir(path: str | Path) -> str:

    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return str(target)


def get_experiment_root(config: dict, artifact_dir: str | None = None) -> str:

    explicit_output = config.get("experiment", {}).get("output_dir")
    if explicit_output:
        return ensure_dir(Path(explicit_output))
    root = artifact_dir or config["experiment"]["artifact_root"]
    dataset_name = config["dataset"]["name"]
    exp_name = config["experiment"]["name"]
    return ensure_dir(Path(root) / dataset_name / exp_name)


def get_stage_dir(
    config: dict,
    stage_name: str,
    artifact_dir: str | None = None,
) -> str:


    root = Path(get_experiment_root(config, artifact_dir))
    relative_dirs = {
        "stage1_target": Path("common") / "stage1_target",
        "recommender_eval": Path("common") / "recommender_eval",
        "target_topk": Path("common") / "target_topk",
        "stage2_shadow": Path("attacks") / "ours" / "stage2_shadow",
        "stage3_encoder": Path("attacks") / "ours" / "stage3_encoder",
        "stage4_attack": Path("attacks") / "ours" / "stage4_attack",
    }
    relative = relative_dirs.get(stage_name, Path(stage_name))
    return ensure_dir(root / relative)


def get_target_stage_dir(
    config: dict,
    artifact_dir: str | None = None,
) -> str:

    source_dir = config.get("experiment", {}).get("target_source_dir")
    if source_dir:
        resolved = Path(str(source_dir)).resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Frozen target source directory is missing: {resolved}")
        return str(resolved)
    return get_stage_dir(config, "stage1_target", artifact_dir)


def get_data_dir(config: dict, artifact_dir: str | None = None) -> str:

    shared_dir = config.get("experiment", {}).get("shared_dir")
    if shared_dir:
        return ensure_dir(Path(shared_dir) / "data")
    return ensure_dir(Path(get_experiment_root(config, artifact_dir)) / "data")


def get_split_dir(config: dict, artifact_dir: str | None = None) -> str:

    shared_dir = config.get("experiment", {}).get("shared_dir")
    if shared_dir:
        return ensure_dir(Path(shared_dir) / "splits")
    return ensure_dir(Path(get_experiment_root(config, artifact_dir)) / "splits")


def get_candidate_dir(config: dict, artifact_dir: str | None = None) -> str:

    shared_dir = config.get("experiment", {}).get("shared_dir")
    if shared_dir:
        return ensure_dir(Path(shared_dir) / "candidates")
    return ensure_dir(Path(get_experiment_root(config, artifact_dir)) / "candidates")
