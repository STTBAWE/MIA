
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MIA_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = MIA_ROOT.parent
CONFIG_ROOT = PROJECT_ROOT / "configs"
if str(MIA_ROOT) not in sys.path:
    sys.path.insert(0, str(MIA_ROOT))

from utils.runtime_env import configure_runtime_environment

configure_runtime_environment()

from utils.config import compose_configs, dump_config_text
from defend.common import SMIA_TRAINING_BASELINES
from defend.item_replacement import validate_item_replacement_config, audit_item_replacement_artifacts
from defend.training_baselines import validate_config as validate_smia_baseline_config
from train.target_graph import TARGET_SOCIAL_GRAPH_PROTOCOL, load_target_social_graph
from utils.checkpoint import load_checkpoint
from utils.sampled_ranking import DEFENSE_REAPPLIED_SAMPLED_RANKING_PROTOCOL
from utils.summary import build_standard_summary_row, upsert_summary
from baselines.smia.shadow_training import audit_shadow_artifacts, shadow_settings
from baselines.social_attacks import METHODS as SOCIAL_ATTACKS
from train.ours_shadow import (
    audit_shadow as audit_ours_shadow,
    audit_representation as audit_ours_representation,
    shadow_settings as ours_shadow_settings,
)


DATASETS = ("flickr", "ciaodvd", "gowalla")
BACKBONES = ("design", "diffnetpp")
DEFENSES = ("nodef", "sal", "item_replacement", *SMIA_TRAINING_BASELINES)
ATTACKS = ("ours", "smia", *SOCIAL_ATTACKS)
SHARED_INPUTS_SCHEMA = "shared_inputs_v2"
COMMON_STAGES = (
    "preprocess",
    "split",
    "target",
    "topk",
    "rec_eval",
)
OURS_STAGES = ("ours_shadow", "ours_encoder", "ours_attack", "ours_eval")
SMIA_STAGES = ("smia_shadow_data", "smia_shadow", "smia_features", "smia_attack", "smia_eval")
SOCIAL_ATTACK_STAGES = tuple(f"{name}_{stage}" for name in SOCIAL_ATTACKS
                             for stage in ("features", "attack", "eval"))
STAGE_ALIASES = {
    "preprocess": "preprocess",
    "split": "split",
    "social_split": "split",
    "target": "target",
    "train_target": "target",
    "topk": "topk",
    "generate_topk": "topk",
    "rec_eval": "rec_eval",
    "recommender_eval": "rec_eval",
    "shadow": "ours_shadow",
    "train_shadow": "ours_shadow",
    "encoder": "ours_encoder",
    "train_encoder": "ours_encoder",
    "attack": "ours_attack",
    "train_attack": "ours_attack",
    "eval": "ours_eval",
    "evaluate": "ours_eval",
    **{stage: stage for stage in OURS_STAGES + SMIA_STAGES + SOCIAL_ATTACK_STAGES},
}
_VERIFIED_SHARED_MANIFESTS: set[tuple[Any, ...]] = set()


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(description="Run the reproducible MIA pipeline matrix.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, required=True)
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=["design"])
    parser.add_argument("--defenses", nargs="+", choices=DEFENSES, default=["nodef"])
    parser.add_argument("--attacks", nargs="+", choices=ATTACKS, default=["ours"])
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--topk", type=int, default=None, help="Shared target Top-K; default comes from common config (50).")
    parser.add_argument("--data_root", default=None, help="Raw dataset root; defaults to ../raw dataset.")
    parser.add_argument("--python", default=sys.executable or "python")
    parser.add_argument("--output_root", default="outputs")
    parser.add_argument("--run_tag", default="main")
    parser.add_argument(
        "--target_source_run_dir",
        default=None,
        help=(
            "Read an already completed run's immutable Stage 1 target model instead of "
            "training a new target recommender. Intended for controlled post-processing studies."
        ),
    )
    parser.add_argument(
        "--stage3_source_run_tag",
        default=None,
        help="Reuse a compatible Stage 3 cache from another run tag when rerunning attack/eval.",
    )
    parser.add_argument("--override_config", default=None)
    parser.add_argument("--stages", nargs="+", default=["all"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--collect_only", action="store_true")
    return parser.parse_args()


def resolve_project_path(value: str | Path) -> Path:

    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def normalize_stages(raw_stages: list[str], attacks: list[str]) -> list[str]:

    if len(raw_stages) == 1 and raw_stages[0].lower() == "all":
        stages = list(COMMON_STAGES)
        if "ours" in attacks:
            stages.extend(OURS_STAGES)
        if "smia" in attacks:
            stages.extend(SMIA_STAGES)
        elif any(name in attacks for name in SOCIAL_ATTACKS):
            stages.extend(SMIA_STAGES[:2])
        for name in SOCIAL_ATTACKS:
            if name in attacks:
                stages.extend(f"{name}_{stage}" for stage in ("features", "attack", "eval"))
        return stages
    stages: list[str] = []
    for raw_stage in raw_stages:
        key = raw_stage.lower()
        if key not in STAGE_ALIASES:
            raise ValueError(f"Unsupported stage {raw_stage!r}")
        stage = STAGE_ALIASES[key]
        if stage not in stages:
            stages.append(stage)
    return stages


def config_layers(dataset: str, backbone: str, defense: str, attacks: list[str]) -> list[Path]:

    layers = [
        CONFIG_ROOT / "common.yaml",
        CONFIG_ROOT / "datasets" / f"{dataset}.yaml",
        CONFIG_ROOT / "backbones" / f"{backbone}.yaml",
        CONFIG_ROOT / "defenses" / f"{defense}.yaml",
    ]
    dependencies = ["smia"] if any(name in attacks for name in SOCIAL_ATTACKS) and "smia" not in attacks else []
    layers.extend(CONFIG_ROOT / "attacks" / f"{attack}.yaml" for attack in dependencies + attacks)
    return layers


def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _raw_input_paths(config: dict[str, Any]) -> list[Path]:

    raw_cfg = config.get("raw_dataset", {})
    values: list[str] = []
    if raw_cfg.get("interactions_path"):
        values.append(str(raw_cfg["interactions_path"]))
    values.extend(str(value) for value in raw_cfg.get("interactions_paths", []))
    if raw_cfg.get("social_edges_path"):
        values.append(str(raw_cfg["social_edges_path"]))
    return [Path(value).resolve() for value in values]


def shared_signature(config: dict[str, Any]) -> str:


    raw_config_identity = json.loads(json.dumps(config["raw_dataset"]))
    raw_hashes: dict[str, dict[str, str]] = {}
    interaction_path = raw_config_identity.get("interactions_path")
    if interaction_path:
        path = Path(str(interaction_path))
        if not path.is_file():
            raise FileNotFoundError(f"Raw dataset file not found: {path}")
        raw_config_identity["interactions_path"] = path.name
        raw_hashes["interactions_path"] = {
            "filename": path.name,
            "sha256": sha256_file(path),
        }
    interaction_paths = raw_config_identity.get("interactions_paths", [])
    if interaction_paths:
        stable_names: list[str] = []
        for index, value in enumerate(interaction_paths):
            path = Path(str(value))
            if not path.is_file():
                raise FileNotFoundError(f"Raw dataset file not found: {path}")
            stable_names.append(path.name)
            raw_hashes[f"interactions_paths[{index}]"] = {
                "filename": path.name,
                "sha256": sha256_file(path),
            }
        raw_config_identity["interactions_paths"] = stable_names
    social_path_value = raw_config_identity.get("social_edges_path")
    if social_path_value:
        path = Path(str(social_path_value))
        if not path.is_file():
            raise FileNotFoundError(f"Raw dataset file not found: {path}")
        raw_config_identity["social_edges_path"] = path.name
        raw_hashes["social_edges_path"] = {
            "filename": path.name,
            "sha256": sha256_file(path),
        }
    payload = {
        "schema": SHARED_INPUTS_SCHEMA,
        "dataset": config["dataset"],
        "raw_dataset": raw_config_identity,
        "raw_sha256": raw_hashes,
        "preprocessing": config["preprocessing"],
        "splits": config["splits"],
        "ranking_num_negatives": config["recommender_eval"]["num_negatives"],
        "seed": int(config["seed"]),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def make_experiment_name(dataset: str, backbone: str, defense: str, seed: int) -> str:

    return f"{dataset}_{backbone}_{defense}_seed{seed}"


def validate_composed_config(
    config: dict[str, Any],
    dataset: str,
    backbone: str,
    defense: str,
    run_tag: str,
    attacks: list[str],
) -> None:


    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_tag):
        raise ValueError("run_tag may contain only letters, digits, dot, underscore and hyphen")
    if config["dataset"]["name"] != dataset:
        raise ValueError("An override config may not change dataset.name")
    if config["recommender"]["target_backbone"] != backbone:
        raise ValueError("An override config may not change the target backbone")
    if config["defense"].get("mode") != defense:
        raise ValueError(f"Defense mode mismatch for {defense}")
    graph_protocol = TARGET_SOCIAL_GRAPH_PROTOCOL
    if config.get("target", {}).get("social_graph_protocol") != graph_protocol:
        raise ValueError(
            "target.social_graph_protocol must be "
            f"{graph_protocol!r}"
        )
    segments = int(config["encoder"]["num_rank_segments"])
    topk = int(config["target"]["topk"])
    if topk <= 0:
        raise ValueError("target.topk must be a positive integer")
    if "ours" in attacks and (segments != 5 or topk < segments or topk % segments != 0):
        raise ValueError("The formal attack requires target.topk divisible by five")
    for attack_name in attacks:
        if attack_name not in config.get("attack_methods", {}):
            raise ValueError(f"Missing attack configuration for {attack_name!r}")
    if (
        any(name in attacks for name in ("smia", *SOCIAL_ATTACKS))
        and config["attack_methods"]["smia"].get("implementation")
        != "smia_unified_fair_v2"
    ):
        raise ValueError("SMIA must use implementation='smia_unified_fair_v2'")
    if "ours" in attacks:
        ours_shadow_settings(config)
    if any(name in attacks for name in ("smia", *SOCIAL_ATTACKS)):
        if topk < 3:
            raise ValueError("SMIA author-aligned shadow validation requires target.topk >= 3")
        shadow_settings(config)
    if "en_miars" in attacks:
        from baselines.social_attacks.en_miars_author import settings as en_miars_settings
        en_miars_settings(config)
    if "en_miner" in attacks:
        from baselines.social_attacks.pipeline import settings
        settings(config, "en_miner")
    attack_cfg = config.get("attack", {})
    learning_rates = attack_cfg.get("lr_candidates")
    if not isinstance(learning_rates, list) or not learning_rates:
        raise ValueError("attack.lr_candidates must be a non-empty list")
    normalized_lrs = [float(value) for value in learning_rates]
    if any(not math.isfinite(value) or value <= 0.0 for value in normalized_lrs):
        raise ValueError("attack.lr_candidates must contain only finite positive values")
    if len(set(normalized_lrs)) != len(normalized_lrs):
        raise ValueError("attack.lr_candidates must not contain duplicates")
    fractions = attack_cfg.get("first_epoch_validation_fractions")
    if not isinstance(fractions, list) or not fractions:
        raise ValueError("attack.first_epoch_validation_fractions must be a non-empty list")
    if any(
        not math.isfinite(float(value)) or float(value) <= 0.0 or float(value) > 1.0
        for value in fractions
    ):
        raise ValueError("first-epoch validation fractions must be in (0, 1]")
    if defense == "nodef":
        if config["defense"].get("enabled"):
            raise ValueError("nodef must keep defense.enabled=false")
        return
    if not config["defense"].get("enabled"):
        raise ValueError(f"{defense} requires defense.enabled=true")
    if defense not in {"sal", "item_replacement", *SMIA_TRAINING_BASELINES}:
        raise ValueError(f"Unsupported defense: {defense}")
    if defense == "item_replacement":
        validate_item_replacement_config(config)
    elif defense in SMIA_TRAINING_BASELINES:
        if config["defense"].get("mode") != defense:
            raise ValueError(f"Defense mode mismatch for {defense}")
        validate_smia_baseline_config(config)


def build_experiment_config(
    dataset: str,
    backbone: str,
    defense: str,
    seed: int,
    resume: bool,
    *,
    attacks: list[str] | None = None,
    topk: int | None = None,
    data_root: str | Path | None = None,
    output_root: str | Path = "outputs",
    run_tag: str = "main",
    override_config: str | Path | None = None,
) -> dict[str, Any]:


    selected_attacks = list(attacks or ["ours"])
    if dataset not in DATASETS or backbone not in BACKBONES or defense not in DEFENSES:
        raise ValueError("Unsupported dataset, backbone or defense")
    if any(name not in ATTACKS for name in selected_attacks):
        raise ValueError("Unsupported attack")
    layers: list[str | Path] = list(config_layers(dataset, backbone, defense, selected_attacks))
    if override_config:
        layers.append(resolve_project_path(override_config))
    config = compose_configs(layers)
    if topk is not None:
        config.setdefault("target", {})["topk"] = int(topk)
    raw_root = resolve_project_path(data_root or config.get("data_root", "../raw dataset"))
    config["data_root"] = str(raw_root)
    raw_cfg = config.setdefault("raw_dataset", {})
    for field_name in ("interactions_path", "social_edges_path"):
        value = raw_cfg.get(field_name)
        if value and not Path(str(value)).is_absolute():
            raw_cfg[field_name] = str((raw_root / str(value)).resolve())
    if raw_cfg.get("interactions_paths"):
        raw_cfg["interactions_paths"] = [
            str(Path(str(value)).resolve())
            if Path(str(value)).is_absolute()
            else str((raw_root / str(value)).resolve())
            for value in raw_cfg["interactions_paths"]
        ]
    config["seed"] = int(seed)
    validate_composed_config(config, dataset, backbone, defense, run_tag, selected_attacks)
    output_root_path = resolve_project_path(output_root)
    run_dir = output_root_path / "runs" / run_tag / dataset / f"{backbone}_{defense}" / f"seed{seed}"
    config.setdefault("experiment", {})
    config["experiment"].update(
        {
            "name": make_experiment_name(dataset, backbone, defense, seed),
            "run_tag": run_tag,
            "defense_name": defense,
            "attacks": selected_attacks,
            "resume": bool(resume),
            "output_dir": str(run_dir),
        }
    )
    signature = shared_signature(config)
    shared_dir = output_root_path / "shared" / dataset / f"seed{seed}" / signature
    config["experiment"]["shared_dir"] = str(shared_dir)
    config["experiment"]["shared_signature"] = signature
    return config


def stage3_dependency_signature(config: dict[str, Any]) -> str:


    payload = {
        key: value
        for key, value in config.items()
        if key not in {"attack", "attack_methods", "baseline", "experiment"}
    }
    payload["ours_attack_method"] = config.get("attack_methods", {}).get("ours")
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def attach_stage3_source(
    config: dict[str, Any],
    *,
    output_root: Path,
    source_run_tag: str,
) -> Path:


    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", source_run_tag):
        raise ValueError("stage3_source_run_tag contains unsupported characters")
    if source_run_tag == config["experiment"]["run_tag"]:
        raise ValueError("stage3_source_run_tag must differ from the new run_tag")
    source_run_dir = (
        output_root
        / "runs"
        / source_run_tag
        / config["dataset"]["name"]
        / f"{config['recommender']['target_backbone']}_{config['experiment']['defense_name']}"
        / f"seed{config['seed']}"
    )
    source_config_path = source_run_dir / "config.resolved.yaml"
    source_stage3_dir = source_run_dir / "attacks" / "ours" / "stage3_encoder"
    source_cache_path = source_stage3_dir / "user_repr_cache.json"
    if not source_config_path.is_file():
        raise FileNotFoundError(f"Stage 3 source config not found: {source_config_path}")
    if not source_cache_path.is_file():
        raise FileNotFoundError(f"Stage 3 source cache not found: {source_cache_path}")
    source_config = compose_configs([source_config_path])
    if stage3_dependency_signature(source_config) != stage3_dependency_signature(config):
        raise ValueError(
            "The requested Stage 3 source was trained with different upstream settings; "
            "rerun Stage 1-3 or choose a compatible source run tag."
        )
    audit_ours_representation(
        config, source_stage3_dir, source_run_dir / "common" / "target_topk" / "topk_target.csv",
        Path(config["experiment"]["shared_dir"]) / "splits" / "observed_edges.csv",
    )
    config["experiment"]["stage3_source_run_tag"] = source_run_tag
    config["experiment"]["stage3_source_dir"] = str(source_stage3_dir)
    config["experiment"]["stage3_dependency_signature"] = stage3_dependency_signature(config)
    return source_stage3_dir


def _target_training_signature(config: dict[str, Any]) -> str:


    target_cfg = {
        key: value
        for key, value in config.get("target", {}).items()
        if key not in {"topk", "topk_user_batch_size"}
    }
    payload = {
        "dataset": config.get("dataset", {}).get("name"),
        "seed": int(config["seed"]),
        "shared_signature": config.get("experiment", {}).get("shared_signature"),
        "target_backbone": config.get("recommender", {}).get("target_backbone"),
        "model": config.get("model", {}),
        "target": target_cfg,
        "early_stopping": config.get("early_stopping", {}),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def attach_target_source(config: dict[str, Any], source_run_dir: str | Path) -> Path:


    defense_cfg = config.get("defense", {})
    if bool(defense_cfg.get("target_training", False)):
        raise ValueError(
            "--target_source_run_dir cannot be used by a target-training defense such as "
            "SAL."
        )
    source_run = resolve_project_path(source_run_dir)
    if source_run == Path(config["experiment"]["output_dir"]).resolve():
        raise ValueError("Frozen target source must be a different completed run directory")
    source_config_path = source_run / "config.resolved.yaml"
    source_target_dir = source_run / "common" / "stage1_target"
    if not source_config_path.is_file():
        raise FileNotFoundError(f"Frozen target source config is missing: {source_config_path}")
    source_config = compose_configs([source_config_path])
    if bool(source_config.get("defense", {}).get("target_training", False)):
        raise ValueError("Frozen target source must come from standard target training")
    if _target_training_signature(source_config) != _target_training_signature(config):
        raise ValueError(
            "Frozen target source has different data, seed, backbone, model, or target-training "
            "settings. Choose a compatible source instead of mixing target recommenders."
        )

    required_names = (
        "model.ckpt",
        "metadata.json",
        "embedding_bundle.json",
        "user_embeddings.pt",
        "item_embeddings.pt",
        "social_user_embeddings.pt",
        "behavior_user_embeddings.pt",
    )
    if "smia" in config.get("experiment", {}).get("attacks", []):
        required_names += ("smia_raw_auxiliary_embeddings.pt",)
    missing = [name for name in required_names if not (source_target_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Frozen target source is incomplete at {source_target_dir}; missing={missing}"
        )
    source_metadata = json.loads(
        (source_target_dir / "metadata.json").read_text(encoding="utf-8")
    )
    if bool(source_metadata.get("defense_enabled", False)):
        raise ValueError("Frozen target source metadata indicates target-training defense weights")

    file_hashes = {
        name: sha256_file(source_target_dir / name)
        for name in required_names
    }
    contract = {
        "protocol": "frozen_standard_target_source_v1",
        "target_training_signature": _target_training_signature(config),
        "source_dataset": source_config.get("dataset", {}).get("name"),
        "source_backbone": source_config.get("recommender", {}).get("target_backbone"),
        "source_seed": int(source_config["seed"]),
        "source_run_tag": source_config.get("experiment", {}).get("run_tag", ""),
        "file_sha256": file_hashes,
    }
    contract_sha256 = hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    experiment = config.setdefault("experiment", {})
    experiment["target_source_run_dir"] = str(source_run)
    experiment["target_source_dir"] = str(source_target_dir)
    experiment["target_source_protocol"] = contract["protocol"]
    experiment["target_source_contract"] = contract
    experiment["target_source_contract_sha256"] = contract_sha256

    return source_target_dir


def stage_script(dataset: str, stage: str) -> str:

    if stage == "preprocess":
        return str(MIA_ROOT / "data" / "preprocess_flickr.py")
    if stage == "split":
        return str(MIA_ROOT / "data" / "prepare_social_split.py")
    if stage.startswith("smia_"):
        return str(PROJECT_ROOT / "baselines" / "smia" / "pipeline.py")
    if stage.startswith("en_miars_"):
        return str(PROJECT_ROOT / "baselines" / "social_attacks" / "en_miars_author.py")
    if any(stage.startswith(f"{name}_") for name in SOCIAL_ATTACKS):
        return str(PROJECT_ROOT / "baselines" / "social_attacks" / "pipeline.py")
    relative = {
        "target": "train/train_target.py",
        "topk": "train/generate_topk.py",
        "rec_eval": "eval/evaluate_recommender.py",
        "ours_shadow": "train/train_shadow.py",
        "ours_encoder": "train/train_encoder_contrastive.py",
        "ours_attack": "train/train_attack.py",
        "ours_eval": "eval/evaluate_attack.py",
    }[stage]
    return str(MIA_ROOT / relative)


def build_command(
    python_bin: str,
    dataset: str,
    stage: str,
    config_path: Path,
    *,
    stage3_source_dir: Path | None = None,
) -> list[str]:

    command = [python_bin, stage_script(dataset, stage), "--config", str(config_path)]
    if stage.startswith("smia_") or any(stage.startswith(f"{name}_") for name in SOCIAL_ATTACKS):
        command.extend(["--stage", stage])
    if stage3_source_dir is not None and stage in {"ours_attack", "ours_eval"}:
        command.extend(["--stage3_dir", str(stage3_source_dir)])
    return command


def format_command(command: list[str]) -> str:

    return " ".join(f'"{part}"' if " " in part else part for part in command)


def run_step(command: list[str], log_path: Path) -> int:


    print(f"[RUN] {format_command(command)}")
    print(f"[LOG] {log_path}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    child_env = os.environ.copy()
    child_env.setdefault("PYTHONUTF8", "1")
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        process = subprocess.Popen(
            command,
            cwd=str(PROJECT_ROOT),
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            try:
                sys.stdout.write(line)
            except UnicodeEncodeError:
                console_encoding = sys.stdout.encoding or "utf-8"
                safe_line = line.encode(console_encoding, errors="replace").decode(
                    console_encoding, errors="replace"
                )
                sys.stdout.write(safe_line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
        return process.wait()


def _git_commit() -> str:

    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def environment_manifest() -> dict[str, Any]:

    payload: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
    }
    try:
        import torch

        payload.update(
            {
                "torch": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_version": torch.version.cuda,
            }
        )
    except ModuleNotFoundError:
        payload["torch"] = None
    return payload


def write_resolved_config(config: dict[str, Any], path: Path) -> str:

    text = dump_config_text(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resume_comparison_payload(config: dict[str, Any]) -> dict[str, Any]:


    payload = json.loads(json.dumps(config))
    payload.pop("data_root", None)
    experiment = payload.setdefault("experiment", {})
    for key in (
        "resume",
        "output_dir",
        "shared_dir",
        "stage3_source_dir",
        "target_source_run_dir",
        "target_source_dir",
    ):
        experiment.pop(key, None)
    ranking_source = experiment.get("target_source_ranking")
    if isinstance(ranking_source, dict):
        ranking_source.pop("topl_path", None)
        ranking_source.pop("score_channels_path", None)
    raw_config = payload.get("raw_dataset", {})
    if raw_config.get("interactions_path"):
        raw_config["interactions_path"] = Path(str(raw_config["interactions_path"])).name
    if raw_config.get("interactions_paths"):
        raw_config["interactions_paths"] = [
            Path(str(value)).name for value in raw_config["interactions_paths"]
        ]
    if raw_config.get("social_edges_path"):
        raw_config["social_edges_path"] = Path(str(raw_config["social_edges_path"])).name
    ground_truth = payload.get("recommender_eval", {}).get("ground_truth_path")
    if ground_truth:
        payload["recommender_eval"]["ground_truth_path"] = Path(str(ground_truth)).name
    return payload


def configs_match_for_resume(existing: dict[str, Any], requested: dict[str, Any]) -> bool:

    return _resume_comparison_payload(existing) == _resume_comparison_payload(requested)


def _topk_only_resume_change(
    existing: dict[str, Any], requested: dict[str, Any]
) -> tuple[bool, int, int]:


    existing_copy = _resume_comparison_payload(existing)
    requested_copy = _resume_comparison_payload(requested)
    old_topk = int(existing_copy["target"]["topk"])
    new_topk = int(requested_copy["target"]["topk"])
    existing_copy["target"]["topk"] = new_topk
    return old_topk != new_topk and existing_copy == requested_copy, old_topk, new_topk


def _required_topk_downstream_stages(attacks: list[str]) -> set[str]:

    required = {"topk", "rec_eval"}
    if "ours" in attacks:
        required.update(OURS_STAGES)
    if "smia" in attacks:
        required.update(SMIA_STAGES)
    elif any(name in attacks for name in SOCIAL_ATTACKS):
        required.update(SMIA_STAGES[:2])
    for name in SOCIAL_ATTACKS:
        if name in attacks:
            required.update(f"{name}_{stage}" for stage in ("features", "attack", "eval"))
    return required


def archive_topk_dependent_artifacts(run_dir: Path, old_topk: int, new_topk: int) -> Path:


    resolved_run = run_dir.resolve()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_dir = (run_dir / "superseded" / f"topk{old_topk}_to_topk{new_topk}_{timestamp}").resolve()
    if not archive_dir.is_relative_to(resolved_run):
        raise RuntimeError(f"Unsafe Top-K archive path: {archive_dir}")
    suffix = 1
    while archive_dir.exists():
        archive_dir = (
            run_dir
            / "superseded"
            / f"topk{old_topk}_to_topk{new_topk}_{timestamp}_{suffix}"
        ).resolve()
        suffix += 1
    archive_dir.mkdir(parents=True, exist_ok=False)

    for name in ("config.resolved.yaml", "run_manifest.json"):
        source = run_dir / name
        if source.is_file():
            shutil.copy2(source, archive_dir / name)

    attacks_dir = run_dir / "attacks"
    if attacks_dir.exists():
        shutil.move(str(attacks_dir), str(archive_dir / "attacks"))

    topk_dir = run_dir / "common" / "target_topk"
    if topk_dir.exists():
        archived_topk_dir = archive_dir / "common" / "target_topk"
        archived_topk_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(topk_dir), str(archived_topk_dir))

    recommender_eval_dir = run_dir / "common" / "recommender_eval"
    if recommender_eval_dir.exists():
        archived_eval_dir = archive_dir / "common" / "recommender_eval"
        archived_eval_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(recommender_eval_dir), str(archived_eval_dir))

    logs_dir = run_dir / "logs"
    archived_logs = archive_dir / "logs"
    dependent_logs = {f"{stage}.log" for stage in OURS_STAGES + SMIA_STAGES + SOCIAL_ATTACK_STAGES}
    dependent_logs.add("topk.log")
    dependent_logs.add("rec_eval.log")
    for name in sorted(dependent_logs):
        source = logs_dir / name
        if source.exists():
            archived_logs.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(archived_logs / name))
    return archive_dir


def write_shared_manifest(shared_dir: Path, signature: str) -> None:

    shared_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = shared_dir / "manifest.json"
    previous_files: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("signature") == signature:
            previous_files = previous.get("files", {})
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(shared_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            relative_path = path.relative_to(shared_dir).as_posix()
            stat = path.stat()
            previous_entry = previous_files.get(relative_path, {})
            unchanged = (
                previous_entry.get("size_bytes") == stat.st_size
                and previous_entry.get("mtime_ns") == stat.st_mtime_ns
                and bool(previous_entry.get("sha256"))
            )
            files[relative_path] = {
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": previous_entry["sha256"] if unchanged else sha256_file(path),
            }
    manifest_path.write_text(
        json.dumps(
            {"schema": SHARED_INPUTS_SCHEMA, "signature": signature, "files": files},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def verify_shared_manifest(shared_dir: Path, signature: str) -> None:

    if not shared_dir.exists():
        return
    manifest_path = shared_dir / "manifest.json"
    actual_paths = {
        path.relative_to(shared_dir).as_posix(): path
        for path in shared_dir.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    if not manifest_path.exists():
        if actual_paths:
            raise RuntimeError(f"Shared directory has files but no manifest: {shared_dir}")
        return
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema") != SHARED_INPUTS_SCHEMA or payload.get("signature") != signature:
        raise ValueError(f"Shared manifest signature mismatch: {manifest_path}")
    expected = payload.get("files", {})
    if set(actual_paths) != set(expected):
        missing = sorted(set(expected).difference(actual_paths))
        unexpected = sorted(set(actual_paths).difference(expected))
        raise RuntimeError(
            f"Shared file set mismatch at {shared_dir}; missing={missing}, unexpected={unexpected}"
        )
    manifest_stat = manifest_path.stat()
    cache_key = (
        str(shared_dir.resolve()),
        signature,
        manifest_stat.st_size,
        manifest_stat.st_mtime_ns,
        tuple(
            (relative_path, path.stat().st_size, path.stat().st_mtime_ns)
            for relative_path, path in sorted(actual_paths.items())
        ),
    )
    if cache_key in _VERIFIED_SHARED_MANIFESTS:
        return
    for relative_path, path in actual_paths.items():
        entry = expected[relative_path]
        if path.stat().st_size != int(entry["size_bytes"]):
            raise RuntimeError(f"Shared file size mismatch: {path}")
        if sha256_file(path) != entry["sha256"]:
            raise RuntimeError(f"Shared file SHA256 mismatch: {path}")
    _VERIFIED_SHARED_MANIFESTS.add(cache_key)


def _file_audit(path: Path) -> dict[str, Any] | None:

    if not path.is_file():
        return None
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _target_stage_dir(config: dict[str, Any]) -> Path:

    source = config.get("experiment", {}).get("target_source_dir")
    if source:
        return Path(str(source))
    return Path(config["experiment"]["output_dir"]) / "common" / "stage1_target"


def _validate_frozen_target_contract(config: dict[str, Any]) -> None:

    experiment = config.get("experiment", {})
    contract = experiment.get("target_source_contract")
    if not contract:
        return
    if contract.get("protocol") != "frozen_standard_target_source_v1":
        raise ValueError("Unsupported frozen target source protocol")
    target_dir = _target_stage_dir(config)
    mismatched = {}
    for name, expected_sha in contract.get("file_sha256", {}).items():
        path = target_dir / str(name)
        actual_sha = sha256_file(path) if path.is_file() else None
        if actual_sha != expected_sha:
            mismatched[str(path)] = {"actual": actual_sha, "expected": expected_sha}
    ranking = experiment.get("target_source_ranking")
    if isinstance(ranking, dict):
        for path_key, sha_key in (
            ("topl_path", "topl_sha256"),
            ("score_channels_path", "score_channels_sha256"),
        ):
            path = Path(str(ranking[path_key]))
            actual_sha = sha256_file(path) if path.is_file() else None
            if actual_sha != ranking[sha_key]:
                mismatched[str(path)] = {
                    "actual": actual_sha,
                    "expected": ranking[sha_key],
                }
    if mismatched:
        raise ValueError(f"Frozen target source content changed: {mismatched}")


def _run_artifact_audit(config: dict[str, Any]) -> dict[str, Any]:

    run_dir = Path(config["experiment"]["output_dir"])
    shared_dir = Path(config["experiment"]["shared_dir"])
    target_dir = _target_stage_dir(config)
    topk_dir = run_dir / "common" / "target_topk"
    candidates_dir = shared_dir / "candidates"
    negative_ratio = int(config.get("attack", {}).get("train_negative_ratio", 1))
    paths = {'prepared_dataset_bundle': shared_dir / 'data' / 'prepared' / 'dataset_bundle.json', 'target_private_social_edges': shared_dir / 'data' / 'prepared' / 'social_edges.csv', 'social_split_manifest': shared_dir / 'splits' / 'split_manifest.json', 'attacker_observed_social_edges': shared_dir / 'splits' / 'observed_edges.csv', 'validation_positive_edges': shared_dir / 'splits' / 'val_pos.csv', 'validation_negative_edges': shared_dir / 'splits' / 'val_neg.csv', 'test_positive_edges': shared_dir / 'splits' / 'test_pos.csv', 'test_negative_balanced': shared_dir / 'splits' / 'test_neg_balanced.csv', 'test_negative_x10': shared_dir / 'splits' / 'test_neg_x10.csv', 'test_negative_x100': shared_dir / 'splits' / 'test_neg_x100.csv', 'target_checkpoint': target_dir / 'model.ckpt', 'target_metadata': target_dir / 'metadata.json', 'target_topk': topk_dir / 'topk_target.csv', 'target_topk_original': topk_dir / 'topk_original.csv', 'target_topl_internal': topk_dir / 'topl_internal.csv', 'ours_attack_train_negatives': candidates_dir / f'attack_train_negatives_ratio{negative_ratio}.csv', 'smia_attack_train_pairs': run_dir / 'attacks' / 'smia' / 'stage2_shadow_data' / 'attack_train_pairs.csv'}
    mode = config.get("defense", {}).get("mode")
    for name in SOCIAL_ATTACKS:
        if name in config.get("experiment", {}).get("attacks", []):
            for label, relative in (("features", "stage3_features/metadata.json"),
                                    ("feature_inputs", "stage3_features/feature_inputs.pt"),
                                    ("best", "stage4_attack/best.ckpt"),
                                    ("training", "stage4_attack/training_metadata.json"),
                                    ("metrics", "stage4_attack/attack_metrics.json")):
                paths[f"{name}_{label}"] = run_dir / "attacks" / name / relative
    if mode in SMIA_TRAINING_BASELINES:
        paths["target_training_social_edges"] = paths["target_private_social_edges"]
    return {
        name: audit
        for name, path in paths.items()
        if (audit := _file_audit(path)) is not None
    }


def update_manifest(
    path: Path,
    *,
    config: dict[str, Any],
    config_sha256: str,
    command: list[str],
    stage_status: dict[str, str],
) -> None:


    raw_inputs = {
        str(path): _file_audit(path)
        for path in _raw_input_paths(config)
        if path.is_file()
    }
    artifacts = _run_artifact_audit(config)
    fairness_keys = (
        "target_private_social_edges",
        "target_training_social_edges",
        "attacker_observed_social_edges",
        "target_checkpoint",
        "target_topk",
        "validation_positive_edges",
        "validation_negative_edges",
        "test_positive_edges",
        "test_negative_balanced",
        "test_negative_x10",
        "test_negative_x100",
    )
    common_hashes = {
        name: artifacts[name]["sha256"]
        for name in fairness_keys
        if name in artifacts
    }
    target_metadata_path = _target_stage_dir(config) / "metadata.json"
    target_metadata = (
        json.loads(target_metadata_path.read_text(encoding="utf-8"))
        if target_metadata_path.is_file()
        else {}
    )
    payload = {
        "schema": "unified_mia_smia_manifest_v2",
        "experiment": config["experiment"]["name"],
        "run_tag": config["experiment"]["run_tag"],
        "attacks": list(config["experiment"]["attacks"]),
        "topk": int(config["target"]["topk"]),
        "data_root": config["data_root"],
        "shared_signature": config["experiment"]["shared_signature"],
        "config_sha256": config_sha256,
        "command": command,
        "environment": environment_manifest(),
        "raw_inputs": raw_inputs,
        "artifacts": artifacts,
        "target_graph_contract": {
            "target_social_graph_protocol": config["target"]["social_graph_protocol"],
            "target_social_graph_sha256": common_hashes.get(
                "target_private_social_edges", ""),
            "attacker_observed_graph_sha256": common_hashes.get(
                "attacker_observed_social_edges", ""
            ),
            "num_target_social_edges": target_metadata.get("num_target_social_edges", ""),
            **({"target_defense_contract": target_metadata.get("target_defense_contract", {})}
               if config["defense"]["mode"] in SMIA_TRAINING_BASELINES else {}),
        },
        "target_source_contract": config.get("experiment", {}).get(
            "target_source_contract", {}
        ),
        "fairness_contract": {
            "schema": "shared_target_topk_hidden_edges_v2",
            "per_attack": {
                attack_name: dict(common_hashes)
                for attack_name in config["experiment"]["attacks"]
            },
        },
        "stage_status": stage_status,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def collect_summary_row(
    config: dict[str, Any], status: str, attack_name: str
) -> dict[str, Any]:


    del status
    run_dir = Path(config["experiment"]["output_dir"])
    attack_path = run_dir / "attacks" / attack_name / "stage4_attack" / "attack_metrics.json"
    rec_path = run_dir / "common" / "recommender_eval" / "recommender_metrics.json"
    if not rec_path.exists() and config["experiment"].get("stage3_source_dir"):
        source_run_dir = Path(config["experiment"]["stage3_source_dir"]).parents[2]
        rec_path = source_run_dir / "common" / "recommender_eval" / "recommender_metrics.json"
    if not attack_path.is_file() or not rec_path.is_file():
        return {}
    attack = json.loads(attack_path.read_text(encoding="utf-8")) if attack_path.exists() else {}
    rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}
    row = build_standard_summary_row(
        config=config,
        recommender_metrics=rec,
        attack_metrics=attack,
        attack_name=attack_name,
    )
    return row or {}


def _run_has_outputs(run_dir: Path) -> bool:

    return run_dir.is_dir() and any(run_dir.iterdir())


def _completed_attack_status(config: dict[str, Any], attack_name: str, stages: list[str]) -> str:

    run_dir = Path(config["experiment"]["output_dir"])
    metrics_path = run_dir / "attacks" / attack_name / "stage4_attack" / "attack_metrics.json"
    if metrics_path.is_file():
        return "ok"
    expected_eval = f"{attack_name}_eval"
    return "missing_metrics" if expected_eval in stages else "partial"


def _stage_completion_file(config: dict[str, Any], stage: str) -> Path:

    run_dir = Path(config["experiment"]["output_dir"])
    shared_dir = Path(config["experiment"]["shared_dir"])
    sentinels = {
        "preprocess": shared_dir / "data" / "prepared" / "dataset_bundle.json",
        "split": shared_dir / "splits" / "split_manifest.json",
        "target": _target_stage_dir(config) / "embedding_bundle.json",
        "topk": run_dir / "common" / "target_topk" / "topk_target.csv",
        "rec_eval": run_dir / "common" / "recommender_eval" / "recommender_metrics.json",
        "ours_shadow": run_dir / "attacks" / "ours" / "stage2_shadow" / "embedding_bundle.json",
        "ours_encoder": run_dir / "attacks" / "ours" / "stage3_encoder" / "user_repr_cache.json",
        "ours_attack": run_dir / "attacks" / "ours" / "stage4_attack" / "attack.ckpt",
        "ours_eval": run_dir / "attacks" / "ours" / "stage4_attack" / "attack_metrics.json",
        "smia_shadow_data": run_dir / "attacks" / "smia" / "stage2_shadow_data" / "metadata.json",
        "smia_shadow": run_dir / "attacks" / "smia" / "stage2_shadow" / "embedding_bundle.json",
        "smia_features": run_dir / "attacks" / "smia" / "stage3_features" / "metadata.json",
        "smia_attack": run_dir / "attacks" / "smia" / "stage4_attack" / "training_metadata.json",
        "smia_eval": run_dir / "attacks" / "smia" / "stage4_attack" / "attack_metrics.json",
    }
    for name in SOCIAL_ATTACKS:
        root = run_dir / "attacks" / name
        sentinels.update({f"{name}_features": root / "stage3_features/metadata.json",
                          f"{name}_attack": root / "stage4_attack/training_metadata.json",
                          f"{name}_eval": root / "stage4_attack/attack_metrics.json"})
    return sentinels[stage]


def _read_artifact_json(path: Path, stage: str) -> dict[str, Any]:

    if not path.is_file():
        raise FileNotFoundError(
            f"Cannot resume completed stage {stage!r}: audit file is missing: {path}"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Cannot resume completed stage {stage!r}: invalid JSON audit file: {path}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError(
            f"Cannot resume completed stage {stage!r}: expected a JSON object: {path}"
        )
    return payload


def _require_artifact_fields(
    payload: dict[str, Any],
    expected: dict[str, Any],
    *,
    stage: str,
    path: Path,
) -> None:

    mismatched = {
        key: {"actual": payload.get(key), "expected": value}
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatched:
        raise ValueError(
            f"Cannot resume completed stage {stage!r}: obsolete or incompatible artifact "
            f"at {path}; mismatched={mismatched}. Use a new run_tag and rerun this stage."
        )


def _count_csv_records(path: Path) -> int:

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def _target_graph_contract_from_files(config: dict[str, Any]) -> dict[str, Any]:

    shared_dir = Path(config["experiment"]["shared_dir"])
    private_graph = shared_dir / "data" / "prepared" / "social_edges.csv"
    observed_graph = shared_dir / "splits" / "observed_edges.csv"
    for path in (private_graph, observed_graph):
        if not path.is_file():
            raise FileNotFoundError(f"Social-graph audit input is missing: {path}")
    if config.get("defense", {}).get("mode") in SMIA_TRAINING_BASELINES:
        from data.bundle import DatasetBundle, load_bundle

        bundle = load_bundle(str(shared_dir / "data/prepared/dataset_bundle.json"), DatasetBundle)
        graph = load_target_social_graph(config, bundle)
        return {**graph.metadata(), "attacker_observed_graph_sha256": sha256_file(observed_graph)}
    return {
        "target_social_graph_protocol": TARGET_SOCIAL_GRAPH_PROTOCOL,
        "target_social_graph_sha256": sha256_file(private_graph),
        "num_target_social_edges": _count_csv_records(private_graph),
        "attacker_observed_graph_sha256": sha256_file(observed_graph),
    }


def _validate_target_checkpoint_for_resume(
    config: dict[str, Any], target_contract: dict[str, Any]
) -> Path:


    checkpoint_path = _target_stage_dir(config) / "model.ckpt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Target checkpoint is missing during resume audit: {checkpoint_path}"
        )
    checkpoint = load_checkpoint(str(checkpoint_path), map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Target checkpoint is not a mapping: {checkpoint_path}")
    if checkpoint.get("target_defense_contract") != target_contract.get("target_defense_contract"):
        raise ValueError("Target checkpoint belongs to a different training baseline/configuration")
    _require_artifact_fields(
        checkpoint,
        target_contract,
        stage="target",
        path=checkpoint_path,
    )
    return checkpoint_path


def _ours_source_topk_path(
    config: dict[str, Any], stage3_source_dir: Path | None
) -> Path:

    if stage3_source_dir is not None:
        return stage3_source_dir.resolve().parents[2] / "common" / "target_topk" / "topk_target.csv"
    return (
        Path(config["experiment"]["output_dir"])
        / "common"
        / "target_topk"
        / "topk_target.csv"
    )


def validate_completed_stage_for_resume(
    config: dict[str, Any],
    stage: str,
    *,
    stage3_source_dir: Path | None = None,
) -> None:


    if stage in {"preprocess", "split"}:
        return
    run_dir = Path(config["experiment"]["output_dir"])
    target_contract = _target_graph_contract_from_files(config)
    mode = config["defense"]["mode"]
    downstream_checkpoint_sha = None
    if mode in SMIA_TRAINING_BASELINES and stage not in {"target", "topk"}:
        checkpoint = _validate_target_checkpoint_for_resume(config, target_contract)
        downstream_checkpoint_sha = sha256_file(checkpoint)
        if stage != "rec_eval":
            publication = run_dir / "common/target_topk/metadata.json"
            _require_artifact_fields(_read_artifact_json(publication, stage),
                {"target_checkpoint_sha256": downstream_checkpoint_sha}, stage=stage, path=publication)

    if stage == "target":
        path = _target_stage_dir(config) / "metadata.json"
        _require_artifact_fields(
            _read_artifact_json(path, stage), target_contract, stage=stage, path=path
        )
        _validate_target_checkpoint_for_resume(config, target_contract)
        return
    if stage == "topk":
        _validate_frozen_target_contract(config)
        checkpoint = _validate_target_checkpoint_for_resume(config, target_contract)
        topk_dir = run_dir / "common/target_topk"
        path = topk_dir / "metadata.json"
        expected = {**target_contract, "topk": int(config["target"]["topk"]),
                    "topk_sha256": sha256_file(topk_dir/"topk_target.csv"),
                    "target_checkpoint_sha256": sha256_file(checkpoint)}
        if config["experiment"].get("target_source_contract"):
            expected.update(target_source_protocol=config["experiment"]["target_source_protocol"],
                target_source_contract_sha256=config["experiment"]["target_source_contract_sha256"])
        _require_artifact_fields(_read_artifact_json(path, stage), expected, stage=stage, path=path)
        if config.get("defense", {}).get("mode") == "item_replacement":
            from data.bundle import DatasetBundle, load_bundle
            bundle = load_bundle(str(Path(config["experiment"]["shared_dir"])/"data/prepared/dataset_bundle.json"), DatasetBundle)
            audit_item_replacement_artifacts(config, bundle, topk_dir/"item_replacement", "global")
            import torch
            from data.io import read_topk_csv
            saved = torch.load(topk_dir/"item_replacement/global/lists.pt", map_location="cpu", weights_only=False)
            if read_topk_csv(str(topk_dir/"topk_target.csv")) != dict(zip(saved["user_ids"].tolist(), saved["items"].tolist())):
                raise ValueError("item_replacement publication differs from frozen core output")
        return
    if stage == "rec_eval":
        path = run_dir/"common/recommender_eval/recommender_metrics.json"
        metadata = _read_artifact_json(path, stage)
        _require_artifact_fields(metadata, target_contract, stage=stage, path=path)
        if downstream_checkpoint_sha is not None:
            _require_artifact_fields(metadata, {"target_checkpoint_sha256": downstream_checkpoint_sha},
                                     stage=stage, path=path)
        if config.get("defense", {}).get("mode") == "item_replacement":
            from data.bundle import DatasetBundle, load_bundle
            bundle = load_bundle(str(Path(config["experiment"]["shared_dir"])/"data/prepared/dataset_bundle.json"), DatasetBundle)
            topk_dir = run_dir/"common/target_topk"
            audit_item_replacement_artifacts(config, bundle, topk_dir/"item_replacement", "global")
            audit_item_replacement_artifacts(config, bundle, path.parent/"item_replacement", "sampled_test")
            _require_artifact_fields(metadata, {
                "published_topk_sha256": sha256_file(topk_dir/"topk_target.csv"),
                "original_topk_sha256": sha256_file(topk_dir/"topk_original.csv"),
                "defense_reapplied_sampled_ranking_protocol": DEFENSE_REAPPLIED_SAMPLED_RANKING_PROTOCOL,
            }, stage=stage, path=path)
            if not metadata.get("defense_reapplied_sampled_ranking"):
                raise ValueError("item_replacement requires defended 1+999 recommendation metrics")
            binding = _read_artifact_json(path.parent/"item_replacement/source_binding.json", stage)
            if binding["candidate_sha256"] != metadata["candidate_sha256"]:
                raise ValueError("item_replacement sampled candidate binding mismatch")
        return

    if stage.startswith("en_miars_"):
        from baselines.social_attacks.en_miars_author import audit_artifacts as audit_en_miars
        audit_en_miars(config, stage.rsplit("_", 1)[1])
        return
    for name in SOCIAL_ATTACKS:
        if stage.startswith(f"{name}_"):
            from baselines.social_attacks.pipeline import audit_artifacts
            audit_artifacts(config, name, stage.rsplit("_", 1)[1])
            return

    ours_topk_path = _ours_source_topk_path(config, stage3_source_dir)
    current_ours_topk_sha = sha256_file(ours_topk_path)
    ours_contract = {}
    if stage.startswith("ours_"):
        observed_path = Path(config["experiment"]["shared_dir"]) / "splits" / "observed_edges.csv"
        if stage == "ours_shadow":
            audit_ours_shadow(config, run_dir / "attacks" / "ours" / "stage2_shadow", ours_topk_path, observed_path)
        else:
            source_stage3 = stage3_source_dir or run_dir / "attacks" / "ours" / "stage3_encoder"
            ours_contract = audit_ours_representation(config, source_stage3, ours_topk_path, observed_path)
    if stage == "ours_shadow":
        path = run_dir / "attacks" / "ours" / "stage2_shadow" / "embedding_bundle.json"
        _require_artifact_fields(
            _read_artifact_json(path, stage),
            {"source_topk_sha256": current_ours_topk_sha},
            stage=stage,
            path=path,
        )
        return
    if stage == "ours_encoder":
        path = (
            (stage3_source_dir / "user_repr_cache.json")
            if stage3_source_dir is not None
            else run_dir / "attacks" / "ours" / "stage3_encoder" / "user_repr_cache.json"
        )
        _require_artifact_fields(
            _read_artifact_json(path, stage),
            {
                "schema_version": 4,
                "encoder_method": "fixed_rank5_residual_transformer",
                "source_topk_sha256": current_ours_topk_sha,
            },
            stage=stage,
            path=path,
        )
        return
    if stage in {"ours_attack", "ours_eval"}:
        path = run_dir / "attacks" / "ours" / "stage4_attack" / (
            "metadata.json" if stage == "ours_attack" else "attack_metrics.json"
        )
        expected = {
            **ours_contract,
            "source_topk_sha256": current_ours_topk_sha,
            "threshold_selection_protocol": "validation_f1_max_v1",
        }
        if stage == "ours_attack":
            expected.update(
                {
                    "training_strategy": "separate_frozen_repr_bce_multilr_stepval_v2",
                    "selection_protocol": "validation_auc_only_multilr_subepoch_calibrated_f1_v2",
                }
            )
        else:
            expected["attack_selection_protocol"] = (
                "validation_auc_only_multilr_subepoch_calibrated_f1_v2"
            )
        _require_artifact_fields(
            _read_artifact_json(path, stage), expected, stage=stage, path=path
        )
        return

    audit_shadow_artifacts(config, stage)
    smia_topk_path = run_dir / "common" / "target_topk" / "topk_target.csv"
    current_smia_topk_sha = sha256_file(smia_topk_path)
    smia_root = run_dir / "attacks" / "smia"
    if stage == "smia_shadow_data":
        path = smia_root / "stage2_shadow_data" / "metadata.json"
        expected = {
            "implementation": "smia_unified_fair_v2",
            "topk": int(config["target"]["topk"]),
            "topk_sha256": current_smia_topk_sha,
        }
    elif stage == "smia_shadow":
        path = smia_root / "stage2_shadow" / "embedding_bundle.json"
        expected = {"source_topk_sha256": current_smia_topk_sha}
    elif stage == "smia_features":
        path = smia_root / "stage3_features" / "metadata.json"
        expected = {
            "implementation": "smia_unified_fair_v2",
            "source_topk_sha256": current_smia_topk_sha,
            "feature_source": "design_raw_auxiliary_embedding_parameters_v1",
        }
    elif stage in {"smia_attack", "smia_eval"}:
        path = smia_root / "stage4_attack" / (
            "training_metadata.json" if stage == "smia_attack" else "attack_metrics.json"
        )
        expected = {
            "implementation": "smia_unified_fair_v2",
            "source_topk_sha256": current_smia_topk_sha,
            "threshold_selection_protocol": "validation_f1_max_v1",
        }
        if stage == "smia_eval":
            expected["attack_selection_protocol"] = "validation_auc_only_v2"
    else:
        raise ValueError(f"No resume audit contract is defined for stage {stage!r}")
    _require_artifact_fields(
        _read_artifact_json(path, stage), expected, stage=stage, path=path
    )


def main() -> None:

    args = parse_args()
    stages = normalize_stages(args.stages, args.attacks)
    if "ours_shadow" in stages and "ours" not in args.attacks:
        raise ValueError("Ours shadow requires --attacks ours")
    if any(stage in OURS_STAGES[1:] for stage in stages) and "ours" not in args.attacks:
        raise ValueError("Our-MIA encoder/classifier stages require --attacks ours")
    needs_smia_shadow = any(name in args.attacks for name in ("smia", *SOCIAL_ATTACKS))
    if any(stage in SMIA_STAGES[:2] for stage in stages) and not needs_smia_shadow:
        raise ValueError("SMIA shadow stages require SMIA or a shared-social baseline")
    if any(stage in SMIA_STAGES[2:] for stage in stages) and "smia" not in args.attacks:
        raise ValueError("SMIA classifier stages require --attacks smia")
    for name in SOCIAL_ATTACKS:
        if any(stage.startswith(f"{name}_") for stage in stages) and name not in args.attacks:
            raise ValueError(f"{name} stages require --attacks {name}")
    if args.stage3_source_run_tag and not set(stages).issubset({"ours_attack", "ours_eval"}):
        raise ValueError(
            "--stage3_source_run_tag is only valid when --stages contains attack and/or eval"
        )
    output_root = resolve_project_path(args.output_root)
    invocation = list(sys.argv)
    collected: list[dict[str, Any]] = []

    for dataset in args.datasets:
        for backbone in args.backbones:
            for defense in args.defenses:
                for seed in args.seeds:
                    config = build_experiment_config(
                        dataset,
                        backbone,
                        defense,
                        seed,
                        args.resume,
                        attacks=args.attacks,
                        topk=args.topk,
                        data_root=args.data_root,
                        output_root=output_root,
                        run_tag=args.run_tag,
                        override_config=args.override_config,
                    )
                    target_source_dir = None
                    if args.target_source_run_dir:
                        target_source_dir = attach_target_source(
                            config,
                            args.target_source_run_dir,
                        )
                    stage3_source_dir = None
                    if args.stage3_source_run_tag:
                        stage3_source_dir = attach_stage3_source(
                            config,
                            output_root=output_root,
                            source_run_tag=args.stage3_source_run_tag,
                        )
                    run_dir = Path(config["experiment"]["output_dir"])
                    config_path = run_dir / "config.resolved.yaml"
                    manifest_path = run_dir / "run_manifest.json"
                    print(f"\n=== {config['experiment']['name']} [{args.run_tag}] ===")
                    print(f"[OUTPUT] {run_dir}")
                    print(f"[SHARED] {config['experiment']['shared_dir']}")
                    verify_shared_manifest(
                        Path(config["experiment"]["shared_dir"]),
                        config["experiment"]["shared_signature"],
                    )

                    if args.collect_only:
                        for attack_name in args.attacks:
                            eval_stage = f"{attack_name}_eval"
                            complete = _stage_completion_file(config, eval_stage).exists()
                            if complete:
                                validate_completed_stage_for_resume(
                                    config,
                                    eval_stage,
                                    stage3_source_dir=stage3_source_dir,
                                )
                            collected.append(
                                collect_summary_row(
                                    config,
                                    "ok" if complete else "missing_metrics",
                                    attack_name,
                                )
                            )
                        continue

                    has_outputs = _run_has_outputs(run_dir)
                    topk_change = False
                    previous_stage_status: dict[str, str] = {}
                    if args.execute and has_outputs:
                        if not args.resume:
                            raise FileExistsError(
                                f"Run outputs already exist at {run_dir}. Use --resume or a new --run_tag."
                            )
                        if not config_path.exists():
                            raise FileNotFoundError(
                                f"Cannot resume outputs without config.resolved.yaml: {run_dir}"
                            )
                        existing_config = compose_configs([config_path])
                        if not configs_match_for_resume(existing_config, config):
                            topk_change, old_topk, new_topk = _topk_only_resume_change(
                                existing_config, config
                            )
                            if not topk_change:
                                raise ValueError(
                                    "Resume config differs from the existing resolved config; "
                                    "use a new --run_tag for a changed experiment."
                                )
                            required = _required_topk_downstream_stages(args.attacks)
                            missing = sorted(required.difference(stages))
                            if missing:
                                raise ValueError(
                                    "Changing Top-K reuses Stage 1 but must rerun Top-K, published-list "
                                    "recommendation evaluation and every selected attack downstream "
                                    f"stage; missing stages: {missing}"
                                )
                            archive_dir = archive_topk_dependent_artifacts(
                                run_dir, old_topk, new_topk
                            )
                            print(
                                f"[TOPK] {old_topk} -> {new_topk}; kept Stage 1 and archived "
                                f"dependent artifacts at {archive_dir}"
                            )
                        elif manifest_path.is_file():
                            previous_manifest = json.loads(
                                manifest_path.read_text(encoding="utf-8")
                            )
                            previous_stage_status = dict(
                                previous_manifest.get("stage_status", {})
                            )

                    if not args.execute:
                        print("[DRY-RUN] No files will be written. Resolved layers:")
                        for layer in config_layers(dataset, backbone, defense, args.attacks):
                            print(f"  - {layer}")
                        if args.override_config:
                            print(f"  - {resolve_project_path(args.override_config)}")
                        if stage3_source_dir is not None:
                            print(f"  - Stage 3 source: {stage3_source_dir}")
                        if target_source_dir is not None:
                            print(f"  - Frozen target source: {target_source_dir}")
                        for stage in stages:
                            if stage == "target" and target_source_dir is not None:
                                print(
                                    "[SKIP] target training is replaced by the verified frozen "
                                    f"source: {target_source_dir}"
                                )
                                continue
                            command = build_command(
                                args.python,
                                dataset,
                                stage,
                                config_path,
                                stage3_source_dir=stage3_source_dir,
                            )
                            print(f"[RUN] {format_command(command)}")
                        for attack_name in args.attacks:
                            collected.append(collect_summary_row(config, "dry_run", attack_name))
                        continue

                    config_sha = write_resolved_config(config, config_path)
                    stage_status: dict[str, str] = {} if topk_change else previous_stage_status
                    update_manifest(
                        manifest_path,
                        config=config,
                        config_sha256=config_sha,
                        command=invocation,
                        stage_status=stage_status,
                    )
                    for stage in stages:
                        if stage == "target" and target_source_dir is not None:
                            _validate_frozen_target_contract(config)
                            print(
                                "[SKIP] target training is replaced by the verified frozen "
                                f"source: {target_source_dir}"
                            )
                            stage_status[stage] = "frozen_source"
                            update_manifest(
                                manifest_path,
                                config=config,
                                config_sha256=config_sha,
                                command=invocation,
                                stage_status=stage_status,
                            )
                            continue
                        completion_file = _stage_completion_file(config, stage)
                        if stage in {"preprocess", "split"} and completion_file.exists():
                            print(f"[SKIP] shared stage cache already exists: {completion_file}")
                            stage_status[stage] = "shared_cache"
                            update_manifest(
                                manifest_path,
                                config=config,
                                config_sha256=config_sha,
                                command=invocation,
                                stage_status=stage_status,
                            )
                            continue
                        if args.resume and completion_file.exists():
                            validate_completed_stage_for_resume(
                                config,
                                stage,
                                stage3_source_dir=stage3_source_dir,
                            )
                            print(f"[SKIP] completed stage already exists: {completion_file}")
                            stage_status[stage] = "resume_complete"
                            update_manifest(
                                manifest_path,
                                config=config,
                                config_sha256=config_sha,
                                command=invocation,
                                stage_status=stage_status,
                            )
                            continue
                        command = build_command(
                            args.python,
                            dataset,
                            stage,
                            config_path,
                            stage3_source_dir=stage3_source_dir,
                        )
                        return_code = run_step(command, run_dir / "logs" / f"{stage}.log")
                        stage_status[stage] = "ok" if return_code == 0 else f"failed:{return_code}"
                        if return_code == 0 and stage in {
                            "preprocess",
                            "split",
                            "rec_eval",
                            "ours_shadow",
                            "ours_attack",
                            "smia_shadow_data",
                        }:
                            write_shared_manifest(
                                Path(config["experiment"]["shared_dir"]),
                                config["experiment"]["shared_signature"],
                            )
                        update_manifest(
                            manifest_path,
                            config=config,
                            config_sha256=config_sha,
                            command=invocation,
                            stage_status=stage_status,
                        )
                        if return_code != 0:
                            for attack_name in args.attacks:
                                collected.append(
                                    collect_summary_row(
                                        config,
                                        f"failed:{stage}:{return_code}",
                                        attack_name,
                                    )
                                )
                            upsert_summary(output_root / "summary.csv", collected)
                            raise RuntimeError(f"Stage {stage} failed; see {run_dir / 'logs' / f'{stage}.log'}")
                    update_manifest(
                        manifest_path,
                        config=config,
                        config_sha256=config_sha,
                        command=invocation,
                        stage_status=stage_status,
                    )
                    for attack_name in args.attacks:
                        collected.append(
                            collect_summary_row(
                                config,
                                _completed_attack_status(config, attack_name, stages),
                                attack_name,
                            )
                        )
                    upsert_summary(output_root / "summary.csv", collected)

    if args.collect_only or args.execute:
        upsert_summary(output_root / "summary.csv", collected)
        print(f"\nsummary csv: {output_root / 'summary.csv'}")
    else:
        print("\n[DRY-RUN] No summary file was changed.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
