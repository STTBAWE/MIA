

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

MIA_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = MIA_ROOT.parent
if str(MIA_ROOT) not in sys.path:
    sys.path.insert(0, str(MIA_ROOT))

from data.bundle import (
    FIXED_RANK_NO_TRANSFORMER_METHOD,
    RANK_TRANSFORMER_ENCODER_METHOD,
    SHADOW_USER_ONLY_METHOD,
    USER_REPR_CACHE_SCHEMA_VERSION,
    UserReprCache,
    load_bundle,
    save_bundle,
)
from attacks.checkpoints import ATTACK_SELECTION_PROTOCOL
from data.io import read_json, write_json
from run_mia_pipeline import (
    BACKBONES,
    DATASETS,
    DEFENSES,
    build_experiment_config,
    configs_match_for_resume,
    format_command,
    resolve_project_path,
)
from utils.artifacts import get_data_dir
from utils.config import dump_config_text, load_config
from utils.metrics import F1_THRESHOLD_SELECTION_PROTOCOL
from train.ours_shadow import audit_shadow


ABLATIONS = ("no_neighbor_aug", "neighbor_only", "shadow_user_only", "no_residual_transformer")
ABLATION_METHODS = {
    "no_neighbor_aug": RANK_TRANSFORMER_ENCODER_METHOD,
    "no_residual_transformer": FIXED_RANK_NO_TRANSFORMER_METHOD,
    "shadow_user_only": SHADOW_USER_ONLY_METHOD,
    "neighbor_only": RANK_TRANSFORMER_ENCODER_METHOD,
}
REUSE_ENCODER_ABLATIONS = {"no_neighbor_aug", "neighbor_only"}


def _target_topk_dir(source_ours_root: Path) -> Path:

    return source_ours_root.parents[1] / "common" / "target_topk"


FEATURE_MODES = {
    "no_neighbor_aug": "legacy",
    "no_residual_transformer": "neighbor_aug",
    "shadow_user_only": "neighbor_aug",
    "neighbor_only": "neighbor_only",
}
SUMMARY_FIELDS = [
    "source_run_tag",
    "dataset",
    "backbone",
    "defense",
    "seed",
    "ablation",
    "status",
    "encoder_method",
    "feature_mode",
    "representation_dim",
    "input_dim",
    "selected_encoder_epoch",
    "selected_attack_epoch",
    "selected_attack_lr",
    "selected_attack_global_step",
    "selected_attack_epoch_fraction",
    "attack_selection_protocol",
    "selected_decision_threshold",
    "threshold_selection_protocol",
    "validation_auc",
    "validation_f1",
    "validation_f1_at_0_5",
    "balanced_auc",
    "balanced_f1",
    "balanced_f1_at_0_5",
    "x10_auc",
    "x10_f1",
    "x10_f1_at_0_5",
    "x100_auc",
    "x100_f1",
    "x100_f1_at_0_5",
    "source_topk_sha256",
    "train_negative_sha256",
    "metrics_path",
]


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(description="Run Ours attack ablations from completed experiments.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, required=True)
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=["design"])
    parser.add_argument("--defenses", nargs="+", choices=DEFENSES, default=["nodef"])
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--ablations", nargs="+", choices=tuple(ABLATION_METHODS), default=list(ABLATIONS))
    parser.add_argument("--python", default=sys.executable or "python")
    parser.add_argument("--output_root", default="outputs")
    parser.add_argument("--run_tag", default="main", help="Formal run tag used as the source.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--collect_only", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path, description: str) -> None:

    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def validate_source_paths(config: dict[str, Any], source_root: Path, ablation: str) -> None:

    shared_data = Path(get_data_dir(config))
    shared_splits = Path(config["experiment"]["shared_dir"]) / "splits"
    required = {
        shared_data / "prepared" / "dataset_bundle.json": "prepared dataset bundle",
        shared_splits / "observed_edges.csv": "observed social edges",
        shared_splits / "val_pos.csv": "validation positives",
        shared_splits / "val_neg.csv": "validation negatives",
        shared_splits / "test_pos.csv": "test positives",
        shared_splits / "test_neg_balanced.csv": "balanced test negatives",
        shared_splits / "test_neg_x10.csv": "x10 test negatives",
        shared_splits / "test_neg_x100.csv": "x100 test negatives",
        source_root / "stage2_shadow" / "user_embeddings.pt": "shadow user embeddings",
    }
    if ablation in REUSE_ENCODER_ABLATIONS:
        required[source_root / "stage3_encoder" / "user_repr_cache.json"] = "formal Stage 3 cache"
    if ablation == "no_residual_transformer":
        required[_target_topk_dir(source_root) / "topk_target.csv"] = "target Top-K"
        required[source_root / "stage2_shadow" / "item_embeddings.pt"] = "shadow item embeddings"
    for path, description in required.items():
        require_file(path, description)


def _validated_shadow_users(config: dict[str, Any], source_root: Path) -> tuple[Any, torch.Tensor]:

    import torch

    from train.recommender_common import load_dataset_bundle

    dataset_bundle = load_dataset_bundle(
        str(Path(get_data_dir(config)) / "prepared" / "dataset_bundle.json")
    )
    embedding_dim = int(config["model"]["embedding_dim"])
    users = torch.load(source_root / "stage2_shadow" / "user_embeddings.pt", map_location="cpu").float()
    if tuple(users.shape) != (dataset_bundle.num_users, embedding_dim):
        raise ValueError("Shadow user embedding shape does not match dataset/config")
    if not torch.isfinite(users).all():
        raise FloatingPointError("Shadow user embeddings contain NaN or Inf")
    return dataset_bundle, users.contiguous()


def save_deterministic_representation(
    representation: torch.Tensor,
    stage3_dir: Path,
    *,
    method: str,
    ablation: str,
    config: dict[str, Any],
    source_root: Path,
    extra_metadata: dict[str, Any] | None = None,
) -> UserReprCache:


    import torch

    from attacks.diagnostics import representation_diagnostics
    from train.target_graph import sha256_file

    representation = representation.float().cpu().contiguous()
    if representation.ndim != 2 or not torch.isfinite(representation).all():
        raise ValueError("Ablation representation must be a finite rank-2 tensor")
    stage3_dir.mkdir(parents=True, exist_ok=True)
    representation_path = stage3_dir / "user_representations.pt"
    metadata_path = stage3_dir / "metadata.json"
    source_topk_sha256 = sha256_file(_target_topk_dir(source_root) / "topk_target.csv")
    torch.save(representation, representation_path)
    contract = audit_shadow(config, source_root / "stage2_shadow",
        _target_topk_dir(source_root) / "topk_target.csv",
        Path(config["experiment"]["shared_dir"]) / "splits/observed_edges.csv")
    metadata = {
        **contract,
        "ablation": ablation,
        "encoder_method": method,
        "cache_schema_version": USER_REPR_CACHE_SCHEMA_VERSION,
        "training_strategy": "deterministic_no_train_ablation_v1",
        "selected_epoch": None,
        "representation_dim": int(representation.shape[1]),
        "source_experiment_root": str(source_root),
        "source_topk_sha256": source_topk_sha256,
        "user_representation_sha256": sha256_file(representation_path),
        "encoder_checkpoint_sha256": "",
        "final_diagnostics": representation_diagnostics(representation, seed=int(config["seed"])),
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    write_json(metadata_path, metadata)
    cache = UserReprCache(
        schema_version=USER_REPR_CACHE_SCHEMA_VERSION,
        encoder_method=method,
        encoder_checkpoint_path=None,
        user_representation_path=str(representation_path),
        representation_dim=int(representation.shape[1]),
        metadata_path=str(metadata_path),
        source_topk_sha256=source_topk_sha256,
    )
    save_bundle(str(stage3_dir / "user_repr_cache.json"), cache)
    return cache


def build_no_transformer(config: dict[str, Any], source_root: Path, stage3_dir: Path) -> None:


    import torch

    from data.io import read_topk_csv
    from train.train_encoder_contrastive import build_ranked_item_tensors, precompute_rank_tokens

    dataset_bundle, shadow_users = _validated_shadow_users(config, source_root)
    embedding_dim = int(config["model"]["embedding_dim"])
    num_segments = int(config["encoder"]["num_rank_segments"])
    topk_length = int(config["target"]["topk"])
    shadow_items = torch.load(source_root / "stage2_shadow" / "item_embeddings.pt", map_location="cpu").float()
    if tuple(shadow_items.shape) != (dataset_bundle.num_items, embedding_dim):
        raise ValueError("Shadow item embedding shape does not match dataset/config")
    topk = read_topk_csv(_target_topk_dir(source_root) / "topk_target.csv")
    ranked_ids, ranked_mask = build_ranked_item_tensors(
        topk, dataset_bundle.num_users, dataset_bundle.num_items, topk_length
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokens, token_mask = precompute_rank_tokens(
        ranked_ids,
        ranked_mask,
        shadow_items.to(device),
        num_rank_segments=num_segments,
        batch_size=int(config["encoder"]["batch_size"]),
        device=device,
        rank_weighting="log",
    )
    representation = torch.cat([shadow_users, tokens.flatten(start_dim=1)], dim=-1)
    save_deterministic_representation(
        representation,
        stage3_dir,
        method=FIXED_RANK_NO_TRANSFORMER_METHOD,
        ablation="no_residual_transformer",
        config=config,
        source_root=source_root,
        extra_metadata={
            "rank_pooling": "fixed_contiguous_global_log_discount",
            "average_valid_rank_segments": float(token_mask.sum(dim=1).float().mean().item()),
            "transformer_delta_ratio": 0.0,
        },
    )


def build_shadow_only(config: dict[str, Any], source_root: Path, stage3_dir: Path) -> None:

    _, shadow_users = _validated_shadow_users(config, source_root)
    save_deterministic_representation(
        shadow_users,
        stage3_dir,
        method=SHADOW_USER_ONLY_METHOD,
        ablation="shadow_user_only",
        config=config,
        source_root=source_root,
        extra_metadata={"representation_source": "frozen_stage2_shadow_user_embeddings"},
    )


def validate_cache(stage3_dir: Path, expected_method: str) -> UserReprCache:

    import torch

    cache = load_bundle(str(stage3_dir / "user_repr_cache.json"), UserReprCache)
    if cache.encoder_method != expected_method:
        raise ValueError(
            f"Ablation cache mismatch: got {cache.encoder_method!r}, expected {expected_method!r}"
        )
    representation = torch.load(cache.user_representation_path, map_location="cpu")
    if representation.ndim != 2 or representation.shape[1] != cache.representation_dim:
        raise ValueError("Invalid ablation representation cache")
    return cache


def reuse_formal_stage3(source_root: Path, stage3_dir: Path, ablation: str) -> None:

    source_cache = validate_cache(source_root / "stage3_encoder", RANK_TRANSFORMER_ENCODER_METHOD)
    stage3_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = stage3_dir / "metadata.json"
    write_json(
        metadata_path,
        {
            **read_json(Path(source_cache.metadata_path)),
            "ablation": ablation,
            "encoder_method": RANK_TRANSFORMER_ENCODER_METHOD,
            "representation_reused_without_copy": True,
            "source_stage3_cache": str(source_root / "stage3_encoder" / "user_repr_cache.json"),
            "source_topk_sha256": source_cache.source_topk_sha256,
        },
    )
    save_bundle(
        str(stage3_dir / "user_repr_cache.json"),
        UserReprCache(
            schema_version=USER_REPR_CACHE_SCHEMA_VERSION,
            encoder_method=RANK_TRANSFORMER_ENCODER_METHOD,
            encoder_checkpoint_path=source_cache.encoder_checkpoint_path,
            user_representation_path=source_cache.user_representation_path,
            representation_dim=source_cache.representation_dim,
            metadata_path=str(metadata_path),
            source_topk_sha256=source_cache.source_topk_sha256,
        ),
    )


def run_step(command: list[str], log_path: Path) -> None:


    print(f"[RUN] {format_command(command)}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    child_env = os.environ.copy()
    child_env.setdefault("PYTHONUTF8", "1")
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        process = subprocess.Popen(
            command,
            cwd=str(MIA_ROOT),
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
                encoding = sys.stdout.encoding or "utf-8"
                sys.stdout.write(
                    line.encode(encoding, errors="replace").decode(encoding, errors="replace")
                )
            sys.stdout.flush()
            log_file.write(line)
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"Ablation command failed; see {log_path}")


def metric(metrics: dict[str, Any], section: str, key: str) -> str:

    value = metrics.get(section, {}).get(key, "")
    if value == "":
        return ""
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"Invalid attack metric {section}.{key}={value}")
    return f"{value:.8f}"


def f1_at_half(metrics: dict[str, Any], section: str) -> str:

    value = metrics.get(section, {}).get("f1_at_0_5", "")
    if value == "":
        value = metrics.get(f"{section}_at_0_5", {}).get("f1", "")
    if value == "":
        return ""
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"Invalid attack metric {section}.f1_at_0_5={value}")
    return f"{value:.8f}"


def collect_row(
    config: dict[str, Any],
    *,
    source_tag: str,
    ablation: str,
    status: str,
    metrics_path: Path,
) -> dict[str, Any]:


    metrics = read_json(metrics_path) if metrics_path.exists() else {}
    expected_method = (
        RANK_TRANSFORMER_ENCODER_METHOD if ablation == "full_reference" else ABLATION_METHODS[ablation]
    )
    expected_feature = "neighbor_aug" if ablation == "full_reference" else FEATURE_MODES[ablation]
    if metrics:
        if metrics.get("encoder_method") != expected_method:
            raise ValueError(f"Mixed encoder cache recorded at {metrics_path}")
        if metrics.get("feature_mode") != expected_feature:
            raise ValueError(f"Mixed feature mode recorded at {metrics_path}")
        if metrics.get("attack_selection_protocol") != ATTACK_SELECTION_PROTOCOL:
            raise ValueError(f"Obsolete Stage 4 selection protocol at {metrics_path}")
        if metrics.get("threshold_selection_protocol") != F1_THRESHOLD_SELECTION_PROTOCOL:
            raise ValueError(f"Missing validation-only F1 threshold protocol at {metrics_path}")
        source_run_dir = (
            metrics_path.parents[3]
            if ablation == "full_reference"
            else Path(config["ablation"]["source_experiment_root"]).parents[1]
        )
        source_topk_path = source_run_dir / "common" / "target_topk" / "topk_target.csv"
        require_file(source_topk_path, "source target Top-K")
        if metrics.get("source_topk_sha256") != sha256_file(source_topk_path):
            raise ValueError(f"Attack metrics belong to a different target Top-K: {metrics_path}")
    train_neg = metrics_path.parent / "train_neg.csv"
    defense_name = str(config["experiment"].get("defense_name", ""))
    return {
        "source_run_tag": source_tag,
        "dataset": config["dataset"]["name"],
        "backbone": config["recommender"]["target_backbone"],
        "defense": defense_name,
        "seed": config["seed"],
        "ablation": ablation,
        "status": status,
        "encoder_method": metrics.get("encoder_method", ""),
        "feature_mode": metrics.get("feature_mode", ""),
        "representation_dim": metrics.get("representation_dim", ""),
        "input_dim": metrics.get("input_dim", ""),
        "selected_encoder_epoch": metrics.get("selected_encoder_epoch", ""),
        "selected_attack_epoch": metrics.get("selected_attack_epoch", ""),
        "selected_attack_lr": metrics.get("selected_attack_lr", ""),
        "selected_attack_global_step": metrics.get("selected_attack_global_step", ""),
        "selected_attack_epoch_fraction": metrics.get("selected_attack_epoch_fraction", ""),
        "attack_selection_protocol": metrics.get("attack_selection_protocol", ""),
        "selected_decision_threshold": metrics.get("selected_decision_threshold", ""),
        "threshold_selection_protocol": metrics.get("threshold_selection_protocol", ""),
        "validation_auc": metric(metrics, "validation", "auc"),
        "validation_f1": metric(metrics, "validation", "f1"),
        "validation_f1_at_0_5": f1_at_half(metrics, "validation"),
        "balanced_auc": metric(metrics, "test_balanced", "auc"),
        "balanced_f1": metric(metrics, "test_balanced", "f1"),
        "balanced_f1_at_0_5": f1_at_half(metrics, "test_balanced"),
        "x10_auc": metric(metrics, "test_x10", "auc"),
        "x10_f1": metric(metrics, "test_x10", "f1"),
        "x10_f1_at_0_5": f1_at_half(metrics, "test_x10"),
        "x100_auc": metric(metrics, "test_x100", "auc"),
        "x100_f1": metric(metrics, "test_x100", "f1"),
        "x100_f1_at_0_5": f1_at_half(metrics, "test_x100"),
        "source_topk_sha256": metrics.get("source_topk_sha256", ""),
        "train_negative_sha256": (
            str(metrics.get("train_negative_sha256") or "")
            or (sha256_file(train_neg) if train_neg.exists() else "")
        ),
        "metrics_path": str(metrics_path),
    }


def summary_key(row: dict[str, Any]) -> tuple[str, str, str, str, str, str]:

    return tuple(str(row[key]) for key in (
        "source_run_tag", "dataset", "backbone", "defense", "seed", "ablation"
    ))


def upsert_summary(path: Path, new_rows: list[dict[str, Any]]) -> None:

    rows: dict[tuple[str, ...], dict[str, Any]] = {}
    if path.exists():
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                rows[summary_key(row)] = row
    for row in new_rows:
        rows[summary_key(row)] = row
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))


def main() -> None:

    args = parse_args()
    output_root = resolve_project_path(args.output_root)
    summary_path = output_root / "attack_ablations" / "diagnostics.csv"
    rows: list[dict[str, Any]] = []

    for dataset in args.datasets:
        for backbone in args.backbones:
            for defense in args.defenses:
                for seed in args.seeds:
                    source_run_dir = (
                        output_root
                        / "runs"
                        / args.run_tag
                        / dataset
                        / f"{backbone}_{defense}"
                        / f"seed{seed}"
                    )
                    source_root = source_run_dir / "attacks" / "ours"
                    source_config_path = source_run_dir / "config.resolved.yaml"
                    if source_config_path.exists():
                        source_config = load_config(str(source_config_path))
                    else:
                        source_config = build_experiment_config(
                            dataset,
                            backbone,
                            defense,
                            seed,
                            args.resume,
                            output_root=output_root,
                            run_tag=args.run_tag,
                        )
                    source_config["experiment"]["output_dir"] = str(source_run_dir)
                    source_signature = str(source_config["experiment"]["shared_signature"])
                    source_config["experiment"]["shared_dir"] = str(
                        output_root
                        / "shared"
                        / dataset
                        / f"seed{seed}"
                        / source_signature
                    )
                    source_config["experiment"]["defense_name"] = defense
                    full_metrics = source_root / "stage4_attack" / "attack_metrics.json"
                    rows.append(
                        collect_row(
                            source_config,
                            source_tag=args.run_tag,
                            ablation="full_reference",
                            status="reference" if full_metrics.exists() else "missing_reference",
                            metrics_path=full_metrics,
                        )
                    )

                    for ablation in args.ablations:
                        variant_root = (
                            output_root
                            / "attack_ablations"
                            / args.run_tag
                            / dataset
                            / f"{backbone}_{defense}"
                            / f"seed{seed}"
                            / ablation
                        )
                        stage3_dir = variant_root / "stage3_encoder"
                        stage4_dir = variant_root / "stage4_attack"
                        metrics_path = stage4_dir / "attack_metrics.json"
                        config = json.loads(json.dumps(source_config))
                        config["experiment"].update(
                            {
                                "resume": bool(args.resume),
                                "output_dir": str(variant_root),
                                "source_run_dir": str(source_run_dir),
                                "defense_name": defense,
                            }
                        )
                        config["attack"]["feature_mode"] = FEATURE_MODES[ablation]
                        config["encoder"]["rank_weighting"] = "log"
                        config["ablation"] = {
                            "name": ablation,
                            "encoder_method": ABLATION_METHODS[ablation],
                            "source_experiment_root": str(source_root),
                        }
                        print(f"\n=== {dataset}/{backbone}/{defense}/seed{seed}/{ablation} ===")
                        print(f"[SOURCE] {source_root}")
                        print(f"[OUTPUT] {variant_root}")

                        if metrics_path.exists():
                            status = "skipped_complete"
                        elif args.collect_only:
                            status = "missing_metrics"
                        elif not args.execute:
                            print("[DRY-RUN] No files will be written.")
                            status = "dry_run"
                        else:
                            validate_source_paths(config, source_root, ablation)
                            config_path = variant_root / "config.resolved.yaml"
                            if variant_root.exists() and any(variant_root.iterdir()):
                                if not args.resume:
                                    raise FileExistsError(
                                        f"Partial ablation output exists at {variant_root}; use --resume."
                                    )
                                if not config_path.exists():
                                    raise FileNotFoundError(
                                        f"Cannot resume ablation without config.resolved.yaml: {variant_root}"
                                    )
                                existing_config = load_config(str(config_path))
                                if not configs_match_for_resume(existing_config, config):
                                    raise ValueError(
                                        "Ablation resume config differs from the existing resolved config."
                                    )
                            variant_root.mkdir(parents=True, exist_ok=True)
                            config_path.write_text(dump_config_text(config), encoding="utf-8")
                            if ablation in REUSE_ENCODER_ABLATIONS:
                                reuse_formal_stage3(source_root, stage3_dir, ablation)
                            elif ablation == "no_residual_transformer":
                                build_no_transformer(config, source_root, stage3_dir)
                            elif ablation == "shadow_user_only":
                                build_shadow_only(config, source_root, stage3_dir)
                            validate_cache(stage3_dir, ABLATION_METHODS[ablation])
                            run_step(
                                [
                                    args.python,
                                    "train/train_attack.py",
                                    "--config",
                                    str(config_path),
                                    "--stage3_dir",
                                    str(stage3_dir),
                                    "--stage4_dir",
                                    str(stage4_dir),
                                ],
                                variant_root / "logs" / "attack.log",
                            )
                            run_step(
                                [
                                    args.python,
                                    "eval/evaluate_attack.py",
                                    "--config",
                                    str(config_path),
                                    "--stage3_dir",
                                    str(stage3_dir),
                                    "--stage4_dir",
                                    str(stage4_dir),
                                ],
                                variant_root / "logs" / "eval.log",
                            )
                            require_file(metrics_path, "completed attack metrics")
                            status = "ok"

                        rows.append(
                            collect_row(
                                config,
                                source_tag=args.run_tag,
                                ablation=ablation,
                                status=status,
                                metrics_path=metrics_path,
                            )
                        )
                        if args.collect_only or args.execute:
                            upsert_summary(summary_path, rows)

    if args.collect_only or args.execute:
        upsert_summary(summary_path, rows)
        print(f"\nablation diagnostics csv: {summary_path}")
    else:
        print("\n[DRY-RUN] No ablation artifacts were changed.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
