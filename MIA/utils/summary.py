
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable

from utils.config import load_config


SUMMARY_FIELDS = (
    "run_tag",
    "dataset",
    "backbone",
    "defense",
    "attack",
    "seed",
    "hr_at_5",
    "hr_at_10",
    "ndcg_at_5",
    "ndcg_at_10",
    "balanced_auc",
    "balanced_f1",
)
SUMMARY_KEY_FIELDS = SUMMARY_FIELDS[:6]
SUMMARY_METRIC_FIELDS = SUMMARY_FIELDS[6:]
DEFENSE_REAPPLIED_SAMPLED_DEFENSES = {"item_replacement"}
EXCLUDED_LEGACY_UTILITY_DEFENSES: set[str] = set()
ATTACK_NAMES = ("ours", "smia", "en_miars", "en_miner")


def canonical_defense_name(value: str) -> str:

    return "item_replacement" if value == "zero_reference_h10" else value


def summary_key(row: dict[str, Any]) -> tuple[str, str, str, str, str, str]:

    return tuple(str(row.get(field, "")) for field in SUMMARY_KEY_FIELDS)  # type: ignore[return-value]


def _read_json(path: Path) -> dict[str, Any]:

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return payload


def _metric(payload: dict[str, Any], section: str, key: str) -> Any:

    nested = payload.get(section, {})
    return nested.get(key, "") if isinstance(nested, dict) else ""


def _normalize_complete_row(row: dict[str, Any]) -> dict[str, Any] | None:

    normalized: dict[str, Any] = {
        field: row.get(field, "")
        for field in SUMMARY_FIELDS
    }
    if any(str(normalized[field]).strip() == "" for field in SUMMARY_KEY_FIELDS):
        return None
    try:
        normalized["seed"] = int(normalized["seed"])
        for field in SUMMARY_METRIC_FIELDS:
            value = float(normalized[field])
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                return None
            normalized[field] = f"{value:.8f}"
    except (TypeError, ValueError):
        return None
    return normalized


def build_standard_summary_row(
    *,
    config: dict[str, Any],
    recommender_metrics: dict[str, Any],
    attack_metrics: dict[str, Any],
    attack_name: str,
) -> dict[str, Any] | None:


    defense_name = canonical_defense_name(str(config["experiment"]["defense_name"]))
    if defense_name in EXCLUDED_LEGACY_UTILITY_DEFENSES:
        return None
    if defense_name in DEFENSE_REAPPLIED_SAMPLED_DEFENSES:
        recommendation = recommender_metrics.get(
            "defense_reapplied_sampled_ranking",
            {},
        )
    else:
        recommendation = recommender_metrics
    if not isinstance(recommendation, dict):
        recommendation = {}
    return _normalize_complete_row(
        {
            "run_tag": config["experiment"]["run_tag"],
            "dataset": config["dataset"]["name"],
            "backbone": config["recommender"]["target_backbone"],
            "defense": defense_name,
            "attack": attack_name,
            "seed": config["seed"],
            "hr_at_5": recommendation.get("hr_at_5", ""),
            "hr_at_10": recommendation.get("hr_at_10", ""),
            "ndcg_at_5": recommendation.get("ndcg_at_5", ""),
            "ndcg_at_10": recommendation.get("ndcg_at_10", ""),
            "balanced_auc": _metric(attack_metrics, "test_balanced", "auc"),
            "balanced_f1": _metric(attack_metrics, "test_balanced", "f1"),
        }
    )




def collect_standard_summary_rows(output_root: Path) -> list[dict[str, Any]]:

    runs_root = output_root / "runs"
    if not runs_root.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    indexed_runs: set[Path] = set()
    index_path = output_root / "final_results_index.json"
    if index_path.is_file():
        for entry in _read_json(index_path)["experiments"]:
            run_dir = Path(entry["run_dir"])
            indexed_runs.add(run_dir.resolve())
            config = load_config(str(run_dir / "config.resolved.yaml"))
            defense_name = canonical_defense_name(entry["defense"])
            config["experiment"]["defense_name"] = defense_name
            rec = _read_json(Path(entry["recommendation_path"]))
            if entry.get("recommendation_section"):
                rec = rec[entry["recommendation_section"]]
            if defense_name == "item_replacement":
                rec = {"defense_reapplied_sampled_ranking": rec}
            row = build_standard_summary_row(config=config, recommender_metrics=rec,
                attack_metrics=_read_json(Path(entry["attack_metrics_path"])), attack_name=entry["attack"])
            if row is None:
                raise ValueError(f"Incomplete retained result: {entry}")
            rows.append(row)
    for config_path in sorted(runs_root.rglob("config.resolved.yaml")):
        run_dir = config_path.parent
        if run_dir.resolve() in indexed_runs:
            continue
        rec_path = run_dir / "common" / "recommender_eval" / "recommender_metrics.json"
        config = load_config(str(config_path))
        if not rec_path.is_file():
            continue
        if canonical_defense_name(config["experiment"]["defense_name"]) not in {
            "nodef", "sal", "item_replacement", "er", "dp_sgd"
        }:
            continue
        recommender_metrics = _read_json(rec_path)
        for attack_name in ATTACK_NAMES:
            attack_path = (
                run_dir
                / "attacks"
                / attack_name
                / "stage4_attack"
                / "attack_metrics.json"
            )
            if not attack_path.is_file():
                continue
            row = build_standard_summary_row(
                config=config,
                recommender_metrics=recommender_metrics,
                attack_metrics=_read_json(attack_path),
                attack_name=attack_name,
            )
            if row is not None:
                rows.append(row)
    return rows




def write_summary(path: Path, rows: Iterable[dict[str, Any]]) -> int:

    unique: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
    for row in rows:
        normalized = _normalize_complete_row(row)
        if normalized is not None:
            unique[summary_key(normalized)] = normalized
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(unique[key] for key in sorted(unique))
    temporary_path.replace(path)
    return len(unique)


def rebuild_summary_from_artifacts(output_root: Path) -> int:

    rows = [
        *collect_standard_summary_rows(output_root),
    ]
    return write_summary(output_root / "summary.csv", rows)


def upsert_summary(path: Path, new_rows: Iterable[dict[str, Any]]) -> int:

    existing_rows: list[dict[str, Any]] = []
    if path.is_file():
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) == SUMMARY_FIELDS:
                existing_rows = [row for row in reader]
            else:
                output_root = path.parent
                existing_rows = [
                    *collect_standard_summary_rows(output_root),
                ]
    return write_summary(path, [*existing_rows, *new_rows])
