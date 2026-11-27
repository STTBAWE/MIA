

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.runtime_env import configure_runtime_environment

configure_runtime_environment()

from data.bundle import DatasetBundle, save_bundle
from data.preprocess_common import (
    InteractionRecord,
    apply_social_rec_cleaning,
    leave_one_out_split_interactions,
)
from data.io import (
    write_id_map_csv,
    write_interactions_csv,
    write_json,
    write_social_edges_csv,
)
from utils.artifacts import ensure_dir, get_data_dir
from utils.config import load_config
from utils.logging import get_logger, log_config


CIAODVD_PREPROCESSING = "ciaodvd_max_score_positive_v1"
CIAODVD_MERGE_POLICY = "max_raw_score_per_user_item_v1"
GOWALLA_PREPROCESSING = "gowalla_capri_distinct_checkins_binary_v1"
GOWALLA_MERGE_POLICY = "distinct_user_location_binary_v1"


def _read_scored_interactions(
    path: str, *, expected_columns: int, score_column: int, delimiter: str | None,
    preprocessing_version: str, dataset_label: str,
) -> tuple[list[InteractionRecord], dict]:

    scores: dict[tuple[str, str], float] = {}
    conflicts: set[tuple[str, str]] = set()
    source_rows = 0
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle, delimiter=delimiter) if delimiter else (line.split() for line in handle)
        for line_number, row in enumerate(rows, 1):
            if not row:
                continue
            try:
                if len(row) != expected_columns:
                    raise ValueError(f"expected {expected_columns} columns")
                user_id, item_id = str(int(row[0])), str(int(row[1]))
                score = float(row[score_column])
                if not 1 <= score <= 5:
                    raise ValueError("movie rating must be finite and in [1, 5]")
            except ValueError as exc:
                raise ValueError(f"Invalid {dataset_label} rating at {path}:{line_number}: {exc}") from exc
            source_rows += 1
            key = (user_id, item_id)
            if key in scores and scores[key] != score:
                conflicts.add(key)
            scores[key] = max(scores.get(key, score), score)
    if not scores:
        raise ValueError(f"No {dataset_label} movie ratings were parsed from {path}.")
    interactions = [(u, i, score, score) for (u, i), score in sorted(scores.items())]
    return interactions, {
        "preprocessing_version": preprocessing_version,
        "source_rating_rows": source_rows,
        "unique_user_item_pairs": len(scores),
        "duplicate_rows_removed": source_rows - len(scores),
        "conflicting_user_item_pairs": len(conflicts),
        "deduplication_policy": CIAODVD_MERGE_POLICY,
        "raw_score_column_zero_based": score_column,
    }


def _read_ciaodvd_interactions(path: str) -> tuple[list[InteractionRecord], dict]:

    return _read_scored_interactions(path, expected_columns=6, score_column=4, delimiter=",",
                                    preprocessing_version=CIAODVD_PREPROCESSING, dataset_label="CiaoDVD")








def _read_gowalla_interactions(path: str) -> tuple[list[InteractionRecord], dict]:

    pairs: set[tuple[str, str]] = set()
    source_rows = 0
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            tokens = line.split()
            if not tokens:
                continue
            try:
                if len(tokens) != 3:
                    raise ValueError("expected user, location and timestamp columns")
                user_id, item_id = str(int(tokens[0])), str(int(tokens[1]))
                if not math.isfinite(float(tokens[2])):
                    raise ValueError("timestamp must be finite")
            except ValueError as exc:
                raise ValueError(f"Invalid Gowalla check-in at {path}:{line_number}: {exc}") from exc
            pairs.add((user_id, item_id))
            source_rows += 1
    if not pairs:
        raise ValueError(f"No Gowalla check-ins were parsed from {path}")
    return [(u, i, 1.0, None) for u, i in sorted(pairs)], {
        "preprocessing_version": GOWALLA_PREPROCESSING,
        "source_checkin_rows": source_rows,
        "unique_user_item_pairs": len(pairs),
        "duplicate_rows_removed": source_rows - len(pairs),
        "deduplication_policy": GOWALLA_MERGE_POLICY,
        "interaction_weight_mode": "binary",
        "timestamp_used_for_split": False,
    }


def _split_tokens(line: str) -> list[str]:

    normalized = line.strip().replace(",", " ").replace("\t", " ")
    return [token for token in normalized.split(" ") if token]


def _read_raw_interactions(path: str) -> list[InteractionRecord]:

    interactions: list[InteractionRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            tokens = _split_tokens(line)
            if len(tokens) < 2:
                continue
            try:
                float(tokens[0])
                float(tokens[1])
            except ValueError:
                continue
            weight = float(tokens[2]) if len(tokens) >= 3 else 1.0
            interactions.append((tokens[0], tokens[1], weight, None))
    if not interactions:
        raise ValueError(f"No interactions were parsed from {path}.")
    return interactions


def _interaction_paths(raw_cfg: dict) -> list[str]:

    configured_paths = raw_cfg.get("interactions_paths")
    if configured_paths is None:
        configured_path = raw_cfg.get("interactions_path")
        if not configured_path:
            raise ValueError(
                "raw_dataset must define interactions_path or interactions_paths."
            )
        return [str(configured_path)]
    if not isinstance(configured_paths, list) or not configured_paths:
        raise ValueError("raw_dataset.interactions_paths must be a non-empty list.")
    return [str(path) for path in configured_paths]


def _read_raw_social_edges(path: str) -> list[tuple[str, str]]:

    edges: list[tuple[str, str]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            tokens = _split_tokens(line)
            if len(tokens) < 2:
                continue
            try:
                float(tokens[0])
                float(tokens[1])
            except ValueError:
                continue
            if tokens[0] == tokens[1]:
                continue
            edges.append((tokens[0], tokens[1]))
    if not edges:
        raise ValueError(f"No social edges were parsed from {path}.")
    return edges


def _apply_flickr_cleaning(
    raw_interactions: list[InteractionRecord],
    raw_edges: list[tuple[str, str]],
    config: dict,
) -> tuple[list[InteractionRecord], list[tuple[str, str]], dict]:

    return apply_social_rec_cleaning(
        raw_interactions=raw_interactions,
        raw_edges=raw_edges,
        config=config,
        dataset_supports_raw_score_filter=config["dataset"]["name"] == "ciaodvd",
    )


def preprocess_text_dataset(output_dir: str, config: dict) -> DatasetBundle:


    raw_cfg = config["raw_dataset"]
    interaction_paths = _interaction_paths(raw_cfg)
    dataset_name = config["dataset"]["name"]
    if dataset_name not in {"flickr", "ciaodvd", "gowalla"}:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    if dataset_name == "ciaodvd" and (
        len(interaction_paths) != 1
        or raw_cfg.get("preprocessing_version") != CIAODVD_PREPROCESSING
        or raw_cfg.get("interaction_merge_policy") != CIAODVD_MERGE_POLICY
        or raw_cfg.get("interaction_weight_mode") != "raw"
    ):
        raise ValueError("ciaodvd requires the versioned single-file maximum-score preprocessing protocol")
    if dataset_name == "gowalla" and (
        len(interaction_paths) != 1
        or raw_cfg.get("preprocessing_version") != GOWALLA_PREPROCESSING
        or raw_cfg.get("interaction_merge_policy") != GOWALLA_MERGE_POLICY
        or raw_cfg.get("interaction_weight_mode") != "binary"
        or config.get("preprocessing", {}).get("min_raw_interaction_score") is not None
    ):
        raise ValueError("Gowalla requires versioned CAPRI binary distinct check-ins without rating filtering")
    raw_interactions: list[InteractionRecord] = []
    source_interaction_counts: dict[str, int] = {}
    parsing_stats: dict = {}
    for interaction_path in interaction_paths:
        if dataset_name == "gowalla":
            source_interactions, parsing_stats = _read_gowalla_interactions(interaction_path)
            source_interaction_counts[interaction_path] = parsing_stats["source_checkin_rows"]
        elif dataset_name == "ciaodvd":
            source_interactions, parsing_stats = _read_ciaodvd_interactions(interaction_path)
            source_interaction_counts[interaction_path] = parsing_stats["source_rating_rows"]
        else:
            source_interactions = _read_raw_interactions(interaction_path)
            source_interaction_counts[interaction_path] = len(source_interactions)
        raw_interactions.extend(source_interactions)
    raw_edges = _read_raw_social_edges(raw_cfg["social_edges_path"])
    cleaned_interactions, cleaned_edges, cleaning_stats = _apply_flickr_cleaning(
        raw_interactions=raw_interactions,
        raw_edges=raw_edges,
        config=config,
    )
    cleaning_stats.update(
        {
            "source_interaction_files": source_interaction_counts,
            "source_interaction_merge_policy": str(
                raw_cfg.get("interaction_merge_policy", "single_source_v1")
            ),
            **parsing_stats,
        }
    )

    user_ids = sorted(
        {user_id for user_id, _, _, _ in cleaned_interactions}.union(
            {user_id for edge in cleaned_edges for user_id in edge}
        )
    )
    item_ids = sorted({item_id for _, item_id, _, _ in cleaned_interactions})
    if not user_ids:
        raise ValueError("No users remain after preprocessing. Relax the filtering thresholds.")
    if not item_ids:
        raise ValueError("No items remain after preprocessing. Relax the filtering thresholds.")
    user_map = {raw_id: index for index, raw_id in enumerate(user_ids)}
    item_map = {raw_id: index for index, raw_id in enumerate(item_ids)}

    standardized_interactions = [
        (user_map[user_id], item_map[item_id], weight)
        for user_id, item_id, weight, _ in cleaned_interactions
    ]
    standardized_edges = sorted(
        {
            (
                min(user_map[user_u], user_map[user_v]),
                max(user_map[user_u], user_map[user_v]),
            )
            for user_u, user_v in cleaned_edges
            if user_map[user_u] != user_map[user_v]
        }
    )

    output_root = Path(output_dir)
    ensure_dir(output_root)
    interactions_path = str(output_root / "interactions.csv")
    train_interactions_path = str(output_root / "train_interactions.csv")
    val_interactions_path = str(output_root / "val_interactions.csv")
    test_interactions_path = str(output_root / "test_interactions.csv")
    social_edges_path = str(output_root / "social_edges.csv")
    user_map_path = str(output_root / "user_id_map.csv")
    item_map_path = str(output_root / "item_id_map.csv")
    stats_path = str(output_root / "dataset_stats.json")
    bundle_path = str(output_root / "dataset_bundle.json")
    train_interactions, val_interactions, test_interactions = leave_one_out_split_interactions(
        standardized_interactions,
        seed=int(config["seed"]),
    )

    write_interactions_csv(interactions_path, standardized_interactions)
    write_interactions_csv(train_interactions_path, train_interactions)
    write_interactions_csv(val_interactions_path, val_interactions)
    write_interactions_csv(test_interactions_path, test_interactions)
    write_social_edges_csv(social_edges_path, standardized_edges)
    write_id_map_csv(user_map_path, user_map, "raw_user_id")
    write_id_map_csv(item_map_path, item_map, "raw_item_id")
    bundle = DatasetBundle(
        name=config["dataset"]["name"],
        root_dir=str(output_root),
        interactions_path=interactions_path,
        train_interactions_path=train_interactions_path,
        val_interactions_path=val_interactions_path,
        test_interactions_path=test_interactions_path,
        social_edges_path=social_edges_path,
        user_map_path=user_map_path,
        item_map_path=item_map_path,
        stats_path=stats_path,
        num_users=len(user_map),
        num_items=len(item_map),
    )
    write_json(
        stats_path,
        {
            "dataset": config["dataset"]["name"],
            "num_users": len(user_map),
            "num_items": len(item_map),
            "num_interactions": len(standardized_interactions),
            "num_train_interactions": len(train_interactions),
            "num_val_interactions": len(val_interactions),
            "num_test_interactions": len(test_interactions),
            "num_val_users": len({user_id for user_id, _, _ in val_interactions}),
            "num_test_users": len({user_id for user_id, _, _ in test_interactions}),
            "num_social_edges": len(standardized_edges),
            "preprocessing": cleaning_stats,
        },
    )
    save_bundle(bundle_path, bundle)
    return bundle


def preprocess_flickr_dataset(output_dir: str, config: dict) -> DatasetBundle:
    return preprocess_text_dataset(output_dir, config)


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Preprocess text-format social recommendation data."
    )
    parser.add_argument("--config", required=True, help="Path to the main experiment config.")
    parser.add_argument("--artifact_dir", default=None, help="Optional artifact root override.")
    args = parser.parse_args()

    config = load_config(args.config)
    random.seed(config["seed"])

    data_dir = get_data_dir(config, args.artifact_dir)
    prepared_dir = ensure_dir(Path(data_dir) / "prepared")
    dataset_name = str(config["dataset"]["name"])
    logger = get_logger(f"preprocess_{dataset_name}", str(Path(data_dir) / "preprocess.log"))
    log_config(logger, config)

    bundle = preprocess_text_dataset(prepared_dir, config)

    logger.info("Prepared dataset bundle at %s", Path(prepared_dir) / "dataset_bundle.json")
    logger.info("Users=%s Items=%s", bundle.num_users, bundle.num_items)


if __name__ == "__main__":
    main()
