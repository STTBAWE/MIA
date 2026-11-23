"""Flickr/Yelp等文本格式数据集的统一预处理入口。

支持一个或多个交互文件合并，随后复用公共清洗、连续ID映射和leave-one-out逻辑，
输出与MATLAB数据集完全一致的标准产物接口。
"""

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
DOUBAN_MOVIE_PREPROCESSING = "douban_movie_max_score_positive_v1"
DOUBAN_BOOK_PREPROCESSING = "douban_book_max_score_positive_v1"
DELICIOUS_PREPROCESSING = "delicious_distinct_bookmarks_binary_v1"
DELICIOUS_MERGE_POLICY = "distinct_user_bookmark_binary_v1"
GOWALLA_PREPROCESSING = "gowalla_capri_distinct_checkins_binary_v1"
GOWALLA_MERGE_POLICY = "distinct_user_location_binary_v1"


def _read_scored_interactions(
    path: str, *, expected_columns: int, score_column: int, delimiter: str | None,
    preprocessing_version: str, dataset_label: str,
) -> tuple[list[InteractionRecord], dict]:
    """显式指定评分列，复用最高评分去重；不把类型列或普通文本权重误当评分。"""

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
    # 固定原始ID对顺序；评分同时作为原始过滤依据和推荐训练边权，沿用Ciao口径。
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
    """保留原CiaoDVD接口和输出，第5列为CSV电影评分。"""

    return _read_scored_interactions(path, expected_columns=6, score_column=4, delimiter=",",
                                    preprocessing_version=CIAODVD_PREPROCESSING, dataset_label="CiaoDVD")


def _read_douban_movie_interactions(path: str) -> tuple[list[InteractionRecord], dict]:
    """Douban-Movie为三列Tab/空格文本，第3列为原始电影评分。"""

    return _read_scored_interactions(path, expected_columns=3, score_column=2, delimiter=None,
                                    preprocessing_version=DOUBAN_MOVIE_PREPROCESSING, dataset_label="Douban-Movie")


def _read_douban_book_interactions(path: str) -> tuple[list[InteractionRecord], dict]:
    """Douban-Book第三列为书籍评分，复用最高评分去重但使用独立缓存版本。"""

    return _read_scored_interactions(path, expected_columns=3, score_column=2, delimiter=None,
                                    preprocessing_version=DOUBAN_BOOK_PREPROCESSING, dataset_label="Douban-Book")


def _read_delicious_interactions(path: str) -> tuple[list[InteractionRecord], dict]:
    """标签赋值按用户—网页去重；第三列为标签ID，不能当作评分或边权。"""

    pairs: set[tuple[str, str]] = set()
    source_rows = 0
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or reader.fieldnames[:3] != ["userID", "bookmarkID", "tagID"]:
            raise ValueError(f"Delicious requires the userID/bookmarkID/tagID header: {path}")
        for row in reader:
            try:
                pair = (str(int(row["userID"])), str(int(row["bookmarkID"])))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid Delicious user/bookmark ID at {path}:{reader.line_num}") from exc
            pairs.add(pair)
            source_rows += 1
    if not pairs:
        raise ValueError(f"No Delicious bookmarks were parsed from {path}")
    # 同一网页的多个标签只产生一条二值交互；固定顺序保证留一划分可复现。
    return [(u, i, 1.0, None) for u, i in sorted(pairs)], {
        "preprocessing_version": DELICIOUS_PREPROCESSING,
        "source_assignment_rows": source_rows,
        "unique_user_item_pairs": len(pairs),
        "duplicate_rows_removed": source_rows - len(pairs),
        "deduplication_policy": DELICIOUS_MERGE_POLICY,
        "interaction_weight_mode": "binary",
    }


def _read_gowalla_interactions(path: str) -> tuple[list[InteractionRecord], dict]:
    """CAPRI签到为用户、地点、时间戳；重复签到合为一条二值交互。"""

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
    # 时间戳不是评分，签到次数也不作为边权；后续仍按现有seed随机留一划分。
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
    """兼容逗号、Tab和空格分隔的原始文本行。"""

    normalized = line.strip().replace(",", " ").replace("\t", " ")
    return [token for token in normalized.split(" ") if token]


def _read_raw_interactions(path: str) -> list[InteractionRecord]:
    """读取文本交互，自动跳过表头或无法解析的行。"""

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
    """统一解析单文件和多文件交互配置。"""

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
    """读取文本社交边，过滤表头、坏行和自环。"""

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
    """只有明确提供原始评分的CiaoDVD和两个Douban文本数据集启用评分阈值。"""

    return apply_social_rec_cleaning(
        raw_interactions=raw_interactions,
        raw_edges=raw_edges,
        config=config,
        dataset_supports_raw_score_filter=config["dataset"]["name"] in {"ciaodvd", "douban_movie", "douban_book"},
    )


def preprocess_text_dataset(output_dir: str, config: dict) -> DatasetBundle:
    """完成文本数据集到标准共享产物的转换。

    Args:
        output_dir: 当前共享签名下的数据输出目录。
        config: 含一个或多个交互文件、社交文件、过滤规则和 seed 的完整配置。

    Returns:
        标准零起始 ID 数据路径、统计与交互留一划分组成的 ``DatasetBundle``。

    Raises:
        ValueError: 原始格式非法或联合清洗后没有可训练数据。
    """

    # 1. 合并配置中的交互来源并读取社交图。
    raw_cfg = config["raw_dataset"]
    interaction_paths = _interaction_paths(raw_cfg)
    dataset_name = config["dataset"]["name"]
    # 读取格式相同的Movie/Book仍分别绑定版本，不能因文件名相同而复用其他数据缓存。
    scored_versions = {"ciaodvd": CIAODVD_PREPROCESSING, "douban_movie": DOUBAN_MOVIE_PREPROCESSING,
                       "douban_book": DOUBAN_BOOK_PREPROCESSING}
    scored_readers = {"ciaodvd": _read_ciaodvd_interactions, "douban_movie": _read_douban_movie_interactions,
                      "douban_book": _read_douban_book_interactions}
    if dataset_name in scored_versions and (
        len(interaction_paths) != 1
        or raw_cfg.get("preprocessing_version") != scored_versions[dataset_name]
        or raw_cfg.get("interaction_merge_policy") != CIAODVD_MERGE_POLICY
        or raw_cfg.get("interaction_weight_mode") != "raw"
    ):
        raise ValueError(f"{dataset_name} requires the versioned single-file maximum-score preprocessing protocol")
    # 独立契约防止误走通用三列读取器，将标签ID当作权重或重复计算标签赋值。
    if dataset_name == "delicious" and (
        len(interaction_paths) != 1
        or raw_cfg.get("preprocessing_version") != DELICIOUS_PREPROCESSING
        or raw_cfg.get("interaction_merge_policy") != DELICIOUS_MERGE_POLICY
        or raw_cfg.get("interaction_weight_mode") != "binary"
        or config.get("preprocessing", {}).get("min_raw_interaction_score") is not None
    ):
        raise ValueError("Delicious requires versioned binary distinct bookmarks without rating filtering")
    # 单独绑定CAPRI三列签到格式，禁止误用SNAP原始五列或把时间戳作为训练权重。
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
        if dataset_name == "delicious":
            source_interactions, parsing_stats = _read_delicious_interactions(interaction_path)
            source_interaction_counts[interaction_path] = parsing_stats["source_assignment_rows"]
        elif dataset_name == "gowalla":
            source_interactions, parsing_stats = _read_gowalla_interactions(interaction_path)
            source_interaction_counts[interaction_path] = parsing_stats["source_checkin_rows"]
        elif dataset_name in scored_readers:
            source_interactions, parsing_stats = scored_readers[dataset_name](interaction_path)
            source_interaction_counts[interaction_path] = parsing_stats["source_rating_rows"]
        else:
            # 旧文本数据仍按原列号、原权重和原顺序读取，不引入去重或评分阈值。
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

    # 2. 对清洗后实体建立连续ID，保证模型embedding可直接索引。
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

    # 3. 完成交互留一划分并保存与其他数据集一致的文件结构。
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
    """兼容旧调用方保留的Flickr专用函数名。"""
    return preprocess_text_dataset(output_dir, config)


def main() -> None:
    """解析配置并执行当前文本格式数据集的预处理。"""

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
