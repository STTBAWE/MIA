"""Ciao/Epinions等MATLAB格式数据集的统一预处理入口。

读取评分矩阵和信任矩阵，执行社交推荐联合清洗、连续ID映射以及交互leave-one-out
划分，最终生成后续Stage 1–4共享的标准CSV和 ``DatasetBundle``。
"""

from __future__ import annotations

import argparse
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


def _load_mat_matrix(path: str, key: str):
    """从.mat文件读取指定二维矩阵，并兼容SciPy稀疏矩阵。"""

    try:
        import scipy.io as scio  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "MATLAB-dataset preprocessing requires scipy. Install it with `pip install scipy`."
        ) from exc

    payload = scio.loadmat(path)
    if key not in payload:
        available_keys = sorted(name for name in payload if not name.startswith("__"))
        raise KeyError(f"Key {key!r} was not found in {path}. Available keys: {available_keys}")
    matrix = payload[key]
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    if getattr(matrix, "ndim", None) != 2:
        raise ValueError(f"Expected a 2D matrix for {key!r} in {path}, but got ndim={getattr(matrix, 'ndim', None)}.")
    return matrix


def _normalize_raw_id(value: float) -> str:
    """把MATLAB数值ID稳定转换成字符串，避免浮点显示造成映射漂移。"""

    if value != value:
        raise ValueError("NaN IDs are not supported.")
    return str(int(value)) if float(value).is_integer() else format(float(value), ".15g")


def _read_mat_interactions(config: dict) -> list[InteractionRecord]:
    """按照列配置读取用户—物品交互和可选原始评分。"""

    raw_cfg = config["raw_dataset"]
    matrix = _load_mat_matrix(raw_cfg["interactions_path"], raw_cfg.get("interactions_key", "rating"))
    user_col = int(raw_cfg.get("interactions_user_col", 0))
    item_col = int(raw_cfg.get("interactions_item_col", 1))
    weight_col = raw_cfg.get("interactions_weight_col", 3)
    interaction_weight_mode = str(raw_cfg.get("interaction_weight_mode", "raw")).lower()

    interactions: list[InteractionRecord] = []
    for row in matrix:
        user_id = _normalize_raw_id(float(row[user_col]))
        item_id = _normalize_raw_id(float(row[item_col]))
        raw_score = float(row[int(weight_col)]) if weight_col is not None else None
        if interaction_weight_mode == "binary":
            weight = 1.0
        elif raw_score is None:
            weight = 1.0
        else:
            weight = raw_score
        interactions.append((user_id, item_id, weight, raw_score))

    if not interactions:
        dataset_name = str(config["dataset"]["name"])
        raise ValueError(f"No interactions remain after reading the {dataset_name} rating matrix.")
    return interactions


def _read_mat_social_edges(config: dict) -> list[tuple[str, str]]:
    """从信任矩阵读取社交边，跳过自环。"""

    raw_cfg = config["raw_dataset"]
    dataset_name = str(config["dataset"]["name"])
    matrix = _load_mat_matrix(raw_cfg["social_edges_path"], raw_cfg.get("social_edges_key", "trustnetwork"))
    src_col = int(raw_cfg.get("social_src_col", 0))
    dst_col = int(raw_cfg.get("social_dst_col", 1))

    edges: list[tuple[str, str]] = []
    for row in matrix:
        user_u = _normalize_raw_id(float(row[src_col]))
        user_v = _normalize_raw_id(float(row[dst_col]))
        if user_u == user_v:
            continue
        edges.append((user_u, user_v))

    if not edges:
        raise ValueError(f"No social edges remain after reading the {dataset_name} trust matrix.")
    return edges


def preprocess_mat_dataset(output_dir: str, config: dict) -> DatasetBundle:
    """完成 MAT 数据集从原始矩阵到标准共享产物的全部转换。

    Args:
        output_dir: 当前共享签名下的数据输出目录。
        config: 含原始 MAT 路径、列索引、过滤阈值和 seed 的完整配置。

    Returns:
        记录连续 ID 数据、映射、统计及 train/val/test 交互路径的 ``DatasetBundle``。

    Raises:
        ValueError: 清洗后无可用用户、物品或交互。
    """

    # 1. 读取并联合清洗用户—物品交互和用户—用户社交图。
    raw_interactions = _read_mat_interactions(config)
    raw_edges = _read_mat_social_edges(config)
    cleaned_interactions, cleaned_edges, cleaning_stats = apply_social_rec_cleaning(
        raw_interactions=raw_interactions,
        raw_edges=raw_edges,
        config=config,
        dataset_supports_raw_score_filter=True,
    )

    # 2. 为保留用户和物品建立从0开始的连续内部ID。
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

    # 3. 按用户留出验证/测试物品，并保存全部标准化产物。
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


def main() -> None:
    """解析实验配置并运行当前MAT格式数据集的预处理。"""

    parser = argparse.ArgumentParser(
        description="Preprocess a MATLAB-format social recommendation dataset into standard CSV artifacts."
    )
    parser.add_argument("--config", required=True, help="Path to the main experiment config.")
    parser.add_argument("--artifact_dir", default=None, help="Optional artifact root override.")
    args = parser.parse_args()

    config = load_config(args.config)
    random.seed(config["seed"])
    dataset_name = str(config["dataset"]["name"])

    data_dir = get_data_dir(config, args.artifact_dir)
    prepared_dir = ensure_dir(Path(data_dir) / "prepared")
    logger = get_logger(f"preprocess_{dataset_name}", str(Path(data_dir) / "preprocess.log"))
    log_config(logger, config)

    bundle = preprocess_mat_dataset(prepared_dir, config)

    logger.info("Prepared dataset bundle at %s", Path(prepared_dir) / "dataset_bundle.json")
    logger.info("Users=%s Items=%s", bundle.num_users, bundle.num_items)


if __name__ == "__main__":
    main()
