"""按训练历史 Jaccard 重构二值无向 UU 图，默认边数等于原图。"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from data.io import read_interactions_csv, read_json, read_social_edges_csv, write_json, write_social_edges_csv
from defend.common import file_sha256

IMPLEMENTATION = "jaccard_graph_edge_ratio_v2"
GRAPH_PROTOCOL = "jaccard_reconstructed_social_v1"


def validate_config(config: dict) -> None:
    """限定首版的数学定义，禁止配置把图重构变成冻结目标的后处理。"""

    cfg = config["defense"]
    if cfg.get("mode") != "jaccard_graph" or cfg.get("enabled") is not True:
        raise ValueError("jaccard_graph must be explicitly enabled")
    if cfg.get("implementation") != IMPLEMENTATION or cfg.get("target_training") is not True:
        raise ValueError(f"jaccard_graph requires {IMPLEMENTATION} and target_training=true")
    block = cfg.get("block_size", 512)
    if isinstance(block, bool) or not isinstance(block, int) or block <= 0:
        raise ValueError("jaccard_graph.block_size must be a positive integer")
    ratio = cfg.get("edge_ratio", 1.0)
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("jaccard_graph.edge_ratio must be finite and positive")


def _private_edges(path: str | Path, num_users: int) -> set[tuple[int, int]]:
    """原图只决定边数；删除自环、去重，并检查用户 ID 所属空间。"""

    edges = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            u, v = int(row["src_user_id"]), int(row["dst_user_id"])
            if not (0 <= u < num_users and 0 <= v < num_users):
                raise ValueError("Private graph contains an out-of-range user")
            if u != v:
                edges.add((min(u, v), max(u, v)))
    return edges


def build_jaccard_edges(num_users: int, num_items: int, interactions: list,
                        edge_count: int, block_size: int = 512) -> tuple[list, dict]:
    """精确维护全局前 M 对；不按每名用户截断，也不保留整张两两相似度矩阵。"""

    if num_users < 1 or num_items < 1 or not 0 <= edge_count <= num_users * (num_users - 1) // 2:
        raise ValueError("Invalid graph size or requested undirected edge count")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    rows = np.asarray([x[0] for x in interactions], dtype=np.int64)
    cols = np.asarray([x[1] for x in interactions], dtype=np.int64)
    if ((rows < 0) | (rows >= num_users)).any() or ((cols < 0) | (cols >= num_items)).any():
        raise ValueError("Training history contains an out-of-range user/item")
    matrix = csr_matrix((np.ones(len(rows), dtype=np.int64), (rows, cols)), shape=(num_users, num_items))
    matrix.sum_duplicates()
    matrix.data.fill(1)  # 历史是集合：重复交互和原权重均不改变 Jaccard。
    degree = matrix.getnnz(axis=1)
    transpose = matrix.T.tocsr()
    best_u, best_v = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    best_score = np.empty(0, dtype=np.float64)
    positive_pairs = 0
    for start in range(0, num_users, block_size):
        overlap = (matrix[start:start + block_size] @ transpose).tocoo()
        u, v = overlap.row.astype(np.int64) + start, overlap.col.astype(np.int64)
        upper = v > u  # 只处理 u<v，排除自环与双向重复。
        u, v, common = u[upper], v[upper], overlap.data[upper]
        positive_pairs += len(u)
        score = common.astype(np.float64) / (degree[u] + degree[v] - common)
        u, v, score = np.concatenate((best_u, u)), np.concatenate((best_v, v)), np.concatenate((best_score, score))
        # 同分优先较小的 (u,v)，分块大小不会改变最终集合。
        order = np.lexsort((v, u, -score))[:edge_count]
        best_u, best_v, best_score = u[order], v[order], score[order]

    selected = set(zip(best_u.tolist(), best_v.tolist()))
    zero_fill = edge_count - len(selected)
    if zero_fill:
        # 只有全部正相似度对都已选入时才会进入这里，其余对的分数均为零。
        for u in range(num_users):
            for v in range(u + 1, num_users):
                if (u, v) not in selected:
                    selected.add((u, v))
                    if len(selected) == edge_count:
                        break
            if len(selected) == edge_count:
                break
    edges = sorted(selected)
    counts = np.zeros(num_users, dtype=np.int64)
    for u, v in edges:
        counts[u] += 1
        counts[v] += 1
    return edges, dict(num_edges=len(edges), positive_jaccard_pairs=positive_pairs,
                      zero_similarity_edges_added=zero_fill, no_training_history_users=int((degree == 0).sum()),
                      isolated_users=int((counts == 0).sum()))


def load_graph(config: dict, bundle, directory: Path, *, prepare: bool = False) -> tuple[Path, list, dict]:
    """仅目标训练可生成图；发布、评价和恢复只能校验已有图及其全部来源。"""

    validate_config(config)
    train = bundle.train_interactions_path
    if not train:
        raise ValueError("jaccard_graph requires an explicit training-interactions split")
    original = _private_edges(bundle.social_edges_path, bundle.num_users)
    # 仅改变全局选边数量；取整规则固定，原图及攻击者标签均不修改。
    ratio = float(config["defense"].get("edge_ratio", 1.0))
    requested = ratio * len(original)
    if not math.isfinite(requested):
        raise ValueError("jaccard_graph.edge_ratio produces a non-finite edge count")
    edge_count = math.floor(requested)
    if edge_count > bundle.num_users * (bundle.num_users - 1) // 2:
        raise ValueError("jaccard_graph.edge_ratio requests more edges than all undirected user pairs")
    binding = dict(implementation=IMPLEMENTATION, num_users=bundle.num_users, num_items=bundle.num_items,
                   train_interactions_sha256=file_sha256(train), private_graph_sha256=file_sha256(bundle.social_edges_path),
                   original_edge_count=len(original), edge_ratio=ratio, edge_count=edge_count,
                   selection="global_top_m_desc_jaccard_then_ascending_user_ids", edge_weight="binary")
    path, manifest = directory / "social_edges.csv", directory / "manifest.json"
    if not path.exists() and not manifest.exists() and prepare:
        edges, stats = build_jaccard_edges(bundle.num_users, bundle.num_items, read_interactions_csv(train),
                                          edge_count, config["defense"].get("block_size", 512))
        stats["original_edge_overlap"] = len(set(edges) & original)
        stats["original_edge_overlap_ratio"] = stats["original_edge_overlap"] / max(1, len(original))
        write_social_edges_csv(path, edges)
        write_json(manifest, dict(binding=binding, graph_sha256=file_sha256(path), statistics=stats))
    if not path.is_file() or not manifest.is_file():
        raise FileNotFoundError("Jaccard graph is missing/incomplete; run the target stage under a new run_tag")
    saved = read_json(manifest)
    if saved.get("binding") != binding or saved.get("graph_sha256") != file_sha256(path):
        raise ValueError("Jaccard graph cache/source mismatch; use a new run_tag")
    edges = read_social_edges_csv(path)
    if len(edges) != edge_count or any(not 0 <= u < v < bundle.num_users for u, v in edges):
        raise ValueError("Jaccard graph has incompatible edge count or user IDs")
    contract = dict(mode="jaccard_graph", **binding, manifest_sha256=file_sha256(manifest))
    return path, edges, contract
