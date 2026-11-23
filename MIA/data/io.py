"""项目统一的JSON/CSV读写与无向边规范化工具。

所有阶段通过这些函数共享固定列名和排序规则，避免同一用户对因方向不同被重复统计。
写入函数会自动创建父目录，但不负责实验覆盖策略。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


def canonical_edge(user_a: int, user_b: int) -> tuple[int, int]:
    """把用户对规范为较小ID在前，并拒绝自环。"""

    if user_a == user_b:
        raise ValueError("Self-loops are not supported in canonical social edges.")
    return (user_a, user_b) if user_a < user_b else (user_b, user_a)


def ensure_parent(path: str | Path) -> None:
    """在写文件前创建父目录。"""

    Path(path).parent.mkdir(parents=True, exist_ok=True)


def write_json(path: str | Path, payload: dict) -> None:
    """以UTF-8、稳定键顺序写入便于审计的JSON。"""

    ensure_parent(path)
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def read_json(path: str | Path) -> dict:
    """以UTF-8读取JSON文件并返回字典。"""

    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_interactions_csv(path: str | Path) -> list[tuple[int, int, float]]:
    """读取标准 ``user_id,item_id,weight`` 交互文件。"""

    interactions: list[tuple[int, int, float]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            weight = float(row.get("weight", 1.0))
            interactions.append((int(row["user_id"]), int(row["item_id"]), weight))
    return interactions


def write_interactions_csv(path: str | Path, interactions: list[tuple[int, int, float]]) -> None:
    """按统一字段顺序保存用户—物品交互。"""

    ensure_parent(path)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "item_id", "weight"])
        for user_id, item_id, weight in interactions:
            writer.writerow([user_id, item_id, f"{weight:.10f}"])


def read_social_edges_csv(path: str | Path) -> list[tuple[int, int]]:
    """读取、规范并去重无向社交边。"""

    edges: list[tuple[int, int]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            edges.append(canonical_edge(int(row["src_user_id"]), int(row["dst_user_id"])))
    return sorted(set(edges))


def write_social_edges_csv(path: str | Path, edges: list[tuple[int, int]]) -> None:
    """保存重编号后的用户—用户社交边。"""

    ensure_parent(path)
    unique_edges = sorted({canonical_edge(edge[0], edge[1]) for edge in edges})
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["src_user_id", "dst_user_id"])
        for src_user_id, dst_user_id in unique_edges:
            writer.writerow([src_user_id, dst_user_id])


def read_pairs_csv(path: str | Path) -> list[tuple[int, int]]:
    """读取攻击划分中的标准无向用户对。"""

    pairs: list[tuple[int, int]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pairs.append(canonical_edge(int(row["user_id_u"]), int(row["user_id_v"])))
    return pairs


def write_pairs_csv(path: str | Path, pairs: list[tuple[int, int]]) -> None:
    """保存攻击阶段使用的用户对。"""

    ensure_parent(path)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id_u", "user_id_v"])
        for user_id_u, user_id_v in pairs:
            writer.writerow([user_id_u, user_id_v])


def read_topk_csv(path: str | Path) -> dict[int, list[int]]:
    """读取每个用户按推荐顺序排列的物品ID列表。"""

    topk: dict[int, list[int]] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            item_ids = [
                int(token)
                for token in row["item_id_list"].split(" ")
                if token.strip()
            ]
            topk[int(row["user_id"])] = item_ids
    return topk


def write_topk_csv(path: str | Path, topk: dict[int, list[int]]) -> None:
    """保存每个用户按名次排列的Top-K物品列表。"""

    ensure_parent(path)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "item_id_list"])
        for user_id in sorted(topk):
            item_id_list = " ".join(str(item_id) for item_id in topk[user_id])
            writer.writerow([user_id, item_id_list])


def write_id_map_csv(path: str | Path, values: dict[str, int], key_name: str) -> None:
    """保存原始ID到连续内部ID的映射，便于结果追溯。"""

    ensure_parent(path)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([key_name, "mapped_id"])
        for raw_id, mapped_id in sorted(values.items(), key=lambda entry: entry[1]):
            writer.writerow([raw_id, mapped_id])
