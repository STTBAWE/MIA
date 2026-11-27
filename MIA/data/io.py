
from __future__ import annotations

import csv
import json
from pathlib import Path


def canonical_edge(user_a: int, user_b: int) -> tuple[int, int]:

    if user_a == user_b:
        raise ValueError("Self-loops are not supported in canonical social edges.")
    return (user_a, user_b) if user_a < user_b else (user_b, user_a)


def ensure_parent(path: str | Path) -> None:

    Path(path).parent.mkdir(parents=True, exist_ok=True)


def write_json(path: str | Path, payload: dict) -> None:

    ensure_parent(path)
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def read_json(path: str | Path) -> dict:

    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_interactions_csv(path: str | Path) -> list[tuple[int, int, float]]:

    interactions: list[tuple[int, int, float]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            weight = float(row.get("weight", 1.0))
            interactions.append((int(row["user_id"]), int(row["item_id"]), weight))
    return interactions


def write_interactions_csv(path: str | Path, interactions: list[tuple[int, int, float]]) -> None:

    ensure_parent(path)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "item_id", "weight"])
        for user_id, item_id, weight in interactions:
            writer.writerow([user_id, item_id, f"{weight:.10f}"])


def read_social_edges_csv(path: str | Path) -> list[tuple[int, int]]:

    edges: list[tuple[int, int]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            edges.append(canonical_edge(int(row["src_user_id"]), int(row["dst_user_id"])))
    return sorted(set(edges))


def write_social_edges_csv(path: str | Path, edges: list[tuple[int, int]]) -> None:

    ensure_parent(path)
    unique_edges = sorted({canonical_edge(edge[0], edge[1]) for edge in edges})
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["src_user_id", "dst_user_id"])
        for src_user_id, dst_user_id in unique_edges:
            writer.writerow([src_user_id, dst_user_id])


def read_pairs_csv(path: str | Path) -> list[tuple[int, int]]:

    pairs: list[tuple[int, int]] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pairs.append(canonical_edge(int(row["user_id_u"]), int(row["user_id_v"])))
    return pairs


def write_pairs_csv(path: str | Path, pairs: list[tuple[int, int]]) -> None:

    ensure_parent(path)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id_u", "user_id_v"])
        for user_id_u, user_id_v in pairs:
            writer.writerow([user_id_u, user_id_v])


def read_topk_csv(path: str | Path) -> dict[int, list[int]]:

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

    ensure_parent(path)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_id", "item_id_list"])
        for user_id in sorted(topk):
            item_id_list = " ".join(str(item_id) for item_id in topk[user_id])
            writer.writerow([user_id, item_id_list])


def write_id_map_csv(path: str | Path, values: dict[str, int], key_name: str) -> None:

    ensure_parent(path)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([key_name, "mapped_id"])
        for raw_id, mapped_id in sorted(values.items(), key=lambda entry: entry[1]):
            writer.writerow([raw_id, mapped_id])
