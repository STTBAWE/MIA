
from __future__ import annotations

import random
from pathlib import Path

from data.bundle import SplitBundle
from data.io import canonical_edge, write_json, write_pairs_csv


def _sample_without_replacement(
    values: list[tuple[int, int]],
    sample_size: int,
    rng: random.Random,
) -> list[tuple[int, int]]:

    if sample_size <= 0:
        return []
    if sample_size > len(values):
        raise ValueError(
            f"Requested sample size {sample_size} exceeds candidate pool size {len(values)}."
        )
    copied = list(values)
    rng.shuffle(copied)
    return copied[:sample_size]


def sample_non_edges(
    num_users: int,
    forbidden_edges: set[tuple[int, int]],
    sample_size: int,
    rng: random.Random,
) -> list[tuple[int, int]]:

    max_possible = (num_users * (num_users - 1) // 2) - len(forbidden_edges)
    sample_size = min(sample_size, max_possible)
    samples: set[tuple[int, int]] = set()
    max_attempts = max(sample_size * 50, 1000)
    attempts = 0
    while len(samples) < sample_size:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                "Failed to sample enough non-edges. "
                "Increase candidate space or reduce requested sample size."
            )
        user_u = rng.randrange(num_users)
        user_v = rng.randrange(num_users)
        if user_u == user_v:
            continue
        edge = canonical_edge(user_u, user_v)
        if edge in forbidden_edges or edge in samples:
            continue
        samples.add(edge)
    return sorted(samples)


def split_social_edges(
    edges: list[tuple[int, int]],
    num_users: int,
    output_dir: str | Path,
    rho: float,
    val_ratio: float,
    seed: int,
) -> SplitBundle:


    if not 0.0 < rho < 1.0:
        raise ValueError("rho must lie in (0, 1).")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must lie in [0, 1).")

    rng = random.Random(seed)
    unique_edges = sorted({canonical_edge(edge[0], edge[1]) for edge in edges})
    observed_count = max(1, int(len(unique_edges) * rho))
    observed_edges = _sample_without_replacement(unique_edges, observed_count, rng)

    observed_set = set(observed_edges)
    remaining_pos = [edge for edge in unique_edges if edge not in observed_set]
    val_count = int(len(remaining_pos) * val_ratio)
    val_pos = _sample_without_replacement(remaining_pos, val_count, rng)
    held_out_set = set(val_pos)
    test_pos = [edge for edge in remaining_pos if edge not in held_out_set]

    full_edge_set = set(unique_edges)
    val_neg = sample_non_edges(num_users, full_edge_set, max(1, len(val_pos)), rng)
    test_neg_balanced = sample_non_edges(
        num_users,
        full_edge_set.union(set(val_neg)),
        max(1, len(test_pos)),
        rng,
    )
    test_neg_x10 = sample_non_edges(
        num_users,
        full_edge_set.union(set(val_neg)).union(set(test_neg_balanced)),
        max(1, len(test_pos) * 10),
        rng,
    )
    test_neg_x100 = sample_non_edges(
        num_users,
        full_edge_set.union(set(val_neg)).union(set(test_neg_balanced)).union(set(test_neg_x10)),
        max(1, len(test_pos) * 100),
        rng,
    )

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    split_bundle = SplitBundle(
        root_dir=str(output_root),
        observed_edges_path=str(output_root / "observed_edges.csv"),
        val_pos_path=str(output_root / "val_pos.csv"),
        val_neg_path=str(output_root / "val_neg.csv"),
        test_pos_path=str(output_root / "test_pos.csv"),
        test_neg_balanced_path=str(output_root / "test_neg_balanced.csv"),
        test_neg_x10_path=str(output_root / "test_neg_x10.csv"),
        test_neg_x100_path=str(output_root / "test_neg_x100.csv"),
        manifest_path=str(output_root / "split_manifest.json"),
    )

    write_pairs_csv(split_bundle.observed_edges_path, observed_edges)
    write_pairs_csv(split_bundle.val_pos_path, val_pos)
    write_pairs_csv(split_bundle.val_neg_path, val_neg)
    write_pairs_csv(split_bundle.test_pos_path, test_pos)
    write_pairs_csv(split_bundle.test_neg_balanced_path, test_neg_balanced)
    write_pairs_csv(split_bundle.test_neg_x10_path, test_neg_x10)
    write_pairs_csv(split_bundle.test_neg_x100_path, test_neg_x100)
    write_json(
        split_bundle.manifest_path,
        {
            "seed": seed,
            "rho": rho,
            "val_ratio": val_ratio,
            "num_users": num_users,
            "num_edges_total": len(unique_edges),
            "num_observed_edges": len(observed_edges),
            "num_val_pos": len(val_pos),
            "num_val_neg": len(val_neg),
            "num_test_pos": len(test_pos),
            "num_test_neg_balanced": len(test_neg_balanced),
            "num_test_neg_x10": len(test_neg_x10),
            "num_test_neg_x100": len(test_neg_x100),
            "paths": split_bundle.to_dict(),
        },
    )
    return split_bundle
