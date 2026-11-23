"""社交边的observed/validation/test划分与测试非边采样。

真实社交边先按 ``rho`` 暴露一部分作为攻击训练可见图，其余正边再划分为验证和测试。
验证、balanced、x10、x100非边从完整真实图之外采样，因此最终评估标签是确定的。
"""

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
    """使用局部随机数生成器无放回抽取指定数量元素。"""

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
    """从完整用户对空间采样唯一非边，并排除给定禁用集合。"""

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
    """完成社交关系划分、保存全部CSV并返回产物清单。

    observed边供Stage 3/4训练；val边只用于早停；三种test集合只用于最终评估。

    Args:
        edges: 清洗后的全部真实无向社交边。
        num_users: 连续内部用户总数。
        output_dir: 共享社交划分输出目录。
        rho: 真实边中可被攻击者观察的比例。
        val_ratio: 留出真实边中分配给验证集的比例。
        seed: 控制划分和非边采样的随机种子。

    Returns:
        observed、验证和三种测试比例文件组成的 ``SplitBundle``。

    Raises:
        ValueError: 比例非法或正边不足以形成所需划分。
    """

    if not 0.0 < rho < 1.0:
        raise ValueError("rho must lie in (0, 1).")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must lie in [0, 1).")

    # 1. 从全部真实边中抽取攻击者能够观察到的社交子图。
    rng = random.Random(seed)
    unique_edges = sorted({canonical_edge(edge[0], edge[1]) for edge in edges})
    observed_count = max(1, int(len(unique_edges) * rho))
    observed_edges = _sample_without_replacement(unique_edges, observed_count, rng)

    # 2. 剩余真实边严格拆成验证正边与测试正边。
    # 集合必须只构造一次；若写在列表推导式条件中，会为每条边重建整套集合，
    # 在Epinions上把本应O(E)的成员判断放大为近似O(E²)。
    observed_set = set(observed_edges)
    remaining_pos = [edge for edge in unique_edges if edge not in observed_set]
    val_count = int(len(remaining_pos) * val_ratio)
    val_pos = _sample_without_replacement(remaining_pos, val_count, rng)
    held_out_set = set(val_pos)
    test_pos = [edge for edge in remaining_pos if edge not in held_out_set]

    # 3. 评估非边排除完整真实图，保证不会把隐藏真边标为测试负样本。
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

    # 4. 保存固定划分；不同防御共享同一份文件和SHA256。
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
