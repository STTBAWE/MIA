"""Stage 4关系对的特征构造。

基础特征由左右用户表示、绝对差和逐元素乘积组成；正式攻击还拼接双方
observed邻居均值的同类特征，共得到 ``8×用户表示维度``。邻接成员查询采用
排序边键而非 ``[N,N]`` 稠密矩阵，避免大图上的平方级显存。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


ATTACK_FEATURE_MODES = {"legacy", "neighbor_aug", "neighbor_only"}


@dataclass(slots=True)
class ObservedNeighborContext:
    """缓存observed图的边键、邻居表示和与度数，供批量邻居增强使用。"""

    num_users: int
    directed_edge_keys: torch.Tensor
    neighbor_sums: torch.Tensor
    neighbor_counts: torch.Tensor


def validate_feature_mode(feature_mode: str) -> None:
    """拒绝未知的pair feature模式。"""

    if feature_mode not in ATTACK_FEATURE_MODES:
        supported = ", ".join(sorted(ATTACK_FEATURE_MODES))
        raise ValueError(f"Unsupported attack feature mode '{feature_mode}'. Expected: {supported}.")


def get_attack_input_dim(representation_dim: int, feature_mode: str) -> int:
    """根据基础/邻居增强模式计算AttackMLP输入维度。"""

    validate_feature_mode(feature_mode)
    if representation_dim <= 0:
        raise ValueError("representation_dim must be positive")
    return representation_dim * (8 if feature_mode == "neighbor_aug" else 4)


def build_pair_features(left_repr: torch.Tensor, right_repr: torch.Tensor) -> torch.Tensor:
    """拼接 ``[左; 右; |左-右|; 左⊙右]`` 四部分有序关系特征。"""

    return torch.cat(
        [left_repr, right_repr, torch.abs(left_repr - right_repr), left_repr * right_repr],
        dim=-1,
    )


def build_symmetric_pair_features(
    user_representations: torch.Tensor,
    left_ids: torch.Tensor,
    right_ids: torch.Tensor,
) -> torch.Tensor:
    """构造 ``[|左-右|; 左⊙右]``，供独立论文基线使用的对称特征。"""
    left_repr = user_representations[left_ids]
    right_repr = user_representations[right_ids]
    return torch.cat([torch.abs(left_repr - right_repr), left_repr * right_repr], dim=-1)


def build_observed_neighbor_context(
    user_representations: torch.Tensor,
    observed_edges: list[tuple[int, int]],
) -> ObservedNeighborContext:
    """从 observed 边预计算每个用户的邻居表示和、邻居数和有向边键。

    Args:
        user_representations: 冻结用户表示，形状 ``[U,D]``。
        observed_edges: 攻击者训练阶段可见的无向社交边。

    Returns:
        邻居和 ``[U,D]``、邻居数 ``[U]`` 及有序有向边键组成的缓存。

    Raises:
        ValueError: observed 边含自环或越界用户 ID。
    """

    # 1. 分配每个用户的邻居表示和与度数；空图直接返回同结构零缓存。
    num_users, representation_dim = user_representations.shape
    device = user_representations.device
    dtype = user_representations.dtype
    neighbor_sums = torch.zeros((num_users, representation_dim), dtype=dtype, device=device)
    neighbor_counts = torch.zeros(num_users, dtype=dtype, device=device)
    if not observed_edges:
        return ObservedNeighborContext(
            num_users=num_users,
            directed_edge_keys=torch.empty(0, dtype=torch.long, device=device),
            neighbor_sums=neighbor_sums,
            neighbor_counts=neighbor_counts,
        )
    # 2. 将每条无向 observed 边展开为两个方向，便于一次 index_add 聚合。
    rows: list[int] = []
    cols: list[int] = []
    for left, right in observed_edges:
        if not 0 <= left < num_users or not 0 <= right < num_users or left == right:
            raise ValueError("observed edge contains invalid user ids")
        rows.extend((left, right))
        cols.extend((right, left))
    row_ids = torch.tensor(rows, dtype=torch.long, device=device)
    col_ids = torch.tensor(cols, dtype=torch.long, device=device)
    # 3. 预计算邻居和与有向边键，后续每个 batch 不再遍历整张图。
    neighbor_sums.index_add_(0, row_ids, user_representations[col_ids])
    neighbor_counts.index_add_(0, row_ids, torch.ones_like(row_ids, dtype=dtype))
    directed_edge_keys = torch.unique(row_ids * num_users + col_ids, sorted=True)
    return ObservedNeighborContext(
        num_users=num_users,
        directed_edge_keys=directed_edge_keys,
        neighbor_sums=neighbor_sums,
        neighbor_counts=neighbor_counts,
    )


def _contains_observed_edges(
    context: ObservedNeighborContext,
    left_ids: torch.Tensor,
    right_ids: torch.Tensor,
) -> torch.Tensor:
    """利用二分查找判断批量用户对是否属于observed图。"""

    keys = context.directed_edge_keys
    if keys.numel() == 0:
        return torch.zeros_like(left_ids, dtype=torch.bool)
    queries = left_ids * context.num_users + right_ids
    indices = torch.searchsorted(keys, queries)
    in_bounds = indices < keys.numel()
    safe_indices = indices.clamp(max=keys.numel() - 1)
    return in_bounds & (keys[safe_indices] == queries)


def build_neighbor_augmented_features(
    user_representations: torch.Tensor,
    left_ids: torch.Tensor,
    right_ids: torch.Tensor,
    neighbor_context: ObservedNeighborContext,
    *,
    include_user_pair: bool = True,
) -> torch.Tensor:
    """构造邻居配对特征，并按需拼接候选用户自身的配对特征。

    对候选对 ``(u,v)``，计算邻居均值时若二者本来是observed邻居，会互相排除，
    防止把“该边是否存在”直接作为泄漏标签塞进特征。

    Args:
        user_representations: 冻结用户表示 ``[U,D]``。
        left_ids: batch 左端用户 ID，形状 ``[B]``。
        right_ids: batch 右端用户 ID，形状 ``[B]``。
        neighbor_context: 仅由 observed 图预计算的邻居缓存。
        include_user_pair: 消融时关闭，输出与完整版相同的邻居四部分。

    Returns:
        正式特征 ``[B,8D]`` 或仅邻居特征 ``[B,4D]``。
    """

    # 即使只保留邻居特征，仍需取双方表示以扣除 observed 候选边。
    left_repr = user_representations[left_ids]
    right_repr = user_representations[right_ids]
    # 2. 若候选本身是 observed 边，从双方邻居统计中互相扣除，阻断标签直通。
    exclude_left = _contains_observed_edges(neighbor_context, left_ids, right_ids).to(
        user_representations.dtype
    )
    exclude_right = _contains_observed_edges(neighbor_context, right_ids, left_ids).to(
        user_representations.dtype
    )
    left_sums = neighbor_context.neighbor_sums[left_ids] - exclude_left.unsqueeze(-1) * right_repr
    right_sums = neighbor_context.neighbor_sums[right_ids] - exclude_right.unsqueeze(-1) * left_repr
    left_counts = neighbor_context.neighbor_counts[left_ids] - exclude_left
    right_counts = neighbor_context.neighbor_counts[right_ids] - exclude_right
    # 3. 得到排除候选对后的邻居均值；无剩余邻居时使用零向量。
    left_neighbor = torch.where(
        (left_counts > 0).unsqueeze(-1),
        left_sums / left_counts.clamp_min(1).unsqueeze(-1),
        torch.zeros_like(left_sums),
    )
    right_neighbor = torch.where(
        (right_counts > 0).unsqueeze(-1),
        right_sums / right_counts.clamp_min(1).unsqueeze(-1),
        torch.zeros_like(right_sums),
    )
    neighbor_features = build_pair_features(left_neighbor, right_neighbor)
    if not include_user_pair:
        return neighbor_features
    return torch.cat([build_pair_features(left_repr, right_repr), neighbor_features], dim=-1)


def build_attack_features(
    user_representations: torch.Tensor,
    left_ids: torch.Tensor,
    right_ids: torch.Tensor,
    feature_mode: str,
    neighbor_context: ObservedNeighborContext | None = None,
) -> torch.Tensor:
    """统一分发仅用户、用户和邻居、仅邻居三种特征。"""

    validate_feature_mode(feature_mode)
    if feature_mode == "legacy":
        return build_pair_features(user_representations[left_ids], user_representations[right_ids])
    if neighbor_context is None:
        raise ValueError(f"ObservedNeighborContext is required for {feature_mode}")
    return build_neighbor_augmented_features(
        user_representations,
        left_ids,
        right_ids,
        neighbor_context,
        include_user_pair=feature_mode == "neighbor_aug",
    )
