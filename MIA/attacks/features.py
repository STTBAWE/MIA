

from __future__ import annotations

from dataclasses import dataclass

import torch


ATTACK_FEATURE_MODES = {"legacy", "neighbor_aug", "neighbor_only"}


@dataclass(slots=True)
class ObservedNeighborContext:


    num_users: int
    directed_edge_keys: torch.Tensor
    neighbor_sums: torch.Tensor
    neighbor_counts: torch.Tensor


def validate_feature_mode(feature_mode: str) -> None:


    if feature_mode not in ATTACK_FEATURE_MODES:
        supported = ", ".join(sorted(ATTACK_FEATURE_MODES))
        raise ValueError(f"Unsupported attack feature mode '{feature_mode}'. Expected: {supported}.")


def get_attack_input_dim(representation_dim: int, feature_mode: str) -> int:


    validate_feature_mode(feature_mode)
    if representation_dim <= 0:
        raise ValueError("representation_dim must be positive")
    return representation_dim * (8 if feature_mode == "neighbor_aug" else 4)


def build_pair_features(left_repr: torch.Tensor, right_repr: torch.Tensor) -> torch.Tensor:


    return torch.cat(
        [left_repr, right_repr, torch.abs(left_repr - right_repr), left_repr * right_repr],
        dim=-1,
    )


def build_symmetric_pair_features(
    user_representations: torch.Tensor,
    left_ids: torch.Tensor,
    right_ids: torch.Tensor,
) -> torch.Tensor:

    left_repr = user_representations[left_ids]
    right_repr = user_representations[right_ids]
    return torch.cat([torch.abs(left_repr - right_repr), left_repr * right_repr], dim=-1)


def build_observed_neighbor_context(
    user_representations: torch.Tensor,
    observed_edges: list[tuple[int, int]],
) -> ObservedNeighborContext:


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
    rows: list[int] = []
    cols: list[int] = []
    for left, right in observed_edges:
        if not 0 <= left < num_users or not 0 <= right < num_users or left == right:
            raise ValueError("observed edge contains invalid user ids")
        rows.extend((left, right))
        cols.extend((right, left))
    row_ids = torch.tensor(rows, dtype=torch.long, device=device)
    col_ids = torch.tensor(cols, dtype=torch.long, device=device)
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


    left_repr = user_representations[left_ids]
    right_repr = user_representations[right_ids]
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
