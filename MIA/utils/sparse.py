
from __future__ import annotations

import torch


def build_ui_matrices(
    num_users: int,
    num_items: int,
    interactions: list[tuple[int, int, float]],
    device: torch.device,
    binary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:


    if not interactions:
        raise ValueError("At least one interaction is required to build the UI graph.")

    user_rows: list[int] = []
    item_cols: list[int] = []
    values: list[float] = []
    for user_id, item_id, weight in interactions:
        user_rows.append(user_id)
        item_cols.append(item_id)
        values.append(weight)

    indices = torch.tensor([user_rows, item_cols], dtype=torch.long, device=device)
    values_tensor = torch.tensor(values, dtype=torch.float32, device=device)
    user_item = torch.sparse_coo_tensor(indices, values_tensor, (num_users, num_items)).coalesce()
    if binary:
        user_item = torch.sparse_coo_tensor(
            user_item.indices(),
            torch.ones_like(user_item.values()),
            user_item.size(),
        ).coalesce()

    indices = user_item.indices()
    values_tensor = user_item.values()

    user_degree = torch.sparse.sum(user_item, dim=1).to_dense().clamp_min(1e-12)
    item_degree = torch.sparse.sum(user_item, dim=0).to_dense().clamp_min(1e-12)

    normalized_values_u = values_tensor / user_degree[indices[0]]
    normalized_values_i = values_tensor / item_degree[indices[1]]

    user_to_item = torch.sparse_coo_tensor(
        indices,
        normalized_values_u,
        (num_users, num_items),
    ).coalesce()
    item_to_user = torch.sparse_coo_tensor(
        torch.stack([indices[1], indices[0]], dim=0),
        normalized_values_i,
        (num_items, num_users),
    ).coalesce()
    return user_to_item, item_to_user


def build_recommender_matrices(
    backbone_name: str,
    num_users: int,
    num_items: int,
    interactions: list[tuple[int, int, float]],
    social_edges: list[tuple[int, int]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    is_design = str(backbone_name).lower() == "design"
    user_to_item, item_to_user = build_ui_matrices(
        num_users,
        num_items,
        interactions,
        device=device,
        binary=is_design,
    )
    social_matrix = build_social_matrix(
        num_users,
        social_edges,
        device=device,
        add_self_loops=not is_design,
    )
    return user_to_item, item_to_user, social_matrix


def build_social_matrix(
    num_users: int,
    edges: list[tuple[int, int]],
    device: torch.device,
    add_self_loops: bool = True,
) -> torch.Tensor:

    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []

    for user_u, user_v in edges:
        rows.extend([user_u, user_v])
        cols.extend([user_v, user_u])
        values.extend([1.0, 1.0])

    if add_self_loops:
        for user_id in range(num_users):
            rows.append(user_id)
            cols.append(user_id)
            values.append(1.0)

    indices = torch.tensor([rows, cols], dtype=torch.long, device=device)
    values_tensor = torch.tensor(values, dtype=torch.float32, device=device)
    adjacency = torch.sparse_coo_tensor(indices, values_tensor, (num_users, num_users)).coalesce()
    degree = torch.sparse.sum(adjacency, dim=1).to_dense().clamp_min(1e-12)
    normalized_values = adjacency.values() / degree[adjacency.indices()[0]]
    return torch.sparse_coo_tensor(
        adjacency.indices(),
        normalized_values,
        adjacency.size(),
    ).coalesce()
