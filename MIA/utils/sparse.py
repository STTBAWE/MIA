"""构造DESIGN和DiffNet++使用的稀疏用户—物品及用户—用户传播矩阵。

DESIGN使用二值、行归一化二部图且社交图不显式加self-loop；DiffNet++保留交互权重
并在社交图增加self-loop。两种骨干的差异集中在本模块，防止训练入口误建图。
"""

from __future__ import annotations

import torch


def build_ui_matrices(
    num_users: int,
    num_items: int,
    interactions: list[tuple[int, int, float]],
    device: torch.device,
    binary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """建立行归一化 ``U→I`` 和 ``I→U`` 稀疏传播矩阵。

    Args:
        num_users/num_items: 连续内部用户和物品规模。
        interactions: ``(user,item,weight)`` 训练交互。
        device: 稀疏矩阵所在设备。
        binary: 是否忽略原权重并将所有存在边置为 1。

    Returns:
        用户到物品 ``[U,I]`` 与物品到用户 ``[I,U]`` 稀疏传播矩阵。

    Raises:
        ValueError: 没有任何训练交互。
    """

    # 1. 把交互三元组转为 ``[U,I]`` COO 稀疏矩阵。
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
    # 2. DESIGN 只关心是否交互，因此可将重复累计后的权重统一为 1。
    if binary:
        user_item = torch.sparse_coo_tensor(
            user_item.indices(),
            torch.ones_like(user_item.values()),
            user_item.size(),
        ).coalesce()

    indices = user_item.indices()
    values_tensor = user_item.values()

    # 3. 分别按用户行和物品列归一化，得到两个传播方向的消息平均算子。
    user_degree = torch.sparse.sum(user_item, dim=1).to_dense().clamp_min(1e-12)
    item_degree = torch.sparse.sum(user_item, dim=0).to_dense().clamp_min(1e-12)

    normalized_values_u = values_tensor / user_degree[indices[0]]
    normalized_values_i = values_tensor / item_degree[indices[1]]

    # 4. 返回 ``[U,I]`` 与 ``[I,U]`` 稀疏矩阵，数值和梯度语义保持一致。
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
    """按骨干语义统一返回用户—物品双向矩阵和社交矩阵。"""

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
    """把无向社交边展开为双向COO，可选self-loop后按行归一化。"""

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
