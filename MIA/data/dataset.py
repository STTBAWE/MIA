"""PyTorch训练数据集和交互历史构造。

推荐器使用 ``InteractionDataset``，Stage 3使用可双向展开的 ``EdgeDataset``，
Stage 4使用带0/1标签的 ``PairDataset``。本模块不负责采样或划分。
"""

from __future__ import annotations

from collections import defaultdict

import torch
from torch.utils.data import Dataset

from data.io import canonical_edge
from data.preprocess_common import leave_one_out_split_interactions


def build_interaction_history(
    interactions: list[tuple[int, int, float]],
) -> dict[int, set[int]]:
    """把交互三元组整理成“用户→已交互物品集合”，用于负物品排除。"""

    history: dict[int, set[int]] = defaultdict(set)
    for user_id, item_id, _ in interactions:
        history[user_id].add(item_id)
    return history


class InteractionDataset(Dataset):
    """向推荐器返回 ``(user,item,weight)`` 的交互数据集。"""

    def __init__(self, interactions: list[tuple[int, int, float]]) -> None:
        """保存交互三元组；数据集本身不改写或重采样输入。"""

        self.interactions = interactions

    def __len__(self) -> int:
        """返回交互样本数。"""

        return len(self.interactions)

    def __getitem__(self, index: int) -> tuple[int, int, float]:
        """返回指定位置的 ``(用户, 物品, 权重)``。"""

        return self.interactions[index]


class EdgeDataset(Dataset):
    """向Stage 3返回社交边，可将每条无向边展开成两个方向。"""

    def __init__(self, edges: list[tuple[int, int]], bidirectional: bool = True) -> None:
        """保存社交边，并可将无向边展开为两个有向训练样本。"""

        if bidirectional:
            expanded = []
            for user_u, user_v in edges:
                expanded.append((user_u, user_v))
                expanded.append((user_v, user_u))
            self.edges = expanded
        else:
            self.edges = [canonical_edge(edge[0], edge[1]) for edge in edges]

    def __len__(self) -> int:
        """返回展开或规范化后的边数量。"""

        return len(self.edges)

    def __getitem__(self, index: int) -> tuple[int, int]:
        """返回指定位置的一对用户 ID。"""

        return self.edges[index]


class PairDataset(Dataset):
    """向Stage 4返回 ``((user_u,user_v), label)`` 的关系分类数据集。"""

    def __init__(self, pairs: list[tuple[int, int]], labels: list[int]) -> None:
        """保存长度严格一致的用户对与二分类标签。"""

        if len(pairs) != len(labels):
            raise ValueError("Pairs and labels must have identical lengths.")
        self.pairs = pairs
        self.labels = labels

    def __len__(self) -> int:
        """返回关系分类样本数。"""

        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[tuple[int, int], int]:
        """返回 ``((用户u, 用户v), 0/1标签)``。"""

        return self.pairs[index], self.labels[index]
