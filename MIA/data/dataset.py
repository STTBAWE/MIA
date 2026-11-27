
from __future__ import annotations

from collections import defaultdict

import torch
from torch.utils.data import Dataset

from data.io import canonical_edge
from data.preprocess_common import leave_one_out_split_interactions


def build_interaction_history(
    interactions: list[tuple[int, int, float]],
) -> dict[int, set[int]]:


    history: dict[int, set[int]] = defaultdict(set)
    for user_id, item_id, _ in interactions:
        history[user_id].add(item_id)
    return history


class InteractionDataset(Dataset):

    def __init__(self, interactions: list[tuple[int, int, float]]) -> None:

        self.interactions = interactions

    def __len__(self) -> int:

        return len(self.interactions)

    def __getitem__(self, index: int) -> tuple[int, int, float]:

        return self.interactions[index]


class EdgeDataset(Dataset):

    def __init__(self, edges: list[tuple[int, int]], bidirectional: bool = True) -> None:

        if bidirectional:
            expanded = []
            for user_u, user_v in edges:
                expanded.append((user_u, user_v))
                expanded.append((user_v, user_u))
            self.edges = expanded
        else:
            self.edges = [canonical_edge(edge[0], edge[1]) for edge in edges]

    def __len__(self) -> int:

        return len(self.edges)

    def __getitem__(self, index: int) -> tuple[int, int]:

        return self.edges[index]


class PairDataset(Dataset):

    def __init__(self, pairs: list[tuple[int, int]], labels: list[int]) -> None:

        if len(pairs) != len(labels):
            raise ValueError("Pairs and labels must have identical lengths.")
        self.pairs = pairs
        self.labels = labels

    def __len__(self) -> int:

        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[tuple[int, int], int]:

        return self.pairs[index], self.labels[index]
