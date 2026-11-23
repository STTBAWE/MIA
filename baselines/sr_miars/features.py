"""SR-MIARS 的等权平均聚合及按用户 ID 规范顺序的拼接特征。"""

from __future__ import annotations

import torch
from torch import nn

@torch.no_grad()
def aggregate_lists(topk: dict[int, list[int]], items: torch.Tensor, num_users: int,
                    k: int, batch_size: int = 512) -> torch.Tensor:
    """直接平均 Top-K 的冻结物品表示，只分块缓存用户级表示，不使用排名权重。"""

    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("SR-MIARS mean pooling requires a positive integer K")
    if items.ndim != 2 or items.shape[1] < 1 or not torch.isfinite(items).all():
        raise ValueError("Invalid shadow item embedding table")
    if num_users < 1 or set(topk) != set(range(num_users)):
        raise ValueError("Published lists must cover every contiguous user ID")
    if batch_size < 1:
        raise ValueError("Aggregation batch size must be positive")
    for user in range(num_users):
        sequence = topk[user]
        if len(sequence) != k or len(set(sequence)) != k:
            raise ValueError(f"User {user} must have exactly K distinct published items")
        if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(items) for i in sequence):
            raise ValueError(f"User {user} has an invalid published item ID")
    items = items.detach().to(device="cpu", dtype=torch.float32)
    result = torch.empty((num_users, items.shape[1]), dtype=torch.float32)
    for start in range(0, num_users, batch_size):
        stop = min(start + batch_size, num_users)
        indices = torch.tensor([topk[u] for u in range(start, stop)], dtype=torch.long)
        # 不按位置设置权重，也不对最终均值做额外归一化。
        result[start:stop] = items[indices].mean(dim=1)
    return result


class MeanPairFeatures(nn.Module):
    """只注册冻结均值；较小用户 ID 在左，特征严格为 [z_u; z_v]。"""

    def __init__(self, representations: torch.Tensor) -> None:
        super().__init__()
        if representations.ndim != 2 or not torch.isfinite(representations).all():
            raise ValueError("Invalid SR-MIARS user representations")
        self.register_buffer("representations", representations.detach())
        self.num_users, dimension = representations.shape
        self.input_dim = 2 * dimension

    def forward(self, pairs: torch.Tensor) -> torch.Tensor:
        ordered = pairs.sort(dim=1).values
        return torch.cat([self.representations[ordered[:, 0]], self.representations[ordered[:, 1]]], dim=-1)
