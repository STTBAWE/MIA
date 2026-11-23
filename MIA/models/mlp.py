"""Stage 4关系推断分类器。

AttackMLP只消费已经构造好的用户对特征，不更新Stage 3表示。正式配置将3072维
邻居增强特征依次映射到128、64和一个二分类logit。
"""

from __future__ import annotations

import torch
from torch import nn


class AttackMLP(nn.Module):
    """由若干Linear-ReLU-Dropout块和单logit输出层组成的攻击器。"""

    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float) -> None:
        """按 ``input_dim → hidden_dims → 1`` 创建关系二分类 MLP。"""

        super().__init__()
        layers: list[nn.Module] = []
        last_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(last_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            last_dim = hidden_dim
        layers.append(nn.Linear(last_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """把 ``[B,input_dim]`` 用户对特征映射为 ``[B]`` 未归一化logit。"""

        return self.network(features).squeeze(-1)
