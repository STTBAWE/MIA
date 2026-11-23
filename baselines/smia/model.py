"""SMIA论文攻击器的可复现实现。

网络结构保持原项目的“输入维度 -> 输入维度 -> 一半维度 -> 1”，训练时返回logit，
概率阈值统一在评估代码中处理，避免旧实现把logit与0.5直接比较。
"""

from __future__ import annotations

import torch
from torch import nn


class SMIADiscriminator(nn.Module):
    """原SMIA三层MLP攻击器。"""

    def __init__(self, input_dim: int, dropout: float = 0.5) -> None:
        """构造两层隐藏映射和一个二分类输出层。

        Args:
            input_dim: 用户对特征维度，正式流程中为 ``4×用户特征维度``。
            dropout: 两个隐藏层之后使用的随机失活比例。

        Raises:
            ValueError: 输入维度不足以构造逐层减半的网络。
        """

        super().__init__()
        if input_dim <= 1:
            raise ValueError("input_dim must exceed one")
        self.input_dim = int(input_dim)
        self.network = nn.Sequential(
            nn.Linear(self.input_dim, self.input_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(float(dropout)),
            nn.Linear(self.input_dim, self.input_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(float(dropout)),
            nn.Linear(self.input_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """返回未经过sigmoid的二分类logit。"""

        return self.network(features).squeeze(-1)
