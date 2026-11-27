

from __future__ import annotations

import torch
from torch import nn


class SMIADiscriminator(nn.Module):


    def __init__(self, input_dim: int, dropout: float = 0.5) -> None:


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


        return self.network(features).squeeze(-1)
