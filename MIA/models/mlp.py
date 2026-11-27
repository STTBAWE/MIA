
from __future__ import annotations

import torch
from torch import nn


class AttackMLP(nn.Module):

    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float) -> None:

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

        return self.network(features).squeeze(-1)
