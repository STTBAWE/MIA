
from __future__ import annotations

import torch
from torch import nn


class ResidualRankTransformerEncoder(nn.Module):

    def __init__(
        self,
        embedding_dim: int,
        num_layers: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        residual_scale: float,
    ) -> None:

        super().__init__()
        if residual_scale < 0.0:
            raise ValueError("residual_scale must be non-negative")
        self.embedding_dim = int(embedding_dim)
        self.residual_scale = float(residual_scale)
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(embedding_dim)

    def forward(self, rank_tokens: torch.Tensor, rank_mask: torch.Tensor) -> torch.Tensor:

        if rank_tokens.ndim != 3 or rank_tokens.shape[-1] != self.embedding_dim:
            raise ValueError("rank_tokens must have shape [B, S, embedding_dim]")
        if rank_mask.shape != rank_tokens.shape[:2]:
            raise ValueError("rank_mask must have shape [B, S]")

        output = torch.zeros_like(rank_tokens)
        valid_rows = rank_mask.bool().any(dim=1)
        if valid_rows.any():
            valid_tokens = rank_tokens[valid_rows]
            valid_mask = rank_mask[valid_rows].bool()
            contextual = self.encoder(
                valid_tokens,
                src_key_padding_mask=~valid_mask,
            )
            contextual = self.output_norm(contextual)
            contextualized = valid_tokens + self.residual_scale * contextual
            contextualized = contextualized * valid_mask.unsqueeze(-1).to(contextualized.dtype)
            output[valid_rows] = contextualized
        return output
