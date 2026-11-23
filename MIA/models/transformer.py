"""Stage 3排名token的残差Transformer。

Transformer只在五个排名区间之间交换上下文，不使用CLS，也不把五个token压缩成单向量。
输出保持 ``[B,5,64]``，并通过 ``原token + 0.1×上下文化结果`` 保留原始排名信号。
"""

from __future__ import annotations

import torch
from torch import nn


class ResidualRankTransformerEncoder(nn.Module):
    """上下文化固定排名token，同时通过小残差保留未经训练的稳定信息。"""

    def __init__(
        self,
        embedding_dim: int,
        num_layers: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        residual_scale: float,
    ) -> None:
        """建立Pre-LN TransformerEncoder和输出归一化层。"""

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
        """仅编码含有效段的用户，并将空段和空用户输出保持为零。"""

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
            # 残差系数限制Transformer改变量，避免训练破坏原始固定分段表示。
            contextualized = valid_tokens + self.residual_scale * contextual
            contextualized = contextualized * valid_mask.unsqueeze(-1).to(contextualized.dtype)
            output[valid_rows] = contextualized
        return output
