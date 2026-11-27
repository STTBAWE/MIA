
from __future__ import annotations

import torch
from torch import nn

from models.transformer import ResidualRankTransformerEncoder


class UserRepresentationEncoder(nn.Module):

    def __init__(
        self,
        embedding_dim: int,
        num_layers: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        num_rank_segments: int,
        residual_scale: float,
    ) -> None:

        super().__init__()
        if embedding_dim <= 0 or num_rank_segments <= 0:
            raise ValueError("embedding_dim and num_rank_segments must be positive")
        self.embedding_dim = int(embedding_dim)
        self.num_rank_segments = int(num_rank_segments)
        self.representation_dim = self.embedding_dim * (self.num_rank_segments + 1)
        self.rank_transformer = ResidualRankTransformerEncoder(
            embedding_dim=embedding_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            dropout=dropout,
            residual_scale=residual_scale,
        )

    def encode_rank_tokens(
        self,
        rank_tokens: torch.Tensor,
        rank_mask: torch.Tensor,
    ) -> torch.Tensor:

        if rank_tokens.shape[1] != self.num_rank_segments:
            raise ValueError(
                f"Expected {self.num_rank_segments} rank segments, got {rank_tokens.shape[1]}"
            )
        return self.rank_transformer(rank_tokens, rank_mask)

    def encode_with_tokens(
        self,
        shadow_user_embeddings: torch.Tensor,
        rank_tokens: torch.Tensor,
        rank_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:


        if (
            shadow_user_embeddings is None
            or shadow_user_embeddings.shape != (rank_tokens.shape[0], self.embedding_dim)
        ):
            raise ValueError("shadow user embeddings and rank tokens are incompatible")
        contextual_tokens = self.encode_rank_tokens(rank_tokens, rank_mask)
        user_repr = contextual_tokens.flatten(start_dim=1)
        user_repr = torch.cat([shadow_user_embeddings, user_repr], dim=-1)
        return user_repr, contextual_tokens

    def forward(
        self,
        shadow_user_embeddings: torch.Tensor,
        rank_tokens: torch.Tensor,
        rank_mask: torch.Tensor,
    ) -> torch.Tensor:

        user_repr, _ = self.encode_with_tokens(
            shadow_user_embeddings,
            rank_tokens,
            rank_mask,
        )
        return user_repr
