"""Stage 3最终用户表示编码器。

输入由冻结的64维影子用户embedding和五个64维排名段token组成。Transformer只更新
五个token，随后直接拼接 ``[shadow_user; H1;...;H5]`` 得到384维表示；没有CLS、
FusionMLP或跨部分压缩，因此各信息通道可被Stage 4直接使用。
"""

from __future__ import annotations

import torch
from torch import nn

from models.transformer import ResidualRankTransformerEncoder


class UserRepresentationEncoder(nn.Module):
    """以“冻结影子用户表示+残差上下文化排名token”构造用户表示。"""

    def __init__(
        self,
        embedding_dim: int,
        num_layers: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        num_rank_segments: int,
        residual_scale: float,
        *,
        include_shadow_user: bool = True,
    ) -> None:
        """创建排名Transformer并计算最终拼接维度。"""

        super().__init__()
        if embedding_dim <= 0 or num_rank_segments <= 0:
            raise ValueError("embedding_dim and num_rank_segments must be positive")
        self.embedding_dim = int(embedding_dim)
        self.num_rank_segments = int(num_rank_segments)
        self.include_shadow_user = include_shadow_user
        self.representation_dim = self.embedding_dim * (self.num_rank_segments + int(include_shadow_user))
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
        """验证段数后，将排名token送入残差Transformer。"""

        if rank_tokens.shape[1] != self.num_rank_segments:
            raise ValueError(
                f"Expected {self.num_rank_segments} rank segments, got {rank_tokens.shape[1]}"
            )
        return self.rank_transformer(rank_tokens, rank_mask)

    def encode_with_tokens(
        self,
        shadow_user_embeddings: torch.Tensor | None,
        rank_tokens: torch.Tensor,
        rank_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """返回用户表示及五个上下文化token。

        影子用户和预计算排名token由调用方detach，梯度只更新本编码器的Transformer。
        """

        if self.include_shadow_user and (
            shadow_user_embeddings is None
            or shadow_user_embeddings.shape != (rank_tokens.shape[0], self.embedding_dim)
        ):
            raise ValueError("shadow user embeddings and rank tokens are incompatible")
        contextual_tokens = self.encode_rank_tokens(rank_tokens, rank_mask)
        user_repr = contextual_tokens.flatten(start_dim=1)
        # 消融时直接输出五段表示，InfoNCE 和分类器使用同一表示。
        if self.include_shadow_user:
            user_repr = torch.cat([shadow_user_embeddings, user_repr], dim=-1)
        return user_repr, contextual_tokens

    def forward(
        self,
        shadow_user_embeddings: torch.Tensor | None,
        rank_tokens: torch.Tensor,
        rank_mask: torch.Tensor,
    ) -> torch.Tensor:
        """训练和缓存生成使用的标准前向接口，只返回最终用户表示。"""

        user_repr, _ = self.encode_with_tokens(
            shadow_user_embeddings,
            rank_tokens,
            rank_mask,
        )
        return user_repr
