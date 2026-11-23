"""Stage 3固定排名分段池化。

将目标推荐器Top-K列表按顺序切成固定数量的连续等宽区间，每段得到一个64维token。
正式方法使用全局 ``1/log2(rank+1)`` 折扣；均匀池化仅供正式消融。padding不会进入分母。
"""

from __future__ import annotations

import torch


def build_log_rank_weights(
    sequence_length: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """为从1开始的全局名次生成固定折扣 ``1/log2(rank+1)``。"""
    if sequence_length < 0:
        raise ValueError("sequence_length must be non-negative")
    if sequence_length == 0:
        return torch.empty(0, device=device, dtype=dtype)
    ranks = torch.arange(1, sequence_length + 1, device=device, dtype=dtype)
    return torch.reciprocal(torch.log2(ranks + 1.0))


def pool_fixed_rank_segments(
    ranked_item_embeddings: torch.Tensor,
    item_mask: torch.Tensor,
    *,
    num_segments: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """使用全局对数排名权重池化等宽连续区间。

    输入为 ``[B,K,D]``，K必须能被段数整除；输出 ``[B,S,D]`` 和 ``[B,S]``
    有效段mask。短列表padding被忽略，完全为空的后段保持零向量。

    Args:
        ranked_item_embeddings: 保留目标排名顺序的物品表示 ``[B,K,D]``。
        item_mask: 指示真实推荐位置的布尔张量 ``[B,K]``。
        num_segments: 固定连续排名段数，正式方法为 5。

    Returns:
        对数折扣池化 token ``[B,S,D]`` 与有效段 mask ``[B,S]``。

    Raises:
        ValueError: 输入形状不符或 K 不能被段数整除。
    """
    # 1. 校验 ``[B,K,D]``、mask 和 K 可整分为固定段数。
    if ranked_item_embeddings.ndim != 3:
        raise ValueError("ranked_item_embeddings must have shape [B, K, D]")
    batch_size, sequence_length, embedding_dim = ranked_item_embeddings.shape
    if item_mask.shape != (batch_size, sequence_length):
        raise ValueError("item_mask must have shape [B, K]")
    if num_segments <= 0:
        raise ValueError("num_segments must be positive")
    if sequence_length <= 0 or sequence_length % num_segments != 0:
        raise ValueError("sequence length must be positive and divisible by num_segments")

    # 2. 根据全局名次生成对数折扣；同一段内靠前物品仍有更高权重。
    segment_width = sequence_length // num_segments
    weights = build_log_rank_weights(
        sequence_length,
        device=ranked_item_embeddings.device,
        dtype=ranked_item_embeddings.dtype,
    ).view(1, sequence_length, 1)
    valid = item_mask.to(dtype=ranked_item_embeddings.dtype).unsqueeze(-1)
    # 3. padding 同时从分子和分母移除，再重排为 ``[B,S,W,D]``。
    weighted = ranked_item_embeddings * weights * valid
    weighted = weighted.reshape(batch_size, num_segments, segment_width, embedding_dim)
    segment_weights = (weights * valid).reshape(
        batch_size, num_segments, segment_width, 1
    )
    denominator = segment_weights.sum(dim=2)
    segment_mask = denominator.squeeze(-1) > 0
    # 4. 每段归一化池化；完全为空的段显式保持零向量并返回有效 mask。
    pooled = weighted.sum(dim=2) / denominator.clamp_min(
        torch.finfo(ranked_item_embeddings.dtype).eps
    )
    pooled = pooled * segment_mask.unsqueeze(-1).to(pooled.dtype)
    return pooled, segment_mask


def pool_uniform_rank_segments(
    ranked_item_embeddings: torch.Tensor,
    item_mask: torch.Tensor,
    *,
    num_segments: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """用等权平均池化相同排名区间，仅改变段内权重以支持消融。"""
    if ranked_item_embeddings.ndim != 3:
        raise ValueError("ranked_item_embeddings must have shape [B, K, D]")
    batch_size, sequence_length, embedding_dim = ranked_item_embeddings.shape
    if item_mask.shape != (batch_size, sequence_length):
        raise ValueError("item_mask must have shape [B, K]")
    if num_segments <= 0:
        raise ValueError("num_segments must be positive")
    if sequence_length <= 0 or sequence_length % num_segments != 0:
        raise ValueError("sequence length must be positive and divisible by num_segments")

    segment_width = sequence_length // num_segments
    valid = item_mask.to(dtype=ranked_item_embeddings.dtype).unsqueeze(-1)
    weighted = (ranked_item_embeddings * valid).reshape(
        batch_size, num_segments, segment_width, embedding_dim
    )
    segment_weights = valid.reshape(batch_size, num_segments, segment_width, 1)
    denominator = segment_weights.sum(dim=2)
    segment_mask = denominator.squeeze(-1) > 0
    pooled = weighted.sum(dim=2) / denominator.clamp_min(
        torch.finfo(ranked_item_embeddings.dtype).eps
    )
    pooled = pooled * segment_mask.unsqueeze(-1).to(pooled.dtype)
    return pooled, segment_mask
