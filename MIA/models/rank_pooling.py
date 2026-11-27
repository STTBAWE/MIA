

from __future__ import annotations

import torch


def build_log_rank_weights(
    sequence_length: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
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
    weights = build_log_rank_weights(
        sequence_length,
        device=ranked_item_embeddings.device,
        dtype=ranked_item_embeddings.dtype,
    ).view(1, sequence_length, 1)
    valid = item_mask.to(dtype=ranked_item_embeddings.dtype).unsqueeze(-1)
    weighted = ranked_item_embeddings * weights * valid
    weighted = weighted.reshape(batch_size, num_segments, segment_width, embedding_dim)
    segment_weights = (weights * valid).reshape(
        batch_size, num_segments, segment_width, 1
    )
    denominator = segment_weights.sum(dim=2)
    segment_mask = denominator.squeeze(-1) > 0
    pooled = weighted.sum(dim=2) / denominator.clamp_min(
        torch.finfo(ranked_item_embeddings.dtype).eps
    )
    pooled = pooled * segment_mask.unsqueeze(-1).to(pooled.dtype)
    return pooled, segment_mask
