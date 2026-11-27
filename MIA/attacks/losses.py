
from __future__ import annotations

import torch
from torch.nn import functional as F


def relation_contrastive_loss(
    anchor_repr: torch.Tensor,
    positive_repr: torch.Tensor,
    negative_repr: torch.Tensor,
    temperature: float,
) -> torch.Tensor:

    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if anchor_repr.shape != positive_repr.shape:
        raise ValueError("anchor_repr and positive_repr must have identical shapes")
    if negative_repr.ndim != 3 or negative_repr.shape[0] != anchor_repr.shape[0]:
        raise ValueError("negative_repr must have shape [B, N, D]")
    if negative_repr.shape[-1] != anchor_repr.shape[-1]:
        raise ValueError("negative representation dimension does not match anchors")
    positive_logits = F.cosine_similarity(anchor_repr, positive_repr, dim=-1) / temperature
    negative_logits = F.cosine_similarity(
        anchor_repr.unsqueeze(1), negative_repr, dim=-1
    ) / temperature
    logits = torch.cat([positive_logits.unsqueeze(1), negative_logits], dim=1)
    labels = torch.zeros(anchor_repr.shape[0], dtype=torch.long, device=anchor_repr.device)
    return F.cross_entropy(logits, labels)
