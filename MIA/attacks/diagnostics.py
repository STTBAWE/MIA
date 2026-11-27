
from __future__ import annotations

import torch
from torch.nn import functional as F


@torch.inference_mode()
def representation_diagnostics(
    representation: torch.Tensor,
    *,
    seed: int,
    pair_samples: int = 20_000,
) -> dict[str, float | bool]:


    if representation.ndim != 2 or representation.shape[0] < 2:
        raise ValueError("representation must have shape [N, D] with N >= 2")
    values = representation.detach().cpu().float()
    if not torch.isfinite(values).all():
        raise FloatingPointError("representation contains NaN or Inf")
    norms = values.norm(dim=1)
    dimension_std = values.std(dim=0, unbiased=False)
    generator = torch.Generator().manual_seed(int(seed))
    count = min(int(pair_samples), max(1, values.shape[0] * 4))
    left = torch.randint(values.shape[0], (count,), generator=generator)
    right = torch.randint(values.shape[0] - 1, (count,), generator=generator)
    right = right + (right >= left).long()
    cosine = F.cosine_similarity(values[left], values[right], dim=-1)
    cosine_mean = float(cosine.mean().item())
    return {
        "mean_user_norm": float(norms.mean().item()),
        "std_user_norm": float(norms.std(unbiased=False).item()),
        "mean_dimension_std": float(dimension_std.mean().item()),
        "min_dimension_std": float(dimension_std.min().item()),
        "random_pair_cosine_mean": cosine_mean,
        "random_pair_cosine_std": float(cosine.std(unbiased=False).item()),
        "collapse_alarm_cosine_gt_0_95": cosine_mean > 0.95,
    }
