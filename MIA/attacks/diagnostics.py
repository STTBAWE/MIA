"""Stage 3用户表示诊断。

对最终 ``[用户数, 表示维度]`` 张量统计范数、逐维方差和随机用户余弦相似度，
用来发现表示塌缩或数值异常；诊断值只写日志，不参与梯度和模型选择。
"""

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
    """返回表示尺度、离散程度和随机用户相似度等只读诊断指标。"""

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
