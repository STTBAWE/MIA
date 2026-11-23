"""统一Python与PyTorch随机种子，支持可复现实验和候选公平比较。"""

from __future__ import annotations

import random


def set_seed(seed: int) -> None:
    """设置Python、Torch CPU及全部CUDA设备随机种子。"""

    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ModuleNotFoundError:
        pass
