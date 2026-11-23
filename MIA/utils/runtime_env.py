"""在导入Torch/NumPy前设置保守的Windows数值库环境变量。"""

from __future__ import annotations

import os
import platform


def configure_runtime_environment() -> None:
    """避免Windows下OpenMP运行库冲突，并限制默认CPU线程数。"""
    if platform.system().lower().startswith("win"):
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
