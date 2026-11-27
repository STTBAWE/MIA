
from __future__ import annotations

import os
import platform


def configure_runtime_environment() -> None:
    if platform.system().lower().startswith("win"):
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
