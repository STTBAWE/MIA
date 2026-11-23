"""控制台与UTF-8文件双写的统一日志工具。"""

from __future__ import annotations

import logging
from pathlib import Path

from utils.config import dump_config_text


def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    """创建不重复handler的INFO日志器。"""

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def log_config(logger: logging.Logger, config: dict) -> None:
    """在阶段日志开头记录本次完整解析配置。"""

    logger.info("Loaded configuration:\n%s", dump_config_text(config))
