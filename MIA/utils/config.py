"""可组合实验配置的加载、继承、深度合并与序列化。

主运行器按“公共→数据集→骨干→防御→可选override”顺序合并，后层只覆盖明确
给出的字段；最终完整配置写入每次实验的 ``config.resolved.yaml``。
"""

from __future__ import annotations

import json
from pathlib import Path


def _parse_config_text(payload: str) -> dict:
    """优先按 YAML 解析文本，缺少 PyYAML 时按 JSON 解析。"""

    try:
        import yaml  # type: ignore

        return yaml.safe_load(payload)
    except ModuleNotFoundError:
        return json.loads(payload)


def deep_merge(base: dict, override: dict) -> dict:
    """递归合并嵌套字典，非字典值由override完整替换。"""

    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_config_path(path: Path, seen: set[Path]) -> dict:
    """递归读取配置片段，同时检测配置继承环。"""

    resolved_path = path.resolve()
    if resolved_path in seen:
        raise ValueError(f"Cyclic config inheritance detected at {resolved_path}")
    seen.add(resolved_path)
    payload = _parse_config_text(resolved_path.read_text(encoding="utf-8"))
    extends = payload.pop("extends", None)
    if extends is None:
        return payload
    base_path = Path(extends)
    if not base_path.is_absolute():
        base_path = resolved_path.parent / base_path
    base_payload = _load_config_path(base_path, seen)
    return deep_merge(base_payload, payload)


def load_config(path: str) -> dict:
    """读取单个配置，并递归解析可选extends继承。"""

    return _load_config_path(Path(path), set())


def compose_configs(paths: list[str | Path]) -> dict:
    """按传入顺序加载并深度合并配置片段，后者优先。"""
    merged: dict = {}
    for path in paths:
        merged = deep_merge(merged, load_config(str(path)))
    return merged


def dump_config_text(config: dict) -> str:
    """优先输出YAML；未安装PyYAML时退化为兼容JSON。"""

    try:
        import yaml  # type: ignore

        return yaml.safe_dump(config, sort_keys=True)
    except ModuleNotFoundError:
        return json.dumps(config, indent=2, sort_keys=True)
