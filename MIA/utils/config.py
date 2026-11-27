

from __future__ import annotations

import json
from pathlib import Path


def _parse_config_text(payload: str) -> dict:

    try:
        import yaml  # type: ignore

        return yaml.safe_load(payload)
    except ModuleNotFoundError:
        return json.loads(payload)


def deep_merge(base: dict, override: dict) -> dict:

    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_config_path(path: Path, seen: set[Path]) -> dict:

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

    return _load_config_path(Path(path), set())


def compose_configs(paths: list[str | Path]) -> dict:
    merged: dict = {}
    for path in paths:
        merged = deep_merge(merged, load_config(str(path)))
    return merged


def dump_config_text(config: dict) -> str:

    try:
        import yaml  # type: ignore

        return yaml.safe_dump(config, sort_keys=True)
    except ModuleNotFoundError:
        return json.dumps(config, indent=2, sort_keys=True)
