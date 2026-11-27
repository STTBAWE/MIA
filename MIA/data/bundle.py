
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath

PROJECT_ROOT = Path(__file__).resolve().parents[2]
USER_REPR_CACHE_SCHEMA_VERSION = 4
RANK_TRANSFORMER_ENCODER_METHOD = "fixed_rank5_residual_transformer"
FIXED_RANK_NO_TRANSFORMER_METHOD = "fixed_rank5_log_pool_no_transformer"
SHADOW_USER_ONLY_METHOD = "shadow_user_only"
SUPPORTED_USER_REPR_METHODS = {
    RANK_TRANSFORMER_ENCODER_METHOD,
    FIXED_RANK_NO_TRANSFORMER_METHOD,
    SHADOW_USER_ONLY_METHOD,
}


def _is_path_field(field_name: str) -> bool:


    return field_name.endswith("_path") or field_name.endswith("_dir")


def _normalize_separator(value: str) -> str:


    return value.replace("\\", "/")


def _serialize_path(value: str) -> str:


    normalized = _normalize_separator(value)
    current_path = Path(value)
    if current_path.is_absolute():
        try:
            return current_path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return current_path.as_posix()
    return normalized


def _deserialize_path(value: str) -> str:


    normalized = _normalize_separator(value)
    current_path = Path(normalized)
    is_absolute = (
        normalized.startswith("/")
        or current_path.is_absolute()
        or PureWindowsPath(normalized).is_absolute()
    )
    if is_absolute and current_path.exists():
        return str(current_path)
    if is_absolute:
        components = [part for part in normalized.split("/") if part and not part.endswith(":")]
        if "outputs" in components:
            output_index = components.index("outputs")
            rebased = (PROJECT_ROOT / Path(*components[output_index:])).resolve(strict=False)
            if rebased.exists():
                return str(rebased)
        return normalized
    return str((PROJECT_ROOT / Path(normalized)).resolve(strict=False))


def _serialize_bundle_payload(payload: dict) -> dict:


    serialized = dict(payload)
    for key, value in serialized.items():
        if isinstance(value, str) and _is_path_field(key):
            serialized[key] = _serialize_path(value)
    return serialized


def _deserialize_bundle_payload(payload: dict) -> dict:


    deserialized = dict(payload)
    for key, value in deserialized.items():
        if isinstance(value, str) and _is_path_field(key):
            deserialized[key] = _deserialize_path(value)
    return deserialized


@dataclass(slots=True)
class DatasetBundle:


    name: str
    root_dir: str
    interactions_path: str
    social_edges_path: str
    user_map_path: str
    item_map_path: str
    stats_path: str
    num_users: int
    num_items: int
    train_interactions_path: str = ""
    val_interactions_path: str = ""
    test_interactions_path: str = ""

    def to_dict(self) -> dict:


        return _serialize_bundle_payload(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict) -> "DatasetBundle":


        return cls(**_deserialize_bundle_payload(payload))


@dataclass(slots=True)
class SplitBundle:


    root_dir: str
    observed_edges_path: str
    val_pos_path: str
    val_neg_path: str
    test_pos_path: str
    test_neg_balanced_path: str
    test_neg_x10_path: str
    test_neg_x100_path: str
    manifest_path: str

    def to_dict(self) -> dict:


        return _serialize_bundle_payload(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict) -> "SplitBundle":


        return cls(**_deserialize_bundle_payload(payload))


@dataclass(slots=True)
class EmbeddingBundle:


    checkpoint_path: str
    user_embedding_path: str
    item_embedding_path: str
    metadata_path: str
    social_user_embedding_path: str = ""
    behavior_user_embedding_path: str = ""
    smia_feature_embedding_path: str = ""
    source_topk_sha256: str = ""

    def to_dict(self) -> dict:


        return _serialize_bundle_payload(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict) -> "EmbeddingBundle":


        return cls(**_deserialize_bundle_payload(payload))


@dataclass(slots=True)
class UserReprCache:


    schema_version: int
    encoder_method: str
    encoder_checkpoint_path: str | None
    user_representation_path: str
    representation_dim: int
    metadata_path: str
    source_topk_sha256: str

    def to_dict(self) -> dict:


        return _serialize_bundle_payload(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict) -> "UserReprCache":


        legacy_fields = {
            "prototype_cache_path",
            "prototype_mask_path",
            "interest_cache_path",
            "interest_mask_path",
        }
        if legacy_fields.intersection(payload):
            raise ValueError(
                "Legacy K-means or routed-interest cache is incompatible with "
                "fixed_rank5_residual_transformer; rerun Stage 3"
            )
        if payload.get("schema_version") != USER_REPR_CACHE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported user representation cache schema: {payload.get('schema_version')!r}; "
                f"expected {USER_REPR_CACHE_SCHEMA_VERSION}"
            )
        if payload.get("encoder_method") not in SUPPORTED_USER_REPR_METHODS:
            raise ValueError(
                f"Unsupported encoder method: {payload.get('encoder_method')!r}; "
                f"expected one of {sorted(SUPPORTED_USER_REPR_METHODS)!r}"
            )
        representation_dim = payload.get("representation_dim")
        if not isinstance(representation_dim, int) or representation_dim <= 0:
            raise ValueError("representation_dim must be a positive integer")
        return cls(**_deserialize_bundle_payload(payload))


def save_bundle(path: str, payload: DatasetBundle | SplitBundle | EmbeddingBundle | UserReprCache) -> None:


    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload.to_dict(), handle, indent=2, sort_keys=True)


def load_bundle(path: str, bundle_cls: type) -> DatasetBundle | SplitBundle | EmbeddingBundle | UserReprCache:


    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return bundle_cls.from_dict(payload)
