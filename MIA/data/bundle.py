"""各阶段产物清单的数据结构与跨平台路径序列化。

Bundle JSON只保存“产物在哪里、形状是什么、采用什么方法”，不保存大型张量本身。
加载时会把项目内相对路径还原为绝对路径，并通过schema和方法标识拒绝旧攻击缓存。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath

# ``bundle.py`` 位于 ``<统一项目>/MIA/data``；产物根目录 ``outputs`` 与 ``MIA``
# 同级，因此序列化锚点必须是 parents[2]。若误用 parents[1]，服务器会把所有
# ``outputs`` 路径写成不可迁移的绝对路径，拉回本地后Bundle将指向失效的Linux目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
USER_REPR_CACHE_SCHEMA_VERSION = 4
RANK_TRANSFORMER_ENCODER_METHOD = "fixed_rank5_residual_transformer"
SINGLE_TOKEN_RANK_TRANSFORMER_METHOD = "full_rank_pool_residual_transformer"
UNIFORM_RANK_TRANSFORMER_ENCODER_METHOD = "fixed_rank5_uniform_pool_residual_transformer"
FIXED_RANK_NO_TRANSFORMER_METHOD = "fixed_rank5_log_pool_no_transformer"
SHADOW_USER_ONLY_METHOD = "shadow_user_only"
RANK_TRANSFORMER_NO_SHADOW_USER_METHOD = "fixed_rank5_residual_transformer_no_shadow_user"
SUPPORTED_USER_REPR_METHODS = {
    RANK_TRANSFORMER_ENCODER_METHOD,
    SINGLE_TOKEN_RANK_TRANSFORMER_METHOD,
    UNIFORM_RANK_TRANSFORMER_ENCODER_METHOD,
    FIXED_RANK_NO_TRANSFORMER_METHOD,
    SHADOW_USER_ONLY_METHOD,
    RANK_TRANSFORMER_NO_SHADOW_USER_METHOD,
}


def _is_path_field(field_name: str) -> bool:
    """判断一个 Bundle 字段是否按文件系统路径处理。"""

    return field_name.endswith("_path") or field_name.endswith("_dir")


def _normalize_separator(value: str) -> str:
    """将 Windows 反斜杠统一为可跨平台保存的正斜杠。"""

    return value.replace("\\", "/")


def _serialize_path(value: str) -> str:
    """尽可能把项目内绝对路径转换为相对项目根目录的路径。"""

    normalized = _normalize_separator(value)
    current_path = Path(value)
    if current_path.is_absolute():
        try:
            return current_path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return current_path.as_posix()
    return normalized


def _deserialize_path(value: str) -> str:
    """将 Bundle 路径还原到当前机器，并兼容服务器拉回的旧统一产物。

    新schema保存项目内相对路径；早期统一版却把服务器的 ``/root/.../outputs``
    写成了绝对路径。若这个绝对路径在当前机器不存在，本函数只允许从明确的
    ``outputs`` 路径段开始重定位到当前项目根目录，避免随意猜测外部数据路径。
    """

    normalized = _normalize_separator(value)
    current_path = Path(normalized)
    # 1. 当前机器可访问的绝对路径保持不变，包括用户显式配置的项目外路径。
    # Windows 的 ``Path('/root/...')`` 被视为“当前盘符根路径”而不一定报告
    # ``is_absolute=True``，因此还要显式识别服务器写出的 POSIX 根路径。
    is_absolute = (
        normalized.startswith("/")
        or current_path.is_absolute()
        or PureWindowsPath(normalized).is_absolute()
    )
    if is_absolute and current_path.exists():
        return str(current_path)
    # 2. 只修复旧统一平台写出的 outputs 绝对路径；原始数据等外部路径不猜测。
    if is_absolute:
        components = [part for part in normalized.split("/") if part and not part.endswith(":")]
        if "outputs" in components:
            output_index = components.index("outputs")
            rebased = (PROJECT_ROOT / Path(*components[output_index:])).resolve(strict=False)
            if rebased.exists():
                return str(rebased)
        return normalized
    # 3. 新格式的项目内相对路径直接锚定统一项目根目录。
    return str((PROJECT_ROOT / Path(normalized)).resolve(strict=False))


def _serialize_bundle_payload(payload: dict) -> dict:
    """复制 Bundle 字典，并序列化其中所有路径字段。"""

    serialized = dict(payload)
    for key, value in serialized.items():
        if isinstance(value, str) and _is_path_field(key):
            serialized[key] = _serialize_path(value)
    return serialized


def _deserialize_bundle_payload(payload: dict) -> dict:
    """复制 Bundle 字典，并还原其中所有路径字段。"""

    deserialized = dict(payload)
    for key, value in deserialized.items():
        if isinstance(value, str) and _is_path_field(key):
            deserialized[key] = _deserialize_path(value)
    return deserialized


@dataclass(slots=True)
class DatasetBundle:
    """预处理数据、ID映射及用户/物品数量的清单。"""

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
        """转换为可跨机器写入 JSON 的数据清单。"""

        return _serialize_bundle_payload(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict) -> "DatasetBundle":
        """从 JSON 字典恢复数据清单并还原路径。"""

        return cls(**_deserialize_bundle_payload(payload))


@dataclass(slots=True)
class SplitBundle:
    """observed、验证和三种测试社交关系文件的清单。"""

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
        """转换为可跨机器写入 JSON 的社交划分清单。"""

        return _serialize_bundle_payload(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict) -> "SplitBundle":
        """从 JSON 字典恢复社交划分清单并还原路径。"""

        return cls(**_deserialize_bundle_payload(payload))


@dataclass(slots=True)
class EmbeddingBundle:
    """Stage 1或Stage 2模型、用户/物品embedding及元数据清单。"""

    checkpoint_path: str
    user_embedding_path: str
    item_embedding_path: str
    metadata_path: str
    social_user_embedding_path: str = ""
    behavior_user_embedding_path: str = ""
    smia_feature_embedding_path: str = ""
    source_topk_sha256: str = ""

    def to_dict(self) -> dict:
        """转换为可跨机器写入 JSON 的推荐表示清单。"""

        return _serialize_bundle_payload(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict) -> "EmbeddingBundle":
        """从 JSON 字典恢复推荐表示清单并还原路径。"""

        return cls(**_deserialize_bundle_payload(payload))


@dataclass(slots=True)
class UserReprCache:
    """Stage 3最终冻结用户表示及其目标Top-K来源的schema v4清单。"""

    schema_version: int
    encoder_method: str
    encoder_checkpoint_path: str | None
    user_representation_path: str
    representation_dim: int
    metadata_path: str
    source_topk_sha256: str

    def to_dict(self) -> dict:
        """转换为可跨机器写入 JSON 的 Stage 3 缓存清单。"""

        return _serialize_bundle_payload(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict) -> "UserReprCache":
        """加载正式/消融表示缓存，并拒绝已废弃的聚类或兴趣槽字段。"""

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
    """以可跨机器迁移的JSON格式保存一个Bundle。"""

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload.to_dict(), handle, indent=2, sort_keys=True)


def load_bundle(path: str, bundle_cls: type) -> DatasetBundle | SplitBundle | EmbeddingBundle | UserReprCache:
    """读取Bundle，并调用目标类型的兼容性校验和路径还原逻辑。"""

    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return bundle_cls.from_dict(payload)
