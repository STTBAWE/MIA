"""目标推荐器私有社交图的唯一加载与审计入口。

默认目标使用完整私有图；Jaccard baseline 显式使用由训练历史重构的图。
真实私有图和 observed 子图不被修改。本模块集中绑定实际训练图与防御契约，
确保训练、Top-K 发布和推荐评价始终使用同一套语义。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from data.bundle import DatasetBundle
from data.io import read_json, read_social_edges_csv, write_json
from utils.checkpoint import load_checkpoint, save_checkpoint


TARGET_SOCIAL_GRAPH_PROTOCOL = "full_private_social_v1"


@dataclass(frozen=True, slots=True)
class TargetSocialGraph:
    """目标实际训练图及其可复现身份，真实图来源另在 baseline 契约中保留。"""

    path: Path
    edges: list[tuple[int, int]]
    sha256: str
    protocol: str = TARGET_SOCIAL_GRAPH_PROTOCOL
    defense_contract: dict | None = None

    def metadata(self) -> dict:
        """返回可写入检查点、指标和manifest的目标图契约。"""

        result = {
            "target_social_graph_protocol": self.protocol,
            "target_social_graph_sha256": self.sha256,
            "num_target_social_edges": len(self.edges),
        }
        if self.defense_contract is not None:
            result["target_defense_contract"] = dict(self.defense_contract)
        return result


def sha256_file(path: str | Path) -> str:
    """流式计算文件SHA256。"""

    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_target_social_graph(config: dict, dataset_bundle: DatasetBundle, *, prepare: bool = False) -> TargetSocialGraph:
    """加载实际训练图；只有 Stage 1 显式 prepare 时可创建 baseline 产物。

    Args:
        config: 完整解析配置，图协议必须与当前防御匹配。
        dataset_bundle: 预处理产物清单，其中``social_edges_path``指向完整社交图。
        prepare: 仅目标训练入口传 True；其余调用不得创建或覆盖 baseline 缓存。

    Returns:
        包含边、文件路径和SHA256的不可变目标图对象。

    Raises:
        ValueError: 配置试图让目标模型使用其他社交图协议。
        FileNotFoundError: 完整社交图不存在。
    """

    mode = config.get("defense", {}).get("mode", "nodef")
    protocol = str(config.get("target", {}).get("social_graph_protocol", ""))
    expected = TARGET_SOCIAL_GRAPH_PROTOCOL
    if mode == "jaccard_graph":
        from defend.jaccard_graph import GRAPH_PROTOCOL

        expected = GRAPH_PROTOCOL
    if protocol != expected:
        raise ValueError(
            "Target recommender uses an incompatible social-graph protocol: "
            f"expected {expected!r}, got {protocol!r}."
        )
    path = Path(dataset_bundle.social_edges_path)
    if not path.is_file():
        raise FileNotFoundError(f"Prepared private social graph not found: {path}")
    contract = None
    if mode in {"jaccard_graph", "nonfriend_mean", "similar_nonfriend"}:
        # 新 baseline 必须训练自己的目标；禁止从 No Defense 偷换成熟权重。
        if config.get("experiment", {}).get("target_source_dir"):
            raise ValueError("Training baselines cannot use a frozen target source")
        directory = Path(config["experiment"]["output_dir"]) / "common/stage1_target" / mode
        if mode == "jaccard_graph":
            from defend.jaccard_graph import load_graph

            path, edges, contract = load_graph(config, dataset_bundle, directory, prepare=prepare)
            contract["training_seed"] = int(config["seed"])
            return TargetSocialGraph(path, edges, sha256_file(path), protocol, contract)
        if mode == "similar_nonfriend":
            from defend.similar_nonfriend import load_neighbors

            # 相似集合只服务训练正则；实际传播仍使用完整真实社交图。
            _, contract = load_neighbors(config, dataset_bundle, directory, prepare=prepare)
        else:
            from defend.nonfriend_mean import load_samples

            _, contract = load_samples(config, dataset_bundle, directory, prepare=prepare)
        contract["training_seed"] = int(config["seed"])
    return TargetSocialGraph(
        path=path,
        edges=read_social_edges_csv(path),
        sha256=sha256_file(path),
        defense_contract=contract,
    )


def validate_target_checkpoint_graph(checkpoint_path: str | Path, graph: TargetSocialGraph) -> None:
    """确认检查点的实际训练图及防御损失身份与当前配置完全一致。"""

    checkpoint = load_checkpoint(str(checkpoint_path), map_location="cpu")
    expected = graph.metadata()
    mismatched = {
        key: (checkpoint.get(key), value)
        for key, value in expected.items()
        if checkpoint.get(key) != value
    }
    # 非朋友 baseline 与 No Defense 的 UU 图相同，仍必须拒绝损失身份互换。
    if checkpoint.get("target_defense_contract") != graph.defense_contract:
        mismatched["target_defense_contract"] = (checkpoint.get("target_defense_contract"), graph.defense_contract)
    if mismatched:
        raise ValueError(
            "Target checkpoint uses an obsolete or incompatible social-graph protocol; "
            f"mismatched={mismatched}. Rerun Stage 1 under a new run_tag."
        )


def validate_attacker_observed_graph(
    checkpoint_path: str | Path,
    attacker_observed_graph_sha256: str,
) -> None:
    """确认目标检查点记录的攻击者可见子图与当前公共划分一致。"""

    checkpoint = load_checkpoint(str(checkpoint_path), map_location="cpu")
    if checkpoint.get("attacker_observed_graph_sha256") != attacker_observed_graph_sha256:
        raise ValueError(
            "Target checkpoint was paired with a different attacker-observed graph; "
            "rerun Stage 1 under a new run_tag."
        )


def annotate_target_artifacts(
    checkpoint_path: str | Path,
    metadata_path: str | Path,
    graph: TargetSocialGraph,
    attacker_observed_graph_sha256: str,
) -> None:
    """把实际目标图及防御契约写入训练完成后的检查点和元数据。"""

    checkpoint = load_checkpoint(str(checkpoint_path), map_location="cpu")
    checkpoint.update(graph.metadata())
    checkpoint["attacker_observed_graph_sha256"] = attacker_observed_graph_sha256
    save_checkpoint(str(checkpoint_path), checkpoint)

    metadata_file = Path(metadata_path)
    metadata = read_json(metadata_file) if metadata_file.is_file() else {}
    metadata.update(graph.metadata())
    metadata["attacker_observed_graph_sha256"] = attacker_observed_graph_sha256
    write_json(metadata_file, metadata)
