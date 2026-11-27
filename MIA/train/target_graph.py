

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from data.bundle import DatasetBundle
from data.io import read_json, read_social_edges_csv, write_json
from defend.common import SMIA_TRAINING_BASELINES
from defend.training_baselines import IMPLEMENTATIONS, validate_config
from utils.checkpoint import load_checkpoint, save_checkpoint


TARGET_SOCIAL_GRAPH_PROTOCOL = "full_private_social_v1"


@dataclass(frozen=True, slots=True)
class TargetSocialGraph:

    path: Path
    edges: list[tuple[int, int]]
    sha256: str
    protocol: str = TARGET_SOCIAL_GRAPH_PROTOCOL
    defense_contract: dict | None = None

    def metadata(self) -> dict:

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

    mode = config.get("defense", {}).get("mode", "nodef")
    protocol = str(config.get("target", {}).get("social_graph_protocol", ""))
    if mode not in {"nodef", "sal", "item_replacement", *SMIA_TRAINING_BASELINES}:
        raise ValueError(f"Unsupported defense: {mode}")
    expected = TARGET_SOCIAL_GRAPH_PROTOCOL
    if protocol != expected:
        raise ValueError(
            "Target recommender uses an incompatible social-graph protocol: "
            f"expected {expected!r}, got {protocol!r}."
        )
    path = Path(dataset_bundle.social_edges_path)
    if not path.is_file():
        raise FileNotFoundError(f"Prepared private social graph not found: {path}")
    if mode in SMIA_TRAINING_BASELINES:
        if config.get("experiment", {}).get("target_source_dir"):
            raise ValueError("Training baselines cannot use a frozen target source")
        params = validate_config(config)
        graph_hash = sha256_file(path)
        train_path = dataset_bundle.train_interactions_path or dataset_bundle.interactions_path
        contract = {
            "mode": mode,
            "implementation": IMPLEMENTATIONS[mode],
            "parameters": params,
            "training_seed": int(config["seed"]),
            "training_interactions_sha256": sha256_file(train_path),
            "private_graph_sha256": graph_hash,
        }
        return TargetSocialGraph(path, read_social_edges_csv(path), graph_hash, protocol, contract)
    return TargetSocialGraph(
        path=path,
        edges=read_social_edges_csv(path),
        sha256=sha256_file(path),
        defense_contract=None,
    )


def validate_target_checkpoint_graph(checkpoint_path: str | Path, graph: TargetSocialGraph) -> None:

    checkpoint = load_checkpoint(str(checkpoint_path), map_location="cpu")
    expected = graph.metadata()
    mismatched = {
        key: (checkpoint.get(key), value)
        for key, value in expected.items()
        if checkpoint.get(key) != value
    }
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

    checkpoint = load_checkpoint(str(checkpoint_path), map_location="cpu")
    checkpoint.update(graph.metadata())
    checkpoint["attacker_observed_graph_sha256"] = attacker_observed_graph_sha256
    save_checkpoint(str(checkpoint_path), checkpoint)

    metadata_file = Path(metadata_path)
    metadata = read_json(metadata_file) if metadata_file.is_file() else {}
    metadata.update(graph.metadata())
    metadata["attacker_observed_graph_sha256"] = attacker_observed_graph_sha256
    write_json(metadata_file, metadata)
