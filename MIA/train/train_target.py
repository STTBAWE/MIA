
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.runtime_env import configure_runtime_environment

configure_runtime_environment()

from train.recommender_common import get_stage_backbone_name, load_dataset_bundle, train_recommender
from train.target_graph import (
    annotate_target_artifacts,
    load_target_social_graph,
    sha256_file,
    validate_attacker_observed_graph,
    validate_target_checkpoint_graph,
)
from data.io import read_interactions_csv
from utils.artifacts import get_data_dir, get_split_dir, get_stage_dir
from utils.config import load_config
from utils.logging import get_logger, log_config
from utils.seed import set_seed


def _target_defense_enabled(config: dict) -> bool:

    defense_cfg = config.get("defense", {})
    return bool(defense_cfg.get("enabled", False)) and bool(
        defense_cfg.get("target_training", True)
    )


def main() -> None:

    parser = argparse.ArgumentParser(description="Train the target social recommender on the prepared full graph.")
    parser.add_argument("--config", required=True, help="Path to the experiment config.")
    parser.add_argument("--artifact_dir", default=None, help="Optional artifact root override.")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    data_dir = get_data_dir(config, args.artifact_dir)
    bundle_path = str(Path(data_dir) / "prepared" / "dataset_bundle.json")
    dataset_bundle = load_dataset_bundle(bundle_path)
    train_interactions_path = dataset_bundle.train_interactions_path or dataset_bundle.interactions_path
    interactions = read_interactions_csv(train_interactions_path)
    stage_dir = get_stage_dir(config, "stage1_target", args.artifact_dir)
    target_graph = load_target_social_graph(config, dataset_bundle, prepare=True)
    config["target"].update(target_graph.metadata())
    attacker_observed_graph_sha256 = sha256_file(
        Path(get_split_dir(config, args.artifact_dir)) / "observed_edges.csv"
    )
    config["target"]["attacker_observed_graph_sha256"] = attacker_observed_graph_sha256
    checkpoint_path = Path(stage_dir) / "model.ckpt"
    if config["experiment"]["resume"] and checkpoint_path.is_file():
        validate_target_checkpoint_graph(checkpoint_path, target_graph)
        validate_attacker_observed_graph(checkpoint_path, attacker_observed_graph_sha256)
    logger = get_logger("train_target", str(Path(stage_dir) / "train.log"))
    log_config(logger, config)
    logger.info("Loaded dataset bundle from %s", bundle_path)
    logger.info("Training target recommender with interactions from %s", train_interactions_path)
    logger.info("Using %s backbone for stage1_target", get_stage_backbone_name(config, "target"))
    logger.info("Target defense enabled: %s", _target_defense_enabled(config))
    logger.info(
        "Target private social graph: protocol=%s edges=%s sha256=%s",
        target_graph.protocol,
        len(target_graph.edges),
        target_graph.sha256,
    )

    embedding_bundle = train_recommender(
        config=config,
        dataset_bundle=dataset_bundle,
        interactions=interactions,
        social_edges=target_graph.edges,
        output_dir=stage_dir,
        stage_cfg_key="target",
        resume=config["experiment"]["resume"],
        logger=logger,
    )
    annotate_target_artifacts(
        embedding_bundle.checkpoint_path,
        embedding_bundle.metadata_path,
        target_graph,
        attacker_observed_graph_sha256,
    )
    logger.info("Saved target artifacts to %s", stage_dir)
    logger.info("Embedding bundle: %s", embedding_bundle.to_dict())


if __name__ == "__main__":
    main()
