"""Stage 1目标社交推荐器训练入口。

读取训练交互及当前防御对应的实际训练图，创建 DESIGN 或 DiffNet++。SAL 使用
专用训练器，其余方法复用公共循环；共享真实图和攻击划分不被改变。
"""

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
    """记录当前 Stage 1 是否启用训练期防御，不决定是否使用 SAL 训练器。"""

    defense_cfg = config.get("defense", {})
    return bool(defense_cfg.get("enabled", False)) and bool(
        defense_cfg.get("target_training", True)
    )


def main() -> None:
    """加载共享数据并训练当前配置的目标推荐器。"""

    # 1. 读取配置与训练交互；验证/测试交互不会加入推荐训练集。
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
    # 服务方拥有完整私有图；仅 Jaccard baseline 替换训练图，observed 仍限制攻击者。
    # 仅训练阶段可创建重构图或固定非朋友采样；后续阶段只能读取并校验。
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

    # 2. 由公共训练器分发nodef或对应防御，并保存Stage 1产物。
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
    # 专用防御训练器和标准训练器都在同一出口补写目标图契约。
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
