"""Stage 1目标推荐器的最终1+999采样排名评估。

每位用户使用一个测试正物品和999个唯一负物品；负物品排除train/val/test全部已知正例。
候选由dataset、seed、split和user确定，跨防御共享同一SHA256。该评估与攻击所需
全物品Top-K完全分离。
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

import torch

from data.bundle import DatasetBundle, load_bundle
from data.io import read_interactions_csv, read_topk_csv, write_json
from defend.item_replacement import reapply_item_replacement_on_sampled_ranking
from train.recommender_common import load_recommender_for_inference
from train.target_graph import (
    load_target_social_graph,
    sha256_file,
    validate_attacker_observed_graph,
    validate_target_checkpoint_graph,
)
from utils.artifacts import (
    get_candidate_dir,
    get_data_dir,
    get_split_dir,
    get_stage_dir,
    get_target_stage_dir,
)
from utils.config import load_config
from utils.logging import get_logger, log_config
from utils.metrics import ndcg_at_k, recall_at_k
from utils.sampled_ranking import (
    DEFENSE_REAPPLIED_SAMPLED_RANKING_PROTOCOL,
    SAMPLED_RANKING_PROTOCOL,
    build_sampled_ranking_data,
    evaluate_defended_sampled_topk,
    evaluate_defended_sampled_topk_at_k,
    evaluate_sampled_ranking,
    rank_sampled_candidate_channels,
    rank_sampled_candidates,
    sampled_topk_sha256,
    score_sampled_candidate_channels,
    score_sampled_candidates,
)
from utils.seed import set_seed


SAMPLED_REAPPLICATION_DEFENSES = {"item_replacement"}


def relocate_downloaded_run(config: dict, run_dir: Path) -> None:
    """把服务器拉回的完整运行配置临时重定位到当前本地产物目录。

    该操作只修改内存中的配置，不回写 ``config.resolved.yaml``。正式服务器流水线
    无需使用它；它只用于在本地对已下载的 Top-K 防御重新计算推荐指标，而不重跑
    目标推荐器或攻击器。
    """

    resolved_run_dir = run_dir.resolve()
    runs_root = next(
        (parent for parent in (resolved_run_dir, *resolved_run_dir.parents) if parent.name == "runs"),
        None,
    )
    if runs_root is None:
        raise ValueError(
            "Relocated run directory must be located below an outputs/runs directory: "
            f"{resolved_run_dir}"
        )
    output_root = runs_root.parent
    shared_dir = (
        output_root
        / "shared"
        / str(config["dataset"]["name"])
        / f"seed{int(config['seed'])}"
        / str(config["experiment"]["shared_signature"])
    )
    if not shared_dir.is_dir():
        raise FileNotFoundError(f"Relocated shared artifact directory is missing: {shared_dir}")
    config["experiment"]["output_dir"] = str(resolved_run_dir)
    config["experiment"]["shared_dir"] = str(shared_dir.resolve())


def resolve_positive_path(config: dict, dataset_bundle: DatasetBundle) -> str:
    """优先读取显式测试正例路径，否则使用预处理生成的test交互。"""

    configured_path = config.get("recommender_eval", {}).get("ground_truth_path")
    if configured_path:
        return str(Path(configured_path))
    if dataset_bundle.test_interactions_path:
        return dataset_bundle.test_interactions_path
    raise FileNotFoundError(
        "No recommender test positives are available. Rerun preprocess to create "
        "test_interactions.csv, or set recommender_eval.ground_truth_path."
    )


def evaluate_published_topk(
    topk: dict[int, list[int]],
    positive_interactions: list[tuple[int, int, float]],
    *,
    num_users: int,
    configured_topk: int,
) -> dict[str, float | int | str]:
    """直接评价对外发布列表，而不是重新调用推荐器进行候选集排序。

    该口径用于 Top-K 发布后处理前后的效用比较。现有 1+999 指标仍独立保留，
    模型指标与发布列表指标分别记录，论文使用防御后固定 1+999 结果。

    Args:
        topk: 每名用户最终可见的有序推荐列表。
        positive_interactions: 推荐测试正例，允许同一用户存在多个正物品。
        num_users: 预处理后的连续用户总数。
        configured_topk: 当前实验要求的发布列表长度 K。

    Returns:
        @10、@20（K 足够时）和 @K 的平均 Recall/NDCG，以及评价用户数。
    """

    if set(topk) != set(range(num_users)):
        raise ValueError("Published Top-K must contain every zero-based user id exactly once")
    for user_id, items in topk.items():
        if len(items) != configured_topk or len(set(items)) != configured_topk:
            raise ValueError(
                f"Published Top-K for user {user_id} must contain {configured_topk} unique items"
            )
    ground_truth: dict[int, set[int]] = {}
    for user_id, item_id, _ in positive_interactions:
        ground_truth.setdefault(int(user_id), set()).add(int(item_id))
    eligible_users = sorted(user_id for user_id in ground_truth if user_id in topk)
    if not eligible_users:
        raise ValueError("No users are eligible for published Top-K evaluation")

    cutoffs = sorted({value for value in (10, 20, configured_topk) if value <= configured_topk})
    output: dict[str, float | int | str] = {
        "protocol": "full_catalog_published_topk_v1",
        "topk": configured_topk,
        "num_eval_users": len(eligible_users),
    }
    for cutoff in cutoffs:
        recall_value = sum(
            recall_at_k(topk[user_id], ground_truth[user_id], cutoff)
            for user_id in eligible_users
        ) / len(eligible_users)
        ndcg_value = sum(
            ndcg_at_k(topk[user_id], ground_truth[user_id], cutoff)
            for user_id in eligible_users
        ) / len(eligible_users)
        output[f"recall_at_{cutoff}"] = recall_value
        output[f"ndcg_at_{cutoff}"] = ndcg_value
        if cutoff == configured_topk:
            output["recall_at_k"] = recall_value
            output["ndcg_at_k"] = ndcg_value
    return output


def main() -> None:
    """恢复最佳目标推荐器并在固定1+999候选上计算HR/NDCG。"""

    # 1. 加载共享leave-one-out交互划分并检查协议固定为999个负例。
    parser = argparse.ArgumentParser(description="Evaluate a recommender with fixed 1+999 sampled ranking.")
    parser.add_argument("--config", required=True, help="Path to the experiment config.")
    parser.add_argument("--artifact_dir", default=None, help="Optional artifact root override.")
    parser.add_argument(
        "--relocated_run_dir",
        default=None,
        help=(
            "Optional local run directory for artifacts downloaded from another machine; "
            "the resolved config file itself is never modified."
        ),
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.relocated_run_dir:
        relocate_downloaded_run(config, Path(args.relocated_run_dir))
    set_seed(config["seed"])
    # 推荐评价与全目录Top-K必须读取同一冻结目标源，不能在当前run下另找权重。
    stage1_dir = Path(get_target_stage_dir(config, args.artifact_dir))
    eval_dir = Path(get_stage_dir(config, "recommender_eval", args.artifact_dir))
    data_dir = Path(get_data_dir(config, args.artifact_dir))
    dataset_bundle = load_bundle(
        str(data_dir / "prepared" / "dataset_bundle.json"),
        DatasetBundle,
    )
    logger = get_logger("evaluate_recommender", str(eval_dir / "evaluate.log"))
    log_config(logger, config)

    eval_cfg = config.get("recommender_eval", {})
    num_negatives = int(eval_cfg.get("num_negatives", 999))
    if num_negatives != 999:
        raise ValueError(
            "The final recommender protocol is fixed to one positive plus 999 negatives; "
            f"got num_negatives={num_negatives}."
        )
    batch_size = max(1, int(eval_cfg.get("batch_size", config["target"].get("batch_size", 1024))))

    train_path = dataset_bundle.train_interactions_path or dataset_bundle.interactions_path
    train_interactions = read_interactions_csv(train_path)
    val_interactions = (
        read_interactions_csv(dataset_bundle.val_interactions_path)
        if dataset_bundle.val_interactions_path
        else []
    )
    test_interactions = (
        read_interactions_csv(dataset_bundle.test_interactions_path)
        if dataset_bundle.test_interactions_path
        else []
    )
    positive_path = resolve_positive_path(config, dataset_bundle)
    positive_interactions = read_interactions_csv(positive_path)
    target_graph = load_target_social_graph(config, dataset_bundle)

    # 2. 为每位测试用户确定性生成同一套唯一候选，排除所有已知正物品。
    ranking_data = build_sampled_ranking_data(
        num_items=dataset_bundle.num_items,
        train_interactions=train_interactions,
        val_interactions=val_interactions,
        test_interactions=test_interactions,
        positive_interactions=positive_interactions,
        num_negatives=num_negatives,
        seed=int(config["seed"]),
        split_name="test",
    )
    if ranking_data is None:
        raise ValueError("No users are eligible for final sampled recommender evaluation.")

    # 3. 恢复推荐验证最佳模型，只在候选集合内排序并计算指标。
    checkpoint_path = str(stage1_dir / "model.ckpt")
    validate_target_checkpoint_graph(checkpoint_path, target_graph)
    attacker_observed_graph_sha256 = sha256_file(
        Path(get_split_dir(config, args.artifact_dir)) / "observed_edges.csv"
    )
    validate_attacker_observed_graph(checkpoint_path, attacker_observed_graph_sha256)
    model, user_to_item, item_to_user, social_matrix, device = load_recommender_for_inference(
        config=config,
        dataset_bundle=dataset_bundle,
        checkpoint_path=checkpoint_path,
        interactions=train_interactions,
        social_edges=target_graph.edges,
        stage_cfg_key="target",
    )
    # 4. 先固化候选及哈希。发布后处理防御必须在任何正例指标计算之前完成，
    # 因而标准模型HR/NDCG也延迟到防御列表冻结之后再计算。
    candidate_path = Path(get_candidate_dir(config, args.artifact_dir)) / "sampled_test_candidates.pt"
    candidate_payload = {
        "users": ranking_data.users,
        "candidates": ranking_data.candidates,
        "ranking_protocol": SAMPLED_RANKING_PROTOCOL,
        "candidate_seed": ranking_data.candidate_seed,
        "candidate_sha256": ranking_data.candidate_sha256,
    }
    if candidate_path.exists():
        existing = torch.load(candidate_path, map_location="cpu")
        if (
            existing.get("ranking_protocol") != SAMPLED_RANKING_PROTOCOL
            or existing.get("candidate_sha256") != ranking_data.candidate_sha256
        ):
            raise ValueError(
                f"Shared sampled-ranking candidate mismatch at {candidate_path}; "
                "use a new data signature instead of overwriting it."
            )
    else:
        torch.save(candidate_payload, candidate_path)
    # 5. 直接读取最终公开 Top-K；若当前为任一发布后处理防御，同时评价同一目标
    # 模型的原始 Top-K，从而把列表替换造成的效用变化与模型级指标区分开。
    topk_dir = Path(get_stage_dir(config, "target_topk", args.artifact_dir))
    published_topk_path = topk_dir / "topk_target.csv"
    configured_topk = int(config["target"]["topk"])
    published_topk = (
        read_topk_csv(published_topk_path) if published_topk_path.is_file() else None
    )
    original_topk_path = topk_dir / "topk_original.csv"
    original_topk = read_topk_csv(original_topk_path) if original_topk_path.is_file() else None

    # 6. 发布后处理防御必须在固定1+999候选内部重新执行，而不能把全目录Top-K
    # 强行投影为采样排名前缀。防御核心完成前不读取正例列，最终指标直接在防御后
    # 采样Top-K中定位正例，防止被删除正例凭原模型分数重新进入前10。
    defense_mode = str(config.get("defense", {}).get("mode", "nodef")).lower()
    defense_reapplied_metrics: dict[str, float] | None = None
    original_sampled_metrics: dict[str, float] | None = None
    defense_reapplication_diagnostics: dict | None = None
    defense_reapplied_topk_sha256: str | None = None
    defense_reapplication_artifacts: dict[str, str] | None = None
    if defense_mode in SAMPLED_REAPPLICATION_DEFENSES:
        if published_topk is None or original_topk is None:
            raise FileNotFoundError("item_replacement evaluation requires original and defended publication")
        defended_sampled_topk, original_sampled_topk, defense_reapplication_diagnostics = reapply_item_replacement_on_sampled_ranking(
            config, dataset_bundle, ranking_data, topk_dir/"item_replacement",
            Path(eval_dir)/"item_replacement")
        # 防御列表冻结之后才计算正例指标，按新位置计分，不能再按原分数重排。
        metrics = evaluate_sampled_ranking(model=model, user_to_item=user_to_item,
            item_to_user=item_to_user, social_matrix=social_matrix,
            ranking_data=ranking_data, device=device, batch_size=batch_size)
        original_sampled_metrics = evaluate_defended_sampled_topk(ranking_data=ranking_data,
            defended_topk=original_sampled_topk)
        if any(abs(original_sampled_metrics[key]-metrics[key]) > 1e-7 for key in original_sampled_metrics):
            raise ValueError("Original sampled Top50 does not reproduce No Defense metrics")
        defense_reapplied_metrics = evaluate_defended_sampled_topk(ranking_data=ranking_data,
            defended_topk=defended_sampled_topk)
        defense_reapplied_topk_sha256 = sampled_topk_sha256(ranking_data, defended_sampled_topk)
    else:
        metrics = evaluate_sampled_ranking(
            model=model,
            user_to_item=user_to_item,
            item_to_user=item_to_user,
            social_matrix=social_matrix,
            ranking_data=ranking_data,
            device=device,
            batch_size=batch_size,
        )

    # 7. 发布列表同样只在采样防御完成后读取正例，作为独立的全目录效用诊断。
    published_topk_metrics = (
        evaluate_published_topk(
            published_topk,
            positive_interactions,
            num_users=dataset_bundle.num_users,
            configured_topk=configured_topk,
        )
        if published_topk is not None
        else None
    )
    original_topk_metrics = (
        evaluate_published_topk(
            original_topk,
            positive_interactions,
            num_users=dataset_bundle.num_users,
            configured_topk=configured_topk,
        )
        if original_topk is not None
        else None
    )

    # 8. JSON同时保存模型基线、防御重放1+999和全目录发布列表诊断指标。
    output = {
        **target_graph.metadata(),
        "attacker_observed_graph_sha256": attacker_observed_graph_sha256,
        "target_source_protocol": config.get("experiment", {}).get(
            "target_source_protocol", "current_run_stage1_v1"
        ),
        "target_source_contract_sha256": config.get("experiment", {}).get(
            "target_source_contract_sha256", ""
        ),
        "ranking_protocol": SAMPLED_RANKING_PROTOCOL,
        "positive_item_index": 0,
        "num_negatives": num_negatives,
        "candidate_size": num_negatives + 1,
        "num_eval_users": int(ranking_data.users.numel()),
        "candidate_seed": ranking_data.candidate_seed,
        "candidate_sha256": ranking_data.candidate_sha256,
        "candidate_path": str(candidate_path),
        "positive_interactions_path": positive_path,
        "negative_exclusion": "train_val_test_all_known_positives",
        **metrics,
    }
    if defense_reapplied_metrics is not None:
        output["defense_reapplied_sampled_ranking_protocol"] = (
            DEFENSE_REAPPLIED_SAMPLED_RANKING_PROTOCOL
        )
        output["original_sampled_ranking"] = original_sampled_metrics
        output["defense_reapplied_sampled_ranking"] = defense_reapplied_metrics
        output["defense_reapplied_sampled_topk_sha256"] = (
            defense_reapplied_topk_sha256
        )
        output["defense_reapplication_diagnostics"] = (
            defense_reapplication_diagnostics
        )
        if defense_reapplication_artifacts is not None:
            output["defense_reapplication_artifacts"] = (
                defense_reapplication_artifacts
            )
    if published_topk_metrics is not None:
        output["published_topk_path"] = str(published_topk_path)
        output["published_topk_sha256"] = sha256_file(published_topk_path)
        output["published_topk"] = published_topk_metrics
    else:
        logger.warning(
            "Published Top-K is absent; preserving the standalone 1+999 evaluation result only: %s",
            published_topk_path,
        )
    if original_topk_metrics is not None:
        output["original_topk_path"] = str(original_topk_path)
        output["original_topk_sha256"] = sha256_file(original_topk_path)
        output["original_topk"] = original_topk_metrics
    write_json(str(eval_dir / "recommender_metrics.json"), output)
    logger.info("Sampled recommender evaluation summary: %s", output)


if __name__ == "__main__":
    main()
