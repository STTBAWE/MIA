"""目标推荐器全物品Top-K生成的公共实现。

模型表示只计算一次，随后按用户批次与全部物品点积；训练历史被置为负无穷，保证
输出是未见物品推荐。结果用于攻击管线，不作为HR/NDCG评估候选。
"""

from __future__ import annotations

import torch

from data.dataset import build_interaction_history


# 需要分支评分的调用方需要在多个独立运行之间复用同一个概念上的Full Top-L。物品列天然按
# item ID升序排列，因此对Full分数执行稳定降序排序时，完全同分的物品会按item ID
# 升序破同分。协议常量写入Top-K元数据和resume审计，防止把旧的非确定性排名产物
# 与修正后的实验混用。
STABLE_FULL_RANKING_PROTOCOL = "full_score_desc_item_id_asc_stable_v1"


def _rank_full_scores_stably(
    scores: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """为需要分支评分的调用方生成可重复的Full Top-L及其对齐分数。

    ``scores``的第二维与全局物品ID一一对应且按ID升序排列。这里使用稳定降序排序，
    所以分数严格更高的物品始终靠前，分数完全相同的物品则保持原列顺序，即按物品ID
    升序排列。与给分数添加微小扰动相比，该实现不会错误改变原本不相等的相近分数。

    完整排序只在需要分支评分的调用方请求三路分数时启用；其他已有防御继续使用原来的
    ``torch.topk``路径，避免改变其历史行为和推理开销。
    """

    ranked_items = torch.argsort(
        scores,
        dim=1,
        descending=True,
        stable=True,
    )[:, :topk]
    ranked_scores = torch.gather(scores, 1, ranked_items)
    return ranked_scores, ranked_items


def generate_topk_predictions(
    model,
    user_to_item: torch.Tensor,
    item_to_user: torch.Tensor,
    social_matrix: torch.Tensor,
    dataset_bundle,
    interactions: list[tuple[int, int, float]],
    topk: int,
    device: torch.device,
    user_batch_size: int = 256,
    return_scores: bool = False,
    return_branch_scores: bool = False,
) -> (
    dict[int, list[int]]
    | tuple[dict[int, list[int]], dict[int, list[float]]]
    | tuple[dict[int, list[int]], dict[str, dict[int, list[float]]]]
):
    """为全部用户返回按分数从高到低排列的未见物品 Top-K。

    Args:
        model: 已恢复最佳权重的目标推荐器。
        user_to_item/item_to_user/social_matrix: 与目标训练一致的传播矩阵。
        dataset_bundle: 提供用户数和物品数的数据清单。
        interactions: 需要从全物品排名中屏蔽的训练交互。
        topk: 每名用户保留的排名长度。
        device: 推荐器和传播矩阵所在设备。
        user_batch_size: 一次完成全物品评分的用户数量。
        return_scores: 是否同时返回与物品位置严格对齐的原始推荐分数。
        return_branch_scores: 是否返回Full/Social/Behavior三路对齐分数；只供需要
            推荐器内部解释分支的发布后处理防御使用。

    Returns:
        默认返回用户到有序物品 ID 的字典；启用 ``return_scores`` 时额外返回
        用户到有序分数的字典。``return_branch_scores``启用时返回三路分数字典。
        默认行为保持不变，现有调用方无需调整。
    """

    if topk <= 0 or topk > dataset_bundle.num_items:
        raise ValueError(
            f"Requested Top-K must lie in [1, {dataset_bundle.num_items}], got {topk}"
        )
    if return_scores and return_branch_scores:
        raise ValueError("return_scores and return_branch_scores may not both be enabled")

    history = build_interaction_history(interactions)
    with torch.no_grad():
        if return_branch_scores:
            embedding_state = model.compute_all_embeddings_with_state(
                user_to_item,
                item_to_user,
                social_matrix,
            )
            user_repr = embedding_state["user_repr"]
            item_repr = embedding_state["item_repr"]
            social_user_repr = embedding_state["social_user_repr"]
            behavior_user_repr = embedding_state["behavior_user_repr"]
            expected_user_shape = tuple(user_repr.shape)
            if (
                tuple(social_user_repr.shape) != expected_user_shape
                or tuple(behavior_user_repr.shape) != expected_user_shape
            ):
                raise ValueError(
                    "Full/social/behavior user representations must have identical shapes"
                )
        else:
            user_repr, item_repr = model.compute_all_embeddings(
                user_to_item,
                item_to_user,
                social_matrix,
            )
    topk_predictions: dict[int, list[int]] = {}
    topk_scores: dict[int, list[float]] = {}
    branch_scores: dict[str, dict[int, list[float]]] = {
        "full": {},
        "social": {},
        "behavior": {},
    }

    for start in range(0, dataset_bundle.num_users, user_batch_size):
        user_ids = list(range(start, min(start + user_batch_size, dataset_bundle.num_users)))
        scores = model.full_sort_scores(
            user_repr=user_repr,
            item_repr=item_repr,
            user_ids=torch.tensor(user_ids, dtype=torch.long, device=device),
        )
        for row_idx, user_id in enumerate(user_ids):
            seen_items = history.get(user_id, set())
            if seen_items:
                scores[row_idx, list(seen_items)] = float("-inf")
        if return_branch_scores:
            # 需要分支评分的调用方的对照实验会分别生成多个防御运行。确定性的item ID破同分
            # 保证这些运行的原始Top-L逐用户完全一致，让候选策略成为唯一实验变量。
            top_scores, top_items = _rank_full_scores_stably(scores, topk)
        else:
            top_scores, top_items = torch.topk(scores, k=topk, dim=1)
        if return_branch_scores:
            batch_users = torch.tensor(user_ids, dtype=torch.long, device=device)
            # Full排序已经固定唯一Top-L；另外两路只对这L个物品点积，避免再创建
            # 两张 ``[用户批量, 全物品数]`` 分数矩阵造成不必要的显存开销。
            selected_item_repr = item_repr[top_items]
            selected_social_scores = (
                social_user_repr[batch_users].unsqueeze(1) * selected_item_repr
            ).sum(dim=-1)
            selected_behavior_scores = (
                behavior_user_repr[batch_users].unsqueeze(1) * selected_item_repr
            ).sum(dim=-1)
        for row_idx, user_id in enumerate(user_ids):
            # SRLC 候选池必须全部是合法未见物品；如果数量不足，
            # ``torch.topk`` 会把已屏蔽的 ``-inf`` 历史物品带回结果。检查只在
            # SRLC 请求分数时启用，保持原有防御的公共 Top-K 行为不变。
            if return_scores and not torch.isfinite(top_scores[row_idx]).all():
                raise ValueError(
                    f"User {user_id} has fewer than {topk} unseen items after history masking"
                )
            topk_predictions[user_id] = top_items[row_idx].cpu().tolist()
            if return_scores:
                topk_scores[user_id] = top_scores[row_idx].detach().cpu().tolist()
            if return_branch_scores:
                if not (
                    torch.isfinite(top_scores[row_idx]).all()
                    and torch.isfinite(selected_social_scores[row_idx]).all()
                    and torch.isfinite(selected_behavior_scores[row_idx]).all()
                ):
                    raise ValueError(
                        f"User {user_id} has invalid branch scores in its Top-{topk}"
                    )
                branch_scores["full"][user_id] = (
                    top_scores[row_idx].detach().cpu().tolist()
                )
                branch_scores["social"][user_id] = (
                    selected_social_scores[row_idx].detach().cpu().tolist()
                )
                branch_scores["behavior"][user_id] = (
                    selected_behavior_scores[row_idx].detach().cpu().tolist()
                )
    if return_branch_scores:
        return topk_predictions, branch_scores
    if return_scores:
        return topk_predictions, topk_scores
    return topk_predictions
