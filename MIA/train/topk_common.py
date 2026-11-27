
from __future__ import annotations

import torch

from data.dataset import build_interaction_history


STABLE_FULL_RANKING_PROTOCOL = "full_score_desc_item_id_asc_stable_v1"


def _rank_full_scores_stably(
    scores: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:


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
            top_scores, top_items = _rank_full_scores_stably(scores, topk)
        else:
            top_scores, top_items = torch.topk(scores, k=topk, dim=1)
        if return_branch_scores:
            batch_users = torch.tensor(user_ids, dtype=torch.long, device=device)
            selected_item_repr = item_repr[top_items]
            selected_social_scores = (
                social_user_repr[batch_users].unsqueeze(1) * selected_item_repr
            ).sum(dim=-1)
            selected_behavior_scores = (
                behavior_user_repr[batch_users].unsqueeze(1) * selected_item_repr
            ).sum(dim=-1)
        for row_idx, user_id in enumerate(user_ids):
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
