
from __future__ import annotations

import math

from utils.progress import progress


def build_rank_scores(topk_length: int) -> list[float]:

    if topk_length <= 0:
        return []
    if topk_length == 1:
        return [1.0]
    return [1.0 - (rank / (topk_length - 1)) for rank in range(topk_length)]


def build_rank_weights(topk_length: int, beta: float) -> list[float]:

    scores = build_rank_scores(topk_length)
    if not scores:
        return []
    logits = [math.exp(beta * score) for score in scores]
    total = sum(logits)
    return [logit / total for logit in logits]


def build_rank_weighted_shadow_interactions(
    topk: dict[int, list[int]],
    beta: float,
) -> list[tuple[int, int, float]]:

    interactions: list[tuple[int, int, float]] = []
    user_iterator = progress(
        list(topk.items()),
        total=len(topk),
        desc="building shadow ui graph",
        leave=False,
    )
    for user_id, ranked_items in user_iterator:
        weights = build_rank_weights(len(ranked_items), beta)
        for item_id, weight in zip(ranked_items, weights, strict=False):
            interactions.append((user_id, item_id, weight))
    return interactions
