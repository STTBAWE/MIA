"""把目标推荐器Top-K输出转换为影子推荐器的带权交互图。

排名越靠前的推荐物品权重越高，Stage 2据此训练影子推荐器，模拟攻击者只能观察
推荐列表而看不到目标模型内部参数的黑盒场景。
"""

from __future__ import annotations

import math

from utils.progress import progress


def build_rank_scores(topk_length: int) -> list[float]:
    """生成从1线性下降到0的排名分数。"""

    if topk_length <= 0:
        return []
    if topk_length == 1:
        return [1.0]
    return [1.0 - (rank / (topk_length - 1)) for rank in range(topk_length)]


def build_rank_weights(topk_length: int, beta: float) -> list[float]:
    """对排名分数做温度为beta的softmax，得到和为1的样本权重。"""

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
    """展开所有用户Top-K，输出Stage 2使用的 ``(用户,物品,排名权重)``。"""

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
