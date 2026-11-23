"""不同社交推荐数据集共享的清洗和交互留一划分逻辑。

预处理先按社交度数、用户交互数和物品交互数迭代过滤，再为每位合格用户保留
一个测试物品、条件允许时再保留一个验证物品。该划分在所有防御之间共享。
"""

from __future__ import annotations

from collections import Counter, defaultdict
import random

InteractionRecord = tuple[str, str, float, float | None]


def leave_one_out_split_interactions(
    interactions: list[tuple[int, int, float]],
    seed: int,
) -> tuple[
    list[tuple[int, int, float]],
    list[tuple[int, int, float]],
    list[tuple[int, int, float]],
]:
    """按用户执行 leave-one-out 交互划分，不依赖 PyTorch 数据集对象。

    Args:
        interactions: 已映射的 ``(user,item,weight)`` 三元组。
        seed: 控制每位用户留出物品的确定性随机种子。

    Returns:
        ``(train, validation, test)`` 三个互斥交互列表。
    """
    # 1. 先按用户和物品分组；同一用户—物品的重复记录必须留在同一划分。
    interactions_by_user: dict[int, dict[int, list[tuple[int, int, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for interaction in interactions:
        user_id, item_id, _ = interaction
        interactions_by_user[user_id][item_id].append(interaction)

    # 2. 用局部随机源为每位用户选择一个测试物品和可选验证物品。
    rng = random.Random(seed)
    train_interactions: list[tuple[int, int, float]] = []
    val_interactions: list[tuple[int, int, float]] = []
    test_interactions: list[tuple[int, int, float]] = []
    # 3. 物品不足时优先保证训练集；至少三个不同物品时才额外留验证物品。
    for user_id in sorted(interactions_by_user):
        item_groups = interactions_by_user[user_id]
        if len(item_groups) < 2:
            for item_id in sorted(item_groups):
                train_interactions.extend(item_groups[item_id])
            continue
        candidate_items = sorted(item_groups)
        test_item_id = rng.choice(candidate_items)
        val_item_id = None
        remaining_items = [item_id for item_id in candidate_items if item_id != test_item_id]
        if len(remaining_items) >= 2:
            val_item_id = rng.choice(remaining_items)
        for item_id in sorted(item_groups):
            if item_id == test_item_id:
                test_interactions.extend(item_groups[item_id])
            elif item_id == val_item_id:
                val_interactions.extend(item_groups[item_id])
            else:
                train_interactions.extend(item_groups[item_id])
    # 4. 三个列表仍保留输入三元组中的权重，供后续统一写盘。
    return train_interactions, val_interactions, test_interactions


def canonical_raw_edge(user_u: str, user_v: str) -> tuple[str, str]:
    """把原始字符串用户边规范为较小ID在前的无向边。"""

    if user_u == user_v:
        raise ValueError("Self-loops are not supported in social edges.")
    return (user_u, user_v) if user_u < user_v else (user_v, user_u)


def make_social_edges_undirected(edges: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """去除方向和重复项，得到排序后的唯一无向社交边。"""

    return sorted({canonical_raw_edge(user_u, user_v) for user_u, user_v in edges})


def build_social_neighbors(edges: list[tuple[str, str]]) -> dict[str, set[str]]:
    """建立字符串用户ID到无向邻居集合的映射。"""

    neighbors: dict[str, set[str]] = defaultdict(set)
    for user_u, user_v in edges:
        neighbors[user_u].add(user_v)
        neighbors[user_v].add(user_u)
    return neighbors


def iteratively_filter_social_users(
    users: set[str],
    edges: list[tuple[str, str]],
    min_social_neighbors: int,
) -> set[str]:
    """反复删除社交度数不足用户，直到剩余诱导子图稳定。"""

    if min_social_neighbors <= 0:
        return set(users)

    retained_users = set(users)
    changed = True
    while changed:
        changed = False
        retained_edges = [
            (user_u, user_v)
            for user_u, user_v in edges
            if user_u in retained_users and user_v in retained_users
        ]
        neighbors = build_social_neighbors(retained_edges)
        low_degree_users = {
            user_id
            for user_id in retained_users
            if len(neighbors.get(user_id, set())) < min_social_neighbors
        }
        if low_degree_users:
            retained_users.difference_update(low_degree_users)
            changed = True
    return retained_users


def apply_social_rec_cleaning(
    raw_interactions: list[InteractionRecord],
    raw_edges: list[tuple[str, str]],
    config: dict,
    *,
    dataset_supports_raw_score_filter: bool,
) -> tuple[list[InteractionRecord], list[tuple[str, str]], dict]:
    """联合清洗交互和社交图，并返回清洗统计。

    用户/物品过滤必须迭代进行，因为删除低频用户会进一步降低物品频次，反之亦然。

    Args:
        raw_interactions: 使用原始字符串 ID 的交互记录。
        raw_edges: 使用原始字符串 ID 的社交边。
        config: 含最少交互、物品频次和社交度数的配置。
        dataset_supports_raw_score_filter: 当前格式是否提供可用于阈值过滤的原始分数。

    Returns:
        清洗后的交互、无向社交边及逐项计数统计。

    Raises:
        ValueError: 请求了当前格式不支持的原始评分过滤。
    """

    preprocessing_cfg = config.get("preprocessing", {})
    min_user_interactions = int(preprocessing_cfg.get("min_user_interactions", 0))
    min_item_interactions = int(preprocessing_cfg.get("min_item_interactions", 0))
    min_social_neighbors = int(preprocessing_cfg.get("min_social_neighbors", 0))
    min_raw_interaction_score = preprocessing_cfg.get("min_raw_interaction_score")
    min_raw_interaction_score = (
        float(min_raw_interaction_score) if min_raw_interaction_score is not None else None
    )
    require_social_users_for_interactions = bool(
        preprocessing_cfg.get("require_social_users_for_interactions", True)
    )
    force_undirected_social = bool(preprocessing_cfg.get("force_undirected_social", True))

    # 1. 规范社交图，并先执行最小社交度数的稳定过滤。
    social_edges = make_social_edges_undirected(raw_edges) if force_undirected_social else list(raw_edges)
    social_users = {user_id for edge in social_edges for user_id in edge}
    retained_social_users = iteratively_filter_social_users(
        users=set(social_users),
        edges=social_edges,
        min_social_neighbors=min_social_neighbors,
    )

    # 2. 仅对确实提供原始评分的数据集应用评分阈值。
    score_filtered_interactions: list[InteractionRecord] = []
    for user_id, item_id, weight, raw_score in raw_interactions:
        if dataset_supports_raw_score_filter and min_raw_interaction_score is not None:
            if raw_score is None:
                raise ValueError(
                    "Raw score filtering is enabled, but the dataset does not provide a raw score column."
                )
            if raw_score < min_raw_interaction_score:
                continue
        score_filtered_interactions.append((user_id, item_id, weight, raw_score))

    # 3. 迭代执行用户/物品频次过滤，直到交互集合不再变化。
    current_interactions = score_filtered_interactions
    while True:
        interaction_count_by_user = Counter(user_id for user_id, _, _, _ in current_interactions)
        interaction_count_by_item = Counter(item_id for _, item_id, _, _ in current_interactions)

        retained_interaction_users = {
            user_id
            for user_id, count in interaction_count_by_user.items()
            if count >= min_user_interactions
        }
        retained_items = {
            item_id
            for item_id, count in interaction_count_by_item.items()
            if count >= min_item_interactions
        }
        if require_social_users_for_interactions:
            retained_interaction_users &= social_users
        retained_interaction_users &= retained_social_users

        next_interactions = [
            (user_id, item_id, weight, raw_score)
            for user_id, item_id, weight, raw_score in current_interactions
            if user_id in retained_interaction_users and item_id in retained_items
        ]
        if len(next_interactions) == len(current_interactions):
            current_interactions = next_interactions
            break
        current_interactions = next_interactions

    # 4. 根据最终保留用户同步裁剪社交边，并输出可审计统计。
    final_interaction_users = {user_id for user_id, _, _, _ in current_interactions}
    final_items = {item_id for _, item_id, _, _ in current_interactions}
    filtered_edges = [
        (user_u, user_v)
        for user_u, user_v in social_edges
        if user_u in retained_social_users and user_v in retained_social_users
    ]

    stats = {
        "raw_num_interactions": len(raw_interactions),
        "score_filtered_num_interactions": len(score_filtered_interactions),
        "raw_num_social_edges": len(raw_edges),
        "raw_num_social_users": len(social_users),
        "retained_num_interaction_users": len(final_interaction_users),
        "retained_num_social_users": len(retained_social_users),
        "retained_num_items": len(final_items),
        "retained_num_interactions": len(current_interactions),
        "retained_num_social_edges": len(filtered_edges),
        "min_user_interactions": min_user_interactions,
        "min_item_interactions": min_item_interactions,
        "min_social_neighbors": min_social_neighbors,
        "min_raw_interaction_score": min_raw_interaction_score,
        "require_social_users_for_interactions": require_social_users_for_interactions,
        "force_undirected_social": force_undirected_social,
    }
    return current_interactions, filtered_edges, stats
