"""攻击二分类和传统Top-K推荐指标的纯Python实现。

Stage 4由验证集确定正式F1阈值，同时保留固定0.5回归指标；AUC通过带并列分数处理
的秩统计计算。
推荐最终1+999指标由 ``sampled_ranking.py`` 批量实现。
"""

from __future__ import annotations

import math


F1_THRESHOLD_SELECTION_PROTOCOL = "validation_f1_max_v1"


def select_f1_threshold(probabilities: list[float], labels: list[int]) -> float:
    """只使用验证集概率选择F1最大的确定性阈值。

    候选包含每个唯一预测概率和0.5。F1并列时先选择最接近0.5的阈值，距离仍
    相同时选择较高阈值，使同一输入在不同平台得到相同结果。实现按概率分组扫描，
    复杂度为 ``O(N log N)``，不会在每个候选上重复遍历全部样本。

    Args:
        probabilities: 验证集正类概率，必须有限且位于 ``[0,1]``。
        labels: 与概率一一对应的二元标签。

    Returns:
        冻结后供balanced、x10和x100共同使用的阈值。

    Raises:
        ValueError: 输入为空、长度不一致或包含非法概率/标签。
    """

    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("Validation probabilities and labels must be non-empty and aligned.")
    if any(not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0 for value in probabilities):
        raise ValueError("Validation probabilities must be finite values in [0, 1].")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Validation labels must be binary values 0 or 1.")

    total_positive = sum(labels)
    sorted_pairs = sorted(
        zip(probabilities, labels, strict=False),
        key=lambda entry: entry[0],
        reverse=True,
    )
    candidates: list[tuple[float, float]] = []  # (F1, threshold)
    true_positive = 0
    predicted_positive = 0
    index = 0
    while index < len(sorted_pairs):
        threshold = float(sorted_pairs[index][0])
        next_index = index
        group_positive = 0
        while (
            next_index < len(sorted_pairs)
            and float(sorted_pairs[next_index][0]) == threshold
        ):
            group_positive += int(sorted_pairs[next_index][1])
            next_index += 1
        predicted_positive += next_index - index
        true_positive += group_positive
        denominator = predicted_positive + total_positive
        f1 = 0.0 if denominator == 0 else 2.0 * true_positive / denominator
        candidates.append((f1, threshold))
        index = next_index

    metrics_at_half = binary_classification_metrics(probabilities, labels, threshold=0.5)
    candidates.append((metrics_at_half["f1"], 0.5))
    best_f1 = max(value[0] for value in candidates)
    tied = [
        threshold
        for f1, threshold in candidates
        if math.isclose(f1, best_f1, rel_tol=1e-12, abs_tol=1e-12)
    ]
    return min(tied, key=lambda threshold: (abs(threshold - 0.5), -threshold))


def binary_classification_metrics(
    probabilities: list[float],
    labels: list[int],
    threshold: float = 0.5,
) -> dict[str, float]:
    """从概率和 0/1 标签计算 AUC、accuracy、precision、recall 及 F1。

    Args:
        probabilities: 正类连续概率；AUC 直接使用这些值。
        labels: 与概率一一对应的 0/1 真值。
        threshold: 仅用于阈值类指标的判定边界。

    Returns:
        五项二分类指标字典，所有值均位于 ``[0,1]``。

    Raises:
        ValueError: 输入长度不一致或没有样本。
    """

    # 1. 校验预测与标签一一对应且非空。
    if len(probabilities) != len(labels):
        raise ValueError("Probabilities and labels must have identical lengths.")
    if not probabilities:
        raise ValueError("At least one prediction is required.")

    # 2. 固定阈值只影响 accuracy/precision/recall/F1，不参与 AUC。
    tp = fp = tn = fn = 0
    for probability, label in zip(probabilities, labels, strict=False):
        prediction = 1 if probability >= threshold else 0
        if prediction == 1 and label == 1:
            tp += 1
        elif prediction == 1 and label == 0:
            fp += 1
        elif prediction == 0 and label == 0:
            tn += 1
        else:
            fn += 1

    accuracy = (tp + tn) / max(1, len(labels))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    if precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    # 3. AUC 使用连续概率的秩统计，避免先阈值化造成信息损失。
    auc = roc_auc(probabilities, labels)
    return {
        "auc": auc,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def roc_auc(probabilities: list[float], labels: list[int]) -> float:
    """用Mann–Whitney秩统计计算ROC-AUC，并对同分样本取平均秩。"""

    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return 0.5

    sorted_pairs = sorted(zip(probabilities, labels, strict=False), key=lambda entry: entry[0])
    rank_sum = 0.0
    rank = 1
    index = 0
    while index < len(sorted_pairs):
        next_index = index
        while (
            next_index < len(sorted_pairs)
            and math.isclose(sorted_pairs[next_index][0], sorted_pairs[index][0], rel_tol=1e-12, abs_tol=1e-12)
        ):
            next_index += 1
        average_rank = (rank + (rank + (next_index - index) - 1)) / 2.0
        positive_count = sum(label for _, label in sorted_pairs[index:next_index])
        rank_sum += average_rank * positive_count
        rank += next_index - index
        index = next_index

    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def recall_at_k(predicted: list[int], ground_truth: set[int], k: int) -> float:
    """计算单个候选集合的Recall@K。"""

    if not ground_truth:
        return 0.0
    return len(set(predicted[:k]).intersection(ground_truth)) / len(ground_truth)


def ndcg_at_k(predicted: list[int], ground_truth: set[int], k: int) -> float:
    """计算单个候选集合的NDCG@K。"""

    dcg = 0.0
    for rank, item_id in enumerate(predicted[:k], start=1):
        if item_id in ground_truth:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(ground_truth), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg
