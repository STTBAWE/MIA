"""Stage 3和Stage 4的observed-only均匀负采样。

默认采样器只使用observed图，不查询隐藏关系标签。扩展固定评估实验时，可显式
排除无标签的评估用户对身份；其余未观测集合仍可能含隐藏真边。
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

import torch

from data.io import canonical_edge, read_pairs_csv


UNIFORM_NEGATIVE_SAMPLING_METHOD = "observed_only_uniform_v2"


def negative_pair_exclusion(config: dict) -> tuple[set[tuple[int, int]], dict]:
    """可选排除预先固定的评估对身份，不读取标签；默认不改变原负采样。"""
    setting = config.get("attack", {}).get("train_negative_pair_exclusion")
    if setting is None:
        return set(), {}
    if not isinstance(setting, dict) or setting.get("protocol") != "fixed_eval_pair_ids_v1":
        raise ValueError("Invalid fixed evaluation pair exclusion protocol")
    path = Path(setting["path"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != setting.get("sha256"):
        raise ValueError("Fixed evaluation pair exclusion file changed")
    return set(read_pairs_csv(path)), {
        "train_negative_exclusion_protocol": setting["protocol"],
        "train_negative_exclusion_sha256": digest,
    }


def generate_uniform_non_edges(
    num_users: int,
    observed_edges: list[tuple[int, int]],
    target_count: int,
    seed: int,
    excluded_pairs: set[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """生成唯一无向训练非边；可附加固定评估身份排除，不查询隐藏标签。

    Args:
        num_users: 零起始用户总数。
        observed_edges: 攻击者可见的训练正边。
        target_count: 所需唯一负边数量。
        seed: 局部确定性随机种子。
        excluded_pairs: 可选固定评估对身份，仅用于预先划分训练/评价，不含标签。

    Returns:
        排序后的唯一规范无向非边列表。

    Raises:
        ValueError: 用户数或目标数量非法。
        RuntimeError: 合法非边容量不足或尝试预算内无法采满。
    """
    # 1. 验证规模，并只根据 observed 图计算可用非边容量。
    if num_users < 2:
        raise ValueError("At least two users are required")
    if target_count <= 0:
        raise ValueError("target_count must be positive")
    observed = {canonical_edge(left, right) for left, right in observed_edges}
    # 默认集合及随机流与旧实现相同；只有显式要求时才排除评估对身份。
    forbidden = observed | (excluded_pairs or set())
    if any(not 0 <= left < right < num_users for left, right in forbidden):
        raise ValueError("Negative-sampling pair contains invalid user IDs")
    legal_count = num_users * (num_users - 1) // 2 - len(forbidden)
    if target_count > legal_count:
        raise RuntimeError(
            f"Requested {target_count} unique negatives, but only {legal_count} are legal"
        )
    # 2. 使用局部随机源拒绝采样自环和 observed 边，不检查隐藏真边。
    rng = random.Random(seed)
    negatives: set[tuple[int, int]] = set()
    max_attempts = max(10_000, target_count * 100)
    attempts = 0
    while len(negatives) < target_count and attempts < max_attempts:
        attempts += 1
        left = rng.randrange(num_users)
        right = rng.randrange(num_users - 1)
        if right >= left:
            right += 1
        pair = canonical_edge(left, right)
        if pair not in forbidden:
            negatives.add(pair)
    # 3. 达到尝试预算仍不足时明确失败，避免返回数量变化的训练集。
    if len(negatives) != target_count:
        raise RuntimeError(
            "Unable to construct the requested unique negatives within the attempt budget"
        )
    return sorted(negatives)


class UniformUserNegativeSampler:
    """为Stage 3按anchor采样确定性的非自身、非observed邻居用户。"""

    def __init__(
        self,
        num_users: int,
        observed_edges: list[tuple[int, int]],
        num_negatives: int,
        seed: int,
    ) -> None:
        """建立每个用户的observed邻居集合和独立伪随机数生成器。"""

        if num_users <= 1 or num_negatives <= 0:
            raise ValueError("num_users must exceed one and num_negatives must be positive")
        self.num_users = int(num_users)
        self.num_negatives = int(num_negatives)
        self.seed = int(seed)
        self.neighbors = [set() for _ in range(self.num_users)]
        for left, right in observed_edges:
            if not 0 <= left < self.num_users or not 0 <= right < self.num_users:
                raise ValueError("observed edge contains an out-of-range user id")
            if left == right:
                raise ValueError("observed edges must not contain self-loops")
            self.neighbors[left].add(right)
            self.neighbors[right].add(left)
        self._rng = random.Random(self.seed)

    def set_epoch(self, epoch: int) -> None:
        """按epoch重置随机流，使中断恢复仍能复现相同负样本。"""

        self._rng = random.Random(self.seed + int(epoch) * 1_000_003)

    def _sample_one(self, anchor: int, positive: int) -> list[int]:
        """为一个anchor无放回抽取指定数量合法负用户。"""

        if not 0 <= anchor < self.num_users or not 0 <= positive < self.num_users:
            raise ValueError("anchor or positive user id is out of range")
        forbidden = set(self.neighbors[anchor])
        forbidden.update((anchor, positive))
        legal_count = self.num_users - len(forbidden)
        if legal_count < self.num_negatives:
            raise RuntimeError(
                f"No sufficient legal negatives for anchor={anchor}: "
                f"required={self.num_negatives}, available={legal_count}"
            )
        selected: set[int] = set()
        max_attempts = max(100, self.num_negatives * 50)
        attempts = 0
        while len(selected) < self.num_negatives and attempts < max_attempts:
            attempts += 1
            candidate = self._rng.randrange(self.num_users)
            if candidate not in forbidden:
                selected.add(candidate)
        if len(selected) < self.num_negatives:
            legal = [
                user
                for user in range(self.num_users)
                if user not in forbidden and user not in selected
            ]
            selected.update(self._rng.sample(legal, self.num_negatives - len(selected)))
        values = sorted(selected)
        self._rng.shuffle(values)
        return values

    def sample_batch(
        self,
        anchors: torch.Tensor | list[int],
        positives: torch.Tensor | list[int],
    ) -> torch.Tensor:
        """批量采样并把结果放回anchor所在设备，输出形状为 ``[B,N]``。"""

        device = anchors.device if isinstance(anchors, torch.Tensor) else torch.device("cpu")
        anchor_values = anchors.detach().cpu().tolist() if isinstance(anchors, torch.Tensor) else list(anchors)
        positive_values = positives.detach().cpu().tolist() if isinstance(positives, torch.Tensor) else list(positives)
        if len(anchor_values) != len(positive_values):
            raise ValueError("anchors and positives must have the same length")
        sampled = [
            self._sample_one(int(anchor), int(positive))
            for anchor, positive in zip(anchor_values, positive_values, strict=True)
        ]
        return torch.tensor(sampled, dtype=torch.long, device=device)
