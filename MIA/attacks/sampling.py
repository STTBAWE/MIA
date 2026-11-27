
from __future__ import annotations

import hashlib
import random
from pathlib import Path

import torch

from data.io import canonical_edge, read_pairs_csv


UNIFORM_NEGATIVE_SAMPLING_METHOD = "observed_only_uniform_v2"


def negative_pair_exclusion(config: dict) -> tuple[set[tuple[int, int]], dict]:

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

    if num_users < 2:
        raise ValueError("At least two users are required")
    if target_count <= 0:
        raise ValueError("target_count must be positive")
    observed = {canonical_edge(left, right) for left, right in observed_edges}
    forbidden = observed | (excluded_pairs or set())
    if any(not 0 <= left < right < num_users for left, right in forbidden):
        raise ValueError("Negative-sampling pair contains invalid user IDs")
    legal_count = num_users * (num_users - 1) // 2 - len(forbidden)
    if target_count > legal_count:
        raise RuntimeError(
            f"Requested {target_count} unique negatives, but only {legal_count} are legal"
        )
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
    if len(negatives) != target_count:
        raise RuntimeError(
            "Unable to construct the requested unique negatives within the attempt budget"
        )
    return sorted(negatives)


class UniformUserNegativeSampler:


    def __init__(
        self,
        num_users: int,
        observed_edges: list[tuple[int, int]],
        num_negatives: int,
        seed: int,
    ) -> None:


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


        self._rng = random.Random(self.seed + int(epoch) * 1_000_003)

    def _sample_one(self, anchor: int, positive: int) -> list[int]:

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
