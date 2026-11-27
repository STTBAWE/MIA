
from __future__ import annotations

import torch
from typing import Callable

from attacks.features import ObservedNeighborContext, build_attack_features
from utils.metrics import binary_classification_metrics


@torch.no_grad()
def score_pairs(
    model,
    user_representations: torch.Tensor,
    pairs: list[tuple[int, int]],
    device: torch.device,
    batch_size: int,
    feature_mode: str = "legacy",
    neighbor_context: ObservedNeighborContext | None = None,
    feature_builder: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> list[float]:


    model.eval()
    scores: list[float] = []
    user_representations = user_representations.to(device)
    for start in range(0, len(pairs), batch_size):
        batch_pairs = pairs[start : start + batch_size]
        left_ids = torch.tensor([pair[0] for pair in batch_pairs], dtype=torch.long, device=device)
        right_ids = torch.tensor([pair[1] for pair in batch_pairs], dtype=torch.long, device=device)
        if feature_builder is None:
            features = build_attack_features(
                user_representations=user_representations,
                left_ids=left_ids,
                right_ids=right_ids,
                feature_mode=feature_mode,
                neighbor_context=neighbor_context,
            )
        else:
            features = feature_builder(user_representations, left_ids, right_ids)
        logits = model(features)
        probabilities = torch.sigmoid(logits).cpu().tolist()
        scores.extend(probabilities)
    return scores


@torch.no_grad()
def evaluate_pair_set(
    model,
    user_representations: torch.Tensor,
    positive_pairs: list[tuple[int, int]],
    negative_pairs: list[tuple[int, int]],
    device: torch.device,
    batch_size: int,
    threshold: float,
    feature_mode: str = "legacy",
    neighbor_context: ObservedNeighborContext | None = None,
    feature_builder: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> dict[str, float]:


    pairs = list(positive_pairs) + list(negative_pairs)
    labels = [1] * len(positive_pairs) + [0] * len(negative_pairs)
    probabilities = score_pairs(
        model=model,
        user_representations=user_representations,
        pairs=pairs,
        device=device,
        batch_size=batch_size,
        feature_mode=feature_mode,
        neighbor_context=neighbor_context,
        feature_builder=feature_builder,
    )
    return binary_classification_metrics(probabilities, labels, threshold=threshold)


@torch.no_grad()
def score_pair_set(
    model,
    user_representations: torch.Tensor,
    positive_pairs: list[tuple[int, int]],
    negative_pairs: list[tuple[int, int]],
    device: torch.device,
    batch_size: int,
    feature_mode: str = "legacy",
    neighbor_context: ObservedNeighborContext | None = None,
    feature_builder: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> tuple[list[float], list[int]]:


    pairs = list(positive_pairs) + list(negative_pairs)
    labels = [1] * len(positive_pairs) + [0] * len(negative_pairs)
    probabilities = score_pairs(
        model=model,
        user_representations=user_representations,
        pairs=pairs,
        device=device,
        batch_size=batch_size,
        feature_mode=feature_mode,
        neighbor_context=neighbor_context,
        feature_builder=feature_builder,
    )
    return probabilities, labels
