
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
import struct

import torch
from torch import nn

from data.dataset import build_interaction_history


SAMPLED_RANKING_PROTOCOL = "sampled_1p999_unique_v1"
DEFENSE_REAPPLIED_SAMPLED_RANKING_PROTOCOL = (
    "sampled_1p999_defense_reapplication_v1"
)
_SPLIT_OFFSETS = {"validation": 7_919, "test": 15_485}
Interaction = tuple[int, int, float]


@dataclass(slots=True)
class SampledRankingData:

    users: torch.Tensor
    candidates: torch.Tensor
    split_name: str
    candidate_seed: int
    num_negatives: int
    candidate_sha256: str


def _user_seed(base_seed: int, split_name: str, user_id: int) -> int:

    if split_name not in _SPLIT_OFFSETS:
        raise ValueError(f"Unsupported sampled-ranking split: {split_name!r}")
    return int(base_seed) * 1_000_003 + _SPLIT_OFFSETS[split_name] + int(user_id) * 97_409


def _sample_unique_negatives(
    *,
    num_items: int,
    forbidden_items: set[int],
    positive_item: int,
    num_negatives: int,
    seed: int,
) -> list[int]:


    legal_count = num_items - len({item for item in forbidden_items if 0 <= item < num_items})
    if positive_item not in forbidden_items:
        legal_count -= 1
    if legal_count < num_negatives:
        raise ValueError(
            "Strict sampled ranking requires unique legal negatives, but the candidate pool is too small: "
            f"legal={legal_count}, requested={num_negatives}."
        )

    rng = random.Random(seed)
    sampled: list[int] = []
    sampled_set: set[int] = set()
    max_attempts = max(2_000, num_negatives * 50)
    attempts = 0
    while len(sampled) < num_negatives and attempts < max_attempts:
        candidate = rng.randrange(num_items)
        attempts += 1
        if (
            candidate == positive_item
            or candidate in forbidden_items
            or candidate in sampled_set
        ):
            continue
        sampled.append(candidate)
        sampled_set.add(candidate)

    if len(sampled) < num_negatives:
        available = [
            item_id
            for item_id in range(num_items)
            if item_id != positive_item
            and item_id not in forbidden_items
            and item_id not in sampled_set
        ]
        needed = num_negatives - len(sampled)
        if len(available) < needed:
            raise ValueError(
                "Strict sampled ranking could not complete unique negative sampling: "
                f"available={len(available)}, needed={needed}."
            )
        sampled.extend(rng.sample(available, needed))
    return sampled


def candidate_sha256(users: torch.Tensor, candidates: torch.Tensor) -> str:

    digest = hashlib.sha256()
    for value in users.detach().cpu().reshape(-1).tolist():
        digest.update(struct.pack("<q", int(value)))
    for value in candidates.detach().cpu().reshape(-1).tolist():
        digest.update(struct.pack("<q", int(value)))
    return digest.hexdigest()


def build_sampled_ranking_data(
    *,
    num_items: int,
    train_interactions: list[Interaction],
    val_interactions: list[Interaction],
    test_interactions: list[Interaction],
    positive_interactions: list[Interaction],
    num_negatives: int,
    seed: int,
    split_name: str,
) -> SampledRankingData | None:


    if not positive_interactions:
        return None
    if num_negatives < 1:
        raise ValueError("num_negatives must be positive")

    forbidden_history = build_interaction_history(
        train_interactions + val_interactions + test_interactions
    )
    positives_by_user: dict[int, set[int]] = {}
    for user_id, item_id, _ in positive_interactions:
        positives_by_user.setdefault(user_id, set()).add(item_id)

    users: list[int] = []
    candidates: list[list[int]] = []
    for user_id in sorted(positives_by_user):
        positive_items = positives_by_user[user_id]
        if len(positive_items) != 1:
            raise ValueError(
                "The 1+N protocol requires exactly one positive per evaluated user; "
                f"user={user_id} has {len(positive_items)} positives."
            )
        positive_item = next(iter(positive_items))
        negatives = _sample_unique_negatives(
            num_items=num_items,
            forbidden_items=forbidden_history.get(user_id, set()),
            positive_item=positive_item,
            num_negatives=num_negatives,
            seed=_user_seed(seed, split_name, user_id),
        )
        users.append(user_id)
        candidates.append([positive_item, *negatives])

    if not users:
        return None
    user_tensor = torch.tensor(users, dtype=torch.long)
    candidate_tensor = torch.tensor(candidates, dtype=torch.long)
    return SampledRankingData(
        users=user_tensor,
        candidates=candidate_tensor,
        split_name=split_name,
        candidate_seed=int(seed),
        num_negatives=int(num_negatives),
        candidate_sha256=candidate_sha256(user_tensor, candidate_tensor),
    )


def score_sampled_candidates_from_embeddings(
    *,
    user_embeddings: torch.Tensor,
    item_embeddings: torch.Tensor,
    ranking_data: SampledRankingData,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:


    if user_embeddings.ndim != 2 or item_embeddings.ndim != 2:
        raise ValueError("User and item embeddings must both be two-dimensional")
    if user_embeddings.shape[1] != item_embeddings.shape[1]:
        raise ValueError("User and item embedding dimensions must match")
    if ranking_data.candidates.ndim != 2:
        raise ValueError("Sampled-ranking candidates must be a two-dimensional tensor")
    if ranking_data.users.numel() != ranking_data.candidates.shape[0]:
        raise ValueError("Sampled-ranking users and candidate rows must have equal length")
    if batch_size <= 0:
        raise ValueError("Sampled-ranking batch_size must be positive")
    if ranking_data.users.numel() == 0:
        raise ValueError("Sampled-ranking data contains no evaluated users")
    if int(ranking_data.users.min()) < 0 or int(ranking_data.users.max()) >= user_embeddings.shape[0]:
        raise ValueError("Sampled-ranking user id is outside the embedding table")
    if (
        int(ranking_data.candidates.min()) < 0
        or int(ranking_data.candidates.max()) >= item_embeddings.shape[0]
    ):
        raise ValueError("Sampled-ranking item id is outside the embedding table")

    user_embeddings_device = user_embeddings.to(device)
    item_embeddings_device = item_embeddings.to(device)
    score_batches: list[torch.Tensor] = []
    with torch.no_grad():
        total = int(ranking_data.users.numel())
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            users = ranking_data.users[start:end].to(device)
            candidates = ranking_data.candidates[start:end].to(device)
            scores = (
                user_embeddings_device[users].unsqueeze(1)
                * item_embeddings_device[candidates]
            ).sum(dim=-1)
            score_batches.append(scores.detach().cpu())
    return torch.cat(score_batches, dim=0)


def score_sampled_candidates(
    *,
    model: nn.Module,
    user_to_item: torch.Tensor,
    item_to_user: torch.Tensor,
    social_matrix: torch.Tensor,
    ranking_data: SampledRankingData,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:


    was_training = model.training
    model.eval()
    with torch.no_grad():
        user_embeddings, item_embeddings = model.compute_all_embeddings(
            user_to_item,
            item_to_user,
            social_matrix,
        )
        scores = score_sampled_candidates_from_embeddings(
            user_embeddings=user_embeddings,
            item_embeddings=item_embeddings,
            ranking_data=ranking_data,
            device=device,
            batch_size=batch_size,
        )
    if was_training:
        model.train()
    return scores


def score_sampled_candidate_channels(
    *,
    model: nn.Module,
    user_to_item: torch.Tensor,
    item_to_user: torch.Tensor,
    social_matrix: torch.Tensor,
    ranking_data: SampledRankingData,
    device: torch.device,
    batch_size: int,
) -> dict[str, torch.Tensor]:


    if batch_size <= 0:
        raise ValueError("Sampled branch-score batch_size must be positive")
    was_training = model.training
    model.eval()
    score_batches: dict[str, list[torch.Tensor]] = {
        "full": [],
        "social": [],
        "behavior": [],
    }
    with torch.no_grad():
        state = model.compute_all_embeddings_with_state(
            user_to_item,
            item_to_user,
            social_matrix,
        )
        user_views = {
            "full": state["user_repr"],
            "social": state["social_user_repr"],
            "behavior": state["behavior_user_repr"],
        }
        item_embeddings = state["item_repr"]
        expected_shape = tuple(user_views["full"].shape)
        if any(tuple(view.shape) != expected_shape for view in user_views.values()):
            raise ValueError(
                "Sampled Full/Social/Behavior user representations have different shapes"
            )
        total = int(ranking_data.users.numel())
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            users = ranking_data.users[start:end].to(device)
            candidates = ranking_data.candidates[start:end].to(device)
            candidate_items = item_embeddings[candidates]
            for channel_name, user_embeddings in user_views.items():
                scores = (
                    user_embeddings[users].unsqueeze(1) * candidate_items
                ).sum(dim=-1)
                score_batches[channel_name].append(scores.detach().cpu())
    if was_training:
        model.train()
    channels = {
        name: torch.cat(batches, dim=0)
        for name, batches in score_batches.items()
    }
    expected_score_shape = tuple(ranking_data.candidates.shape)
    for name, scores in channels.items():
        if tuple(scores.shape) != expected_score_shape or not torch.isfinite(scores).all():
            raise ValueError(
                f"Sampled {name} score channel is invalid: shape={tuple(scores.shape)}"
            )
    return channels


def rank_sampled_candidate_channels(
    *,
    ranking_data: SampledRankingData,
    score_channels: dict[str, torch.Tensor],
    top_l: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:


    required = {"full", "social", "behavior"}
    if set(score_channels) != required:
        raise ValueError("Sampled score channels must be exactly full/social/behavior")
    candidate_shape = tuple(ranking_data.candidates.shape)
    if not 0 < top_l <= candidate_shape[1]:
        raise ValueError(f"Sampled branch-risk Top-L must lie in [1, {candidate_shape[1]}]")
    for name, scores in score_channels.items():
        if tuple(scores.shape) != candidate_shape or not torch.isfinite(scores).all():
            raise ValueError(f"Sampled {name} score channel does not align with candidates")
    order = torch.argsort(
        score_channels["full"].detach().cpu(),
        dim=1,
        descending=True,
        stable=True,
    )[:, :top_l]
    ranked_items = torch.gather(
        ranking_data.candidates.detach().cpu(),
        1,
        order,
    )
    ranked_scores = {
        name: torch.gather(scores.detach().cpu(), 1, order)
        for name, scores in score_channels.items()
    }
    return ranked_items, ranked_scores


def rank_sampled_candidates(
    *,
    ranking_data: SampledRankingData,
    candidate_scores: torch.Tensor,
    top_l: int,
) -> dict[int, list[int]]:

    if tuple(candidate_scores.shape) != tuple(ranking_data.candidates.shape):
        raise ValueError(
            "Candidate score shape differs from sampled-ranking candidates: "
            f"scores={tuple(candidate_scores.shape)}, "
            f"candidates={tuple(ranking_data.candidates.shape)}"
        )
    candidate_count = int(ranking_data.candidates.shape[1])
    if not 0 < top_l <= candidate_count:
        raise ValueError(
            f"Sampled Top-L must lie in [1, {candidate_count}], got {top_l}"
        )
    if not torch.isfinite(candidate_scores).all():
        raise ValueError("Sampled-ranking candidate scores contain non-finite values")

    scores_cpu = candidate_scores.detach().to(device="cpu")
    candidates_cpu = ranking_data.candidates.detach().to(device="cpu")
    sorted_columns = torch.argsort(
        scores_cpu,
        dim=1,
        descending=True,
        stable=True,
    )[:, :top_l]
    ranked_items = torch.gather(candidates_cpu, 1, sorted_columns)
    users = [int(user_id) for user_id in ranking_data.users.tolist()]
    return {
        user_id: [int(item_id) for item_id in ranked_items[row_index].tolist()]
        for row_index, user_id in enumerate(users)
    }


def sampled_topk_sha256(
    ranking_data: SampledRankingData,
    ranked_topk: dict[int, list[int]],
) -> str:

    aligned = _validate_sampled_topk(ranked_topk, ranking_data)
    return candidate_sha256(ranking_data.users, aligned)


def _validate_sampled_topk(
    ranked_topk: dict[int, list[int]],
    ranking_data: SampledRankingData,
) -> torch.Tensor:

    users = [int(user_id) for user_id in ranking_data.users.tolist()]
    if set(ranked_topk) != set(users):
        raise ValueError("Sampled Top-K must cover exactly the sampled-ranking users")
    lengths = {len(ranked_topk[user_id]) for user_id in users}
    if len(lengths) != 1 or next(iter(lengths), 0) <= 0:
        raise ValueError("Sampled Top-K must use one positive fixed length")
    rows: list[list[int]] = []
    for row_index, user_id in enumerate(users):
        items = [int(item_id) for item_id in ranked_topk[user_id]]
        if len(set(items)) != len(items):
            raise ValueError(f"Sampled Top-K for user {user_id} contains duplicates")
        candidate_items = set(
            int(item_id) for item_id in ranking_data.candidates[row_index].tolist()
        )
        if any(item_id not in candidate_items for item_id in items):
            raise ValueError(
                f"Sampled Top-K for user {user_id} contains an item outside its 1+999 candidates"
            )
        rows.append(items)
    return torch.tensor(rows, dtype=torch.long)


def evaluate_defended_sampled_topk(
    *,
    ranking_data: SampledRankingData,
    defended_topk: dict[int, list[int]],
) -> dict[str, float]:

    aligned_topk = _validate_sampled_topk(defended_topk, ranking_data)
    positive_items = ranking_data.candidates[:, 0].detach().cpu().unsqueeze(1)
    positive_matches = aligned_topk.eq(positive_items)
    match_counts = positive_matches.sum(dim=1)
    if bool((match_counts > 1).any()):
        raise ValueError("A sampled Top-K row contains the positive item more than once")

    topk = int(aligned_topk.shape[1])
    ranks = torch.full(
        (aligned_topk.shape[0],),
        max(topk, 10),
        dtype=torch.long,
    )
    present = match_counts == 1
    if bool(present.any()):
        ranks[present] = positive_matches[present].to(torch.long).argmax(dim=1)
    rank_float = ranks.float()
    discount = 1.0 / torch.log2(rank_float + 2.0)
    hit5 = ranks < 5
    hit10 = ranks < 10
    denominator = max(1, int(ranking_data.users.numel()))
    metrics = {
        "hr_at_5": float(hit5.sum().item()) / denominator,
        "hr_at_10": float(hit10.sum().item()) / denominator,
        "ndcg_at_5": float(
            torch.where(hit5, discount, torch.zeros_like(discount)).sum().item()
        ) / denominator,
        "ndcg_at_10": float(
            torch.where(hit10, discount, torch.zeros_like(discount)).sum().item()
        ) / denominator,
    }
    for name, value in metrics.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"Invalid defended sampled-ranking metric {name}={value}; expected [0, 1]."
            )
    return metrics


def evaluate_defended_sampled_topk_at_k(
    *,
    ranking_data: SampledRankingData,
    defended_topk: dict[int, list[int]],
) -> dict[str, float | int]:

    aligned_topk = _validate_sampled_topk(defended_topk, ranking_data)
    positive_items = ranking_data.candidates[:, 0].detach().cpu().unsqueeze(1)
    matches = aligned_topk.eq(positive_items)
    match_counts = matches.sum(dim=1)
    if bool((match_counts > 1).any()):
        raise ValueError("A sampled Top-K row contains the positive item more than once")
    topk = int(aligned_topk.shape[1])
    ranks = torch.full((aligned_topk.shape[0],), topk, dtype=torch.long)
    present = match_counts == 1
    if bool(present.any()):
        ranks[present] = matches[present].to(torch.long).argmax(dim=1)
    discounts = 1.0 / torch.log2(ranks.float() + 2.0)
    denominator = max(1, int(ranking_data.users.numel()))
    return {
        "hr_at_k": float(present.sum().item()) / denominator,
        "ndcg_at_k": float(
            torch.where(present, discounts, torch.zeros_like(discounts)).sum().item()
        )
        / denominator,
        "k": topk,
    }


def evaluate_sampled_ranking(
    *,
    model: nn.Module,
    user_to_item: torch.Tensor,
    item_to_user: torch.Tensor,
    social_matrix: torch.Tensor,
    ranking_data: SampledRankingData,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:


    was_training = model.training
    model.eval()
    hr5 = hr10 = ndcg5 = ndcg10 = 0.0
    with torch.no_grad():
        user_repr, item_repr = model.compute_all_embeddings(
            user_to_item,
            item_to_user,
            social_matrix,
        )
        total = int(ranking_data.users.numel())
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            users = ranking_data.users[start:end].to(device)
            candidates = ranking_data.candidates[start:end].to(device)
            scores = (user_repr[users].unsqueeze(1) * item_repr[candidates]).sum(dim=-1)
            ranks = (scores[:, 1:] > scores[:, :1]).sum(dim=1)
            rank_float = ranks.float()
            discount = 1.0 / torch.log2(rank_float + 2.0)
            hit5 = ranks < 5
            hit10 = ranks < 10
            hr5 += float(hit5.sum().item())
            hr10 += float(hit10.sum().item())
            ndcg5 += float(torch.where(hit5, discount, torch.zeros_like(discount)).sum().item())
            ndcg10 += float(torch.where(hit10, discount, torch.zeros_like(discount)).sum().item())

    if was_training:
        model.train()
    denominator = max(1, int(ranking_data.users.numel()))
    metrics = {
        "hr_at_5": hr5 / denominator,
        "hr_at_10": hr10 / denominator,
        "ndcg_at_5": ndcg5 / denominator,
        "ndcg_at_10": ndcg10 / denominator,
    }
    for name, value in metrics.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Invalid sampled-ranking metric {name}={value}; expected [0, 1].")
    return metrics
