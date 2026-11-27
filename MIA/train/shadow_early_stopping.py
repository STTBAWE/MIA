
from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from train.early_stopping import EarlyStoppingSettings, clone_state_dict


def file_sha256(path: str | Path) -> str:

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_shadow_topk(topk: dict[int, list[int]], k: int) -> dict[str, list[tuple[int, int, float]]]:

    if k < 3 or not topk:
        raise ValueError("Published Top-K shadow leave-two-out requires nonempty Top-K with K >= 3")
    splits: dict[str, list[tuple[int, int, float]]] = {name: [] for name in ("train", "validation", "holdout")}
    for user in sorted(topk):
        items = topk[user]
        if len(items) != k or len(set(items)) != k:
            raise ValueError("Published Top-K shadow Top-K must have exactly K unique items per user")
        splits["train"].extend((user, item, 1.0) for item in items[:-2])
        splits["validation"].append((user, items[-2], 1.0))
        splits["holdout"].append((user, items[-1], 1.0))
    return splits


def require_contract(payload: dict, expected: dict, source: str | Path) -> None:

    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"Incompatible shadow artifact {source}: {key} mismatch; rerun with a new run_tag")


class PublishedTopKShadowEarlyStopping:

    update_every_epoch = True

    def __init__(self, *, settings: EarlyStoppingSettings, seed: int, topk: dict[int, list[int]], num_items: int, contract: dict, scoring: str, state_prefix: str, existing_checkpoint: dict | None = None) -> None:

        self.settings = settings
        self.scoring = scoring
        self.state_prefix = state_prefix
        self.log_prefix = f"{state_prefix}/shadow"
        self.contract = contract
        self.topk = topk
        self.num_items = num_items
        self.users = sorted(topk)
        self.excluded = {user: set(items) for user, items in topk.items()}
        if any(len(items) >= num_items for items in self.excluded.values()):
            raise ValueError("Published Top-K shadow validation has no legal negative items")
        self.validation_rng = np.random.RandomState(seed)
        self.best_score, self.best_epoch = -math.inf, -1
        self.best_metrics: dict[str, float] = {}
        self.best_model_state: dict[str, torch.Tensor] | None = None
        self.last_metrics: dict[str, float] = {}
        self.last_candidate_sha256 = ""
        self.bad_count, self.stopped_early = 0, False
        self.history: list[dict[str, Any]] = []
        self.training_state: dict = {}
        if existing_checkpoint is not None:
            require_contract(existing_checkpoint, contract, "shadow checkpoint")
            state = existing_checkpoint.get(f"{self.state_prefix}_shadow_selection")
            if not state or "selected_model_state" not in existing_checkpoint:
                raise ValueError("Published Top-K shadow checkpoint lacks author-aligned early-stopping state")
            self.best_score, self.best_epoch = float(state["best_score"]), int(state["best_epoch"])
            self.best_metrics, self.last_metrics = state["best_metrics"], state["last_metrics"]
            self.best_model_state = clone_state_dict(existing_checkpoint["selected_model_state"])
            self.bad_count, self.stopped_early = int(state["bad_count"]), bool(state["stopped_early"])
            self.history = state["history"]
            self.last_candidate_sha256 = state["last_candidate_sha256"]
            name, keys, pos, has_gauss, cached = state["validation_rng_state"]
            self.validation_rng.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
            self.training_state = existing_checkpoint[f"{self.state_prefix}_shadow_training_state"]

    def should_validate(self, epoch: int) -> bool:

        return epoch % self.settings.eval_interval == 0

    def sample_candidates(self, users: list[int]) -> torch.Tensor:

        rows = []
        for user in users:
            remaining = self.settings.num_negatives
            accepted = []
            while remaining:
                draws = self.validation_rng.randint(0, self.num_items, remaining)
                legal = draws[~np.isin(draws, list(self.excluded[user]))]
                accepted.append(legal)
                remaining -= len(legal)
            negatives = np.concatenate(accepted)
            rows.append([self.topk[user][-2], *negatives.tolist()])
        return torch.tensor(rows, dtype=torch.long)

    @torch.no_grad()
    def evaluate(self, *, model, user_to_item, item_to_user, social_matrix, device) -> dict[str, float]:

        was_training = model.training
        model.eval()
        totals = {key: 0.0 for key in ("hr_at_5", "hr_at_10", "ndcg_at_5", "ndcg_at_10")}
        candidate_digest = hashlib.sha256()
        try:
            state = model.compute_all_embeddings_with_state(user_to_item, item_to_user, social_matrix)
            for start in range(0, len(self.users), self.settings.batch_size):
                users = self.users[start:start + self.settings.batch_size]
                candidates = self.sample_candidates(users)
                candidate_digest.update(candidates.numpy().astype("<i8").tobytes())
                candidates = candidates.to(device)
                if self.scoring == "smia_auxiliary":
                    social = (state["aux_social_user_repr"][users, None] * state["aux_social_item_repr"][candidates]).mean(dim=-1)
                    behavior = (state["aux_rating_user_repr"][users, None] * state["aux_rating_item_repr"][candidates]).mean(dim=-1)
                    scores = (social + behavior) / 2
                elif self.scoring == "main_fused":
                    scores = (state["user_repr"][users, None] * state["item_repr"][candidates]).sum(dim=-1)
                else:
                    raise ValueError(f"Unknown shadow validation scoring: {self.scoring}")
                _, order = torch.sort(scores, dim=-1, descending=True)
                ranks = torch.argwhere(order == 0)[:, 1]
                discount = 1 / torch.log2(ranks.float() + 2)
                for cutoff in (5, 10):
                    hits = ranks < cutoff
                    totals[f"hr_at_{cutoff}"] += float(hits.sum().item())
                    totals[f"ndcg_at_{cutoff}"] += float((hits * discount).sum().item())
        finally:
            model.train(was_training)
        self.last_candidate_sha256 = candidate_digest.hexdigest()
        return {key: value / len(self.users) for key, value in totals.items()}

    def update(self, *, epoch: int, metrics: dict, model) -> tuple[float, bool, bool]:

        self.last_metrics = dict(metrics)
        score = float(metrics["hr_at_5"] + metrics["hr_at_10"])
        improved = score > self.best_score
        if improved:
            self.best_score, self.best_epoch = score, epoch
            self.best_metrics = dict(metrics)
            self.best_model_state = clone_state_dict(model.state_dict())
            self.bad_count = 0
        else:
            self.bad_count += 1
        self.stopped_early = self.settings.enabled and self.bad_count > self.settings.patience
        self.history.append({
            "epoch": epoch + 1, "fresh_validation": self.should_validate(epoch),
            **metrics, "score": score, "improved": improved, "bad_count": self.bad_count,
            "candidate_sha256": self.last_candidate_sha256,
        })
        return score, improved, self.stopped_early

    def capture_training_state(self, rng: random.Random, interactions: list) -> None:

        self.training_state = {
            "shuffle_rng_state": rng.getstate(), "interaction_order": list(interactions),
            "python_rng_state": random.getstate(), "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    def restore_training_state(self, rng: random.Random, interactions: list) -> None:

        if not self.training_state:
            return
        state = self.training_state
        rng.setstate(state["shuffle_rng_state"])
        interactions[:] = [tuple(row) for row in state["interaction_order"]]
        random.setstate(state["python_rng_state"])
        torch.set_rng_state(state["torch_rng_state"].cpu())
        if torch.cuda.is_available() and state["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng_state"]])

    def checkpoint_payload(self) -> dict:

        name, keys, pos, has_gauss, cached = self.validation_rng.get_state()
        return {
            **self.contract, "selected_model_state": self.best_model_state,
            f"{self.state_prefix}_shadow_training_state": self.training_state,
            f"{self.state_prefix}_shadow_selection": {
                "best_score": self.best_score, "best_epoch": self.best_epoch,
                "best_metrics": self.best_metrics, "last_metrics": self.last_metrics,
                "bad_count": self.bad_count, "stopped_early": self.stopped_early,
                "history": self.history, "last_candidate_sha256": self.last_candidate_sha256,
                "validation_rng_state": (name, keys.tolist(), pos, has_gauss, cached),
            },
        }

    def metadata_payload(self) -> dict:

        return {
            **self.contract, "early_stopping_enabled": self.settings.enabled,
            "best_epoch": self.best_epoch, "selected_shadow_epoch": self.best_epoch + 1,
            "best_valid_score": self.best_score, "best_validation": self.best_metrics,
            "early_stop_bad_count": self.bad_count, "stopped_early": self.stopped_early,
            "shadow_validation_monitor": "hr_at_5_plus_hr_at_10",
            "shadow_validation_sampling": "resampled_999_with_replacement_exclude_released_topk",
            "shadow_validation_history": self.history,
        }

    def load_best_model(self, model) -> bool:

        if self.best_model_state is None:
            raise RuntimeError("Published Top-K shadow training produced no validation-selected model")
        model.load_state_dict(self.best_model_state)
        return True
