
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Callable

import torch
from torch import nn

from data.bundle import DatasetBundle
from data.io import read_interactions_csv
from utils.sampled_ranking import (
    SAMPLED_RANKING_PROTOCOL,
    SampledRankingData,
    build_sampled_ranking_data,
    evaluate_sampled_ranking,
)


Interaction = tuple[int, int, float]


@dataclass(slots=True)
class EarlyStoppingSettings:

    enabled: bool
    eval_interval: int
    patience: int
    min_epochs: int
    num_negatives: int
    monitor: str
    batch_size: int
    min_delta: float


def get_early_stopping_settings(config: dict, stage_cfg_key: str) -> EarlyStoppingSettings:

    stage_cfg = config.get(stage_cfg_key, {})
    cfg = {
        "enabled": stage_cfg_key == "target",
        "eval_interval": 2,
        "patience": 8,
        "min_epochs": 30,
        "num_negatives": 999,
        "monitor": "hr10_ndcg10",
        "batch_size": stage_cfg.get("batch_size", 1024),
        "min_delta": 0.0,
    }
    cfg.update(config.get("early_stopping", {}))
    cfg.update(stage_cfg.get("early_stopping", {}))
    return EarlyStoppingSettings(
        enabled=bool(cfg["enabled"]) and stage_cfg_key == "target",
        eval_interval=max(1, int(cfg["eval_interval"])),
        patience=max(1, int(cfg["patience"])),
        min_epochs=max(1, int(cfg["min_epochs"])),
        num_negatives=max(1, int(cfg["num_negatives"])),
        monitor=str(cfg["monitor"]),
        batch_size=max(1, int(cfg["batch_size"])),
        min_delta=float(cfg["min_delta"]),
    )


def _load_interactions(path: str) -> list[Interaction]:

    if not path or not Path(path).exists():
        return []
    return read_interactions_csv(path)


def validation_score(metrics: dict[str, float], monitor: str) -> float:

    if monitor == "hr_at_10":
        return metrics["hr_at_10"]
    if monitor == "ndcg_at_10":
        return metrics["ndcg_at_10"]
    return metrics["hr_at_10"] + metrics["ndcg_at_10"]


def clone_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:

    return {key: value.detach().cpu().clone() for key, value in state_dict.items()}


class EarlyStoppingController:

    def __init__(
        self,
        *,
        settings: EarlyStoppingSettings,
        validation_data: SampledRankingData,
        existing_checkpoint: dict | None = None,
    ) -> None:

        self.settings = settings
        self.validation_data = validation_data
        self.best_score = -math.inf
        self.best_epoch = -1
        self.best_metrics: dict[str, float] = {}
        self.bad_count = 0
        self.stopped_early = False
        self.best_model_state: dict[str, torch.Tensor] | None = None
        if existing_checkpoint:
            best_validation = existing_checkpoint.get("best_validation", {})
            self.best_score = float(best_validation.get("score", -math.inf))
            self.best_epoch = int(best_validation.get("epoch", -1))
            self.best_metrics = {
                key: float(value)
                for key, value in best_validation.get("metrics", {}).items()
            }
            self.bad_count = int(best_validation.get("bad_count", 0))
            selected_state = existing_checkpoint.get("selected_model_state")
            if selected_state:
                self.best_model_state = selected_state

    def should_validate(self, epoch: int) -> bool:

        epoch_number = epoch + 1
        if epoch_number < self.settings.min_epochs:
            return False
        return epoch_number % self.settings.eval_interval == 0

    def evaluate(
        self,
        *,
        model: nn.Module,
        user_to_item: torch.Tensor,
        item_to_user: torch.Tensor,
        social_matrix: torch.Tensor,
        device: torch.device,
    ) -> dict[str, float]:

        return evaluate_sampled_ranking(
            model=model,
            user_to_item=user_to_item,
            item_to_user=item_to_user,
            social_matrix=social_matrix,
            ranking_data=self.validation_data,
            device=device,
            batch_size=self.settings.batch_size,
        )

    def update(self, *, epoch: int, metrics: dict[str, float], model: nn.Module) -> tuple[float, bool, bool]:

        score = validation_score(metrics, self.settings.monitor)
        improved = score > self.best_score + self.settings.min_delta
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.best_metrics = dict(metrics)
            self.best_model_state = clone_state_dict(model.state_dict())
            self.bad_count = 0
        else:
            self.bad_count += 1
        should_stop = self.bad_count >= self.settings.patience
        if should_stop:
            self.stopped_early = True
        return score, improved, should_stop

    def checkpoint_payload(self) -> dict:

        payload = {
            "best_validation": {
                "epoch": self.best_epoch,
                "score": self.best_score,
                "metrics": self.best_metrics,
                "bad_count": self.bad_count,
                "stopped_early": self.stopped_early,
                "settings": {
                    "eval_interval": self.settings.eval_interval,
                    "patience": self.settings.patience,
                    "min_epochs": self.settings.min_epochs,
                    "num_negatives": self.settings.num_negatives,
                    "monitor": self.settings.monitor,
                    "ranking_protocol": SAMPLED_RANKING_PROTOCOL,
                    "candidate_sha256": self.validation_data.candidate_sha256,
                },
            }
        }
        if self.best_model_state is not None:
            payload["selected_model_state"] = self.best_model_state
        return payload

    def metadata_payload(self) -> dict:

        return {
            "early_stopping_enabled": True,
            "best_epoch": self.best_epoch,
            "best_valid_score": self.best_score if math.isfinite(self.best_score) else None,
            "best_hr_at_5": self.best_metrics.get("hr_at_5"),
            "best_hr_at_10": self.best_metrics.get("hr_at_10"),
            "best_ndcg_at_5": self.best_metrics.get("ndcg_at_5"),
            "best_ndcg_at_10": self.best_metrics.get("ndcg_at_10"),
            "early_stop_bad_count": self.bad_count,
            "stopped_early": self.stopped_early,
            "validation_ranking_protocol": SAMPLED_RANKING_PROTOCOL,
            "validation_candidate_sha256": self.validation_data.candidate_sha256,
        }

    def load_best_model(self, model: nn.Module) -> bool:

        if self.best_model_state is None:
            return False
        model.load_state_dict(self.best_model_state)
        return True


def build_early_stopping_controller(
    *,
    config: dict,
    stage_cfg_key: str,
    dataset_bundle: DatasetBundle,
    train_interactions: list[Interaction],
    seed: int,
    existing_checkpoint: dict | None = None,
    log: Callable[[str], None] | None = None,
) -> EarlyStoppingController | None:


    settings = get_early_stopping_settings(config, stage_cfg_key)
    if not settings.enabled:
        return None
    val_interactions = _load_interactions(dataset_bundle.val_interactions_path)
    if not val_interactions:
        if log:
            log(
                "[early-stopping] Disabled: no val_interactions.csv found. "
                "Rerun preprocess to enable sampled validation early stopping."
            )
        return None
    test_interactions = _load_interactions(dataset_bundle.test_interactions_path)
    validation_data = build_sampled_ranking_data(
        num_items=dataset_bundle.num_items,
        train_interactions=train_interactions,
        val_interactions=val_interactions,
        test_interactions=test_interactions,
        positive_interactions=val_interactions,
        num_negatives=settings.num_negatives,
        seed=seed,
        split_name="validation",
    )
    if validation_data is None:
        if log:
            log("[early-stopping] Disabled: validation candidate sampling produced no usable users.")
        return None
    if log:
        log(
            "[early-stopping] Enabled deterministic sampled validation: "
            f"protocol={SAMPLED_RANKING_PROTOCOL}, users={validation_data.users.numel()}, "
            f"negatives={settings.num_negatives}, sha256={validation_data.candidate_sha256}, "
            f"interval={settings.eval_interval}, patience={settings.patience}, "
            f"min_epochs={settings.min_epochs}"
        )
    return EarlyStoppingController(
        settings=settings,
        validation_data=validation_data,
        existing_checkpoint=existing_checkpoint,
    )
