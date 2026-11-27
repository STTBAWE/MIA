
from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(slots=True)
class AucEarlyStoppingSettings:

    enabled: bool = True
    eval_interval: int = 1
    patience: int = 10
    min_epochs: int = 20
    min_delta: float = 1e-4

    @classmethod
    def from_mapping(cls, payload: dict | None) -> "AucEarlyStoppingSettings":

        payload = payload or {}
        settings = cls(
            enabled=bool(payload.get("enabled", True)),
            eval_interval=max(1, int(payload.get("eval_interval", 1))),
            patience=max(1, int(payload.get("patience", 10))),
            min_epochs=max(1, int(payload.get("min_epochs", 20))),
            min_delta=max(0.0, float(payload.get("min_delta", 1e-4))),
        )
        return settings


class AucEarlyStopper:

    def __init__(self, settings: AucEarlyStoppingSettings) -> None:

        self.settings = settings
        self.best_score = -math.inf
        self.best_epoch: int | None = None
        self.bad_evaluations = 0
        self.stopped_early = False

    def should_evaluate(self, epoch: int) -> bool:

        return epoch == 0 or epoch % self.settings.eval_interval == 0

    def update(
        self,
        epoch: int,
        score: float,
        *,
        count_bad_evaluation: bool = True,
    ) -> tuple[bool, bool]:


        if not math.isfinite(score):
            raise ValueError("early-stopping score must be finite")
        improved = self.best_epoch is None or score > self.best_score + self.settings.min_delta
        if improved:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.bad_evaluations = 0
        elif count_bad_evaluation:
            self.bad_evaluations += 1
        should_stop = (
            self.settings.enabled
            and count_bad_evaluation
            and epoch >= self.settings.min_epochs
            and self.bad_evaluations >= self.settings.patience
        )
        self.stopped_early = self.stopped_early or should_stop
        return improved, should_stop

    def state_dict(self) -> dict:

        return {
            "settings": asdict(self.settings),
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "bad_evaluations": self.bad_evaluations,
            "stopped_early": self.stopped_early,
        }

    def load_state_dict(self, payload: dict) -> None:

        if payload.get("settings") != asdict(self.settings):
            raise ValueError("Early-stopping settings differ from the checkpoint")
        self.best_score = float(payload["best_score"])
        self.best_epoch = payload.get("best_epoch")
        self.bad_evaluations = int(payload.get("bad_evaluations", 0))
        self.stopped_early = bool(payload.get("stopped_early", False))


def build_first_epoch_validation_schedule(
    total_batches: int,
    fractions: list[float] | tuple[float, ...],
) -> list[tuple[int, float]]:


    if total_batches <= 0:
        raise ValueError("total_batches must be positive")
    batch_indices: set[int] = set()
    for fraction in fractions:
        value = float(fraction)
        if not math.isfinite(value) or value <= 0.0 or value > 1.0:
            raise ValueError("first-epoch validation fractions must be in (0, 1]")
        batch_indices.add(min(total_batches, max(1, math.ceil(value * total_batches))))
    batch_indices.add(total_batches)
    return [(index, index / total_batches) for index in sorted(batch_indices)]


def choose_best_attack_candidate(candidates: list[dict]) -> dict:


    if not candidates:
        raise ValueError("at least one attack candidate is required")
    for candidate in candidates:
        for key in ("best_val_auc", "best_val_f1", "best_global_step", "candidate_index"):
            if key not in candidate:
                raise ValueError(f"attack candidate is missing {key!r}")
        if not math.isfinite(float(candidate["best_val_auc"])):
            raise ValueError("candidate validation AUC must be finite")
        if not math.isfinite(float(candidate["best_val_f1"])):
            raise ValueError("candidate validation F1 must be finite")
    return min(
        candidates,
        key=lambda item: (
            -float(item["best_val_auc"]),
            int(item["best_global_step"]),
            int(item["candidate_index"]),
        ),
    )


def is_better_attack_validation_record(candidate: dict, incumbent: dict | None) -> bool:


    if incumbent is None:
        return True
    candidate_metrics = candidate["validation"]
    incumbent_metrics = incumbent["validation"]
    return (
        -float(candidate_metrics["auc"]),
        int(candidate["global_step"]),
    ) < (
        -float(incumbent_metrics["auc"]),
        int(incumbent["global_step"]),
    )
