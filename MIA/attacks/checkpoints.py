

from __future__ import annotations

import copy
import math

from data.bundle import USER_REPR_CACHE_SCHEMA_VERSION
from train.shadow_early_stopping import require_contract


ATTACK_TRAINING_STRATEGY = "separate_frozen_repr_bce_multilr_stepval_v2"
ATTACK_SELECTION_PROTOCOL = "validation_auc_only_multilr_subepoch_calibrated_f1_v2"


def build_selected_attack_checkpoint(
    candidate_checkpoint: dict,
    selected_candidate: dict,
    candidate_summaries: list[dict],
) -> dict:


    final_checkpoint = copy.deepcopy(candidate_checkpoint)
    final_checkpoint.update(
        {
            "selected_attack_lr": float(selected_candidate["learning_rate"]),
            "selected_attack_epoch": int(selected_candidate["best_epoch"]),
            "selected_attack_global_step": int(selected_candidate["best_global_step"]),
            "selected_attack_epoch_fraction": float(
                selected_candidate["best_epoch_fraction"]
            ),
            "attack_selection_protocol": ATTACK_SELECTION_PROTOCOL,
            "attack_candidate_summaries": copy.deepcopy(candidate_summaries),
        }
    )
    return final_checkpoint


def validate_attack_checkpoint(
    checkpoint: dict,
    *,
    feature_mode: str,
    input_dim: int,
    representation_dim: int,
    encoder_method: str,
    learning_rate: float | None = None,
    attack_config_signature: str | None = None,
    source_topk_sha256: str | None = None,
    source_contract_expected: dict | None = None,
) -> None:


    if (
        checkpoint.get("feature_mode") != feature_mode
        or checkpoint.get("input_dim") != input_dim
        or checkpoint.get("representation_dim") != representation_dim
        or checkpoint.get("encoder_method") != encoder_method
        or checkpoint.get("cache_schema_version") != USER_REPR_CACHE_SCHEMA_VERSION
        or checkpoint.get("training_strategy") != ATTACK_TRAINING_STRATEGY
        or checkpoint.get("selection_protocol") != ATTACK_SELECTION_PROTOCOL
        or (
            source_topk_sha256 is not None
            and checkpoint.get("source_topk_sha256") != source_topk_sha256
        )
    ):
        raise ValueError(
            "Attack checkpoint is incompatible with the requested frozen representation. "
            "Remove old Stage 4 outputs or disable resume, then rerun Stage 4."
        )
    if learning_rate is not None and not math.isclose(
        float(checkpoint.get("learning_rate", float("nan"))),
        float(learning_rate),
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise ValueError("Attack checkpoint belongs to a different learning-rate candidate")
    if (
        attack_config_signature is not None
        and checkpoint.get("attack_config_signature") != attack_config_signature
    ):
        raise ValueError(
            "Attack checkpoint was produced by different Stage 4 settings; "
            "use a new run_tag or remove only the incompatible Stage 4 directory."
        )
    if source_contract_expected is not None:
        require_contract(checkpoint, source_contract_expected, "Ours attack checkpoint")
