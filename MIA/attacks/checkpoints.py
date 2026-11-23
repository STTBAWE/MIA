"""Stage 4攻击器检查点的版本与兼容性校验。

检查点不仅绑定用户表示和特征维度，也绑定本次多学习率、细粒度验证协议。
这样旧的“每个epoch验证一次”模型不会被误当成新协议产物继续训练或评估。
"""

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
    """由胜出候选构造根检查点，并保持模型参数逐元素一致。

    主要职责：给最终检查点增加易于汇总的``selected_attack_*``字段，同时深拷贝
    候选内容，避免写根元数据时意外修改候选目录中的内存对象。

    Args:
        candidate_checkpoint: 验证集选中的候选检查点。
        selected_candidate: 该候选的验证指标、训练位置和学习率摘要。
        candidate_summaries: 全部学习率候选的选择证据。

    Returns:
        模型/优化器状态不变、但包含显式选择字段的独立检查点字典。
    """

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
    """确认攻击器与当前表示、特征和训练协议完全兼容。

    ``learning_rate``和``attack_config_signature``主要用于候选目录resume；最终评估
    只需验证公共结构和协议，因此可以不传这两个字段。

    Args:
        checkpoint: 待验证的候选或最终攻击器检查点。
        feature_mode: ``legacy`` 或正式 ``neighbor_aug``。
        input_dim: AttackMLP 实际输入维度。
        representation_dim: Stage 3 单用户表示维度。
        encoder_method: 正式方法或四项消融的方法标识。
        learning_rate: 候选 resume 时要求的学习率。
        attack_config_signature: 候选 resume 时要求的完整 Stage 4 签名。
        source_contract_expected: 可选来源链，绑定新版影子、编码器及冻结用户表示。

    Raises:
        ValueError: 结构、方法、训练协议、学习率或配置签名不一致。
    """

    # 1. 校验决定网络结构和训练口径的公共字段；任一不符都拒绝加载。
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
    # 2. 候选 resume 还必须属于同一学习率，最终根检查点评估时可省略此项。
    if learning_rate is not None and not math.isclose(
        float(checkpoint.get("learning_rate", float("nan"))),
        float(learning_rate),
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise ValueError("Attack checkpoint belongs to a different learning-rate candidate")
    # 3. 配置签名绑定早停、候选学习率等细节，防止同目录静默混跑。
    if (
        attack_config_signature is not None
        and checkpoint.get("attack_config_signature") != attack_config_signature
    ):
        raise ValueError(
            "Attack checkpoint was produced by different Stage 4 settings; "
            "use a new run_tag or remove only the incompatible Stage 4 directory."
        )
    # 只增加来源审计，不改变网络、早停或验证AUC选择逻辑。
    if source_contract_expected is not None:
        require_contract(checkpoint, source_contract_expected, "Ours attack checkpoint")
