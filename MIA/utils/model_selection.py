"""训练阶段的模型选择工具。

本模块只负责“根据验证集选择模型”，不接触测试集。Stage 3 使用
``AucEarlyStopper``按完整 epoch 早停；Stage 4 额外使用批次计划和候选选择函数，
在多个学习率及第一轮的多个训练位置中选出验证 AUC 最高的攻击器。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(slots=True)
class AucEarlyStoppingSettings:
    """描述以验证 AUC 为监控量的早停参数。"""

    enabled: bool = True
    eval_interval: int = 1
    patience: int = 10
    min_epochs: int = 20
    min_delta: float = 1e-4

    @classmethod
    def from_mapping(cls, payload: dict | None) -> "AucEarlyStoppingSettings":
        """从配置字典读取参数，并把非法的非正数修正到安全下界。"""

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
    """记录最佳验证 AUC，并在连续若干次无显著提升后发出停止信号。"""

    def __init__(self, settings: AucEarlyStoppingSettings) -> None:
        """保存早停参数，并初始化尚无最佳验证点的状态。"""

        self.settings = settings
        self.best_score = -math.inf
        self.best_epoch: int | None = None
        self.bad_evaluations = 0
        self.stopped_early = False

    def should_evaluate(self, epoch: int) -> bool:
        """判断一个完整 epoch 是否需要进行验证。"""

        return epoch == 0 or epoch % self.settings.eval_interval == 0

    def update(
        self,
        epoch: int,
        score: float,
        *,
        count_bad_evaluation: bool = True,
    ) -> tuple[bool, bool]:
        """用一次验证结果更新状态。

        Args:
            epoch: 当前训练轮次；初始化模型使用 0。
            score: 当前验证 AUC。
            count_bad_evaluation: 是否让本次“未提升”消耗 patience。Stage 4
                第一轮内部会多次验证，这些中间点可以成为最佳模型，但不应让一次
                epoch 内的多个点提前耗尽早停耐心，因此传入 ``False``。

        Returns:
            ``(是否刷新最佳模型, 是否应该停止训练)``。
        """

        # 1. 非有限验证分数无法用于可重复排序，直接拒绝。
        if not math.isfinite(score):
            raise ValueError("early-stopping score must be finite")
        improved = self.best_epoch is None or score > self.best_score + self.settings.min_delta
        # 2. 显著提升刷新最佳点；细粒度中间点未提升时不消耗 patience。
        if improved:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.bad_evaluations = 0
        elif count_bad_evaluation:
            self.bad_evaluations += 1
        # 3. 只有完整 epoch、达到最少轮数且耐心耗尽时才发出停止信号。
        should_stop = (
            self.settings.enabled
            and count_bad_evaluation
            and epoch >= self.settings.min_epochs
            and self.bad_evaluations >= self.settings.patience
        )
        self.stopped_early = self.stopped_early or should_stop
        return improved, should_stop

    def state_dict(self) -> dict:
        """返回可写入检查点的早停状态。"""

        return {
            "settings": asdict(self.settings),
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "bad_evaluations": self.bad_evaluations,
            "stopped_early": self.stopped_early,
        }

    def load_state_dict(self, payload: dict) -> None:
        """恢复早停状态，并拒绝使用参数不同的旧检查点。"""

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
    """把第一轮验证比例转换成去重后的 batch 位置。

    例如 10 个 batch 和 ``[0.1, 0.25, 0.5, 1.0]`` 会得到第
    ``1、3、5、10`` 个 batch。若训练集很小，不同比例落到同一个 batch，
    只验证一次，并记录该 batch 对应的真实完成比例。
    """

    if total_batches <= 0:
        raise ValueError("total_batches must be positive")
    batch_indices: set[int] = set()
    for fraction in fractions:
        value = float(fraction)
        if not math.isfinite(value) or value <= 0.0 or value > 1.0:
            raise ValueError("first-epoch validation fractions must be in (0, 1]")
        batch_indices.add(min(total_batches, max(1, math.ceil(value * total_batches))))
    # 完整 epoch 必须被验证，即使调用方漏写了 1.0。
    batch_indices.add(total_batches)
    return [(index, index / total_batches) for index in sorted(batch_indices)]


def choose_best_attack_candidate(candidates: list[dict]) -> dict:
    """仅根据验证集指标，从多个学习率候选中选择最终攻击器。

    模型选择量严格只有验证AUC；AUC完全相同时再偏好训练步数更少、配置顺序
    更靠前的候选。验证F1只记录作诊断，不参与checkpoint或学习率选择，因为
    正式F1阈值要等模型选定后再由验证集单独校准。
    """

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
    """判断同一学习率的新验证点是否应替换已保存的最佳权重。

    与跨学习率选择保持同一语义：只比较真实AUC，AUC相同时偏好更少训练步。
    ``min_delta``不在这里使用，它只决定早停耐心是否重置。
    """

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
