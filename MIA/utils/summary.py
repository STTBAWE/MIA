"""统一实验结果简表的读取、完整性检查、去重与重建。

``summary.csv`` 只承担“这是哪组实验、推荐效果如何、攻击效果如何”的快速查看
职责。完整配置、哈希、诊断和辅助指标继续保存在各运行目录的 JSON 产物中，避免
把审计字段与读者最关心的结果混在同一张宽表里。
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

from utils.config import load_config


SUMMARY_FIELDS = (
    "run_tag",
    "dataset",
    "backbone",
    "defense",
    "attack",
    "seed",
    "hr_at_5",
    "hr_at_10",
    "ndcg_at_5",
    "ndcg_at_10",
    "balanced_auc",
    "balanced_f1",
)
SUMMARY_KEY_FIELDS = SUMMARY_FIELDS[:6]
SUMMARY_METRIC_FIELDS = SUMMARY_FIELDS[6:]
DEFENSE_REAPPLIED_SAMPLED_DEFENSES = {"item_replacement"}
EXCLUDED_LEGACY_UTILITY_DEFENSES: set[str] = set()
# 新攻击沿用同一12列格式，分别读取自己的正式测试结果。
ATTACK_NAMES = ("ours", "smia", "en_miars", "en_miner", "sr_miars")


def canonical_defense_name(value: str) -> str:
    """旧名称只用于读取历史结果；正式命令与新产物统一使用 item_replacement。"""

    return "item_replacement" if value == "zero_reference_h10" else value


def summary_key(row: dict[str, Any]) -> tuple[str, str, str, str, str, str]:
    """返回六个实验身份字段组成的稳定去重键。"""

    return tuple(str(row.get(field, "")) for field in SUMMARY_KEY_FIELDS)  # type: ignore[return-value]


def _read_json(path: Path) -> dict[str, Any]:
    """读取对象型 JSON，并拒绝被误写成列表或标量的指标文件。"""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return payload


def _metric(payload: dict[str, Any], section: str, key: str) -> Any:
    """读取攻击嵌套指标；缺失时返回空值，由完整性检查统一排除。"""

    nested = payload.get(section, {})
    return nested.get(key, "") if isinstance(nested, dict) else ""


def _normalize_complete_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """投影为12列并只保留身份和六项指标全部有效的完整实验。"""

    normalized: dict[str, Any] = {
        field: row.get(field, "")
        for field in SUMMARY_FIELDS
    }
    if any(str(normalized[field]).strip() == "" for field in SUMMARY_KEY_FIELDS):
        return None
    try:
        normalized["seed"] = int(normalized["seed"])
        for field in SUMMARY_METRIC_FIELDS:
            value = float(normalized[field])
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                return None
            # 八位小数足以展示实验差异，也与现有攻击汇总精度保持一致。
            normalized[field] = f"{value:.8f}"
    except (TypeError, ValueError):
        return None
    return normalized


def build_standard_summary_row(
    *,
    config: dict[str, Any],
    recommender_metrics: dict[str, Any],
    attack_metrics: dict[str, Any],
    attack_name: str,
) -> dict[str, Any] | None:
    """从一组正式流水线原始指标构造精简汇总行。

    支持重放的Top-K后处理防御读取固定1+999候选内的防御后指标；训练期防御继续
    读取目标模型原始1+999结果。item_replacement 缺少防御后指标时不生成汇总行。
    """

    defense_name = canonical_defense_name(str(config["experiment"]["defense_name"]))
    if defense_name in EXCLUDED_LEGACY_UTILITY_DEFENSES:
        return None
    if defense_name in DEFENSE_REAPPLIED_SAMPLED_DEFENSES:
        recommendation = recommender_metrics.get(
            "defense_reapplied_sampled_ranking",
            {},
        )
    else:
        recommendation = recommender_metrics
    if not isinstance(recommendation, dict):
        recommendation = {}
    return _normalize_complete_row(
        {
            "run_tag": config["experiment"]["run_tag"],
            "dataset": config["dataset"]["name"],
            "backbone": config["recommender"]["target_backbone"],
            "defense": defense_name,
            "attack": attack_name,
            "seed": config["seed"],
            "hr_at_5": recommendation.get("hr_at_5", ""),
            "hr_at_10": recommendation.get("hr_at_10", ""),
            "ndcg_at_5": recommendation.get("ndcg_at_5", ""),
            "ndcg_at_10": recommendation.get("ndcg_at_10", ""),
            "balanced_auc": _metric(attack_metrics, "test_balanced", "auc"),
            "balanced_f1": _metric(attack_metrics, "test_balanced", "f1"),
        }
    )




def collect_standard_summary_rows(output_root: Path) -> list[dict[str, Any]]:
    """从 ``outputs/runs`` 的原始 JSON 重建所有完整正式实验行。"""

    runs_root = output_root / "runs"
    if not runs_root.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    indexed_runs: set[Path] = set()
    # 整理后的历史结果只读保留，由索引明确指定推荐评价文件及规范防御名称。
    # 不重写旧配置，也不把旧探索方法误归入当前 item_replacement。
    index_path = output_root / "final_results_index.json"
    if index_path.is_file():
        for entry in _read_json(index_path)["experiments"]:
            run_dir = Path(entry["run_dir"])
            indexed_runs.add(run_dir.resolve())
            config = load_config(str(run_dir / "config.resolved.yaml"))
            defense_name = canonical_defense_name(entry["defense"])
            config["experiment"]["defense_name"] = defense_name
            rec = _read_json(Path(entry["recommendation_path"]))
            if entry.get("recommendation_section"):
                rec = rec[entry["recommendation_section"]]
            if defense_name == "item_replacement":
                rec = {"defense_reapplied_sampled_ranking": rec}
            row = build_standard_summary_row(config=config, recommender_metrics=rec,
                attack_metrics=_read_json(Path(entry["attack_metrics_path"])), attack_name=entry["attack"])
            if row is None:
                raise ValueError(f"Incomplete retained result: {entry}")
            rows.append(row)
    for config_path in sorted(runs_root.rglob("config.resolved.yaml")):
        run_dir = config_path.parent
        if run_dir.resolve() in indexed_runs:
            continue
        rec_path = run_dir / "common" / "recommender_eval" / "recommender_metrics.json"
        config = load_config(str(config_path))
        if not rec_path.is_file() and config["experiment"].get("sr_miars_source_run_dir"):
            # 仅兼容已完成历史结果的展示，不恢复旧训练或引入跨运行模型复用。
            exp = config["experiment"]
            rec_path = Path(exp["sr_miars_source_run_dir"]) / "common/recommender_eval/recommender_metrics.json"
            expected = exp.get("sr_miars_source_binding", {}).get("files_sha256", {}).get("recommendation")
            if not expected or not rec_path.is_file() or hashlib.sha256(rec_path.read_bytes()).hexdigest() != expected:
                continue
        if not rec_path.is_file():
            continue
        # 新增训练期 baseline 也属于正式结果；重建汇总时不能漏掉它们。
        if canonical_defense_name(config["experiment"]["defense_name"]) not in {
            "nodef", "sal", "item_replacement", "jaccard_graph", "nonfriend_mean", "similar_nonfriend"
        }:
            continue
        recommender_metrics = _read_json(rec_path)
        for attack_name in ATTACK_NAMES:
            attack_path = (
                run_dir
                / "attacks"
                / attack_name
                / "stage4_attack"
                / "attack_metrics.json"
            )
            if not attack_path.is_file():
                continue
            row = build_standard_summary_row(
                config=config,
                recommender_metrics=recommender_metrics,
                attack_metrics=_read_json(attack_path),
                attack_name=attack_name,
            )
            if row is not None:
                rows.append(row)
    return rows




def write_summary(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """按精确12列表头、去重键和稳定顺序原子写入 Summary。"""

    unique: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
    for row in rows:
        normalized = _normalize_complete_row(row)
        if normalized is not None:
            unique[summary_key(normalized)] = normalized
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(unique[key] for key in sorted(unique))
    temporary_path.replace(path)
    return len(unique)


def rebuild_summary_from_artifacts(output_root: Path) -> int:
    """完全忽略旧 Summary 行，只从保留的正式原始产物重建。"""

    rows = [
        *collect_standard_summary_rows(output_root),
    ]
    return write_summary(output_root / "summary.csv", rows)


def upsert_summary(path: Path, new_rows: Iterable[dict[str, Any]]) -> int:
    """增量写入新结果；遇到旧表头时从原始产物重建而不迁移旧行。"""

    existing_rows: list[dict[str, Any]] = []
    if path.is_file():
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) == SUMMARY_FIELDS:
                existing_rows = [row for row in reader]
            else:
                # 旧表头、空列或错位列都不能安全迁移；重新扫描原始 JSON 是唯一
                # 能保证推荐/攻击指标没有列错位的来源。
                output_root = path.parent
                existing_rows = [
                    *collect_standard_summary_rows(output_root),
                ]
    return write_summary(path, [*existing_rows, *new_rows])
