"""运行 Ours 攻击超参对照，使用固定隐藏社交评估集。"""

from __future__ import annotations

import argparse
import csv
import math
import random
import shutil
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

from MIA.run_mia_pipeline import (
    OURS_STAGES,
    _stage_completion_file,
    _validate_frozen_target_contract,
    attach_target_source,
    build_command,
    build_experiment_config,
    configs_match_for_resume,
    resolve_project_path,
    run_step,
    sha256_file,
    shared_signature,
    validate_completed_stage_for_resume,
    verify_shared_manifest,
    write_resolved_config,
    write_shared_manifest,
)
from attacks.sampling import generate_uniform_non_edges
from data.bundle import DatasetBundle, SplitBundle, load_bundle, save_bundle
from data.io import (
    read_interactions_csv, read_json, read_pairs_csv, read_social_edges_csv,
    read_topk_csv, write_json, write_pairs_csv, write_topk_csv,
)
from data.splits import sample_non_edges
from utils.config import load_config


SEED = 41
DATASET = "ciaodvd"
PROTOCOL = "ciaodvd_nested_observed_fixed_eval_v1"
BASELINE = (50, 10)
TOPKS = (10, 30, 50, 70, 100)
PERCENTS = (10, 20, 30, 40, 50)
DEFAULT_SOURCE = "outputs/runs/ciaodvd_seed41/ciaodvd/design_nodef/seed41"


def make_matrix(topks: tuple[int, ...], percents: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    """合并两条曲线，共同点只在被请求时运行，且优先生成对照结果。"""
    settings = dict.fromkeys((*((k, 10) for k in topks), *((50, p) for p in percents)))
    if BASELINE in settings:
        return (BASELINE, *(setting for setting in settings if setting != BASELINE))
    return tuple(settings)


def save_config(config: dict, path: Path) -> None:
    """拒绝在已有目录中恢复不同实验配置。"""
    if path.exists():
        if not configs_match_for_resume(load_config(str(path)), config):
            raise ValueError(f"实验配置已变化，请使用新输出目录：{path}")
    else:
        write_resolved_config(config, path)


def write_progress(path: Path, payload: dict) -> None:
    """原子替换实验清单，便于从上一个完整阶段恢复。"""
    pending = path.with_suffix(".tmp")
    write_json(pending, payload)
    pending.replace(path)


def run_stage(config: dict, stage: str, config_path: Path) -> None:
    """运行正式阶段，复用完成产物前调用统一流水线的来源审计。"""
    run_dir = config_path.parent
    progress_path = run_dir / "stage_timings.json"
    progress = read_json(progress_path) if progress_path.exists() else {}
    entry = progress.get(stage, {})
    if _stage_completion_file(config, stage).exists() and entry.get("status") in {"ok", "running"}:
        validate_completed_stage_for_resume(config, stage)
        if entry["status"] == "running":
            # 上次在阶段产物落盘后中断，恢复已通过审计的产物。
            entry.update(status="ok", seconds=time.time() - entry["started_at"])
            write_progress(progress_path, progress)
        return
    command = build_command(sys.executable, config["dataset"]["name"], stage, config_path)
    started = time.time()
    progress[stage] = {"status": "running", "command": command, "started_at": started}
    write_progress(progress_path, progress)
    log = run_dir / "logs" / f"{stage}.log"
    code = run_step(command, log)
    progress[stage].update(status="ok" if code == 0 else "failed", seconds=time.time() - started)
    if code == 0:
        validate_completed_stage_for_resume(config, stage)
    write_progress(progress_path, progress)
    if code:
        raise RuntimeError(f"{stage} 退出码 {code}，查看 {log}")


def make_splits(
    bundle: DatasetBundle, source_shared: Path, seed: int, percents: tuple[int, ...], reservoir_percent: int,
) -> tuple[dict, dict, dict, int]:
    """一次打乱真实图，固定留出集，并排除所有档位的分类器负例。"""
    full_edges = set(read_social_edges_csv(bundle.social_edges_path))
    order = sorted(full_edges)
    rng = random.Random(seed)
    rng.shuffle(order)
    observed = {p: order[:len(order) * p // 100] for p in percents}
    if observed[10] != read_pairs_csv(source_shared / "splits/observed_edges.csv"):
        raise ValueError("10% 可见边与冻结目标的历史划分不一致")
    train_neg = {p: generate_uniform_non_edges(bundle.num_users, pairs, len(pairs), seed)
                 for p, pairs in observed.items()}
    all_train_neg = set().union(*train_neg.values())
    held_out = order[len(order) * reservoir_percent // 100:]
    eligible = [edge for edge in held_out if edge not in all_train_neg]
    rng.shuffle(eligible)
    val_count = len(eligible) // 5
    evaluation = {"val_pos": sorted(eligible[:val_count]), "test_pos": sorted(eligible[val_count:])}
    forbidden = full_edges | all_train_neg
    for name, count in (("val_neg", val_count), ("test_neg_balanced", len(evaluation["test_pos"])),
                        ("test_neg_x10", 10 * len(evaluation["test_pos"])),
                        ("test_neg_x100", 100 * len(evaluation["test_pos"]))):
        negatives = sample_non_edges(bundle.num_users, forbidden, count, rng)
        if len(negatives) != count:
            raise ValueError(f"无法为 {name} 准备 {count} 条真实非边")
        evaluation[name] = negatives
        forbidden.update(negatives)
    return observed, train_neg, evaluation, len(held_out) - len(eligible)


def copy_prepared(bundle: DatasetBundle, dest: Path) -> None:
    """将各档位共同的推荐训练数据绑定到本轮目录，原产物只读。"""
    dest.mkdir(parents=True, exist_ok=True)
    new_paths = {}
    for field in fields(bundle):
        if field.name.endswith("_path") and (value := getattr(bundle, field.name)):
            source = Path(value)
            path = dest / source.name
            shutil.copyfile(source, path)
            new_paths[field.name] = str(path)
    save_bundle(str(dest / "dataset_bundle.json"), replace(bundle, root_dir=str(dest), **new_paths))


def prepare_inputs(root: Path, configs: dict, bundle: DatasetBundle, source_shared: Path) -> dict:
    """生成所有档位的共享输入，逐文件一致性校验通过后才开始训练。"""
    path = root / "fixed_inputs.json"
    by_percent = {percent: config for (_, percent), config in configs.items()}
    percents = tuple(sorted(by_percent))
    # 沿用至少隐藏到 50% 的评估协议，并保证评估正边在所有档位都不可见。
    reservoir_percent = max(50, max(percents))
    seed = int(by_percent[10]["seed"])
    protocol = by_percent[10]["splits"]["protocol"]
    identity = {
        "protocol": protocol,
        "source_shared": str(source_shared),
        "source_manifest_sha256": sha256_file(source_shared / "manifest.json"),
        "seed": seed,
    }
    is_default_matrix = tuple(configs) == make_matrix(TOPKS, PERCENTS)
    if not is_default_matrix:
        identity["matrix"] = [list(setting) for setting in configs]
    if path.exists():
        record = read_json(path)
        if record["identity"] != identity:
            raise ValueError("固定评估集的来源或协议已变化")
    else:
        observed, train_neg, evaluation, excluded = make_splits(bundle, source_shared, seed, percents, reservoir_percent)
        expected = [3311, 6623, 9934, 13246, 16558]
        if bundle.name == DATASET and seed == SEED and percents == PERCENTS and (
            [len(observed[p]) for p in PERCENTS] != expected
            or (excluded, len(evaluation["val_pos"]), len(evaluation["test_pos"])) != (13, 3309, 13236)
        ):
            raise ValueError("CiaoDVD 可见边或固定评估样本数量与预检不一致")
        num_edges_total = len(set(read_social_edges_csv(bundle.social_edges_path)))
        fixed_dir = root / "fixed_eval"
        evaluation_hashes = {}
        for name, pairs in evaluation.items():
            dest = fixed_dir / f"{name}.csv"
            write_pairs_csv(dest, pairs)
            evaluation_hashes[name] = sha256_file(dest)

        groups = {}
        for percent, config in by_percent.items():
            exp = config["experiment"]
            shared = Path(exp["shared_dir"])
            copy_prepared(bundle, shared / "data/prepared")
            splits = shared / "splits"
            write_pairs_csv(splits / "observed_edges.csv", observed[percent])
            for name in evaluation:
                shutil.copyfile(fixed_dir / f"{name}.csv", splits / f"{name}.csv")
            negatives_path = shared / "candidates/attack_train_negatives_ratio1.csv"
            write_pairs_csv(negatives_path, train_neg[percent])
            split_bundle = SplitBundle(
                root_dir=str(splits), observed_edges_path=str(splits / "observed_edges.csv"),
                manifest_path=str(splits / "split_manifest.json"),
                **{f"{name}_path": str(splits / f"{name}.csv") for name in evaluation},
            )
            group = {
                "num_observed_edges": len(observed[percent]),
                "observed_sha256": sha256_file(splits / "observed_edges.csv"),
                "train_negative_sha256": sha256_file(negatives_path),
                "shared_signature": exp["shared_signature"],
            }
            groups[str(percent)] = group
            write_json(Path(split_bundle.manifest_path), {
                **group, "protocol": protocol, "seed": seed, "rho": percent / 100,
                "num_users": bundle.num_users, "num_edges_total": num_edges_total,
                "evaluation_reservoir_rho": reservoir_percent / 100, "validation_fraction": 0.2,
                "excluded_hidden_positives": excluded, "evaluation_sha256": evaluation_hashes,
                "paths": split_bundle.to_dict(),
                **{f"num_{name}": len(pairs) for name, pairs in evaluation.items()},
            })
            write_shared_manifest(shared, exp["shared_signature"])
        record = {
            "identity": identity, "groups": groups,
            "evaluation_sha256": evaluation_hashes,
            "evaluation_counts": {name: len(pairs) for name, pairs in evaluation.items()},
            "excluded_hidden_positives": excluded,
        }
        write_progress(path, record)

    previous_observed = []
    for percent in percents:
        config = by_percent[percent]
        exp = config["experiment"]
        shared = Path(exp["shared_dir"])
        verify_shared_manifest(shared, exp["shared_signature"])
        group = record["groups"][str(percent)]
        observed_path = shared / "splits/observed_edges.csv"
        current_observed = read_pairs_csv(observed_path)
        if (group["shared_signature"] != exp["shared_signature"]
                or sha256_file(observed_path) != group["observed_sha256"]
                or len(current_observed) != group["num_observed_edges"]
                or current_observed[:len(previous_observed)] != previous_observed):
            raise ValueError(f"{percent}% 可见边的内容或嵌套关系不一致")
        previous_observed = current_observed
        for name, digest in record["evaluation_sha256"].items():
            if sha256_file(shared / "splits" / f"{name}.csv") != digest:
                raise ValueError(f"{percent}% 的固定评估样本不一致：{name}")
        for name in ("social_edges.csv", "train_interactions.csv", "val_interactions.csv",
                     "test_interactions.csv", "user_id_map.csv", "item_id_map.csv"):
            if sha256_file(shared / "data/prepared" / name) != sha256_file(source_shared / "data/prepared" / name):
                raise ValueError(f"{percent}% 的推荐数据或 ID 映射与冻结目标不一致：{name}")
        if sha256_file(shared / "candidates/attack_train_negatives_ratio1.csv") != group["train_negative_sha256"]:
            raise ValueError(f"{percent}% 的分类器训练负例不一致")
    return record


def publish_lists(configs: dict, anchor: dict, rankings: dict[int, list[int]]) -> dict:
    """每档列表都取唯一 Top-100 排名的前缀，并记录分组输入的哈希。"""
    import torch

    anchor_dir = Path(anchor["experiment"]["output_dir"]) / "common/target_topk"
    anchor_meta = read_json(anchor_dir / "metadata.json")
    results = {}
    for (k, percent), config in configs.items():
        exp = config["experiment"]
        topk_dir = Path(exp["output_dir"]) / "common/target_topk"
        csv_path = topk_dir / "topk_target.csv"
        metadata_path = topk_dir / "metadata.json"
        expected = {u: items[:k] for u, items in rankings.items()}
        if not metadata_path.exists():
            write_topk_csv(csv_path, expected)
            torch.save(expected, topk_dir / "topk_target.pt")
        if read_topk_csv(csv_path) != expected:
            raise ValueError(f"公开列表不等于冻结榜单的 Top-{k} 前缀：{csv_path}")
        metadata = {
            **anchor_meta, "topk": k, "topk_sha256": sha256_file(csv_path),
            "topk_tensor_sha256": sha256_file(topk_dir / "topk_target.pt"),
            "top100_sha256": anchor_meta["topk_sha256"],
            "attacker_observed_graph_sha256": sha256_file(Path(exp["shared_dir"]) / "splits/observed_edges.csv"),
        }
        if metadata_path.exists() and read_json(metadata_path) != metadata:
            raise ValueError(f"公开列表的来源记录不匹配：{metadata_path}")
        if not metadata_path.exists():
            write_progress(metadata_path, metadata)
        results[k, percent] = metadata
    if len({entry["topk_sha256"] for (k, _), entry in results.items() if k == 50}) > 1:
        raise ValueError("可见比例对照没有使用完全一致的 Top-50 文件")
    return results


def collect_result(config: dict, k: int, percent: int, inputs: dict, topk_metadata: dict) -> dict:
    """核对训练所用图、榜单和验证协议后，从正式测试指标取数。"""
    exp = config["experiment"]
    run_dir = Path(exp["output_dir"])
    metrics_path = _stage_completion_file(config, "ours_eval")
    metrics = read_json(metrics_path)
    group = inputs["groups"][str(percent)]
    train_neg = Path(metrics["train_negative_path"])
    shadow_manifest = read_json(run_dir / "attacks/ours/stage2_shadow/metadata.json")
    observed = Path(exp["shared_dir"]) / "splits/observed_edges.csv"
    if (metrics["source_topk_sha256"] != topk_metadata["topk_sha256"]
            or sha256_file(observed) != group["observed_sha256"]
            or metrics["train_negative_sha256"] != group["train_negative_sha256"]
            or sha256_file(train_neg) != group["train_negative_sha256"]
            or metrics["shadow_training_signature"] != shadow_manifest["shadow_training_signature"]
            or metrics["representation_dim"] != 6 * config["model"]["embedding_dim"]
            or metrics["feature_mode"] != "neighbor_aug"):
        raise ValueError(f"攻击结果的实际输入与实验配置不一致：{metrics_path}")
    scores = {f"{split}_{metric}": float(metrics[key][metric])
              for split, key in (("balanced", "test_balanced"), ("x10", "test_x10"), ("x100", "test_x100"))
              for metric in ("auc", "f1")}
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in scores.values()):
        raise ValueError(f"攻击指标越界：{metrics_path}")
    times = read_json(run_dir / "stage_timings.json")
    return {
        "dataset": config["dataset"]["name"], "backbone": "design", "defense": "nodef", "attack": "ours",
        "seed": config["seed"], "topk": k, "rho": percent / 100, "observed_edges": group["num_observed_edges"],
        **scores,
        "validation_auc": metrics["validation"]["auc"],
        "validation_f1": metrics["validation"]["f1"],
        "decision_threshold": metrics["selected_decision_threshold"],
        "threshold_selection_protocol": metrics["threshold_selection_protocol"],
        "attack_selection_protocol": metrics["attack_selection_protocol"],
        **{f"{stage}_seconds": round(times[stage]["seconds"], 3) for stage in OURS_STAGES},
        "target_checkpoint_sha256": topk_metadata["target_checkpoint_sha256"],
        "topk_sha256": topk_metadata["topk_sha256"],
        "observed_sha256": group["observed_sha256"],
        **{f"{name}_sha256": digest for name, digest in inputs["evaluation_sha256"].items()},
        "metrics_path": str(metrics_path),
    }


def save_results(root: Path, entries: dict) -> None:
    """增量记录结果，有共同点时才计算相对变化。"""
    baseline = entries.get(BASELINE)
    rows = list(entries.values())
    if baseline is not None:
        rows = [{**row, **{f"delta_{name}": row[name] - baseline[name]
                         for name in ("balanced_auc", "balanced_f1")}} for row in rows]
    summary = root / "hparams_results.csv"
    pending = summary.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(summary)


def plot_results(
    root: Path, entries: dict, *, topks: tuple[int, ...] = TOPKS, percents: tuple[int, ...] = PERCENTS,
    panel_labels: tuple[str, str] = ("a", "b"),
) -> None:
    """在各参数图中同轴绘制 AUC 和 F1，并统一两张图的纵轴范围。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    series = (
        ("balanced_auc", "AUC", "#266294", "o", "-"),
        ("balanced_f1", "F1", "#B55430", "s", "--"),
    )
    all_values = [entry[key] for entry in entries.values() for key, *_ in series]
    lower, upper = min(all_values), max(all_values)
    padding = max(0.005, (upper - lower) * 0.08)
    # Leave room above the curves for the legend in each panel.
    ylim = (max(0, lower - padding), min(1, upper + 3 * padding))
    topk_panel, observed_panel = panel_labels
    for filename, x, keys, label, labels in (
        ("topk_sensitivity", topks, [(k, 10) for k in topks], f"({topk_panel}) Length of Top-K", topks),
        ("observed_ratio_sensitivity", percents, [(50, p) for p in percents],
         rf"({observed_panel}) Observed social edges $\rho$", [f"{p}%" for p in percents]),
    ):
        fig, ax = plt.subplots(figsize=(3.3, 2.35), layout="constrained")
        for key, metric, color, marker, linestyle in series:
            values = [entries[setting][key] for setting in keys]
            ax.plot(x, values, label=metric, color=color, linestyle=linestyle,
                    linewidth=1.55, marker=marker, markersize=4.5)
            if BASELINE in keys:
                base = keys.index(BASELINE)
                ax.scatter(x[base], values[base], s=39, facecolor="white", edgecolor=color,
                           marker=marker, linewidth=1.3, zorder=3)
        ax.set(xticks=x, xticklabels=labels, xlabel=label, ylabel="Attack Performance", ylim=ylim)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.grid(axis="y", color="#E4E8EC", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper left", ncol=2, columnspacing=1.2, frameon=False)
        for suffix in ("pdf", "png"):
            fig.savefig(root / f"{filename}.{suffix}", dpi=320)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(DATASET, "flickr"), default=DATASET)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--topks", nargs="+", type=int, default=TOPKS, help="Top-K values at 10%% observed edges")
    parser.add_argument("--observed_percents", nargs="+", type=int, default=PERCENTS,
                        help="Integer observed percentages with K fixed at 50")
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--target_source_run_dir")
    parser.add_argument("--output_root")
    args = parser.parse_args()
    dataset = args.dataset
    seed = args.seed
    topks = tuple(sorted(set(args.topks)))
    percents = tuple(sorted(set(args.observed_percents)))
    if any(k < 5 or k > 100 or k % 5 for k in topks):
        parser.error("--topks requires multiples of 5 between 5 and 100")
    if any(p < 1 or p > 99 for p in percents):
        parser.error("--observed_percents requires percentages between 1 and 99")
    matrix = make_matrix(topks, percents)
    source_path = args.target_source_run_dir
    if source_path is None:
        if dataset != DATASET or seed != SEED:
            parser.error(f"Provide --target_source_run_dir with a completed {dataset} DESIGN seed{seed} target")
        source_path = DEFAULT_SOURCE
    default_output = f"outputs/{dataset}_attack_hparams_seed{seed}"
    root = resolve_project_path(args.output_root or default_output)
    source = resolve_project_path(source_path)
    if root == source or source.is_relative_to(root) or root.is_relative_to(source):
        raise ValueError("超参输出目录必须与冻结目标目录独立")

    anchor = build_experiment_config(dataset, "design", "nodef", seed, True, topk=100,
                                     data_root=args.data_root, output_root=root, run_tag="frozen_top100")
    attach_target_source(anchor, source)
    source_config = load_config(str(source / "config.resolved.yaml"))
    source_shared = Path(source_config["experiment"]["shared_dir"])
    verify_shared_manifest(source_shared, anchor["experiment"]["shared_signature"])
    anchor["experiment"]["shared_dir"] = str(source_shared)
    _validate_frozen_target_contract(anchor)
    bundle = load_bundle(str(source_shared / "data/prepared/dataset_bundle.json"), DatasetBundle)
    anchor_dir = Path(anchor["experiment"]["output_dir"])
    anchor_config_path = anchor_dir / "config.resolved.yaml"
    save_config(anchor, anchor_config_path)
    run_stage(anchor, "topk", anchor_config_path)
    rankings = read_topk_csv(anchor_dir / "common/target_topk/topk_target.csv")
    histories: dict[int, set[int]] = {}
    for u, i, _ in read_interactions_csv(bundle.train_interactions_path):
        histories.setdefault(u, set()).add(i)
    if set(rankings) != set(range(bundle.num_users)) or any(
        len(items) != 100 or len(set(items)) != 100 or min(items) < 0 or max(items) >= bundle.num_items
        or (u in histories and histories[u].intersection(items)) for u, items in rankings.items()
    ):
        raise ValueError("Top-100 未覆盖所有用户或包含无效、重复、已交互物品")

    configs = {}
    for k, percent in matrix:
        config = build_experiment_config(dataset, "design", "nodef", seed, True, topk=k,
                                         data_root=args.data_root, output_root=root, run_tag=f"k{k:03d}_rho{percent:02d}")
        if config["attack"]["train_negative_ratio"] != 1:
            raise ValueError("固定评估划分依赖原有的 1:1 分类器负采样协议")
        # 分数据集记录协议身份，历史 CiaoDVD 产物仍可按原签名恢复。
        config["splits"].update(rho=percent / 100, protocol=PROTOCOL.replace(DATASET, dataset, 1))
        signature = shared_signature(config)
        config["experiment"].update(
            shared_dir=str(root / "shared" / dataset / f"seed{seed}" / signature),
            shared_signature=signature,
            **{key: value for key, value in anchor["experiment"].items() if key.startswith("target_source_")},
        )
        configs[k, percent] = config

    inputs = prepare_inputs(root, configs, bundle, source_shared)
    published = publish_lists(configs, anchor, rankings)
    entries = {}
    for number, ((k, percent), config) in enumerate(configs.items(), start=1):
        _validate_frozen_target_contract(config)
        config_path = Path(config["experiment"]["output_dir"]) / "config.resolved.yaml"
        save_config(config, config_path)
        print(f"[GROUP {number}/{len(matrix)}] K={k} observed={percent}%", flush=True)
        for stage in OURS_STAGES:
            run_stage(config, stage, config_path)
        result = collect_result(config, k, percent, inputs, published[k, percent])
        entries[k, percent] = result
        save_results(root, entries)
        print(f"[COMPLETE {number}/{len(matrix)}] K={k} observed={percent}% "
              f"AUC={result['balanced_auc']:.6f} F1={result['balanced_f1']:.6f}", flush=True)
    _validate_frozen_target_contract(anchor)
    plot_results(root, entries, topks=topks, percents=percents,
                 panel_labels=("c", "d") if dataset == "ciaodvd" else ("a", "b"))
    print(f"超参结果：{root / 'hparams_results.csv'}")


if __name__ == "__main__":
    main()
