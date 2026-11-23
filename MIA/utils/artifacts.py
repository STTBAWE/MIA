"""统一解析实验、阶段和共享只读产物目录。

预处理数据、社交划分和候选集合放在shared目录；目标推荐器放在run的common目录；
Our-MIA的Stage 2--4放在attacks/ours目录。SMIA基线使用自己的attacks/smia目录，
从而保证两种攻击共享目标，却不会混写后续产物。
"""

from __future__ import annotations

from pathlib import Path


def ensure_dir(path: str | Path) -> str:
    """创建产物目录并返回字符串路径，便于命令行参数传递。"""

    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return str(target)


def get_experiment_root(config: dict, artifact_dir: str | None = None) -> str:
    """返回当前实验独立输出根目录。"""

    explicit_output = config.get("experiment", {}).get("output_dir")
    if explicit_output:
        return ensure_dir(Path(explicit_output))
    root = artifact_dir or config["experiment"]["artifact_root"]
    dataset_name = config["dataset"]["name"]
    exp_name = config["experiment"]["name"]
    return ensure_dir(Path(root) / dataset_name / exp_name)


def get_stage_dir(
    config: dict,
    stage_name: str,
    artifact_dir: str | None = None,
) -> str:
    """返回并创建指定Stage目录。

    旧的Stage名称仍由MIA内部脚本使用，但物理路径已经映射到统一项目结构。
    """

    root = Path(get_experiment_root(config, artifact_dir))
    relative_dirs = {
        "stage1_target": Path("common") / "stage1_target",
        "recommender_eval": Path("common") / "recommender_eval",
        "target_topk": Path("common") / "target_topk",
        "stage2_shadow": Path("attacks") / "ours" / "stage2_shadow",
        "stage3_encoder": Path("attacks") / "ours" / "stage3_encoder",
        "stage4_attack": Path("attacks") / "ours" / "stage4_attack",
    }
    relative = relative_dirs.get(stage_name, Path(stage_name))
    return ensure_dir(root / relative)


def get_target_stage_dir(
    config: dict,
    artifact_dir: str | None = None,
) -> str:
    """返回目标推荐器的只读来源目录或当前运行的Stage 1目录。

    发布后处理防御允许通过统一入口冻结一个已经训练完成的目标推荐器。此时下游
    Top-K生成和推荐评价必须读取 ``experiment.target_source_dir``，而不能在当前
    run下悄悄重新训练或读取另一套权重。没有声明冻结来源时保持原有目录行为。

    注意：本函数不会创建外部来源目录；来源缺失应当立即报错，避免把拼写错误的
    路径创建成空目录。当前运行自己的Stage 1目录仍由 ``get_stage_dir`` 创建。
    """

    source_dir = config.get("experiment", {}).get("target_source_dir")
    if source_dir:
        resolved = Path(str(source_dir)).resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Frozen target source directory is missing: {resolved}")
        return str(resolved)
    return get_stage_dir(config, "stage1_target", artifact_dir)


def get_data_dir(config: dict, artifact_dir: str | None = None) -> str:
    """返回共享或实验内预处理数据目录。"""

    shared_dir = config.get("experiment", {}).get("shared_dir")
    if shared_dir:
        return ensure_dir(Path(shared_dir) / "data")
    return ensure_dir(Path(get_experiment_root(config, artifact_dir)) / "data")


def get_split_dir(config: dict, artifact_dir: str | None = None) -> str:
    """返回共享或实验内社交划分目录。"""

    shared_dir = config.get("experiment", {}).get("shared_dir")
    if shared_dir:
        return ensure_dir(Path(shared_dir) / "splits")
    return ensure_dir(Path(get_experiment_root(config, artifact_dir)) / "splits")


def get_candidate_dir(config: dict, artifact_dir: str | None = None) -> str:
    """返回共享推荐候选和攻击训练负样本目录。"""

    shared_dir = config.get("experiment", {}).get("shared_dir")
    if shared_dir:
        return ensure_dir(Path(shared_dir) / "candidates")
    return ensure_dir(Path(get_experiment_root(config, artifact_dir)) / "candidates")
