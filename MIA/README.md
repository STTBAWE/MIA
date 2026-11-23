# MIA 实现包

安装依赖和执行实验均从仓库根目录开始，统一配置在 `configs/`。

- `data/`：原始数据读取、清洗、ID 映射和共享划分。
- `models/`、`train/`：DESIGN／DiffNet++、目标训练、Ours 影子训练、编码器和攻击分类器。
- `defend/`：SAL、item_replacement、Jaccard 图重构和两种非朋友对齐防御。
- `attacks/`、`eval/`：攻击特征、负采样、推荐质量和攻击评价。
- `utils/`：配置、路径、缓存审计、指标和恢复支持。
- `run_mia_pipeline.py`：根 `run_experiment.py` 调用的编排引擎。
- `run_attack_ablations.py`：`python -m MIA.run_attack_ablations` 消融入口。
- `run_attack_hparams.py`：`python -m MIA.run_attack_hparams` 攻击超参入口。

运行参数和示例见[根 README](../README.md)与[实验运行说明](../docs/EXPERIMENTS.md)。当前入口仍保留七项可选消融；论文选定的四项需显式指定，不改变早期默认选择。
