# 社交推荐系统的关系推断攻击与隐私防御

本项目提供社交推荐器、社交关系推断攻击、防御、消融和超参数实验。正式训练代码位于 `MIA/` 和 `baselines/`，参数统一放在 `configs/`。

## 支持范围

| 类别 | 已实现选项 |
|---|---|
| 目标推荐器 | `design`、`diffnetpp` |
| 攻击 | `ours`、`smia`、`en_miars`、`en_miner`、`sr_miars` |
| 防御条件 | `nodef`、`sal`、`item_replacement`、`jaccard_graph`、`nonfriend_mean`、`similar_nonfriend` |
| 数据集 | `flickr`、`ciaodvd`、`gowalla`、`ciao`、`epinions`、`yelp`、`lastfm`、`delicious`、`douban_movie`、`douban_book` |

可运行范围仍受数据容量和方法约束影响，例如 `item_replacement` 固定发布 Top-50；原始文件及其处理规则见[数据说明](docs/DATASETS.md)。

## 环境和数据

在已安装适合本机 CUDA 的 PyTorch 环境中安装依赖：

```bash
python -m pip install -r requirements.txt
```

原始数据默认位于仓库旁边的 `../raw dataset/`，全部数据集使用同一个规则，包括 Gowalla。也可传入 `--data_root` 指定其他根目录。运行清单会记录 Python、PyTorch 和 CUDA 环境。

```text
project/
├── raw dataset/
│   ├── flickr/
│   ├── ciaodvd/
│   └── gowalla/
│       ├── checkins.txt
│       └── socialRelations.txt
└── SMIA-main/                 # 仓库目录名可以不同
    ├── run_experiment.py
    ├── MIA/
    ├── baselines/
    ├── configs/
    └── docs/
```

## 快速运行

在仓库根目录执行。以下命令适用于 PowerShell 和 Bash，将训练目标推荐器并评价三种攻击：

```bash
python run_experiment.py --datasets flickr --backbones design --defenses nodef --attacks ours smia en_miner --seeds 41 --topk 50 --run_tag three_attacks_seed41 --stages all --execute
```

`run_experiment.py` 不加 `--execute` 时只进行配置检查和命令展示。恢复同一实验时添加 `--resume`；更换方法、参数或攻击组合时使用新的 `--run_tag`。已有数据和模型必须通过一致性校验。

## 三个实验入口

| 实验 | 入口 | 说明 |
|---|---|---|
| 常规攻击、防御及防御调参 | `python run_experiment.py` | 多数据集、两种目标骨干、多个 seed；通过 `--override_config` 覆盖参数 |
| Ours 攻击消融 | `python -m MIA.run_attack_ablations` | 复用同一完整实验的上游模型，各消融重新训练攻击分类器 |
| Ours 攻击超参 | `python -m MIA.run_attack_hparams` | 当前支持 Flickr／CiaoDVD、DESIGN；固定目标和评估样本分析 K 与可见社交比例 |

攻击超参入口没有 `--execute` 开关，调用即执行训练，并自动审计和恢复兼容的阶段。所有命令、前置条件及最终四项消融见[实验运行说明](docs/EXPERIMENTS.md)。

## 方法和默认值

- Ours：排名加权影子推荐器、五段排名表示、残差 Transformer，以及用户自身／邻居配对特征。
- 当前 `item_replacement`：原始列表训练学生、有符号朋友—非朋友概率差风险、仅处理正 Mask 归因位置、原始推荐分数门槛及逐步贪心替换。默认 `eta=0.5`、`proposal_count=100`，不是旧版的两段门槛或四分之一随机选择。
- `jaccard_graph`：由推荐训练历史全局选择 Jaccard 最高的用户对，默认边数倍率 `edge_ratio=1.0`。

其余攻击、防御和评价协议见[方法说明](docs/METHODS.md)。配置文件及实现版本是运行时的依据。

## 产物与版本管理

运行生成的 `outputs/` 包含共享划分、目标和影子模型、发布列表、表示缓存、日志与指标。主 `summary.csv` 固定为 12 列；消融和超参使用独立诊断表。推荐质量采用固定 1+999 候选；`item_replacement` 必须在该候选内重新执行防御后计分。

数据、训练权重、实验结果、论文材料和编辑器文件不纳入源码仓库。原作者参考代码及旧版探索资料仅在原工作区的 `local_only/` 保存；正式运行依赖的是 `baselines/smia/`，不依赖原作者的独立 `smia/` 目录。新实验也不需要历史 `outputs/` 中的队列脚本。

SMIA 及其增强 baseline 的实现适配来源是 Zhao 等的 SIGIR 2025 论文 [Social Relation-Level Privacy Risks and Preservation in Social Recommender Systems](https://doi.org/10.1145/3726302.3730086)。Gowalla 使用的数据版本及其他方法的适配约定见配套文档。
