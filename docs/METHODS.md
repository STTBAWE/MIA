# 方法、配置与评价协议

## 正式实现与来源

正式代码是 `MIA/`、`baselines/` 和 `configs/`，原作者独立 `smia/` 项目不是运行依赖。

SMIA、En_MIARS、En_MINER 的适配依据 Zhao 等的 SIGIR 2025 论文 [Social Relation-Level Privacy Risks and Preservation in Social Recommender Systems](https://doi.org/10.1145/3726302.3730086) 及作者代码。推荐器实现分别位于 `MIA/models/design.py` 和 `MIA/models/diffnetpp.py`。本项目统一采用验证集选模、验证集 F1 阈值校准和独立测试，不在测试集上选择训练轮数或参数。

## 攻击

| 方法 | 表示和特征 | 影子阶段 |
|---|---|---|
| Ours | 五段排名池化 → 残差 Transformer；与影子用户 embedding 拼接，再构造自身和 observed 邻居的配对特征 | 排名加权的独立 Ours 影子推荐器 |
| SMIA | 社交影子表示及推荐列表统计，正式适配位于 `baselines/smia/` | SMIA 影子模型 |
| En_MIARS | 对公开列表的原始社交分支物品参数取均值，拼接 `[m_u;m_v]` | 与 SMIA 共用同一次运行的影子阶段 |
| En_MINER | 推荐物品与对方社交用户参数的双向 L1、L2、余弦及作者比例距离，共 `8K` 维 | 与 SMIA 共用影子阶段，只训练自己的分类器 |
| SR-MIARS | 对独立影子的最终物品 embedding 取完整 Top-K 均值，拼接 `[z_u;z_v]` | 独立无权 UI 影子；UU 仅用 observed 边 |

En_MIARS／En_MINER 不使用目标 embedding，也不使用社交与行为物品表示的平均值。En_MINER 的两个距离分母保留 `clamp_min(1e-8)`，按批次生成特征。

SR-MIARS 的前 K−2 项用于影子 UI 训练，倒数第二项验证、最后一项留出；训练 UI 边权均为 1。其攻击 MLP 默认 Adam、学习率 0.001，可用命令行单独切换为 SGD；影子推荐器仍使用 Adam。

Ours 的影子只读取公开列表和 observed 社交边，留出和负采样遵循现有影子协议。编码器的 InfoNCE 和邻居特征也仅使用 observed 图；构造候选用户对的邻居特征时，会排除二者之间的候选 observed 边，避免标签直接进入特征。影子模型和用户表示在攻击 MLP 训练时保持冻结。

## 防御

### item_replacement

版本：`item_replacement_positive_mask_raw_scores_v8`。目标模型和目标用户／物品 embedding 冻结，发布长度固定为 50。

1. 教师使用目标用户 embedding 的用户对特征训练。学生使用原始全目录 Top-50 的排名加权物品表示，接受真实标签 BCE 和教师蒸馏监督；不使用随机替换增强。教师、学生各最多 200 轮，按验证 AUC 选模，耐心值 10。
2. 对每个用户固定全部真实朋友和等量、无放回采样的真实非朋友；参照用户始终使用原始全目录列表表示。定义有符号风险 `G = 朋友平均连边概率 − 非朋友平均连边概率`。误判样本也参与计算，`G` 不是形式化隐私保证。历史诊断中的 `J` 字段记录当前 `G`。
3. 原始列表位置 `r` 的 Mask 归因为 `p_r = G(z_original) − G(z_mask_r)`；Mask 只移除该槽位原有的加权物品贡献。仅处理 `p_r > 0` 的位置，按归因降序、原排名升序排序；零和负归因位置保留。
4. 全目录窗口取 `min(5000, 物品数 − 用户训练历史物品数)`，前 50 项为原始列表。候选来自原始第 51 位以后且未换入的物品，原始分数须满足 `s_candidate >= eta * s_original_slot`，等号可通过。所有槽位使用同一个 `eta`，默认 0.5；不做 Z-score 或 Sigmoid 归一化。负分也按这个直接比例规则处理。
5. 从本次合格候选中无放回随机提议最多 `proposal_count=100` 项，在计入此前替换的当前表示上计算真实改善。只接受 `G_current − G_swap > 1e-9` 的候选，选择改善最大者；同分优先 Full 原排名更靠前者。换入后立即更新状态。
6. 无朋友、无额外候选或无严格改善时保留相应列表／槽位。最终同批比较原始与最终风险；上升超过 `1e-12` 时整表回退。

全目录发布和 1+999 重评价使用同一替换核心。评价时先在固定 1000 项中按冻结目标评分排序并执行防御，再根据最终位置计算 HR／NDCG，不用原始推荐指标代替。学生／参照上下文仍来自原始全目录列表，不能将公开 Top-50 的结果直接裁剪当作采样评价。

可覆盖的替换参数是 `eta` 和 `proposal_count`。旧 `eta_head`、`eta_tail`、`candidate_fraction` 会明确报错；旧覆盖配置不属于当前运行配置。

### 其他防御

| 防御 | 当前行为 |
|---|---|
| SAL | 使用原有专用训练器，重新训练目标推荐器 |
| Jaccard 图重构 | 只用推荐训练历史的去重集合；全局按 Jaccard 降序选择 `floor(edge_ratio*M)` 个无向用户对，默认倍率 1；同分按 ID 对升序，必要时用零相似度对补足，边权为二值 |
| nonfriend_mean | 保留真实图，每用户固定采样最多 10 名真实非朋友；每步对所有有效用户的最终融合表示计算到当前非朋友均值的 MSE，默认权重 0.1，双方都有梯度 |
| similar_nonfriend | 保留真实图，仅从正 Jaccard 的真实非朋友中取每用户最多 10 人；每步为批次去重后的有效用户均匀采样一名成员，对最终融合表示施加 MSE；前 5 轮关闭，第 6 轮开始，默认权重 0.1 |

这些训练期防御必须重新训练目标模型，不能用 `--target_source_run_dir` 绕过训练。攻击 observed 图和评价社交标签始终来自原始真实图，不跟随 Jaccard 重构图变化。各防御独立运行，不叠加。

## 消融与评价

论文选定的四项消融为 `no_neighbor_aug`、`neighbor_only`、`shadow_user_only`、`no_residual_transformer`。最后一项保留原始五段池化和影子用户向量，跳过 Transformer 以及该编码阶段的 InfoNCE 训练。`shadow_user_only` 不经过列表编码，但仍使用后续自身／邻居配对特征。

入口还保留 `no_shadow_user`、`uniform_rank_weight`、`no_rank_segments` 三项探索配置。`uniform_rank_weight` 改的是编码器池化，不等同于取消影子 UI 训练的排名权重。默认四项仍是早期组合，因此论文四项必须通过 `--ablations` 显式指定。

常规推荐指标来自固定 1+999 候选。攻击报告 balanced、x10、x100 测试 AUC／F1，共用最佳模型和验证集校准阈值，并另存阈值 0.5 的诊断。`summary.csv` 保持 12 列；防御内部诊断、消融及超参结果独立保存。
