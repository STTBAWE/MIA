# 实验运行说明

所有命令从仓库根目录执行，使用已经安装依赖的同一个 Python 环境。代码不依赖历史输出目录内的队列脚本。示例会执行训练；仅验证入口时使用 `--help`。

## 常规攻击

```bash
python run_experiment.py --datasets flickr --backbones design --defenses nodef --attacks ours smia en_miner --seeds 41 --topk 50 --run_tag three_attacks_seed41 --stages all --execute
```

增加 `en_miars sr_miars` 可评价五种攻击。DESIGN／DiffNet++ 对应参数为 `design`／`diffnetpp`。`--datasets`、`--backbones`、`--defenses`、`--seeds` 接受多个值，执行其组合；攻击共享同一条件的目标和公开列表。

只运行常规入口时，省略 `--execute` 会进行配置检查并展示命令，不开始训练。新比较使用新标签；向同一标签改变攻击组合或其他语义参数会被恢复校验拒绝。

## No Defense 与三种防御

下面从头训练同 seed 的 No Defense、SAL、item_replacement、Jaccard，仅评价 Ours。item 门槛由当前有效配置 `configs/tuning/item_eta080.yaml` 覆盖为 0.8；不改变正式默认值 0.5。

PowerShell：

```powershell
$ErrorActionPreference = 'Stop'
$dataset = 'ciaodvd'             # 也可用 flickr、gowalla 等已准备的数据集
$backbone = 'design'             # 或 diffnetpp
$seed = 41
$runTag = "${dataset}_${backbone}_eta080_seed${seed}"
foreach ($defense in 'nodef', 'sal', 'item_replacement', 'jaccard_graph') {
    $experimentArgs = @('run_experiment.py', '--datasets', $dataset, '--backbones', $backbone,
        '--defenses', $defense, '--attacks', 'ours', '--seeds', "$seed", '--topk', '50',
        '--run_tag', $runTag, '--stages', 'all', '--resume', '--execute')
    if ($defense -eq 'item_replacement') {
        $experimentArgs += @('--override_config', 'configs/tuning/item_eta080.yaml',
            '--target_source_run_dir', "outputs/runs/$runTag/$dataset/${backbone}_nodef/seed$seed")
    }
    python @experimentArgs
    if ($LASTEXITCODE -ne 0) { throw "$defense 失败，停止后续实验。" }
}
```

Bash：

```bash
set -euo pipefail
dataset=ciaodvd
backbone=design
seed=41
run_tag="${dataset}_${backbone}_eta080_seed${seed}"
for defense in nodef sal item_replacement jaccard_graph; do
    extra_args=()
    if [[ "$defense" == item_replacement ]]; then
        extra_args=(--override_config configs/tuning/item_eta080.yaml
            --target_source_run_dir "outputs/runs/$run_tag/$dataset/${backbone}_nodef/seed$seed")
    fi
    python run_experiment.py --datasets "$dataset" --backbones "$backbone" \
        --defenses "$defense" --attacks ours --seeds "$seed" --topk 50 \
        --data_root "../raw dataset" --run_tag "$run_tag" --stages all --resume --execute "${extra_args[@]}"
done
```

`nonfriend_mean` 和 `similar_nonfriend` 可作为其他独立防御运行，也需要训练自己的目标推荐器。SAL 和三种训练期 baseline 不允许冻结目标复用。`item_replacement` 可通过通用来源接口只读复用兼容的同 seed No Defense 目标。

## 最终四项攻击消融

先完成作为来源的完整 Ours：

```bash
python run_experiment.py --datasets ciaodvd --backbones design --defenses nodef --attacks ours --seeds 41 --run_tag ciaodvd_ablation_seed41 --stages all --execute
python -m MIA.run_attack_ablations --datasets ciaodvd --backbones design --defenses nodef --seeds 41 --run_tag ciaodvd_ablation_seed41 --ablations no_neighbor_aug neighbor_only shadow_user_only no_residual_transformer --resume --execute
```

| 选项 | 删除的内容及保留项 |
|---|---|
| `no_neighbor_aug` | 删除邻居配对特征；保留完整用户表示和自身配对特征 |
| `neighbor_only` | 删除候选用户自身配对特征；邻居仍基于完整用户表示聚合 |
| `shadow_user_only` | 删除整个列表分段／Transformer 表示分支；以影子用户 embedding 构造自身和邻居配对特征 |
| `no_residual_transformer` | 保留五段固定池化及影子用户 embedding，跳过 Transformer 和该编码阶段训练 |

`--run_tag` 必须指向同一来源完整实验；若使用非默认 `--output_root`，两条命令都须传入相同根目录。消融不加 `--execute` 时仅展示计划。结果位于 `outputs/attack_ablations/`，宽表为 `diagnostics.csv`，不覆盖常规 12 列汇总。其他三项探索消融仍可显式选择；默认组合保持原样。

## 攻击超参：K 和可见社交比例

专用入口只支持 `--dataset flickr` 或 `--dataset ciaodvd`，目标推荐器固定 DESIGN，攻击固定完整 Ours、无防御。先准备同 seed 的完整目标模型，不需要先训练完整攻击：

```bash
python run_experiment.py --datasets ciaodvd --backbones design --defenses nodef --attacks ours --seeds 41 --topk 100 --run_tag hparams_target_seed41 --stages preprocess split target --execute
python -m MIA.run_attack_hparams --dataset ciaodvd --seed 41 --target_source_run_dir outputs/runs/hparams_target_seed41/ciaodvd/design_nodef/seed41 --topks 10 20 30 40 50 60 70 80 90 100 --observed_percents 5 10 15 20 25 30 35 40 45 50 --output_root outputs/ciaodvd_hparams_complete_seed41
```

Flickr 使用同样命令，将两条命令中的数据集及相关目录一并改为 `flickr`。本例合并两条曲线，共 19 组，共同点只运行一次；不是 K 与比例的全部笛卡尔积。

- K 曲线固定 observed 比例 10%；K 须为 5～100 内的 5 的倍数。
- 比例曲线固定 K=50；比例取 1～99 的整数百分数，列表需包含用于原始 observed 划分核对的 10%。
- 仅分析 K 时设置 `--observed_percents 10`；仅分析比例时设置 `--topks 50`。默认取值仍为早期的 K=10／30／50／70／100 与比例10／20／30／40／50%，不会自动改为本例取值。
- 入口直接执行训练，没有 `--execute` 或 `--resume` 参数；重复同一命令会审计并恢复兼容阶段。
- 在训练前一次性声明整个实验矩阵。它固定目标、Top-100 前缀和评估用户对，社交图逐档嵌套；每组独立训练影子、编码器和分类器。改变矩阵或固定输入时使用新的输出目录，不能直接把新结果追加到旧的固定评估批次。

超参输出包含 `fixed_inputs.json`、`hparams_results.csv`、各组日志／检查点、两张 PNG／PDF 曲线。这些产物不纳入 Git。

## 防御超参

常规入口通过 `--override_config` 读取覆盖配置。当前 `item_replacement` 仅使用统一 `eta`，旧 `eta_head`、`eta_tail`、`candidate_fraction` 已不支持。

PowerShell 示例先训练一个固定目标，再只改变门槛运行九组：

```powershell
$ErrorActionPreference = 'Stop'
$seed = 41
$targetTag = 'flickr_eta_target_seed41'
python run_experiment.py --datasets flickr --backbones design --defenses nodef --attacks ours --seeds $seed --topk 50 --run_tag $targetTag --stages preprocess split target --resume --execute
if ($LASTEXITCODE -ne 0) { throw '固定目标准备失败。' }
New-Item -ItemType Directory -Force 'outputs/overrides' | Out-Null
foreach ($percent in 50,55,60,65,70,75,80,85,90) {
    $override = "outputs/overrides/item_eta$percent.json"
    @{ defense = @{ eta = $percent / 100.0 } } | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath $override -Encoding utf8
    python run_experiment.py --datasets flickr --backbones design --defenses item_replacement --attacks ours --seeds $seed --topk 50 --run_tag "flickr_item_eta${percent}_seed${seed}" --override_config $override --target_source_run_dir "outputs/runs/$targetTag/flickr/design_nodef/seed$seed" --stages all --resume --execute
    if ($LASTEXITCODE -ne 0) { throw "eta=$percent/100 失败，停止后续实验。" }
}
```

Bash 中生成覆盖文件并循环的等价方式：

```bash
set -euo pipefail
seed=41
target_tag=flickr_eta_target_seed41
python run_experiment.py --datasets flickr --backbones design --defenses nodef --attacks ours --seeds "$seed" --topk 50 --run_tag "$target_tag" --stages preprocess split target --resume --execute
mkdir -p outputs/overrides
for eta in 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90; do
    suffix="${eta/./}"
    override="outputs/overrides/item_eta${suffix}.json"
    printf '{"defense":{"eta":%s}}\n' "$eta" > "$override"
    python run_experiment.py --datasets flickr --backbones design --defenses item_replacement --attacks ours \
        --seeds "$seed" --topk 50 --run_tag "flickr_item_eta${suffix}_seed${seed}" --override_config "$override" \
        --target_source_run_dir "outputs/runs/$target_tag/flickr/design_nodef/seed$seed" --stages all --resume --execute
done
```

同理可覆盖 `proposal_count`，或为 Jaccard 覆盖 `edge_ratio`；后者必须重新训练目标，不能套用上述冻结目标参数。`configs/tuning/jaccard_r050.yaml`、`jaccard_r200.yaml` 是有效示例。改变其他字段时仍受方法版本约束，不能跳过配置和来源检查。

## SR-MIARS 优化器对照

```bash
python run_experiment.py --datasets flickr --backbones design --defenses nodef --attacks sr_miars --seeds 41 --run_tag sr_miars_adam --stages all --execute
python run_experiment.py --datasets flickr --backbones design --defenses nodef --attacks sr_miars --seeds 41 --sr_miars_optimizer sgd --run_tag sr_miars_sgd --stages all --execute
```

不指定时 Adam 学习率为 0.001；显式选择 SGD 时学习率为 0.05、momentum=0.9，可用 `--sr_miars_lr` 最后覆盖。只影响 SR-MIARS 分类 MLP，不影响独立影子训练或其他攻击。

## 恢复、结果和旧实验

常规和消融入口通过 `--resume` 恢复；更改代码、方法配置、来源模型、列表或评估样本时，审计可能拒绝旧缓存。不要修改旧元数据或关闭审计来绕过检查。验证 AUC 用于选模，验证集用于 F1 阈值校准，测试指标只用于报告。

已完成历史结果保留在原工作区，不随源码发布。旧版本复现应使用原本地仓库保存的对应提交及原输入。数据迁移只改变文件位置，不重写历史模型、配置或指标。跨工作目录移动已有运行时，还需使用已有路径恢复机制及完整来源审计；代码发布本身不保证任意历史绝对路径脚本都能直接运行。
