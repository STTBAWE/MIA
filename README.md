# 社交推荐系统的关系推断攻击与隐私防御

## 安装依赖

```bash
python -m pip install -r requirements.txt
```

数据默认放在仓库同级的 `../raw dataset/`。

| 数据集参数 | 数据根目录下的文件 |
| --- | --- |
| `flickr` | `flickr/flickr.rating`、`flickr/flickr.links` |
| `ciaodvd` | `ciaodvd/movie-ratings.txt`、`ciaodvd/trusts.txt` |
| `gowalla` | CAPRI 版 `gowalla/checkins.txt`、`gowalla/socialRelations.txt` |

## 常规实验

| 参数 | 可选值 |
| --- | --- |
| `--backbones` | `design`、`diffnetpp` |
| `--attacks` | `ours`、`smia`、`en_miner`、`en_miars` |
| `--defenses` | `nodef`、`sal`、`item_replacement`、`er`、`dp_sgd` |

**攻击对比**。

```bash
python run_experiment.py --datasets flickr --backbones design --defenses nodef --attacks ours --seeds 41 --run_tag flickr_design_seed41 --stages all --execute
```

**防御对比**。

```bash
python run_experiment.py --datasets flickr --backbones design --defenses sal er dp_sgd --attacks ours --seeds 41 --run_tag flickr_design_seed41 --stages all --execute
python run_experiment.py --datasets flickr --backbones design --defenses item_replacement --attacks ours --seeds 41 --run_tag flickr_design_seed41 --target_source_run_dir outputs/runs/flickr_design_seed41/flickr/design_nodef/seed41 --stages all --execute
```

## 消融与超参

```bash
python -m MIA.run_attack_ablations --datasets flickr --backbones design --defenses nodef --seeds 41 --run_tag flickr_design_seed41 --execute
python -m MIA.run_attack_hparams --dataset flickr --seed 41 --topks 10 30 50 70 100 --observed_percents 10 20 30 40 50 --target_source_run_dir outputs/runs/flickr_design_seed41/flickr/design_nodef/seed41
```

## 结果

- 常规实验汇总为 `outputs/summary.csv`，单次运行位于 `outputs/runs/<run_tag>/<dataset>/<backbone>_<defense>/seed<seed>/`。
- 消融结果为 `outputs/attack_ablations/diagnostics.csv`，超参结果为 `outputs/<dataset>_attack_hparams_seed<seed>/hparams_results.csv`。
