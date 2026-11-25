# 3. TPT 低熵视图筛选消融

比较同一张测试图像使用不同数量或比例的低熵视图时的 TPT 效果。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`。基础协议和通用参数见 [TPT 图像分类](2_tpt_classification.md)。

## 1. 配置

评测配置：[3_tpt_selection_fraction_ablation.yaml](../configs/evaluation/3_tpt_selection_fraction_ablation.yaml)；绘图配置：[3_tpt_selection_fraction_plots.yaml](../configs/visualization/3_tpt_selection_fraction_plots.yaml)。当前评测使用 64 views、count `1–10`，额外加入 Only origin，记录到 Top-10，并自动绘图。

## 2. 筛选设置

`selection_counts` 与 `selection_fractions` 必须恰有一个为 `true`。

| 模式 | YAML | 约束 | CLI 覆盖示例 |
| --- | --- | --- | --- |
| Count | `selection_counts: true`，使用 `count_options` | 非空、唯一整数，位于 `[1, views]` | `--selection-counts 1 2 3 4 5` |
| Fraction | `selection_fractions: true`，使用 `fraction_options` | 非空、唯一，位于 `(0, 1]`，且 `int(views × fraction) ≥ 1` | `--selection-fractions 0.02 0.04 0.06 0.08 0.1` |

Fraction 模式实际选择 `int(views × fraction)` 个视图；CLI 自动切换模式。切换到 fraction 后，绘图 YAML 的 `data.x_column` 改为 `selection_percent`，标题和 `axis.xlabel` 同步改为百分比；count 模式使用 `selection_count`。

保留增广扫描并加入原图基线：

```yaml
augment: true
only_origin: true
```

`augment: false` 只生成标准原图视图，此时 count 只能为 `[1]`，fraction 只能为 `[1.0]`。`only_origin: false` 不生成额外原图任务；绘图的 `zero_shot.enabled: false` 仅隐藏 zero-shot 横轴类别。

## 3. 小规模验证（Smoke test）

```bash
python scripts/3_evaluate_tpt_selection_ablation.py \
  --config configs/evaluation/3_tpt_selection_fraction_ablation.yaml \
  --models ViT-B/16 --datasets imagenet-a --seeds 42 \
  --views 8 --selection-counts 1 2 \
  --devices cuda:0 --num-workers 0 --limit 2 \
  --output-root smoke_test/outputs/3_tpt_selection_fraction_ablation --idea smoke
```

当前 `only_origin: true`，因此生成 count 1、count 2 和 Only origin 三个任务；结果位于 `smoke_test/outputs/3_tpt_selection_fraction_ablation/idea_smoke/`。

## 4. 正式运行

```bash
python scripts/3_evaluate_tpt_selection_ablation.py \
  --config configs/evaluation/3_tpt_selection_fraction_ablation.yaml
```

`top_k: K` 同时记录 TPT 与 zero-shot 的 Top-1 至 Top-K：逐任务字段为 `topk_correct`、`topk_accuracy` 及对应 `zero_shot_` 字段；汇总 CSV 使用 `topN_accuracy_percent`、`topN_std_percent` 及对应 `zero_shot_` 字段。

## 5. 绘图与重绘

自动绘图由评测 YAML 的 `plot.enabled` 和 `plot.config` 控制；绘制哪些 Top-N 由 YAML 的 `data.series` 决定，例如只画 Top-1、Top-3、Top-5：

```yaml
data:
  series:
    - column: top1_accuracy_percent  # 准确率均值字段
      error_column: top1_std_percent # 标准差字段
      label: Top-1                   # 图例名称
      color: "#4F7C65"               # 颜色
      marker: o                      # 圆形标记
    - column: top3_accuracy_percent  # 准确率均值字段
      error_column: top3_std_percent # 标准差字段
      label: Top-3                   # 图例名称
      color: "#B5823A"               # 颜色
      marker: D                      # 菱形标记
    - column: top5_accuracy_percent  # 准确率均值字段
      error_column: top5_std_percent # 标准差字段
      label: Top-5                   # 图例名称
      color: "#A75B73"               # 颜色
      marker: s                      # 方形标记
```

Zero-shot 使用相同的 Top-N 选择和颜色。

| YAML 字段 | 作用 |
| --- | --- |
| `data.evaluation_config` | 从评测 YAML 的 `output_root`、`idea` 推导输入和输出路径 |
| `data.model`、`data.dataset` | 选择一组模型和数据集结果 |
| `data.learning_rate` | 按 LR 筛选；LR 消融时设为 `null` |
| `data.x_column`、`data.series` | 横轴字段、指标与颜色/marker |
| `zero_shot.enabled`、`zero_shot.label` | 显示和命名 zero-shot 类别 |
| `bar.enabled`、`line.enabled` | 开启柱状图、折线图 |
| `bar.value_format` | 柱顶数值格式，如 `{:.1f}` |
| `line.value_labels`、`line.highlight_best` | 点值标注、最优点标记 |
| `legend.ncol`、`axis.ylim` | 图例列数、纵轴范围 |

独立重绘：

```bash
python scripts/3_plot_tpt_selection_ablation.py \
  --config configs/visualization/3_tpt_selection_fraction_plots.yaml
```

默认读取 `<run_root>/summary/selection_fraction_chart_data.csv`，输出到 `summary/plots/`；`<run_root>` 为 `output_root`，`idea` 非空时追加 `idea_<name>/`。若评测时用 CLI 改过路径，应同步修改绘图配置或使用随图保存的绘图包。

## 6. 输出

基础结果结构见 [TPT 输出](2_tpt_classification.md#5-输出)，另生成：

```text
<run_root>/summary/plots/
  selection_fraction_bar.{png,pdf}
  selection_fraction_line.{png,pdf}
  selection_fraction_plot_data.csv
  selection_fraction_plots_config.json
  3_plot_tpt_selection_ablation.py
```

整个绘图目录可移动；进入该目录后运行下列命令，无需重新评测：

```bash
python 3_plot_tpt_selection_ablation.py --config selection_fraction_plots_config.json
```
