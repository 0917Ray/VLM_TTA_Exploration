# 5. TPT Learning Rate × Steps 消融

联合扫描 AdamW 学习率和每张图像的 prompt 更新次数。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`。固定一步的实验见 [LR 消融](4_tpt_lr_ablation.md)。

## 1. 配置

评测配置：[5_tpt_lr_steps_ablation.yaml](../configs/evaluation/5_tpt_lr_steps_ablation.yaml)；绘图配置：[5_tpt_lr_steps_ablation_plots.json](../configs/visualization/5_tpt_lr_steps_ablation_plots.json)。当前扫描 7 个 LR × 1–10 步，`weight_decay: 0.05`，输出到 `runs/5_tpt_lr_steps_ablation/idea_lr_steps/`。

总任务数为模型 × 数据集 × 筛选设置 × LR × steps × seed，每张 GPU 同时执行一个任务。LR/steps 列表必须非空、无重复且为正数，steps 为整数；`weight_decay` 必须有限且非负。配置优先级为默认值 < YAML < CLI，CLI 不改写 YAML。

单点覆盖使用 `--learning-rate 0.003 --tta-steps 4`。目录名和 `idea` 仅组织输出；实际协议以记录中的 `learning_rate`、`tta_steps`、`weight_decay` 为准。

## 2. 小规模验证（Smoke test）

```bash
python scripts/5_evaluate_tpt_lr_steps_ablation.py \
  --config configs/evaluation/5_tpt_lr_steps_ablation.yaml \
  --learning-rates 0.002 0.003 --tta-step-options 1 2 \
  --devices cuda:0 --seeds 42 --num-workers 0 \
  --views 8 --selection-counts 1 --limit 2 \
  --output-root smoke_test/outputs/5_tpt_lr_steps_ablation --idea smoke
```

该命令运行 4 个任务，结果位于 `smoke_test/outputs/5_tpt_lr_steps_ablation/idea_smoke/`，只验证执行、汇总和绘图。

## 3. 正式运行

```bash
python scripts/5_evaluate_tpt_lr_steps_ablation.py \
  --config configs/evaluation/5_tpt_lr_steps_ablation.yaml
```

需要无 weight decay 时追加 `--weight-decay 0 --idea weight_decay_0`，输出到 `<output_root>/idea_weight_decay_0/`。`idea` 非空时均按此规则追加子目录；相对路径以仓库根目录解析。

## 4. 输出与自动绘图

基础结果与字段见 [LR 消融输出](4_tpt_lr_ablation.md#4-输出与绘图)。`plot.kind: lr_steps` 从 `summary/selection_fraction_chart_data.csv` 生成：

| 文件（均有 PNG/PDF） | 含义 |
| --- | --- |
| `per_learning_rate/lr_<lr>_steps_line`、`..._bar` | 各 LR 的 zero-shot 与步数曲线/柱状图，包含 Top-1/Top-5、总体标准差、数值和最优点 |
| `best_steps_by_lr_line`、`..._bar` | 各 LR 的最佳步数；Top-1/Top-5 分别选择，并列时取较少步数；不包含 zero-shot |
| `best_accuracy_by_lr_line`、`..._bar` | Zero-shot 和各 LR 在各自最佳步数下的准确率 |
| `top1_lr_steps_heatmap`、`top5_lr_steps_heatmap` | 完整 LR × steps 网格的准确率 |

上述文件位于 `summary/lr_steps_plots/`；`best_steps_and_accuracy.csv` 保存所选步数、均值和标准差。只有一个 seed 时总体标准差为 0。

绘图配置的 `data.weight_decay: null` 接受数据中唯一的 weight decay；若包含多个值，必须显式指定筛选值，否则停止绘图，避免混入同一个网格。

Top-1/Top-5 的折线、柱状图和热力图共用各系列 `color`，默认分别为绿色、红色；热力图从近白渐变至该颜色。每张热力图的所有全局最高单元格均标五角星，大小由 `figure.heatmap_best_marker_size` 控制。

## 5. 独立重绘

```bash
python scripts/5_plot_tpt_lr_steps_ablation.py \
  --config configs/visualization/5_tpt_lr_steps_ablation_plots.json
```

评测时通过 CLI 改过输出路径或 idea，应显式指定：

```bash
python scripts/5_plot_tpt_lr_steps_ablation.py \
  --config configs/visualization/5_tpt_lr_steps_ablation_plots.json \
  --data /path/to/run/summary/selection_fraction_chart_data.csv \
  --output-dir /path/to/run/summary/lr_steps_plots
```

## 6. 结果解释

最佳步数及其准确率经过网格选择，存在选择偏差。报告候选网格，并保留完整曲线或热力图；孤立的高值单元应增加 seeds 或复核邻近 LR/steps。更严格的评估在开发集选择 LR/steps 后固定到测试集。

如需比较准确率与耗时，可额外绘制 Pareto 图；`average_elapsed_minutes` 包含模型加载和数据管线开销，小样本计时容易失真，因此本流程不自动生成该图。
