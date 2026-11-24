# 4. TPT Learning-rate 消融

固定模型、数据集、低熵视图筛选和更新步数，只扫描 AdamW 学习率。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`。联合扫描更新步数见 [LR × Steps 消融](5_tpt_lr_steps_ablation.md)。

## 1. 配置

评测配置：[4_tpt_lr_ablation.yaml](../configs/evaluation/4_tpt_lr_ablation.yaml)；绘图配置：[4_tpt_learning_rate_plots.json](../configs/visualization/4_tpt_learning_rate_plots.json)。当前固定 `tta_steps: 1`、`weight_decay: 0.01`，扫描 10 个 LR，输出到 `runs/4_tpt_lr_ablation/idea_one_step_lr/`。

- `learning_rates` 必须为非空、唯一、有限正数列表；单值 `learning_rate` 仍可用，YAML 中二选一。
- 临时扫描用 `--learning-rates 0.001 0.005 0.01`；单点覆盖用 `--learning-rate 0.005`。
- 总任务数为模型 × 数据集 × 筛选设置 × LR × steps × seed；`only_origin: true` 为各模型/数据集/LR/steps/seed 组合额外加入原图任务。每卡同时运行一个任务。
- 配置优先级为默认值 < YAML < CLI；相对路径以仓库根目录解析，CLI 不改写 YAML。`idea` 非空时输出目录追加 `idea_<name>/`。

## 2. 小规模验证（Smoke test）

```bash
python scripts/4_evaluate_tpt_lr_ablation.py \
  --config configs/evaluation/4_tpt_lr_ablation.yaml \
  --models ViT-B/16 --datasets imagenet-a \
  --learning-rates 0.001 0.005 \
  --views 8 --selection-counts 1 \
  --devices cuda:0 --seeds 42 --num-workers 0 --limit 2 \
  --output-root smoke_test/outputs/4_tpt_lr_ablation --idea one_step
```

该命令生成 2 个任务，结果位于 `smoke_test/outputs/4_tpt_lr_ablation/idea_one_step/`，只验证执行、汇总和绘图。

## 3. 正式运行

```bash
python scripts/4_evaluate_tpt_lr_ablation.py \
  --config configs/evaluation/4_tpt_lr_ablation.yaml
```

## 4. 输出与绘图

```text
<run_root>/
  seed_<seed>/results.{csv,json}
  summary/
    results.{csv,json}
    average_results.{csv,json,md}
    selection_fraction_chart_data.csv
    plots/
      learning_rate_bar.{png,pdf}
      learning_rate_line.{png,pdf}
      selection_fraction_plot_data.csv
      selection_fraction_plots_config.json
      3_plot_tpt_selection_ablation.py
```

逐任务、汇总和绘图数据均保留筛选设置、LR、steps、weight decay、seed、TPT 与更新前 zero-shot Top-k。`average_results.*` 仅在相同模型/数据集/筛选/LR/steps 内跨 seed 求均值和总体标准差；每次运行使用一个 weight decay。

绘图 JSON 使用 `data.learning_rate: null`（不筛选 LR）、`data.x_column: "learning_rate"`。Zero-shot 为初始 prompt 的标准视图预测，从各 LR 记录汇总后只显示一次。

折线图的 `value_labels: true` 标注点值；以下配置在 zero-shot 和全部 LR 中标记 Top-1/Top-5 的全局最优点，并列时全部标记，marker 沿用曲线颜色：

```json
"highlight_best": {
  "enabled": true,
  "columns": ["top1_accuracy_percent", "top5_accuracy_percent"],
  "marker": "*"
}
```

分别用 `value_labels: false`、`highlight_best.enabled: false` 关闭标注和最优点。其他样式字段见 [筛选消融](3_tpt_selection_fraction_ablation.md#5-绘图与重绘)。独立重绘：

```bash
python scripts/4_plot_tpt_lr_ablation.py \
  --config configs/visualization/4_tpt_learning_rate_plots.json
```

随图保存的数据、配置和脚本可整体移动后重绘，方法见 [绘图包](3_tpt_selection_fraction_ablation.md#6-输出)。

## 5. 结果解释

先用较宽的对数 LR 范围定位有效区间，再细化扫描，并检查多 seed 稳定性。比较时保持 views、筛选设置、steps 和 seed 列表一致；若各步数分别调 LR，应报告调参协议。

在测试集选择最优 LR 会产生选择偏差，应报告完整曲线，或在预先指定的开发集选择 LR 后固定到最终测试集。一步 LR 消融不能判断一步更新是否足够。
