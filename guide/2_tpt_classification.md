# 2. TPT 图像分类

冻结 CLIP 图像与文本编码器，每张测试图像临时更新 prompt context token。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令均在该目录运行。

## 1. 实验协议

每张图像独立执行：

1. 生成一个标准中心裁剪视图和 `views - 1` 个随机裁剪/翻转视图。
2. 保存初始 prompt 在标准视图上的 zero-shot logits。
3. 按初始预测熵选择低熵视图，最小化所选视图平均预测分布的熵。
4. 用更新后的 prompt 对标准视图分类，再重置 prompt 和 optimizer state。

ImageNet-A/R 分别使用各自 200 个候选类别，ImageNet-V2/Sketch 使用完整 1000 类；类别名称来自 `configs/evaluation/imagenet_classes_tpt.json`。同时记录 TPT 和更新前 zero-shot 的 Top-1 至 Top-k，兼容字段 Top-1/Top-5 始终保留。

## 2. 配置

配置：[2_tpt_classification.yaml](../configs/evaluation/2_tpt_classification.yaml)。优先级为内置默认值 < YAML < 显式 CLI；相对路径以仓库根目录解析，CLI 不改写 YAML。

| 参数 | 含义 |
| --- | --- |
| `data_root`、`model_root` | 数据集父目录、CLIP checkpoint 目录 |
| `class_index`、`class_names` | ImageNet index/WNID 映射、prompt 类别名称 |
| `output_root`、`idea` | 基础输出目录；`idea` 非空时追加 `idea_<name>/` |
| `datasets`、`models`、`seeds` | 数据集、模型和随机增强 seed 列表 |
| `devices`、`num_workers` | 调度设备、每个任务的 DataLoader worker 数；每卡同时执行一个任务 |
| `views` | 总视图数，包含标准视图 |
| `selection_fractions`、`fraction_options` | fraction 模式开关及候选比例；选择 `int(views × fraction)` 个视图，必须至少为 1 |
| `selection_counts`、`count_options` | count 模式开关及候选数量；两个模式必须恰有一个启用 |
| `augment`、`only_origin` | 是否生成随机增强、是否额外加入只使用标准原图的任务 |
| `top_k` | 记录 Top-1 至 Top-k |
| `tta_steps` / `tta_step_options` | 单个更新步数 / 步数扫描列表；YAML 中二选一 |
| `learning_rate` / `learning_rates` | 单个 AdamW 学习率 / LR 扫描列表；YAML 中二选一 |
| `weight_decay` | AdamW weight decay，`0.0` 表示关闭 |
| `prompt_init`、`resolution` | context 初始化文本、与 checkpoint 匹配的输入分辨率 |
| `print_frequency`、`log_file` | 阶段性日志间隔、带时间戳日志的基础名称 |
| `limit` | 每个任务的样本上限；`null` 表示全部 |
| `plot.enabled`、`plot.config` | 是否在评测后自动绘图、绘图配置路径 |

任务按模型 × 数据集 × 筛选设置 × LR × steps × seed 展开，轮询分配到设备队列；单个任务不拆分到多卡。视图筛选和 Only origin 的约束见 [筛选消融](3_tpt_selection_fraction_ablation.md#2-筛选设置)。

## 3. 小规模验证（Smoke test）

```bash
python scripts/2_evaluate_tpt.py \
  --config configs/evaluation/2_tpt_classification.yaml \
  --models ViT-B/16 --datasets imagenet-a \
  --devices cuda:0 --seeds 42 --num-workers 0 \
  --views 8 --selection-fraction 0.25 --limit 8 \
  --output-root smoke_test/outputs/2_tpt_classification --idea smoke
```

检查 `smoke_test/outputs/2_tpt_classification/idea_smoke/seed_42/results.csv` 和 `summary/` 中的 `average_results.csv`、`selection_fraction_chart_data.csv`。少量样本只验证流程。

验证多卡调度时，将上例改为 `--devices cuda:0 cuda:1 --seeds 42 123 --idea multigpu_smoke`，应生成两个任务，分别运行在两张卡上。输出仍位于 `smoke_test/outputs/2_tpt_classification/`，子目录改为 `idea_multigpu_smoke/`。

检查吞吐时可将 `--limit` 改为 `500`，固定其余参数比较 `--num-workers 0`、`2`、`4` 的整次耗时；继续使用上述 smoke 输出根目录。

## 4. 正式运行

```bash
python scripts/2_evaluate_tpt.py \
  --config configs/evaluation/2_tpt_classification.yaml
```

只有一张 GPU 时追加 `--devices cuda:0`；隔离实验结果时追加 `--idea entropy_v1`，结果写入 `<output_root>/idea_entropy_v1/`。

## 5. 输出

```text
<run_root>/
  run_<timestamp>.log
  seed_<seed>/
    results.{csv,json}
    run_<timestamp>.log
  summary/
    results.{csv,json}
    average_results.{csv,json,md}
    selection_fraction_results.{csv,json,md}
    selection_fraction_chart_data.csv
```

- 每个任务完成后更新对应 seed 的 `results.*`；全部完成后生成跨 seed 均值和总体标准差。
- `topk_accuracy`、`zero_shot_topk_accuracy` 分别保存 TPT、更新前 zero-shot 的 Top-k 列表。
- 逐任务和汇总记录均包含 `learning_rate`、`tta_steps`、`weight_decay`；不同 LR/steps 分开汇总。
- `selection_fraction_chart_data.csv` 保留完整精度，供独立绘图使用。
