# 6. Data-wise Learning-rate Selection TPT

每张图像独立选择最终 entropy 最低的学习率，不使用测试标签。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`。

## 1. 方法

1. 生成一个标准中心裁剪和 `views - 1` 个增强视图，用初始 prompt 固定低熵视图索引。
2. 各候选 LR 均从同一 prompt、空 AdamW state 和同一批所选视图出发。
3. 一步设置共享一次初始梯度，用真实首步 AdamW 公式构造候选 prompt；按更新后 entropy 选择 LR，再执行一次真实 `optimizer.step()`。
4. 多步设置为每个 LR 独立运行固定 LR 的完整轨迹，比较最终 entropy，选出对应 prompt。
5. 用选中的 prompt 对标准视图分类；下一图像重置 prompt、LR 和 optimizer state。测试标签只用于 Top-k 统计。

一步需要多次无梯度候选 forward，但只有一次 backward 和一次真实 update；多步不能跨 LR 共享梯度，成本约随候选数 × steps 增长，例如 9 个 LR × 3 步需要 27 次候选 backward。

## 2. 配置与调度

评测配置：[6_datawise_lr_tpt.yaml](../configs/evaluation/6_datawise_lr_tpt.yaml)。当前使用 ImageNet-A、ViT-B/16、seeds `42, 123`、64 views、count `1`、一步更新、9 个候选 LR、`weight_decay: 0.01` 和两张 GPU。

| 字段 | 含义与约束 |
| --- | --- |
| `datasets`、`models`、`seeds` | 数据集、CLIP 模型、随机增强 seed 列表 |
| `devices`、`num_workers` | GPU 任务设备、每个任务的 DataLoader CPU worker 数 |
| `views` | 每张图像的总视图数 |
| `selection_fractions`、`fraction_options` | fraction 模式及候选比例，实际选 `int(views × fraction)` 个视图且至少为 1 |
| `selection_counts`、`count_options` | count 模式及候选数量；与 fraction 模式恰有一个启用 |
| `candidate_lrs` | 非空、升序、唯一、有限非负 LR 列表；加入 `0.0` 才允许选择不更新 |
| `tta_step_options` | 非空、唯一正整数列表；单值可用 `--tta-steps 1` 覆盖 |
| `weight_decay` | 所有候选共用的有限非负 AdamW weight decay |
| `output_root`、`idea`、`run_name` | 输出根目录、可选 `idea_<name>/`、执行 ID；未设 run name 时用时间戳，重名目录拒绝覆盖 |
| `limit` | 每个任务处理的前 N 个样本；`null` 为全量 |
| `plot.enabled`、`plot.config` | 自动绘图开关与配置路径 |

配置优先级为默认值 < YAML < CLI；相对路径以仓库根目录解析，CLI 不改写 YAML。`--selection-fractions 0.1 0.2`、`--selection-counts 1 2 3` 可切换模式并覆盖选项。

完整任务为模型 × 数据集 × 筛选设置 × steps × seed，`candidate_lrs` 在图像内部比较，不展开为任务。任务按配置顺序轮询分配到设备队列，每卡串行执行一个完整任务，不拆到多卡；不同 seed 可并行，任务少于设备时仅使用前面的设备。`num_workers` 不增加 GPU 并发。

启动日志的 `tasks` 包含 seed 维度，`tasks/seed` 不包含；设备分配记在主日志。检查空闲卡时，应同时看任务数量和队列是否已完成。已启动进程不会自动加载代码修改，调度修改需重启实验。

## 3. 小规模验证（Smoke test）

所有验证结果保存在 `smoke_test/outputs/6_datawise_lr_tpt/`。一步验证：

```bash
python scripts/6_evaluate_datawise_lr_tpt.py \
  --config configs/evaluation/6_datawise_lr_tpt.yaml \
  --models ViT-B/16 --datasets imagenet-a \
  --devices cuda:0 --seeds 42 --num-workers 0 \
  --views 8 --selection-counts 1 \
  --candidate-lrs 0.001 0.005 --tta-steps 1 --limit 2 \
  --output-root smoke_test/outputs/6_datawise_lr_tpt --idea smoke
```

在同一命令中替换以下参数即可分别检查多步和多卡，无需另建配置：

| 检查 | 替换参数 | 预期 |
| --- | --- | --- |
| 多步 | `--selection-counts 1 2 --tta-step-options 1 2 --idea multistep_smoke`（移除原 `--tta-steps`） | 4 个任务，分别保存记录和汇总 |
| 多卡 | `--devices cuda:0 cuda:1 --seeds 42 123 --idea multigpu_smoke` | 日志显示 `2 tasks (2 seeds, 1 tasks/seed)`，两张卡各执行一个任务 |

这些小规模运行只验证执行、输出、汇总和绘图。

## 4. 正式运行

```bash
python scripts/6_evaluate_datawise_lr_tpt.py \
  --config configs/evaluation/6_datawise_lr_tpt.yaml
```

多步实验可追加 `--tta-step-options 1 2 3 --idea entropy_min_steps_1_2_3`；全量运行前先验证多步分支。

## 5. 输出与统计

```text
<output_root>/[idea_<name>/]run_<id>/
  resolved_config.yaml
  run_<timestamp>.log
  COMPLETED.json
  seed_<seed>/
    results.{json,csv,md}
    <model>__<dataset>__<selection>__steps_<steps>/
      task.log
      task_result.json
      sample_lr_selection.{jsonl,json,csv}
    summary/
      summary.md
      results.{json,csv,md}
      summary_results.{json,csv,md}
      lr_distribution.{json,md}
      accuracy_plot_data.csv
      lr_distribution_plot_data.csv
      plots/
  summary/                             # 跨 seed
    summary.md
    results.{json,csv,md}
    average_results.{json,csv,md}
    lr_distribution.{json,md}
    accuracy_plot_data.csv
    lr_distribution_plot_data.csv
    plots/
```

逐样本记录包含相对路径、候选 LR 及最终 entropy、所选 LR、初始/最终 entropy、标签、zero-shot/TPT 预测与正确性、AMP 最终 scale 和 overflow retry 次数。JSONL 每张图处理后立即追加，完成后另导出 JSON/CSV。

各任务仅写自身目录，父进程在任务结束后串行更新 seed 结果。每个 seed 的 summary 和标题仅含自身数据；顶层 `results.*` 保留逐 seed 结果，`average_results.*` 保存 seed 均值和样本标准差（`ddof=1`），`summary.md` 同时列出两者。单 seed 标准差未定义，JSON 为 `null`，CSV/Markdown 留空或显示 `n/a`。

全部任务、汇总和绘图成功后才写入 `COMPLETED.json`；失败时保留已写入结果和 JSONL。CUDA AMP overflow 会降低 scale，并从相同 prompt/views 重算该步，恢复情况记入日志和逐样本记录。

## 6. 绘图与重绘

自动绘图使用 [6_datawise_lr_tpt_plots.json](../configs/visualization/6_datawise_lr_tpt_plots.json)。各 seed 和顶层 `summary/plots/<model>_<dataset>/<selection>/` 均生成：

| 文件（PNG/PDF） | 内容 |
| --- | --- |
| `lr_selection_distribution` | 候选 LR 被选择的样本比例；多 steps 时分组显示 |
| `accuracy_bar`、`accuracy_line` | Zero-shot 与各 steps 的 Top-1/Top-5；跨 seed 图标记参与的 seeds |

重绘默认配置最近一次完成的运行：

```bash
python scripts/6_plot_datawise_lr_tpt.py \
  --config configs/visualization/6_datawise_lr_tpt_plots.json
```

重绘指定运行：

```bash
python scripts/6_plot_datawise_lr_tpt.py \
  --config configs/visualization/6_datawise_lr_tpt_plots.json \
  --accuracy-data /path/to/run/summary/accuracy_plot_data.csv \
  --distribution-data /path/to/run/summary/lr_distribution_plot_data.csv \
  --output-dir /path/to/run/summary/plots
```

仅重绘一个 seed 时，将三处 `summary/` 改为 `seed_42/summary/`。图旁保存完整精度数据、有效配置和脚本快照，无需数据集、权重或重新评测。

## 7. 结果解释

最低 entropy 不保证分类正确，应同时检查 LR 分布、entropy reduction、prediction flip 和 accuracy。若大量样本选择候选范围边界，应先扩展或移动范围，再解释“最优 LR”。
