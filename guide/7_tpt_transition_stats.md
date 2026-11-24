# 7. TPT 预测与 Loss 状态转移统计

统计一步 TPT 前后的预测正误及 entropy/监督 CE 变化。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`。

## 1. 实验协议

每张图像重置 prompt 和 optimizer state，生成一个标准中心裁剪与 `views - 1` 个增强视图。初始 prompt 按单视图 entropy 选择最低的 `int(views × selection_fraction)` 个视图，固定索引后执行一步 AdamW entropy 更新。

预测正误使用更新前后的标准视图；loss 使用同一组所选视图的平均预测分布：

$$
\bar p=\frac{1}{M}\sum_{j=1}^{M}\operatorname{softmax}(z_j),\qquad
L_{\mathrm{ent}}=-\sum_c\bar p_c\log\bar p_c,\qquad
L_{\mathrm{CE}}=-\log\bar p_y.
$$

真实标签只用于 CE 和评估，不参与视图选择或更新。每张图像结束后丢弃更新。

| 预测转移 | 含义 |
| --- | --- |
| `correct_to_correct` | 保持初始正确预测 |
| `correct_to_wrong` | 更新引入错误 |
| `wrong_to_correct` | 更新纠正错误 |
| `wrong_to_wrong` | 更新前后均错误，错误类别可能改变 |

| Loss 转移 | 含义 |
| --- | --- |
| `entropy_down_ce_down` | 分布更集中，真实类别概率上升 |
| `entropy_down_ce_up_or_equal` | 分布更集中，真实类别概率未提高 |
| `entropy_up_or_equal_ce_up_or_equal` | 集中程度与监督目标均未改善 |
| `entropy_up_or_equal_ce_down` | 真实类别概率上升，entropy 未下降 |

`after < before - loss_tolerance` 才算下降，其余进入 `up_or_equal`。持平数量另存为 `entropy_equal_count`、`cross_entropy_equal_count`，因此 `up_or_equal` 不等于严格上升。

## 2. 配置与调度

配置：[7_tpt_transition_stats.yaml](../configs/evaluation/7_tpt_transition_stats.yaml)。

| 字段 | 当前 YAML 值 / 含义 |
| --- | --- |
| `datasets`、`models` | `[imagenet-a]`、`[ViT-B/16]` |
| `learning_rates`、`seeds` | `[0.003]`、`[123]`；各值展开为独立任务 |
| `devices` | `cuda:0–3`，任务轮询分配，同卡串行 |
| `views`、`selection_fraction` | `64`、`0.1`，实际选择 6 个视图 |
| `weight_decay`、`loss_tolerance` | `0.01`、`1e-8` |
| `limit`、`num_workers` | `null` 为全量、每任务 2 个 DataLoader workers |
| `output_root`、`idea`、`run_name` | 输出根目录、可选 idea 子目录、执行 ID；run name 为空时使用时间戳 |

配置优先级为默认值 < YAML < CLI；相对路径以仓库根目录解析，CLI 不改写 YAML。完整任务为模型 × 数据集 × LR × seed，不拆分到多卡；默认仅一个任务，使用 `cuda:0`。任务数少于设备数时仅使用前面的设备。

## 3. 小规模验证（Smoke test）

```bash
python scripts/7_evaluate_tpt_transition_stats.py \
  --config configs/evaluation/7_tpt_transition_stats.yaml \
  --datasets imagenet-a --models ViT-B/16 \
  --learning-rates 0.003 --seeds 123 --devices cuda:0 \
  --views 8 --selection-fraction 0.25 \
  --num-workers 0 --limit 8 \
  --output-root smoke_test/outputs/7_tpt_transition_stats
```

选择 2 个低熵视图，输出位于 `smoke_test/outputs/7_tpt_transition_stats/run_<id>/`。检查完成标记、逐样本记录和两张转移图；比例仅用于验证流程。

## 4. 正式运行

```bash
python scripts/7_evaluate_tpt_transition_stats.py \
  --config configs/evaluation/7_tpt_transition_stats.yaml
```

多数据集、LR 和 seed 可追加 `--datasets imagenet-a imagenet-r --learning-rates 0.001 0.003 --seeds 42 123`，产生 8 个任务，四张 GPU 各串行执行两个任务。

## 5. 输出与统计

```text
<output_root>/[idea_<name>/]run_<id>/
  resolved_config.yaml
  run_<timestamp>.log
  COMPLETED.json
  seed_<seed>/
    results.{json,csv,md}
    <model>__<dataset>__lr_<lr>/
      task.log
      task_result.json
      sample_transitions.{jsonl,json,csv}
    summary/
      summary.md
      average_results.{json,csv}
      accuracy_transition_plot_data.csv
      loss_transition_plot_data.csv
      plots/
  summary/                             # 跨 seed
    results.{json,csv,md}
    average_results.{json,csv}
    summary.md
    accuracy_transition_plot_data.csv
    loss_transition_plot_data.csv
    plots/
```

JSONL 逐样本追加，任务结束后导出 JSON/CSV；记录包含更新前后预测、正确性、两种 loss 及 delta、转移类别、所选视图索引和 AMP 状态，中断后可检查已有记录。

跨 seed 先计算各 seed 比例，再求均值与样本标准差（`ddof=1`）。单 seed 的标准差未定义，机器结果为 `null`，图中不画误差条。任务、汇总和绘图全部成功才写 `COMPLETED.json`。

## 6. 绘图与重绘

自动绘图使用 [7_tpt_transition_stats.yaml](../configs/visualization/7_tpt_transition_stats.yaml)，在 `summary/plots/<model>__<dataset>__lr_<lr>/` 生成 `accuracy_transitions.{png,pdf}`、`loss_transitions.{png,pdf}`。

准确率图在 Correct → Wrong 标红叉、Wrong → Correct 标绿勾；loss 图在 entropy down / CE down 标绿勾、entropy down / CE up or equal 标红叉。标记为矢量图元，`annotations` 控制开关、尺寸、偏移和颜色。

重绘默认配置最近一次完成的运行：

```bash
python scripts/7_plot_tpt_transition_stats.py \
  --config configs/visualization/7_tpt_transition_stats.yaml
```

指定结果重绘：

```bash
python scripts/7_plot_tpt_transition_stats.py \
  --config configs/visualization/7_tpt_transition_stats.yaml \
  --accuracy-data /path/to/run/summary/accuracy_transition_plot_data.csv \
  --loss-data /path/to/run/summary/loss_transition_plot_data.csv \
  --output-dir /path/to/run/summary/replotted
```

图旁保存绘图 CSV、有效配置和脚本副本，重绘无需数据集或 checkpoint。

## 7. 结果解释

Entropy 下降只说明分布更集中，可能强化错误类别；CE 下降表示真实类别概率上升，仍不保证 Top-1 正确。Loss 转移是有限步长 AdamW 更新后的结果，不等价于梯度 cosine，也不能单独证明因果关系。

CE 属于使用测试标签的 oracle analysis；TPT 更新本身无标签。比较 LR/数据集时保持模型、views、筛选比例和 seed 列表一致。正误转移比净准确率变化更细，但不能独自解释转移原因。
