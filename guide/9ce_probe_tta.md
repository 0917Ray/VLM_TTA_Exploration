# 9. CE Probe Guided TTA

使用带标签的 CE probe 集构造固定 prompt 子空间和方向规则，目标图像只使用 entropy minimization（EM）梯度更新。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`。

## 1. 方法与四种协议

在初始 prompt $\theta_0$ 上，对 K 个 probe 样本分别计算 CE/EM 梯度，组成 $G_C,G_E\in\mathbb R^{K\times d}$。各样本使用初始 prompt 选定的同一组低熵视图，CE/EM 均基于所选视图平均预测分布。

对 $G_C$ 做 SVD，取前 m 个右奇异向量组成 $V_m$，投影为 $P_m=V_mV_m^\top$。每个方向的总体对齐分数为：

$$
s_j=\frac{\sum_k(v_j^\top g_C^{(k)})(v_j^\top g_E^{(k)})}
{\max\!\left(\sum_k|(v_j^\top g_C^{(k)})(v_j^\top g_E^{(k)})|,10^{-12}\right)}.
$$

`s_j > alignment_threshold` 为 `good`，`s_j < -alignment_threshold` 为 `bad`，其余为 `neutral`。子空间和标签在 probe 阶段固定；目标更新不计算 CE 梯度，目标标签仅用于评估。

| 协议 | 送入优化器的梯度 |
| --- | --- |
| `em` | 完整 EM 梯度 $g_E$ |
| `subspace` | $P_mg_E$ |
| `aligned` | 仅保留 `good` 方向分量 |
| `flip` | `good` 正常，`bad` 乘以 `-flip_strength`，`neutral` 丢弃 |

`project_updates: true` 进一步将实际参数增量投影回允许的子空间：subspace 为全部 m 个方向，aligned 为 good，flip 为 good/bad。该步骤约束 AdamW 预处理和 weight decay 后的实际更新；上表的梯度不直接等同于 AdamW 参数增量。

每张目标图像重置 prompt 和 optimizer，在初始 prompt 下固定所选视图，按协议更新 `tta_steps` 步，再对标准中心裁剪分类。

## 2. 配置

评测配置：[9ce_probe_tta.yaml](../configs/evaluation/9ce_probe_tta.yaml)；绘图配置：[9ce_probe_tta_plots.yaml](../configs/visualization/9ce_probe_tta_plots.yaml)。

| 字段 | 当前 YAML 值 / 含义 |
| --- | --- |
| `datasets`、`models`、`seeds`、`learning_rates` | ImageNet-A、ViT-B/16、`123`、`0.003` |
| `devices` | `cuda:0–3`，每卡同时运行一个子进程 |
| `probe_size`、`probe_rank` | `64` 个 probe、前 `8` 个方向；rank 不超过 probe size |
| `views`、`selection_fraction` | `64`、`0.1`，选择 `max(1, int(views × fraction))` 个低熵视图 |
| `limit`、`eval_limit` | 抽样前的数据池上限、排除 probe 后的目标样本上限；均为 `null` 时全量评估剩余样本 |
| `alignment_threshold`、`flip_strength` | `0.05`、`1.0` |
| `tta_steps`、`weight_decay`、`optimizer` | `1`、`0.01`、`adamw`；也支持 `sgd` |
| `project_updates`、`row_normalize` | `true`、`false`；后者为 SVD 前逐行归一化 CE 梯度 |
| `methods`、`save_vectors` | 四种方法、`false`（不额外保存梯度矩阵） |
| `output_root`、`run_name` | `runs/9ce_probe_tta`、`null`（自动时间戳） |
| `plot.enabled`、`plot.config` | `true`、绘图 YAML 路径 |

配置优先级为默认值 < YAML < CLI；相对路径以仓库根目录解析，CLI 不改写 YAML。脚本内置 `eval_limit` 为 `128`，当前 YAML 明确覆盖为 `null`。CLI 的 `--limit`、`--eval-limit` 仅接受整数，取消截断需将 YAML 对应值改回 `null`。

每个模型/数据集/seed 在前 `limit` 个样本构成的数据池中随机划分 probe 和目标集，两者不重叠，probe size 必须小于池大小。默认数据集共有 N 张图时，每种方法评估 N−64 张。

## 3. 配置检查与小规模验证（Smoke test）

只验证配置和 GPU 可用性，不加载模型或扫描数据集：

```bash
python scripts/9_evaluate_ce_probe_tta.py \
  --config configs/evaluation/9ce_probe_tta.yaml --validate
```

当前应显示 `tasks=4, shared_probes=1, parallel_slots=4`；没有 CUDA 时追加 `--devices cpu` 仅检查 CPU 配置。

使用真实数据和权重做 CPU smoke test：

```bash
python scripts/9_evaluate_ce_probe_tta.py \
  --config configs/evaluation/9ce_probe_tta.yaml \
  --datasets imagenet-a --devices cpu \
  --probe-size 2 --probe-rank 1 --views 4 \
  --eval-limit 2 --limit 6 \
  --output-root smoke_test/outputs/9ce_probe_tta
```

输出到 `smoke_test/outputs/9ce_probe_tta/run_<timestamp>/`，包含 2 个 probe、每种方法 2 张目标图、统计和比较图。可将 `--devices cpu` 改为 `--devices cuda:0` 验证 GPU；小规模结果只验证流程。

共享 probe、并发调度及失败处理的 CPU fixture 测试可用 `python -m unittest discover -s tests -p 'test_9ce_probe_tta.py'` 运行；临时结果放在 `smoke_test/outputs/test_9_lifecycle/`，测试后自动清理。

## 4. 正式运行与扩展

```bash
python scripts/9_evaluate_ce_probe_tta.py \
  --config configs/evaluation/9ce_probe_tta.yaml
```

| 扩展 | 追加参数 / 修改 |
| --- | --- |
| 四数据集 | `--datasets imagenetv2 imagenet-a imagenet-r imagenet-sketch` |
| 两模型、三个 seed | `--models ViT-B/16 RN50 --seeds 123 124 125`，先准备两个模型的权重 |
| 五步 TTA | `--tta-steps 5`；每图仍重置，probe 子空间和方向标签不变 |
| LR 扫描 | `--learning-rates 0.001 0.003 0.01`；勿同时传覆盖列表的 `--learning-rate` |
| 少于四张卡 | `--devices cuda:0 cuda:1`，其余任务排队 |
| 指定运行名 | `--run-name full_vitb16_seed123_v1`；生成 `run_<name>/`，重名拒绝覆盖 |
| 只用部分方法 / 关闭绘图 | 修改 YAML 的 `methods` / `plot.enabled: false` |

每个方法任务为模型 × 数据集 × seed × LR × method；每个模型 × 数据集 × seed 只构建一次共享 probe，跨方法和 LR 复用。默认 4 个方法任务 + 1 个 probe；四数据集为 16 + 4；再扩展两模型、三个 seed 为 96 + 24。

共享缓存只在当前 run 内复用，保存子空间、标签、样本索引和数据集排序签名；各方法加载时核对类别及排序，并使用相同的逐样本增强 seed。空闲 GPU 动态领取就绪任务，已就绪方法优先于新 probe，每个子进程退出后才释放槽位。单数据集的 probe 阶段可能仅一张卡工作。

`CUDA_VISIBLE_DEVICES` 保留；配置编号相对父进程可见 GPU，worker 内部使用分配卡的 `cuda:0`。进度条如 `cuda:0 | imagenet-a | em | target TTA`，每增加 1 表示一张图完成当前方法的所有更新和评估；其他阶段显示 probe、缓存加载、模型加载和保存。启动信息记录模型、seed、LR，Ctrl+C 终止该调度器的 worker；需断开 SSH 时可在 tmux 中运行。

## 5. 输出与结果读取

```text
runs/9ce_probe_tta/run_<id>/
  resolved_config.yaml
  probe_cache/<probe_id>/
    probe_state.pt
    probe_manifest.json
    ce_probe_right_singular_vectors.pt
    ce_probe_direction_statistics.csv
    ce_probe_sample_records.json
    task_launch_config.json
    worker.log
    COMPLETED.json
  <model_dataset_seed_lr_probe_steps_id>__method_<method>/
    target_sample_results.{csv,json}
    target_summary.{csv,json}
    task_manifest.json
    task_launch_config.json
    worker.log
    COMPLETED.json
  dataset_results/<dataset>/
    pooled_target_summary.{csv,json}
    average_target_summary.{csv,json,md}
    EVALUATION_COMPLETED.json
    plot.log
    plots/
    COMPLETED.json
  pooled_target_summary.{csv,json}
  average_target_summary.{csv,json,md}
  plots/
  COMPLETED.json
```

方法目录包含模型、数据集、seed、LR、probe size、rank、views、steps 和方法，例如 `model_ViT-B-16__dataset_imagenet-a__seed_123__lr_0p003__probeK_64__rank_8__views_64__steps_1__method_em/`。

| 查看文件 | 用途 |
| --- | --- |
| `dataset_results/<dataset>/average_target_summary.md` | 首先查看 zero-shot/TTA 准确率、跨 seed 均值/总体标准差及正误转移 |
| `pooled_target_summary.csv` | 各任务逐 seed 结果；`group=all` 为目标全组，`initial_correct` / `initial_wrong` 按更新前标准视图正误分组，空组省略 |
| `ce_probe_direction_statistics.csv` | 各方向的奇异值、能量比例、对齐分数、正负/近零比例和 good/neutral/bad 标签 |
| `target_sample_results.csv` | 单样本预测、loss、正确性及更新变化 |
| `task_manifest.json` | 当前方法、probe 路径、设备、实际 probe/eval size 及索引 |
| `probe_state.pt` | 子空间、标签、固定划分和排序签名；`save_vectors: true` 另存 `ce_probe_gradient_matrices.pt` |

`pooled_target_summary` 不跨 seed 合并；`average_target_summary` 按模型/数据集/LR/方法/初始正误分组，计算 seed 等权均值和总体标准差，单 seed 为零。CSV/JSON 准确率为 `0–1`，Markdown/图中为百分比；空组 seed 不参与均值，`seed_count` 记录实际数量。不同 seed 可能抽到不同 probe 和目标子集，zero-shot 也可能变化。

### 完成与失败状态

每个数据集的全部方法/模型/seed/LR 完成后立即汇总、绘图，终端显示 `[DATASET DONE]`，无需等待其他数据集。

| 标记 | 含义 |
| --- | --- |
| Probe / 方法 `COMPLETED.json` | 当前前置任务 / 方法计算完成 |
| 数据集 `EVALUATION_COMPLETED.json` | 方法计算和统计已保存 |
| 数据集 `COMPLETED.json` | 该数据集统计及请求的图片完成 |
| Run `COMPLETED.json` / `[SUCCESS]` | 所有数据集、最终汇总和跨数据集图完成 |
| `COMPUTE_FAILED.json`、`worker.log` | 计算失败及异常；probe 失败时依赖方法写 `SKIPPED.json` |
| `INCOMPLETE.json`、`partial_target_summary.*` | 数据集不完整，只有部分结果 |
| `PLOT_FAILED.json`、`plot.log` | 绘图失败，已完成评估结果保留 |
| Run `FAILED.json` | 存在计算或后处理失败；其他独立成功数据集仍可使用 |

没有评估断点续跑，重跑使用新运行名。运行根目录汇总需等待全体完成；读取某个数据集前先核对其完成标记。

## 6. 绘图与独立补图

各数据集完成后在自身 `plots/` 出图，全部完成后在 run 的 `plots/` 生成跨数据集图。每个模型 × LR 单独成图，横轴数据集，每组包含 Zero-shot、EM、Subspace EM、Aligned EM、Flip conflicts（按启用方法显示），纵轴 Top-1 accuracy (%)。

Zero-shot 来自相同目标子集，每个模型/数据集/seed/LR 只计一次；多 seed 使用等权均值和总体标准差，单 seed 不画误差棒。不跨模型、LR 或数据集混算准确率。

每张图保存 `accuracy_comparison__model_<model>__lr_<lr>` 前缀的 PNG、PDF、`_data.csv`、`_config.json`、`_plot.py`。数据含完整精度均值/标准差、seed 列表和目标样本数量范围；JSON 可调名称、颜色、画布、纵轴、透明度、边框、标注、误差棒和图例，`axis.ylim: null` 从零自动选上界。

读取已有汇总补图：

```bash
python scripts/9_plot_ce_probe_tta.py \
  --config configs/visualization/9ce_probe_tta_plots.yaml \
  --summary /path/to/run/dataset_results/imagenet-a/pooled_target_summary.csv
```

默认输出到 CSV 同级 `plots/`；跨数据集图改用 run 根目录 CSV，也可指定 `--output-dir`。只需汇总 CSV、Matplotlib 和 NumPy，无 GPU 或 CLIP。

编辑图旁 JSON 后，在绘图目录运行随图脚本：

```bash
python accuracy_comparison__model_ViT-B-16__lr_0p003_plot.py \
  --config accuracy_comparison__model_ViT-B-16__lr_0p003_config.json
```

路径相对 JSON 解析，整组可移动；独立补图不补写评估完成标记。

## 7. 结果解释

当前实现从目标数据集抽取带标签 probe，属于目标域标签校准；目标更新无标签，整个算法仍依赖 probe 标签。`aligned`/`flip` 使用 probe 的总体趋势，不保证每张目标图像 CE 下降。选择 rank 应检查奇异值能量和多 seed 子空间稳定性，不能只取最大值；源域 probe 的迁移效果需要另设实验验证。
