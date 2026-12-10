# 7. CE Probe Guided TTA

使用少量带标签 probe 样本在初始 prompt 处构建监督 CE 梯度主子空间与方向对齐规则，对目标图像仅利用无标签熵最小化（EM）梯度按四种受控协议更新。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录执行（切换目录时显式写出 `cd`）。

**评测与输出约定**：TPT 更新使用增广及低熵筛选视图，最终评测的 loss、预测概率与准确率一律使用标准原图视图 `views[:1]`（$p_0=\mathrm{softmax}(z(x_0;\theta))$）。输出层级、`png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 方法与四种协议

在初始可训练参数 $\theta_0$（`prompt_learner.ctx`）上，从数据集中随机无放回抽取 $K$ 个带标签 probe 样本。每个 probe 样本按初始预测单视图熵筛选最低的 $M=\max(1,\lfloor\text{views}\times\text{selection\_fraction}\rfloor)$ 个视图，在筛选视图平均预测分布 $\bar p(\theta)=\frac{1}{M}\sum_{j=1}^{M}\operatorname{softmax}(z_j(\theta))$ 上分别求监督交叉熵 $L_C=-\log\bar p_y$ 与边缘熵 $L_E=-\sum_c\bar p_c\log\bar p_c$ 的梯度，堆叠得到 $G_C,G_E\in\mathbb R^{K\times d}$。

对 $G_C$（可选 `row_normalize: true` 先逐行除以 $\max(\|g_C^{(k)}\|_2, 10^{-12})$）做经济型 SVD，取前 $m=\min(\text{probe\_rank},\operatorname{rank})$ 个右奇异向量组成正交基 $V_m=[v_1,\dots,v_m]\in\mathbb R^{d\times m}$，投影矩阵为 $P_m=V_mV_m^\top$。第 $j$ 个奇异方向的总体对齐分数定义为：

$$
s_j=\frac{\sum_{k=1}^{K}(v_j^\top g_C^{(k)})(v_j^\top g_E^{(k)})}
{\max\!\left(\sum_{k=1}^{K}\left|(v_j^\top g_C^{(k)})(v_j^\top g_E^{(k)})\right|,\,10^{-12}\right)}.
$$

按阈值 `alignment_threshold` 标记方向：`s_j > alignment_threshold` 为 `good`（`+1`），`s_j < -alignment_threshold` 为 `bad`（`-1`），其余为 `neutral`（`0`）。子空间 $V_m$ 与方向标签在 probe 阶段一次固定；目标集适应过程完全不计算 CE 梯度，真实标签仅用于最终评测。

| 协议（`method`） | 结果表 `method_label` | 送入优化器的替代梯度 $\tilde g$ | `project_updates: true` 允许的参数增量基底 |
| --- | --- | --- | --- |
| `em` | `standard_em` | 完整 EM 梯度 $g_E$ | 不投影（全空间更新） |
| `subspace` | `ce_probe_subspace` | $P_m g_E = V_m(V_m^\top g_E)$ | 全部 $m$ 个方向 $V_m$ |
| `aligned` | `probe_aligned_em` | $\sum_{j:\,\text{good}} v_j(v_j^\top g_E)$ | 仅 `good` 方向子集 |
| `flip` | `probe_flip_conflicts` | $\sum_{j:\,\text{good}} v_j(v_j^\top g_E) - \text{flip\_strength}\sum_{j:\,\text{bad}} v_j(v_j^\top g_E)$ | `good` 与 `bad` 方向并集（丢弃 `neutral`） |

当 `project_updates: true` 时，优化器（`adamw` 或 `sgd`）每步更新后还会将实际参数增量 $\Delta\theta=\theta^+-\theta_{\text{before}}$ 正交投影回上表对应的活跃子空间（若活跃方向数为 0 则增量为零向量），从而消除 AdamW 动量/二阶矩缩放与 weight decay 在允许子空间之外引入的漂移。

每张目标图像独立重置 prompt 与优化器状态，在初始 prompt 下选定并固定低熵视图，连续更新 `tta_steps` 步后，在标准原图视图 `views[:1]` 上计算更新前后的 EM、CE 与 Top-1 预测。

## 2. 配置与数据划分

评测配置：[7_ce_probe_tta.yaml](../configs/evaluation/7_ce_probe_tta.yaml)；绘图配置：[7_ce_probe_tta_plots.yaml](../configs/visualization/7_ce_probe_tta_plots.yaml)。

| 字段 | 当前 YAML 值 | 说明 |
| --- | --- | --- |
| `datasets`、`models`、`seeds`、`learning_rates` | `["imagenet-a"]`、`["ViT-B/16"]`、`[123]`、`[0.003]` | 模型支持 `ViT-B/16`、`RN50`；列表均不可重复 |
| `devices` | `["cuda:0", "cuda:1", "cuda:2", "cuda:3"]` | 相对父进程可见 GPU 解析；少于 4 卡时必须通过 `--devices` 覆盖 |
| `probe_size`、`probe_rank` | `64`、`8` | 要求 `1 <= probe_rank <= probe_size < 样本池大小` |
| `views`、`selection_fraction` | `64`、`0.1` | 选择 $\max(1,\lfloor 64\times 0.1\rfloor)=6$ 个低熵视图 |
| `limit`、`eval_limit` | `null`、`null` | `limit` 截断抽样前的数据池上限；`eval_limit` 截断排除 probe 后的目标评测数（脚本内置默认 `eval_limit: 128`，YAML 覆盖为 `null` 全量） |
| `alignment_threshold`、`flip_strength` | `0.05`、`1.0` | 对齐分类阈值与 `flip` 冲突方向反转倍率 |
| `tta_steps`、`weight_decay`、`optimizer` | `1`、`0.01`、`adamw` | 优化器可选 `adamw` 或 `sgd` |
| `project_updates`、`row_normalize` | `true`、`false` | 参数增量正交回投开关、SVD 前行归一化开关 |
| `methods`、`save_vectors` | `["em", "subspace", "aligned", "flip"]`、`false` | `save_vectors: true` 额外保存 probe 梯度矩阵 |
| `output_root`、`run_name` | `runs/7_ce_probe_tta`、`null` | 输出至 `<output_root>/run_<timestamp>/`（无 `idea_*` 子目录） |
| `plot.enabled`、`plot.config` | `true`、`configs/visualization/7_ce_probe_tta_plots.yaml` | 任务、单数据集与跨数据集自动绘图设置 |

配置优先级为**脚本内置默认值 < YAML < CLI**；相对路径以仓库根目录解析，CLI 不改写源 YAML。CLI 的 `--limit` 与 `--eval-limit` 仅接受正整数，如需恢复全量评测请保持 YAML 中为 `null`。

对每个 `(model, dataset, seed)`，先取前 `limit`（`null` 为全集 $N$）个样本组成候选池，用 `random.Random(seed)` 打乱后将前 `probe_size` 个作为 probe 集，其余样本（或前 `eval_limit` 个）作为目标评测集，二者严格不重叠（全量时每种方法评估 $N - 64$ 张目标图像）。Probe 视图随机种子为 `seed + index`，目标视图随机种子为 `seed + 1000003 + index`，确保跨方法逐样本增强完全一致。

## 3. 小规模验证（Smoke test）

1. **配置与设备可用性校验**（不加载模型、不扫描数据集；注意 `7_ce_probe_tta.yaml` 默认请求 4 张 GPU，单卡或无 GPU 环境需显式传 `--devices`）：

```bash
# 4 卡环境（预期输出 tasks=4, shared_probes=1, parallel_slots=4）
python scripts/7_evaluate_ce_probe_tta.py \
  --config configs/evaluation/7_ce_probe_tta.yaml --validate

# 单卡环境（预期输出 tasks=4, shared_probes=1, parallel_slots=1）
python scripts/7_evaluate_ce_probe_tta.py \
  --config configs/evaluation/7_ce_probe_tta.yaml --devices cuda:0 --validate

# 无 CUDA 环境仅校验配置
python scripts/7_evaluate_ce_probe_tta.py \
  --config configs/evaluation/7_ce_probe_tta.yaml --devices cpu --validate
```

2. **真实数据与权重端到端验证**（CPU 或将 `--devices cpu` 改为 `--devices cuda:0`）：

```bash
python scripts/7_evaluate_ce_probe_tta.py \
  --config configs/evaluation/7_ce_probe_tta.yaml \
  --datasets imagenet-a --devices cpu \
  --probe-size 2 --probe-rank 1 --views 4 \
  --eval-limit 2 --limit 6 \
  --output-root smoke_test/outputs/7_ce_probe_tta
```

输出写入 `smoke_test/outputs/7_ce_probe_tta/run_<timestamp>/`，包含 1 个共享 probe（2 张图像）、4 个方法任务（各评测 2 张目标图像）、汇总统计与对比柱状图。Smoke 结果仅用于验证流程。

3. **调度、共享缓存与绘图单元测试**：

```bash
python -m unittest discover -s tests -p 'test_7_ce_probe_tta*.py' -v
```

CPU fixture 临时文件位于 `smoke_test/outputs/test_7_lifecycle/`，测试结束后自动清理。

## 4. 正式评测

正式运行输出至 `runs/7_ce_probe_tta/run_<timestamp>/`（传 `--run-name <name>` 则输出至 `runs/7_ce_probe_tta/run_<name>/`，同名目录已存在时拒绝覆盖）：

```bash
# 默认按 YAML 使用 cuda:0–3 四卡并行运行 4 种方法
python scripts/7_evaluate_ce_probe_tta.py \
  --config configs/evaluation/7_ce_probe_tta.yaml

# 单卡环境显式覆盖 --devices，先构建 1 次 probe 再顺序运行 4 种方法
python scripts/7_evaluate_ce_probe_tta.py \
  --config configs/evaluation/7_ce_probe_tta.yaml \
  --devices cuda:0
```

| 常见扩展 | CLI 覆盖 / YAML 修改 |
| --- | --- |
| 四数据集全量 | `--datasets imagenetv2 imagenet-a imagenet-r imagenet-sketch` |
| 双模型 × 三 seed | `--models ViT-B/16 RN50 --seeds 123 124 125`（需提前放好两份本地权重） |
| 多步 TTA | `--tta-steps 5`（每张目标图仍重置，probe 子空间与方向标签不变） |
| 学习率扫描 | `--learning-rates 0.001 0.003 0.01`（勿与单值 `--learning-rate` 同时传入） |
| 双卡运行 | `--devices cuda:0 cuda:1`，超出槽位的就绪任务自动排队 |
| 保存 probe 梯度矩阵 | `--save-vectors`（额外写出 `predictions/ce_probe_gradient_matrices.pt`） |
| 筛选协议子集 / 关闭绘图 | 在 YAML 中修改 `methods` 列表 / 将 `plot.enabled` 设为 `false` |

每个方法任务粒度为 `model × dataset × seed × learning_rate × method`；每个 `(model, dataset, seed)` 仅构建一次共享 probe，跨所有学习率与方法复用（默认配置为 `4 个方法任务 + 1 个 probe`；四数据集 × 双模型 × 三 seed 为 `96 + 24`）。

共享缓存仅在同一次 `run_<id>/` 内有效，保存子空间正交基、方向标签、样本划分索引及数据集样本路径 SHA256 签名；各方法 worker 启动时严格校验签名、候选类别与 `(model, dataset, seed)`。调度器使用优先级队列，已就绪的方法任务优先于尚未启动的新 probe；每个子进程完全退出释放显存后才归还 GPU 槽位（单数据集构建唯一 probe 期间只有一张卡工作）。父进程保留外部 `CUDA_VISIBLE_DEVICES` 映射，统一渲染各卡进度条（阶段依次为 `loading CLIP`、`scanning dataset`、`loading model`、`CE probe` / `probe SVD` 或 `loading shared probe` / `target TTA`、`saving results`）。无断点续跑机制，中断后重跑请使用新运行目录。

## 5. 输出与结果读取

```text
runs/7_ce_probe_tta/run_<timestamp>/
├── metadata/
│   ├── resolved_config.yaml
│   └── COMPLETED.json                          # 或失败时为 FAILED.json
├── shared_probes/<probe组合>/seed_<seed>/
│   ├── metadata/                               # task_launch_config.json、probe_manifest.json、COMPLETED.json（或 COMPUTE_FAILED.json）
│   ├── logs/worker.log
│   ├── checkpoints/probe_state.pt
│   ├── metrics/ce_probe_direction_statistics.csv
│   └── predictions/                            # ce_probe_sample_records.json、ce_probe_right_singular_vectors.pt、[ce_probe_gradient_matrices.pt]
├── <方法参数组合>/                             # 如 model_ViT-B-16__dataset_imagenet-a__lr_0p003__probeK_64__rank_8__views_64__steps_1__method_em
│   ├── metadata/combination.json               # 完整评测结束时由 partition_summaries 生成
│   ├── seed_<seed>/
│   │   ├── metadata/                           # task_launch_config.json、task_manifest.json、COMPUTE_COMPLETED.json、PLOTS_COMPLETED.json、COMPLETED.json
│   │   ├── logs/                               # worker.log、plot.log（启用绘图时）
│   │   ├── predictions/                        # target_sample_results.{csv,json}
│   │   ├── metrics/                            # target_summary.{csv,json}、pooled_target_summary.{csv,json}、average_target_summary.{csv,json,md}
│   │   └── plots/                              # 单任务柱状图重绘包及 {png,pdf}/
│   └── summary/metrics/                        # 本方法组合切片：results.{json,csv,md}、average_target_summary.{json,csv,md}
└── summary/
    ├── metrics/                                # 全运行汇总：pooled_target_summary.{csv,json}、average_target_summary.{csv,json,md}
    ├── logs/plot.log                           # 跨数据集绘图日志（启用绘图时）
    ├── plots/                                  # 跨数据集对比图重绘包及 {png,pdf}/（位于 summary/plots/ 而非 <run>/plots/）
    └── by_dataset/<dataset>/
        ├── metadata/                           # EVALUATION_COMPLETED.json、COMPLETED.json（或 INCOMPLETE.json / PLOT_FAILED.json / POSTPROCESS_FAILED.json）
        ├── metrics/                            # pooled_target_summary.{csv,json}、average_target_summary.{csv,json,md}（未完成时为 partial_target_summary.{csv,json}）
        ├── logs/plot.log
        └── plots/                              # 该数据集四方法对比图重绘包及 {png,pdf}/
```

| 常用文件（含所属分类目录） | 用途与口径 |
| --- | --- |
| `summary/by_dataset/<dataset>/metrics/average_target_summary.md` | 首选总览表：Zero-shot 与 TTA 百分比准确率（均值 ± 跨 seed 总体标准差）及正误转移均值 |
| `.../metrics/pooled_target_summary.{csv,json}` | 逐任务、逐 seed 明细（不跨 seed 合并）；按更新前原图正误分为 `all`、`initial_correct`、`initial_wrong`（空组自动省略） |
| `shared_probes/<probe组合>/seed_<seed>/metrics/ce_probe_direction_statistics.csv` | 前 $m$ 个方向的奇异值、解释能量占比、累积能量占比、总体对齐分数 $s_j$、正/负/近零比例及 `good`/`neutral`/`bad` 标签 |
| `<方法参数组合>/seed_<seed>/predictions/target_sample_results.{csv,json}` | 单张目标图像的更新前后原图 EM/CE、预测类别、正误变化与平均每步参数增量范数 `update_norm` |
| `<方法参数组合>/seed_<seed>/metadata/task_manifest.json` | 记录当前方法绑定的 `probe_root`、设备、实际 probe/eval 样本数与抽样索引列表 |
| `shared_probes/<probe组合>/seed_<seed>/checkpoints/probe_state.pt` | 供方法任务复用的子空间正交基、方向标签、固定样本划分与数据集排序签名 |

**统计口径差异**：`average_target_summary.*` 按 `(model, dataset, learning_rate, method, group)` 对有效 seed 等权求均值，并使用**总体标准差**（`statistics.pstdev`，`ddof=0`，单 seed 标准差为 `0`）。CSV/JSON 中的准确率为 `0–1` 比例，Markdown 表与柱状图中转换为百分比（`0–100%`）。若某 seed 的 `initial_correct` 或 `initial_wrong` 为空组则不写入记录，均值仅对非空 seed 计算并由 `seed_count` 标明实际参与的 seed 数。不同 seed 会抽取不同的 probe 与目标子集，因此目标集上的 Zero-shot 基线也会随 seed 变化。

### 完成与失败状态

每个数据集下属的全部方法任务一旦完成，立即在 `summary/by_dataset/<dataset>/` 独立汇总并出图（终端打印 `[DATASET DONE]`），无需等待其他数据集。

| 状态文件 / 日志 | 含义 |
| --- | --- |
| `shared_probes/.../metadata/COMPLETED.json` | 该共享 probe 构建并缓存成功 |
| `<task>/metadata/COMPUTE_COMPLETED.json`、`PLOTS_COMPLETED.json`、`COMPLETED.json` | 单个方法任务的计算落盘、任务绘图及整体输出完成 |
| `summary/by_dataset/<dataset>/metadata/EVALUATION_COMPLETED.json`、`COMPLETED.json` | 该数据集所有方法统计已保存、数据集对比图已生成 |
| `<run>/metadata/COMPLETED.json` | 全部数据集、运行级 `summary/metrics/` 与跨数据集 `summary/plots/` 均已完成 |
| `<task或probe>/metadata/COMPUTE_FAILED.json`、`logs/worker.log` | 计算子进程失败；若共享 probe 失败，依赖它的所有方法任务直接写 `metadata/SKIPPED.json` |
| `summary/by_dataset/<dataset>/metadata/INCOMPLETE.json`、`metrics/partial_target_summary.{csv,json}` | 该数据集存在失败或跳过的任务，仅保留已完成子集的部分结果 |
| `.../metadata/PLOT_FAILED.json`（及任务级 `PLOTS_FAILED.json` / 数据集级 `POSTPROCESS_FAILED.json`）、`logs/plot.log` | 绘图失败，已保存的评测指标与样本预测完整保留 |
| `<run>/metadata/FAILED.json` | 整次运行存在计算或绘图失败；其余已写入 `metadata/COMPLETED.json` 的独立数据集结果仍可正常读取 |

## 6. 绘图与独立补图

单数据集与运行级汇总分别在 `summary/by_dataset/<dataset>/plots/` 与 `summary/plots/` 下按每个 `model × learning_rate` 独立生成分组柱状图：横轴为数据集，每组按启用顺序排列 `Zero-shot`、`EM`、`Subspace EM`、`Aligned EM`、`Flip conflicts`，纵轴为 `Top-1 accuracy (%)`。同一 `(model, dataset, seed, learning_rate)` 下各方法核对共享完全相同的目标样本数与原图 Zero-shot 准确率并去重计入一次；多 seed 柱高为等权均值，误差棒为跨 seed 总体标准差（单 seed 自动隐藏误差棒）。

每张图在对应 `plots/` 根目录保存重绘数据 `accuracy_comparison__model_<model>__lr_<lr>_data.csv`、有效配置 `_config.json` 与独立脚本 `_plot.py`，并在 `{png,pdf}/` 子目录下输出同名 `.png` 与 `.pdf`。

- **场景 A（在仓库根目录从汇总 CSV 重新生成图表）**：
  `scripts/7_plot_ce_probe_tta.py` 在 `--summary` 模式下若省略 `--output-dir`，默认输出到 `<summary文件所在目录>/plots`（当 `--summary` 位于 `metrics/` 内时会落入 `metrics/plots/`）。重绘时请显式传入目标 `plots/` 目录：

```bash
# 重绘单个数据集对比图
python scripts/7_plot_ce_probe_tta.py \
  --config configs/visualization/7_ce_probe_tta_plots.yaml \
  --summary /path/to/run/summary/by_dataset/imagenet-a/metrics/pooled_target_summary.csv \
  --output-dir /path/to/run/summary/by_dataset/imagenet-a/plots

# 重绘跨数据集总对比图
python scripts/7_plot_ce_probe_tta.py \
  --config configs/visualization/7_ce_probe_tta_plots.yaml \
  --summary /path/to/run/summary/metrics/pooled_target_summary.csv \
  --output-dir /path/to/run/summary/plots
```

- **场景 B（进入可搬移 `plots/` 目录编辑 `_config.json` 后原地重绘）**：
  `_config.json` 可直接调整方法名称、颜色、画布尺寸、纵轴范围（`axis.ylim: null` 从 0 自动选上界）、柱体透明度、边框宽度、数值标注、误差棒与图例，内部数据路径相对该 JSON 解析，整个 `plots/` 目录可复制到任意仅含 NumPy 与 Matplotlib 的环境运行：

```bash
cd /path/to/run/summary/by_dataset/imagenet-a/plots
python accuracy_comparison__model_ViT-B-16__lr_0p003_plot.py \
  --config accuracy_comparison__model_ViT-B-16__lr_0p003_config.json
```

独立补图不会加载 CLIP 或图像数据集，也不会改写评测阶段的完成标记。

## 7. 结果解释

- **有标签校准边界**：目标测试图像的适应更新不使用任何标签，但子空间与方向好坏标签来自同一目标数据集划出的 $K$ 个有标签 probe 样本，整体协议属于少量目标域标签校准的半监督/探针引导 TTA；跨数据集或源域 probe 迁移需另设实验验证。
- **统计趋势 vs 单样本保证**：`aligned` 与 `flip` 依据 probe 集合上的加权对齐统计筛选或翻转方向，并不能保证每张独立目标图像的原图 CE 单调下降。选择 `probe_rank` 时应结合 `metrics/ce_probe_direction_statistics.csv` 中的奇异值解释能量占比与多 seed 稳定性综合判断。
- **视图口径区分**：目标集结果中的 `initial_em`、`final_em`、`delta_em` 与 `initial_ce`、`final_ce`、`delta_ce` 均在标准原图视图 `views[:1]` 上计算（标注 `evaluation_view: original`），与预测类别及 `initial_correct` / `initial_wrong` 分组严格同源；而 `predictions/ce_probe_sample_records.json` 中的 `EM_loss` / `CE_loss` 是构造子空间所用的筛选视图损失（标注 `gradient_objective_view: selected`），仅用于 probe 优化诊断。
