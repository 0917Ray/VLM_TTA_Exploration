# 11. 同一 EM 更新方向上的 EM、CE 与分类变化

对每张图像，仅用低熵筛选视图上的熵最小化（EM）目标在初始 prompt 上执行一次 AdamW 更新，并沿这**同一条更新方向**测量初始点、正负小探测点（probe）与实际一步更新点在原图上的 EM、监督交叉熵（CE）、真实标签概率及分类预测，直接检验熵降低时监督目标与分类准确率是否同步改善。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录执行（切换目录时显式写出 `cd`）。

**评测与输出约定**：TPT 更新使用增广及低熵筛选视图，最终评测的 loss、预测概率与准确率一律使用标准原图视图 `views[:1]`（$p_0=\mathrm{softmax}(z(x_0;\theta))$）。输出层级、`png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 测量协议

每张图像生成 `views` 个视图（索引 0 为标准 CLIP Resize / CenterCrop / Normalize 原图视图 `views[:1]`，其余 `views - 1` 个为随机增广视图），在初始 prompt $\theta_0$ 下按单视图预测熵从低到高选出固定索引集合 $S$（$|S|=M$）。一步更新使用固定筛选视图 $S$；所有参数点的 EM、CE、概率与分类评测均固定使用同一原图视图，探测期间不重新增强或重新筛选。冻结的图像编码器对每张图像只提取一次归一化特征；文本编码器在各参数测量点重新前向，覆盖完整候选类别（ImageNet-A/R 为 200 类，ImageNet-V2/Sketch 为 1000 类），按 `class_batch_size`（默认 64）分块计算，反向传播期间启用梯度检查点，拼接全部分块后再计算单一的完整候选类别 softmax 与 loss。

在所选 $M$ 个视图上，唯一的反向传播更新目标为 $L^{\mathrm{update}}_{\mathrm{EM}}(\theta)=H\bigl(\frac{1}{M}\sum_{v\in S}p_v(\theta)\bigr)$。原图评测目标统一定义为：

$$
L_{\mathrm{EM}}(\theta)=H(p_0(\theta)),\qquad
L_{\mathrm{CE}}(\theta)=-\log p_{0,y}(\theta),
$$

其中 $p_0(\theta)=\mathrm{softmax}(z(x_0;\theta))$ 为原图的类别概率分布，$y$ 为真实类别在候选类别中的索引。真实标签仅用于对照评测与分组，不参与视图筛选、EM 更新方向构造或优化器步进。配置项 `losses` 必须包含 `[EM, CE]`（顺序不限）；仅筛选视图的 $L^{\mathrm{update}}_{\mathrm{EM}}$ 执行反向传播，不存在独立的 CE 更新分支。

仅更新 `prompt_learner.ctx`，其余参数冻结，模型置于 `eval` 模式。每张图像均从相同初始参数 $\theta_0$ 和新建空状态 AdamW（`betas=(0.9, 0.999)`，`eps=1e-8`，默认 `weight_decay=0.01`）出发，执行一步更新并构造单位方向：

$$
s_{\mathrm{EM}}=\theta_{\mathrm{AdamW}}-\theta_0,\qquad
u_{\mathrm{EM}}=\frac{s_{\mathrm{EM}}}{\|s_{\mathrm{EM}}\|_2}.
$$

位移 $s_{\mathrm{EM}}$ 包含 AdamW 动量/二阶矩预处理与 decoupled weight decay；被测评测 loss 不含 weight decay 项。每张图像测量结束后（含抛出异常时）均恢复 $\theta_0$ 并清空梯度。

| `point` | 参数位置 | 每张图像的记录数 |
| --- | --- | ---: |
| `center` | $\theta_0$ | 1（`probe_step_size: null`） |
| `probe_minus` | $\theta_0 - h\cdot u_{\mathrm{EM}}$ | 每个 $h$ 各 1 |
| `probe_plus` | $\theta_0 + h\cdot u_{\mathrm{EM}}$ | 每个 $h$ 各 1 |
| `adamw` | **实际 `optimizer.step()` 参数快照 $\theta_{\mathrm{AdamW}}$** | 1，与 $h$ 个数无关（`probe_step_size: null`） |

`step_sizes`（默认 `[0.003]`）是整个 prompt 张量的 L2 探测距离 $h$；`learning_rates`（默认 `[0.003]`）是生成更新方向的 AdamW 学习率，二者相互独立。`adamw` 点直接评测优化器更新后的参数张量快照，避免通过 $\theta_0+\|s_{\mathrm{EM}}\|_2 u_{\mathrm{EM}}$ 重构引入额外浮点舍入；记录同时保存 `EM_update_norm` 与各点的实际 `parameter_l2_distance`。多个 $h$ 复用同一次 AdamW 更新，不重复执行反向传播。

每个测量点仅评测原图：`original_true_probability`、`original_prediction`（全局 ImageNet 类别索引；当前候选集内的局部索引另存为 `local_target`）、`original_confidence` 与 `original_correct`，满足 `CE_loss = -log(original_true_probability)`。同时，对每个 $h$ 用中心有限差分估计 $\ell\in\{\mathrm{EM},\mathrm{CE}\}$ 在 **$u_{\mathrm{EM}}$ 方向**上的原图局部斜率与方向曲率：

$$
\widehat a_\ell=\frac{L_\ell(\theta_0+h u_{\mathrm{EM}})-L_\ell(\theta_0-h u_{\mathrm{EM}})}{2h},\qquad
\widehat\kappa_\ell=\frac{L_\ell(\theta_0+h u_{\mathrm{EM}})+L_\ell(\theta_0-h u_{\mathrm{EM}})-2L_\ell(\theta_0)}{h^2}.
$$

此处的 $\widehat\kappa_{\mathrm{CE}}$ 估计交叉曲率 $u_{\mathrm{EM}}^\top \nabla^2 L_{\mathrm{CE}}(\theta_0) u_{\mathrm{EM}}$，不同于实验 10 沿各自更新方向 $u_{\mathrm{CE}}$ 的自方向曲率。筛选视图更新目标的精确一阶方向导数 $g_{\mathrm{EM}}^\top u_{\mathrm{EM}}$ 另存为 `EM_directional_derivative`（优化诊断量，非原图 EM 导数）；`sample_curvatures` 中的 `EM_slope` 与 `CE_slope` 均为原图中心有限差分。

## 2. 默认配置与调度

工作流入口：[评测配置](../configs/evaluation/11_tpt_em_path.yaml) → [评测脚本](../scripts/11_evaluate_tpt_em_path.py) → `runs/11_tpt_em_path/`；独立重绘使用 [绘图配置](../configs/visualization/11_tpt_em_path.yaml) 与 [绘图脚本](../scripts/11_plot_tpt_em_path.py)；离线统计与恢复使用 [汇总脚本](../scripts/11_summarize_tpt_em_path.py)。

仓库检入的 `configs/evaluation/11_tpt_em_path.yaml` 设定如下：

- 输出与标识：`output_root: runs/11_tpt_em_path`、`idea: EM_direction_EM_CE`、`run_name: ImageNet-R`，对应输出目录 `runs/11_tpt_em_path/idea_EM_direction_EM_CE/run_ImageNet-R/`。
  > **注意**：YAML 中 `run_name` 为固定字符串 `ImageNet-R`（而非 `null`）。重跑实验或通过 CLI 切换 `--datasets` 时，若未显式传入新的 `--run-name <new_name>`（或在 YAML 中改为 `run_name: null` 以自动生成 `run_<时间戳>`），而同名运行目录已存在，启动时会直接抛出 `FileExistsError` 拒绝覆盖。
- 数据集与模型：`datasets: [imagenet-r]`（其余三个变体 `imagenet-a`、`imagenetv2`、`imagenet-sketch` 在 YAML 中注释，可按需取消注释或用 `--datasets` 覆盖）、`models: [ViT-B/16]`、`seeds: [123]`。
- 设备与超参数：`devices: [cuda:0, cuda:1, cuda:2, cuda:3]`（4 张 GPU）、`learning_rates: [0.003]`、`step_sizes: [0.003]`、`precision: float32`、`views: 64`、`num_workers: 4`、`print_frequency: 100`。
- 视图筛选：比例模式与数量模式二选一（布尔开关互斥），当前 YAML 启用数量模式且只选最低熵的 1 个视图（`selection_fractions: false`、`fraction_options: [0.1]`、`selection_counts: true`、`count_options: [1]`，也可设为 `[1, 6, 16]` 扫描多个候选值）。

CLI 传 `--selection-counts 1 6 16` 自动切换为数量模式；传 `--selection-fractions 0.1 0.25`（或单值 `--selection-fraction 0.1`）自动切换为比例模式，选取 `int(views * fraction)` 个视图且要求至少为 1。配置优先级为：内置默认 < YAML < 显式 CLI；所有相对路径相对仓库根目录解析，CLI 覆盖不改写原 YAML。

计算任务粒度为 `model × dataset × learning_rate × selection_setting × seed`。空闲 GPU 从队列领取前四项组成的参数组合，同一组合下的多个 `seeds` 在该 GPU 上按配置顺序依次运行；每个任务使用独立子进程并重置随机种子，每张 GPU 同一时刻只运行一个计算子进程。`devices` 编号相对父进程 `CUDA_VISIBLE_DEVICES` 解析，`num_workers` 为每个计算子进程各自的数据加载进程数。所有模型权重、数据集路径、筛选配置和 CUDA 设备均在创建输出目录前校验。

## 3. 小规模验证（Smoke test）

先运行无需图像与权重的 CLI 与单元测试检查：

```bash
python scripts/11_evaluate_tpt_em_path.py --help
python -m unittest discover -s tests -p 'test_11_tpt_em_path.py' -v
```

真实模型双卡 Smoke test（2 数据集 × 2 seeds × 2 张图像 × 2 个探测步长，显式指定 `--run-name` 以便隔离与重跑）：

```bash
python scripts/11_evaluate_tpt_em_path.py \
  --config configs/evaluation/11_tpt_em_path.yaml \
  --datasets imagenet-a imagenet-r --devices cuda:0 cuda:1 \
  --seeds 11 42 --views 4 --selection-counts 1 \
  --step-sizes 0.003 0.006 --limit 2 --num-workers 1 --print-frequency 1 \
  --output-root smoke_test/outputs/11_tpt_em_path \
  --idea four_tasks --run-name smoke_four_tasks
```

- **单卡覆盖**：若当前环境只有 1 张可用 GPU，将 `--devices cuda:0 cuda:1` 改为 `--devices cuda:0`；重复运行前更换 `--run-name`。
- **进度显示**：主进程统一管理各 GPU 进度条（含 `loading / computing / saving`、`Used`、`Left` 与 `s/image`，ETA 从样本计算阶段起算）；非交互终端按 `print_frequency` 或约 30 秒输出状态行，子进程原始日志写入各自 `logs/worker.log`。
- **预期产物与完成标记**：共完成 4 个任务；每张图像生成 $2 + 2\times 2 = 6$ 条点记录与 2 条曲率记录，合计 48 条点记录、16 条曲率记录。核对运行根目录 `smoke_test/outputs/11_tpt_em_path/idea_four_tasks/run_smoke_four_tasks/metadata/` 与各任务 `seed_<seed>/metadata/` 下均生成 `COMPLETED.json` 和 `PLOTS_COMPLETED.json`。小样本结果仅用于验证流程，不能作为正式结论。

## 4. 正式评测

按默认 YAML 启动四卡评测（运行 `imagenet-r`、`ViT-B/16`、`seed=123`、`count=1`，输出至 `runs/11_tpt_em_path/idea_EM_direction_EM_CE/run_ImageNet-R/`）：

```bash
python scripts/11_evaluate_tpt_em_path.py \
  --config configs/evaluation/11_tpt_em_path.yaml
```

**单卡运行或切换数据集 / 超参数扫描**：默认 YAML 要求 `cuda:0..3` 四张可见卡且固定 `run_name: ImageNet-R`。在单卡环境运行，或改跑其他数据集、多 seeds、多探测步长时，需显式传入 `--devices cuda:0` 与新的 `--run-name`（否则会因设备不存在或 `run_ImageNet-R` 已存在报错）：

```bash
# 单卡运行默认 ImageNet-R 配置
python scripts/11_evaluate_tpt_em_path.py \
  --config configs/evaluation/11_tpt_em_path.yaml \
  --devices cuda:0 --run-name ImageNet-R_single_gpu

# 覆盖数据集、多 seeds 与多探测步长（多卡可传 --devices cuda:0 cuda:1 ...）
python scripts/11_evaluate_tpt_em_path.py \
  --config configs/evaluation/11_tpt_em_path.yaml \
  --datasets imagenet-a --devices cuda:0 \
  --seeds 11 42 123 --step-sizes 0.0015 0.003 0.006 \
  --run-name ImageNet-A_multi_seed_h
```

同样可通过 `--learning-rates 0.001 0.003`、`--models RN50 ViT-B/16`、`--selection-counts` / `--selection-fractions` 扩展任务网格；`--precision float64` 用于高精度曲率对照；`--no-plot` 关闭任务级与运行级自动绘图，仅保留计算和统计表。整次运行全部成功后，运行根目录与各任务目录的 `metadata/` 下分别生成 `COMPLETED.json`（启用绘图时同时生成 `PLOTS_COMPLETED.json`）。本实验需独立推理，无法由实验 10 的自方向曲率记录直接转换得到。

## 5. 输出与字段

```text
runs/11_tpt_em_path/[idea_<name>/]run_<id>/
├── metadata/
│   ├── resolved_config.yaml
│   ├── em_path_plot_config.yaml              # 启用绘图时保存的配置快照
│   ├── task_results.json
│   ├── PLOTS_COMPLETED.json                  # 启用绘图且运行级图完成时生成
│   └── COMPLETED.json                        # 全部计算、统计与启用的图完成后生成
├── <model>__<dataset>__lr_<lr>__<selection_key>/
│   ├── metadata/combination.json
│   ├── seed_<seed>/
│   │   ├── metadata/
│   │   │   ├── task_config.json
│   │   │   ├── task_result.json
│   │   │   ├── COMPLETED.json                # 本任务计算与统计完成
│   │   │   └── PLOTS_COMPLETED.json          # 本任务绘图完成（失败则为 PLOTS_FAILED.json）
│   │   ├── logs/
│   │   │   ├── worker.log                    # 计算子进程日志与进度事件
│   │   │   └── plots.log                     # 启用绘图时的独立绘图子进程日志
│   │   ├── predictions/
│   │   │   ├── sample_points.{jsonl,json,csv}
│   │   │   └── sample_curvatures.{jsonl,json,csv}
│   │   ├── metrics/
│   │   │   ├── results.{json,csv,md}
│   │   │   ├── average_results.{json,csv,md}
│   │   │   ├── curvature_results.{json,csv,md}
│   │   │   └── average_curvature_results.{json,csv,md}
│   │   ├── reports/report.md
│   │   └── plots/
│   │       ├── point_metrics.csv
│   │       ├── plot_config.yaml
│   │       ├── 11_plot_tpt_em_path.py
│   │       ├── plot_manifest.json
│   │       └── <实验条件>__<point>[__h_<h>]/{png,pdf}/<metric>.{png,pdf}
│   └── summary/metrics/                      # 当前参数组合的跨 seed 统计表
└── summary/
    ├── metrics/                              # 保留参数身份的运行级汇总表
    ├── reports/report.md
    ├── plots/                                # 汇集全部 seeds 的运行级分布图与重绘包
    └── by_seed/seed_<seed>/                  # 同一 seed 下的跨组合统计、report.md 与 plots/
```

`sample_points.*` 每行对应**同一样本 × 一个参数测量点**。若有 $K$ 个探测步长 $h$，每张图像保存 $2+2K$ 条记录（默认 $K=1$ 时为 4 条）。JSONL 在每张图像测量完成后立即刷新落盘，完整 JSON/CSV 在任务结束时写出：

| 字段 | 含义 |
| --- | --- |
| `sample_id`、`image_path`、`sample_index` | 样本路径与数据集内顺序索引 |
| `model`、`dataset`、`seed`、`learning_rate`、`precision`、`selection_*` | 实验与视图筛选条件 |
| `evaluation_view`、`update_objective_view` | 固定为 `original` 与 `selected` |
| `selected_view_indices`、`true_label`、`local_target` | 初始低熵视图索引、全局 ImageNet 类号、候选集局部索引 |
| `point`、`probe_step_size`、`requested_distance`、`parameter_l2_distance` | 测量点名称、步长 $h$、有符号目标距离、实际参数 L2 距离 |
| `direction_loss`、`direction_status`、`point_status` | 方向固定为 `EM`；方向与当前测量点的有效状态 |
| `EM_gradient_norm`、`EM_update_norm`、`EM_directional_derivative` | 筛选视图一步 EM 更新的梯度范数、位移范数与精确方向导数 |
| `EM_loss`、`CE_loss`、`original_true_probability` | 原图评测熵、原图监督 CE、原图真实类别概率 |
| `original_prediction`、`original_correct`、`original_confidence` | 原图预测的全局类别号、是否正确、最高类别概率 |
| `EM_loss_change`、`CE_loss_change`、`original_true_probability_change` | 当前点原图指标减去同一图像 `center` 的变化量 |
| `original_prediction_changed` | 相对 `center` 原图预测类别是否改变 |
| `initial_prediction`、`initial_correct`、`original_initial_correct` | `center` 的原图初始预测与正确性（用于固定分组） |

`sample_curvatures.*` 每行对应**同一样本 × 一个步长 $h$**，保存 `EM` 与 `CE` 沿 `direction_loss: EM` 的 `*_curvature`、`*_slope`、`*_loss_zero`、`*_loss_plus`、`*_loss_minus`、`*_second_difference` 与 `*_status`。

`results.*` 与 `reports/report.md` 按 `model / dataset / learning_rate / selection_key / precision / point / probe_step_size / seed / initial_group` 分组（`all`、`initial_correct`、`initial_wrong` 固定由 `center` 原图预测划分，不随更新后预测改变），统计：

- 原图 `EM_loss_change`、`CE_loss_change`、`original_true_probability_change` 的均值、中位数与跨图像样本标准差（`ddof=1`）。
- `EM_decrease_ratio`（$\Delta\mathrm{EM}<0$）、`CE_decrease_ratio`（$\Delta\mathrm{CE}<0$）与 `EM_down_CE_up_ratio`（$\Delta\mathrm{EM}<0$ 且 $\Delta\mathrm{CE}>0$）占有效样本的比例。
- 原图更新前后准确率 `original_accuracy_before`、`original_accuracy`，以及错误变正确 `original_corrected_count` 和正确变错误 `original_harmed_count`。

`average_results.*` 对同一条件下各 seed 的图像级均值/比例做**等权平均**，并给出跨 seed 样本标准差（`ddof=1`，单有效 seed 时为 `null`）。`curvature_results.*` 与 `average_curvature_results.*` 按相同单 seed（跨图像 `ddof=1`）与跨 seed（seed 均值等权，`ddof=1`）口径汇总方向曲率。

## 6. 即时分布图与独立重绘

每个任务计算子进程退出后，立即启动独立 CPU 子进程生成 `<task>/plots/`；全部任务完成后再生成 `<run>/summary/by_seed/seed_<seed>/plots/` 与汇集各 seed 逐图像观测的 `<run>/summary/plots/`（pooled 图直接合并图像×seed 观测，未先对各 seed 求均值）。

对每个固定实验条件组合，默认在两类参数点（`probe_plus` 每个 $h$ 各一组、`adamw` 一组；可在绘图配置 `points` 中加入 `probe_minus` 或 `center`）分别绘制以下 3 种原图变化量的跨样本概率密度直方图，因此 $K$ 个探测步长默认生成 **$3(K+1)$ 张三面板图**（单 $h$ 时为 6 张图，PNG/PDF 共 12 个文件）：

| 图文件名主干（`png/` 与 `pdf/` 同名） | 横轴（当前点 − `center`） | 含义与方向约定 |
| --- | --- | --- |
| `EM_loss_change` | $\Delta H(p_0)$ | 原图预测熵变化；**负值**表示熵下降、分布更尖锐 |
| `CE_loss_change` | $\Delta[-\log p_{0,y}]$ | 原图监督 CE 变化；**负值**表示真实类别对数似然提高 |
| `original_true_probability_change` | $\Delta p_{0,y}$ | 原图真实类别概率差（未乘 100）；**正值**表示真实类别概率上升 |

每张图从左到右固定为 **All / Initial Correct / Initial Wrong** 三个面板，共用同一套横轴分箱（默认取有效样本 `[0.005, 0.995]` 分位数加 5% 留白；改 `histogram.x_quantile_limits: [0, 1]` 可显示全范围）。纵轴为 `Density`（范围外尾部仍计入密度总体归一化、正负零比例与 `outside view` 标注；纵轴科学计数法倍率并入轴标题）。零点虚线两侧按数值符号着色（默认负值玫红 `#A75B73`、正值绿色 `#4F7C65`，颜色仅代表正负号而非优劣）。曲率、斜率、准确率与纠正/损害计数见统计表和 `report.md`，不单独自动出图。

使用仓库绘图入口按任务或整次运行补画/重绘（无需 GPU 与模型权重）：

```bash
# 只补画单个已完成任务（配置快照位于 run 的 metadata/ 下，也可传 configs/visualization/11_tpt_em_path.yaml）
python scripts/11_plot_tpt_em_path.py \
  --task-dir '<run>/vit-b-16__imagenet-r__lr_0p003__count_1/seed_123' \
  --config '<run>/metadata/em_path_plot_config.yaml'

# 重绘完整 run 的逐 seed 与 pooled 分布（要求完整任务网格）
python scripts/11_plot_tpt_em_path.py \
  --run-dir '<run>' \
  --config configs/visualization/11_tpt_em_path.yaml
```

每个 `plots/` 目录均自包含 `point_metrics.csv`、`plot_config.yaml`、`11_plot_tpt_em_path.py` 与 `plot_manifest.json`。复制整个 `plots/` 目录后，可在**任意工作目录**下直接运行包内脚本（不依赖 `torch`、CLIP 权重、原始图像或仓库内部模块）：未显式传 `--config` 时自动读取脚本同目录的 `plot_config.yaml`，包内相对数据路径相对该配置文件目录解析；CLI 显式传入的 `--output-dir`、`--distribution`、`--task-dir`、`--run-dir` 则相对当前 shell 工作目录解析：

```bash
python /path/to/copied/plots/11_plot_tpt_em_path.py --output-dir /path/to/redrawn
```

## 7. 离线汇总、数值边界与失败行为

### 从已保存数据重建汇总、部分快照与旧原图恢复

`scripts/11_summarize_tpt_em_path.py` 不加载 CLIP 权重或原始图像、不使用 GPU（运行在 `clip` 环境中）：

```bash
# 单个已完成任务：重建统计表、reports/report.md 与 plots/
python scripts/11_summarize_tpt_em_path.py --task-dir '<run>/<comb>/seed_123'

# 完整 run：校验完整任务网格，重建逐任务、逐 seed 与运行级汇总
python scripts/11_summarize_tpt_em_path.py --run-dir '<run>'

# 中断/运行中的实验：显式导出已保存完整配对样本的部分快照
python scripts/11_summarize_tpt_em_path.py --run-dir '<run>' --allow-partial

# 含显式 original_EM_loss / original_CE_loss 的历史旧运行：无推理恢复原图口径结果
python scripts/11_summarize_tpt_em_path.py --run-dir '<run>' --recover-legacy-original-view
```

默认读取 `<run>/metadata/em_path_plot_config.yaml`（历史恢复模式默认读取 `configs/visualization/11_tpt_em_path.yaml`）；可用 `--config` 指定绘图 YAML，`--no-plot` 仅生成统计与报告。

- **输出路径契约**：设目标根 `<root>` 在完整模式下为 `<run>`，`--allow-partial` 下为 `<run>/partial_summary`，`--recover-legacy-original-view` 下为 `<run>/original_view_summary`。运行级模式先在对应任务目录（部分模式为 `<task>/partial_summary/`，历史恢复模式为 `<run>/original_view_summary/<comb>/seed_<seed>/`）写出单任务快照，再写出**逐 seed 汇总 `<root>/seed_<seed>/summary/`** 与**跨 seed 汇总 `<root>/summary/`**。每个快照作用域内均按统一目录分类写入 `metadata/POSTPROCESS_COMPLETED.json`、`metadata/em_path_plot_config.yaml`（启用绘图时）、`predictions/sample_{points,curvatures}.{json,csv}`、`metrics/{results,average_results,curvature_results,average_curvature_results}.{json,csv,md}`、`reports/report.md` 与 `plots/`。
- **部分快照校验（`--allow-partial`）**：默认模式要求任务存在 `metadata/COMPLETED.json` 且样本数完整；`--allow-partial` 读取不可变字节快照（记录 SHA256 与字节数，绝不修改原 JSONL，也**不会创建原任务或原 run 的 `COMPLETED.json`**），仅允许排除末尾尚未写完的最后一行或最后一个未配齐样本，若前缀内部存在缺号、重复、身份不符、中心差值不符或曲率复算不一致则直接报错。图表标题与 `plot_manifest.json` 自动标注 `PARTIAL`；注意数据集顺序前缀并非随机子集（例如按类别排序的数据集可能仅覆盖少数类别），不能外推为全数据集结论。
- **历史原图恢复（`--recover-legacy-original-view`）**：当前绘图与后处理强制校验 `evaluation_view == "original"`。若早期已完成记录缺少该标记但完整保存了每个测量点的 `original_EM_loss` 与 `original_CE_loss`，该选项先校验旧曲率配对一致性，再由保存的原图 loss 重算变化量、斜率与方向曲率写入 `original_view_summary/`，不覆盖原数据与原 `FAILED.json`；该模式仅支持已完成任务，不可与 `--allow-partial` 合用，且拒绝用所选视图 loss 冒充原图结果。

### 数值精度与异常状态

默认 `precision: float32`，标量 EM/CE 统一转为 FP64 归约；全程关闭 AMP autocast、TF32 与 MHA 无梯度 fastpath，并在 `center`、正负 probe 与 `adamw` 点保持一致的原图特征张量形状以减小 GEMM 舍入差异。`precision: float64` 将 CLIP 编码器与 LayerNorm 替换为保持双精度的实现，适合检验极小步长 $h$ 下的二阶差分消去误差（`status: ok` 仅表示探测点已分辨且结果有限，不代表免除浮点相消误差；实际一步更新效果应直接读取 `adamw` 点的指标变化）。

若一步 EM 更新范数为 0，仍正常记录 `center` 与 `adamw` 点，标记 `direction_status: zero_update`，正负 probe 与曲率置为 `null`；若因参数浮点舍入导致探测点与 $\theta_0$ 重合，则标记 `unresolved_probe`，绝不将未定义方向记为零曲率。出现非有限 loss、梯度或曲率时任务立即失败，保留已有 JSONL 并写入任务级 `metadata/FAILED.json`；若计算成功而绘图失败，则保留计算结果与 `metadata/COMPLETED.json`，写入 `metadata/PLOTS_FAILED.json` 并将运行级标为失败，修复后可直接用 `11_plot_tpt_em_path.py` 重绘。
