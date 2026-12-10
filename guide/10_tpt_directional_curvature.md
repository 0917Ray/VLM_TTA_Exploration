# 10. EM / CE 一步更新方向的局部曲率

对每张图像从同一初始 prompt 出发，分别计算无监督 EM 与有监督 CE 的一步 AdamW 单位更新方向，并在更新前参数点沿各自方向用中心二阶差分测量原图损失的局部方向曲率。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录执行（切换目录时显式写出 `cd`）。

**评测与输出约定**：TPT 更新使用增广及低熵筛选视图，最终评测的 loss、预测概率与准确率一律使用标准原图视图 `views[:1]`（$p_0=\mathrm{softmax}(z(x_0;\theta))$）。输出层级、`png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 单样本协议与损失定义

每张图像生成第 0 个标准原图中心裁剪视图 `views[:1]` 与 `views - 1` 个随机增强视图。在初始可训练参数 $\theta_0$（`prompt_learner.ctx`）下，按单视图预测熵选择最低的 $M$ 个视图（比例模式取 $\lfloor\text{views}\times\text{fraction}\rfloor\ge 1$ 个，数量模式精确取 `count` 个，`1 <= count <= views`）。同一任务内的所有更新分支共用这次生成的视图与固定筛选索引 `selected_view_indices`；后续中心与两侧探测均只评估原图视图 `views[:1]`，不重新增强、不重新筛选。

设所选视图预测概率为 $p_j(\theta)=\operatorname{softmax}(z_j(\theta))$，真实标签在当前数据集候选类别内的局部索引为 $y$，生成一步更新方向的**筛选视图优化目标**定义为：

$$
\bar p(\theta)=\frac{1}{M}\sum_{j=1}^{M}p_j(\theta),\qquad
L_{\mathrm{EM}}(\theta)=-\sum_c\bar p_c(\theta)\log\bar p_c(\theta),\qquad
L_{\mathrm{CE}}(\theta)=\frac{1}{M}\sum_{j=1}^{M}-\log p_{j,y}(\theta).
$$

其中 EM 为标准 TPT 边缘熵；**CE 对每个所选视图分别计算交叉熵再取平均**（区别于实验 6 的 $-\log\bar p_y$），标量目标均以 FP64（`logits.double()`）归约。CE 分支使用真实标签作为有监督对照，EM 分支的方向计算与探测完全无标签。探测与评测则统一改用**原图目标** $L^{\mathrm{eval}}_{\mathrm{EM}}(\theta)=H(p_0(\theta))$、$L^{\mathrm{eval}}_{\mathrm{CE}}(\theta)=-\log p_{0,y}(\theta)$。

全程冻结图像与文本编码器并置 `model.eval()`，仅训练 `prompt_learner.ctx`。每个损失分支 $\ell\in\{\mathrm{EM},\mathrm{CE}\}$ 均从同一个 $\theta_0$ 与独立空状态 `AdamW`（`betas=(0.9, 0.999)`、`eps=1e-8`，共用配置的 `learning_rate` 与 `weight_decay`）出发，执行一次反向传播与一步更新以提取单位方向：

$$
s_\ell=\theta_\ell^+-\theta_0,\qquad u_\ell=\frac{s_\ell}{\|s_\ell\|_2}.
$$

实际位移 $s_\ell$ 含 AdamW 预处理及 decoupled weight decay（weight decay 不计入被测量的 EM/CE 损失值）。每个分支探测完毕（含异常退出时）立即将参数恢复为 $\theta_0$ 并清空梯度，下一张图像同样重置，分支与样本之间不继承任何参数或优化器状态。

## 2. 探测步长、配置与筛选调度

### 中心差分方向曲率

对配置的每个正探测步长 $h>0$，在初始点 $\theta_0$ 沿分支自身的单位更新方向 $u_\ell$ 计算原图评测目标 $L^{\mathrm{eval}}_\ell$ 的中心二阶差分（分子使用 `math.fsum` 高精度求和，无需二阶反向传播，不计算跨分支交叉曲率）：

$$
\boxed{\widehat\kappa_\ell(h)=
\frac{L^{\mathrm{eval}}_\ell(\theta_0+h u_\ell)+L^{\mathrm{eval}}_\ell(\theta_0-h u_\ell)-2L^{\mathrm{eval}}_\ell(\theta_0)}{h^2}.}
$$

当损失函数充分光滑时，$\widehat\kappa_\ell(h)$ 以 $O(h^2)$ 截断误差估计方向二阶导 $u_\ell^\top\nabla^2 L^{\mathrm{eval}}_\ell(\theta_0)u_\ell$，单位为 `loss / ||Δctx||₂²`（可正可负）。`learning_rates` 控制生成方向 $u_\ell$ 的一步 AdamW 学习率（不同学习率建立独立任务），`step_sizes` 控制整个 `prompt_learner.ctx` 扰动向量的 L2 范数 $h$（两端相距 $2h$，在同一任务内复用同一单位方向 $u_\ell$ 依次探测，并非逐元素加减 $h$，也不要求 $h=\|s_\ell\|_2$）。

### 评测配置与筛选模式

评测配置：[10_tpt_directional_curvature.yaml](../configs/evaluation/10_tpt_directional_curvature.yaml)；绘图配置：[10_tpt_directional_curvature.yaml](../configs/visualization/10_tpt_directional_curvature.yaml)。

| 字段 | 当前评测 YAML 值 | 脚本内置默认值 / 说明 |
| --- | --- | --- |
| `output_root`、`idea` | `runs/10_tpt_directional_curvature`、`paired_EM_CE_curvature` | 脚本默认 `idea: null` |
| `run_name` | `ft32_1_count_2_datasets`（**固定名称**） | 脚本默认 `null`（时间戳）；重跑或扫描参数必须传 `--run-name <新名称>` 或改为 `null`，否则触发 `FileExistsError` |
| `datasets` | `["imagenetv2", "imagenet-a"]` | 脚本默认含 `imagenetv2`、`imagenet-a`、`imagenet-r`、`imagenet-sketch` 四集 |
| `models`、`losses`、`seeds` | `["ViT-B/16"]`、`["EM", "CE"]`、`[123]` | 模型支持 `RN50`、`ViT-B/16`；`--losses` 可单选 `EM` 或 `CE` |
| `devices` | `["cuda:0", "cuda:1", "cuda:2", "cuda:3"]` | 支持 `--devices cuda:0` 或 `cpu`；相对父进程 `CUDA_VISIBLE_DEVICES` 解析 |
| `learning_rates`、`step_sizes` | `[0.003]`、`[0.003]` | 均须为有限正数且无重复 |
| `precision` | `float32` | 脚本默认 `float64`；支持 `float32`（速度较快）与 `float64`（小步长高精度诊断） |
| `views`、`selection_counts`、`count_options` | `64`、`true`、`[1]`（对应 `count_1`） | 脚本默认启用 `selection_fractions: true`、`selection_fraction: 0.1`（对应 `fraction_0p1`，选 6 个视图） |
| `class_batch_size`、`num_workers` | `64`、`4` | 脚本默认 `num_workers: 2`；`class_batch_size` 控制文本编码类别分块大小 |
| `weight_decay`、`prompt_init`、`resolution` | `0.01`、`"a photo of a"`、`224` | `print_frequency: 100`、`limit: null`（全量样本） |
| `plot.enabled`、`plot.config` | `true`、`configs/visualization/10_tpt_directional_curvature.yaml` | CLI 可用 `--plot` / `--no-plot` 覆盖 |

配置优先级为**脚本内置默认值 < YAML < CLI**；相对路径以仓库根目录解析，CLI 不改写源 YAML。

视图筛选布尔开关 `selection_fractions` 与 `selection_counts` **必须恰好一个为 `true`**：
- **数量模式（当前 YAML）**：`selection_counts: true` + `count_options: [1, 6, 16]`（或 CLI `--selection-counts 1 6 16`），生成标识 `count_1`、`count_6` 等。
- **比例模式（脚本默认）**：`selection_fractions: true` + `fraction_options: [0.1, 0.25]`（或 CLI `--selection-fractions 0.1 0.25` / 单值兼容 `--selection-fraction 0.1`），生成标识 `fraction_0p1` 等。三个 CLI 筛选参数互斥，传入时自动切换对应模式。每个候选筛选值均建立独立任务目录并重置相同随机种子，从而严格复用同一随机增强视图序列；即使比例模式与数量模式选出相同视图数，也保持各自独立的 `selection_key` 分别汇总与出图。

### 任务调度、进度显示与计算成本

单个计算任务粒度为 `model × dataset × learning_rate × selection_setting × seed`（内部一次跑完配置的全部 `losses` 与 `step_sizes`）。空闲 GPU 动态领取 `(model, dataset, learning_rate, selection_setting)` 组合，同一组合的多个 `seeds` 在同一张卡上按配置顺序执行（当前 YAML 仅 2 个数据集 × 1 模型 × 1 LR × 1 筛选设置 = 2 个组合，因此 4 张配置卡中实际并发使用 2 张）。计算子进程退出释放显存后，立即由独立 CPU 子进程生成该任务分布图。

主进程统一管理终端进度：交互式终端每张活跃 GPU 显示一行动态进度条（含已完成/总图像数、`Used`、`Left` 与 `s/image`，模型/数据加载 `loading` 与落盘 `saving` 不计入样本 ETA）；非交互日志按每 `print_frequency` 张图像或距上次输出满 30 秒打印状态行。

**计算开销构成**：冻结图像编码器对每张图像的 `views` 个视图仅前向一次并缓存归一化特征（`selected_features` 与 `original_features`）。在 `EM + CE`、单个步长 $h$ 下，每张图像需执行 **7 次完整候选类别的文本前向与 2 次反向传播**（1 次初始选视图前向 + 每个 loss 各 1 次筛选视图前向与反向、1 次原图中心前向、2 次原图 $\pm h$ 探测前向；每增加一个探测步长，每个 loss 增加 2 次文本前向）。文本编码按 `class_batch_size`（默认 64；ImageNet-V2 的 1000 类分 16 块，ImageNet-A 的 200 类分 4 块）分块并在反向阶段启用梯度检查点以控制峰值显存，所有类别分块特征拼接后才进入同一个全候选类 softmax 与损失函数。减小 `selection_count` 只减少参与损失归约的视图数，不会减少候选类别文本编码次数。

## 3. 小规模验证（Smoke test）

1. **无需图像与权重的数值、配置及绘图单元测试**：

```bash
python scripts/10_evaluate_tpt_directional_curvature.py --help
python -m unittest discover -s tests -p 'test_10_tpt_directional_curvature*.py' -v
```

2. **真实数据单卡验证**（2 张图像、2 个探测步长）：

```bash
python scripts/10_evaluate_tpt_directional_curvature.py \
  --config configs/evaluation/10_tpt_directional_curvature.yaml \
  --datasets imagenet-a --devices cuda:0 --seeds 11 \
  --views 4 --selection-fraction 0.5 --limit 2 --num-workers 0 \
  --step-sizes 0.003 0.006 \
  --output-root smoke_test/outputs/10_tpt_directional_curvature \
  --idea smoke --run-name smoke_single
```

输出位于 `smoke_test/outputs/10_tpt_directional_curvature/idea_smoke/run_smoke_single/`。

3. **四数据集 × 双 seed 多卡调度验证**（单卡环境请将 `--devices cuda:0 cuda:1 cuda:2 cuda:3` 改为 `--devices cuda:0`）：

```bash
python scripts/10_evaluate_tpt_directional_curvature.py \
  --config configs/evaluation/10_tpt_directional_curvature.yaml \
  --devices cuda:0 cuda:1 cuda:2 cuda:3 --seeds 11 42 \
  --views 4 --selection-fraction 0.5 --limit 1 --num-workers 1 \
  --step-sizes 0.003 0.006 \
  --datasets imagenetv2 imagenet-a imagenet-r imagenet-sketch \
  --output-root smoke_test/outputs/10_tpt_directional_curvature \
  --idea four_datasets --run-name smoke_four
```

输出位于 `smoke_test/outputs/10_tpt_directional_curvature/idea_four_datasets/run_smoke_four/`，应完成 8 个任务、每个任务 2 条步长记录（共 16 条 EM/CE 配对记录），并生成运行级 `metadata/COMPLETED.json` 与 `metadata/PLOTS_COMPLETED.json`。Smoke 结果仅用于验证流程。

## 4. 正式评测

当前 `configs/evaluation/10_tpt_directional_curvature.yaml` 配置 `idea: paired_EM_CE_curvature`、固定 `run_name: ft32_1_count_2_datasets`、`datasets: [imagenetv2, imagenet-a]`、`precision: float32`、`selection_counts: true`（`count_options: [1]`）与 `devices: [cuda:0, cuda:1, cuda:2, cuda:3]`，输出目录为 `runs/10_tpt_directional_curvature/idea_paired_EM_CE_curvature/run_ft32_1_count_2_datasets/`：

```bash
# 默认按 YAML 配置运行
python scripts/10_evaluate_tpt_directional_curvature.py \
  --config configs/evaluation/10_tpt_directional_curvature.yaml

# 单卡环境显式覆盖 --devices
python scripts/10_evaluate_tpt_directional_curvature.py \
  --config configs/evaluation/10_tpt_directional_curvature.yaml \
  --devices cuda:0
```

> **固定运行名防冲突**：YAML 中设置了固定的 `run_name: ft32_1_count_2_datasets`，同名运行目录已存在时脚本直接拒绝覆盖并抛出 `FileExistsError`。重跑、切换 `float64` 或扫描多组超参数时，务必通过 `--run-name <新名称>` 指定新目录，或将 YAML 中 `run_name` 设为 `null` 以使用自动时间戳：

```bash
# 使用 FP64 高精度扫描多 seed、多学习率与多探测步长
python scripts/10_evaluate_tpt_directional_curvature.py \
  --config configs/evaluation/10_tpt_directional_curvature.yaml \
  --precision float64 --selection-fractions 0.1 \
  --seeds 11 42 123 \
  --learning-rates 0.001 0.003 \
  --step-sizes 0.0015 0.003 0.006 \
  --run-name fp64_fraction0p1_sweep
```

## 5. 输出结构、统计与数值边界

```text
runs/10_tpt_directional_curvature/idea_paired_EM_CE_curvature/run_<id>/
├── metadata/
│   ├── resolved_config.yaml
│   ├── curvature_plot_config.yaml          # 启用绘图时保存配置快照
│   ├── task_results.json
│   ├── PLOTS_COMPLETED.json                # 启用绘图且汇总图成功时生成
│   └── COMPLETED.json                      # 或失败时为 FAILED.json / PLOTS_FAILED.json
├── logs/
│   └── run.log                             # 主进程异常日志（无 task.log，无 reports/）
├── <model_slug>__<dataset>__lr_<lr>__<selection_key>/   # 如 vit-b-16__imagenet-a__lr_0p003__count_1
│   ├── metadata/combination.json
│   ├── seed_<seed>/
│   │   ├── metadata/                       # task_config.json、task_result.json、COMPLETED.json、PLOTS_COMPLETED.json（或 FAILED.json / PLOTS_FAILED.json）
│   │   ├── logs/                           # worker.log、plots.log
│   │   ├── predictions/                    # sample_curvatures.{jsonl,json,csv}
│   │   ├── metrics/                        # results.{json,csv,md}、average_results.{json,csv,md}
│   │   └── plots/                          # 重绘包及 <group_slug>/{png,pdf}/directional_curvature_*.{png,pdf}
│   └── summary/metrics/                    # 本组合切片：results.{json,csv,md}、average_results.{json,csv,md}
└── summary/
    ├── metrics/                            # 全运行汇总：results.{json,csv,md}、average_results.{json,csv,md}
    ├── plots/                              # 跨 seed 汇集重绘包及各 <group_slug>/{png,pdf}/
    └── by_seed/seed_<seed>/
        ├── metrics/results.{json,csv,md}
        └── plots/                          # 单 seed 重绘包及各 <group_slug>/{png,pdf}/
```

### 逐样本配对记录与统计口径

`predictions/sample_curvatures.{jsonl,json,csv}` 的一行对应**一个样本 × 一个筛选设置 × 一个探测步长**（`sample_curvatures.jsonl` 逐条实时刷盘，JSON/CSV 在任务计算完成时写出）：

| 字段 | 含义 |
| --- | --- |
| `sample_index`、`sample_id`、`image_path` | 样本在当前任务内的序号（`0` 起）、数据集内相对路径、运行时绝对路径 |
| `evaluation_view`、`update_objective_view` | 固定标记 `"original"`（评测/探测视图）与 `"selected"`（生成更新方向的视图） |
| `model`、`dataset`、`seed`、`learning_rate`、`step_size`、`precision` | 实验与数值精度标识 |
| `selection_mode`、`selection_value`、`selection_count`、`selection_key` | 筛选模式（`count`/`fraction`）、配置值、实际筛选视图数与唯一标识（如 `count_1`、`fraction_0p1`） |
| `true_label`、`local_target`、`selected_view_indices` | ImageNet 全局标签、候选类别内局部标签与固定低熵视图索引 |
| `initial_prediction`、`initial_correct` | 更新前原图 `views[:1]` 的预测全局类别与 Top-1 正误 |
| `EM_curvature`、`CE_curvature`、`EM_status`、`CE_status` | 各自方向的原图中心差分曲率及状态（`ok`、`zero_update` 或 `unresolved_probe`） |
| `EM_update_loss`、`CE_update_loss` | 反向传播生成方向时在筛选视图上的优化目标值（仅作优化诊断） |
| `EM/CE_loss_zero`、`loss_plus`、`loss_minus`、`second_difference` | 原图在 $\theta_0$、$\theta_0+h u_\ell$、$\theta_0-h u_\ell$ 处的损失及未除 $h^2$ 的二阶差分 |
| `EM/CE_gradient_norm`、`update_norm`、`probe_plus_norm`、`probe_minus_norm` | 初始梯度范数、一步位移 $\|s_\ell\|_2$ 及写入参数后实际测得的正负侧 L2 探测距离 |

（表中 `EM/CE_*` 表示实际拆分为 `EM_*` 与 `CE_*` 独立列；仅配置单一 loss 时只生成该 loss 的列。）读取示例：

```python
import json
from pathlib import Path

task = Path("runs/10_tpt_directional_curvature/idea_paired_EM_CE_curvature/run_<id>/vit-b-16__imagenet-a__lr_0p003__count_1/seed_123")
for row in json.loads((task / "predictions/sample_curvatures.json").read_text(encoding="utf-8")):
    print(row["sample_index"], row["sample_id"], row["step_size"], row["EM_curvature"], row["CE_curvature"])
```

- **`metrics/results.{json,csv,md}`**：按 `(model, dataset, learning_rate, step_size, seed, loss, selection_key)` 对 `status == "ok"` 的有效曲率统计均值、中位数、样本标准差（`ddof=1`）、IQR（`Q3 − Q1`）、`samples`、`valid_count`、`invalid_count`、`nonfinite_count`，以及正（`>0`）、负（`<0`）、精确零（`==0`）与近零（`|x| < 1e-4`，与正负计数重叠）的计数和比例。
- **`metrics/average_results.{json,csv,md}`**：对同一实验条件下各已完成 seed 的均值**等权平均**，并计算跨 seed 均值的样本标准差（`ddof=1`；单 seed 时 JSON 为 `null`、CSV 留空、Markdown 为 `n/a`）。`sample_count` 与 `valid_count` 为跨 seed 图像-seed 观测总次数。

### 数值精度与失败边界

- **`float64` 与 `float32` 对照**：`--precision float64`（脚本内置默认）将整个模型、prompt、梯度、AdamW 与探测统一转为 FP64，并将 CLIP 中强制转回 FP32 的 `LayerNorm` 替换为保持相同权重、`eps` 与输入 dtype 的原生 `nn.LayerNorm`，禁用 autocast 与 GradScaler。`precision: float32`（当前 YAML 设置，运行更快）使用 FP32 模型前向与更新，仅将标量损失归约设为 FP64；由于中心差分会除以 $h^2$，FP32 前向舍入误差在极小步长 $h$ 下可能放大，精细曲率对比建议使用 `--precision float64` 并结合多个相邻步长检验稳定性。两种精度均关闭 TF32（`matmul.allow_tf32 = False`、`cudnn.allow_tf32 = False`）与 MHA 无梯度专用 fastpath，确保中心反向传播与无梯度探测走完全相同的计算路径。
- **退化与异常保护**：若一步更新范数为 `0`，记 `status: "zero_update"`、`curvature: null`；若浮点舍入导致写入后的探测点与 $\theta_0$ 重合（`probe_plus_norm == 0` 或 `probe_minus_norm == 0`），记 `status: "unresolved_probe"`、`curvature: null`，绝不伪造为零曲率。任何非有限损失、梯度、更新或曲率立即判定该任务计算失败，写入 `<task>/metadata/FAILED.json`（详情见 `<task>/logs/worker.log` 与 `<run>/logs/run.log`），不写入 NaN。
- **计算与绘图状态分离**：`<task>/metadata/COMPLETED.json` 表示该任务计算与统计表已完成；`<task>/metadata/PLOTS_COMPLETED.json` 表示该任务分布图已完成。若仅绘图失败，写 `metadata/PLOTS_FAILED.json` 与 `logs/plots.log`，完整保留计算结果并继续其他任务，最终将运行标为 `<run>/metadata/FAILED.json`。只有全部任务计算及启用的绘图均成功后才写入 `<run>/metadata/COMPLETED.json`。绘图脚本强制校验 `evaluation_view == "original"`，拒绝混入旧版筛选视图曲率记录。

## 6. 方向曲率分布图与独立重绘

每个已完成任务、`summary/by_seed/seed_<seed>/` 与顶层 `summary/` 的 `plots/` 根目录保存全精度配对数据 `distribution_data.csv`（含自动重算的 `EM_minus_CE_curvature` 与 `EM_minus_CE_status`）、`plot_config.yaml`、`plot_manifest.json` 及独立脚本 `10_plot_tpt_directional_curvature.py`，并在组合子目录 `<group_slug>/{png,pdf}/` 下分格式输出图像（`<group_slug>` 形如 `vit-b-16__imagenet-a__lr_0p003__h_0p003__float32__count_1`）：

```text
<plots_dir>/<model_slug>__<dataset>__lr_<lr>__h_<h>__<precision>__<selection_key>/
├── png/
│   ├── directional_curvature_combined.png
│   ├── directional_curvature_EM.png
│   ├── directional_curvature_CE.png
│   └── directional_curvature_EM_minus_CE.png
└── pdf/
    ├── directional_curvature_combined.pdf
    ├── directional_curvature_EM.pdf
    ├── directional_curvature_CE.pdf
    └── directional_curvature_EM_minus_CE.pdf
```

同时启用 EM 与 CE 时生成上述 4 张横向三联图（按更新前原图预测分为 `All` / `Initial Correct` / `Initial Wrong`；单 loss 配置仅生成该 loss 的单图）：
- `directional_curvature_combined`：EM（绿 `#4F7C65`）与 CE（玫红 `#A75B73`）半透明叠加，与 `directional_curvature_EM`、`directional_curvature_CE`（负曲率玫红、正曲率绿色）共用同一横轴与分箱。
- `directional_curvature_EM_minus_CE`：逐条配对相减 $\Delta\kappa_i=\widehat\kappa_{\mathrm{EM},i}-\widehat\kappa_{\mathrm{CE},i}$（仅纳入同一样本 `EM_status == "ok"` 且 `CE_status == "ok"` 的有效配对，缺失或退化任一侧记为 `invalid_pair`），纵轴固定为 `Density`，独立确定分箱。

横轴默认取全体有效值的 `[0.005, 0.995]` 分位数加 5% 留白并强制包含 `0` 作为分箱边界（默认 40 箱）；概率密度按**全体有效样本数**与箱宽归一化，区间外尾部不重新归一化到可见区域（面板上方注明区间外占比；设 `histogram.x_quantile_limits: [0, 1]` 可显示完整范围，`histogram.density: false` 可将前三张图切换为样本计数）。科学计数法倍率合并进纵轴标题（如 `Density (×10⁻³)`）以避免遮挡顶部统计文字。注意 `summary/plots/` 直接汇集所有 seed 的图像-seed 观测值出图，与 `metrics/average_results.*` 先求各 seed 均值再等权平均的口径不同。

`scripts/10_plot_tpt_directional_curvature.py` 支持 **4 种无需 GPU 与模型权重的独立重绘方式**：

1. **重绘整次已完成 run 的逐 seed 图与总汇集图**（在仓库根目录执行，核对 `metadata/resolved_config.yaml` 完整任务网格，成功后更新 `<run>/metadata/PLOTS_COMPLETED.json`）：

```bash
python scripts/10_plot_tpt_directional_curvature.py \
  --run-dir 'runs/10_tpt_directional_curvature/idea_paired_EM_CE_curvature/run_<id>' \
  --config configs/visualization/10_tpt_directional_curvature.yaml
```

2. **提前绘制或补画单个已完成子任务**（在仓库根目录执行，允许其他任务仍在计算；固定写回 `<task_dir>/plots/` 并更新 `<task_dir>/metadata/PLOTS_COMPLETED.json`，可传运行快照 `metadata/curvature_plot_config.yaml` 或仓库绘图配置）：

```bash
python scripts/10_plot_tpt_directional_curvature.py \
  --task-dir '<run>/vit-b-16__imagenet-a__lr_0p003__count_1/seed_123' \
  --config '<run>/metadata/curvature_plot_config.yaml'
```

3. **直接读取配对样本 JSON/CSV 输出至指定目录**（在仓库根目录执行，不检查任务完成标记，也不写 `PLOTS_COMPLETED.json`）：

```bash
python scripts/10_plot_tpt_directional_curvature.py \
  --distribution '<task_dir>/predictions/sample_curvatures.json' \
  --output-dir '<task_dir>/plots_preview' \
  --config configs/visualization/10_tpt_directional_curvature.yaml
```

4. **使用可搬移 `plots/` 重绘包独立出图**（仅需 NumPy、Matplotlib、PyYAML，`plot_config.yaml` 内的数据路径相对该配置文件目录解析）：

```bash
# 场景 A：任意工作目录下指定包内脚本与配置
python /path/to/copied/plots/10_plot_tpt_directional_curvature.py \
  --config /path/to/copied/plots/plot_config.yaml \
  --output-dir /path/to/redrawn

# 场景 B：进入可搬移 plots/ 目录编辑 plot_config.yaml 后原地重绘
cd /path/to/copied/plots
python 10_plot_tpt_directional_curvature.py --config plot_config.yaml --output-dir .
```
