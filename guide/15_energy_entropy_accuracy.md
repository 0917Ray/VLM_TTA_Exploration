# 15. Energy 与 Entropy 与 Zero-Shot 准确率的关系

固定 OpenAI CLIP 预训练参数（`RN50` 与 `ViT-B/16`），在标准中心裁剪原图上执行 Pure CLIP Zero-Shot 推理，逐样本计算原始 Energy、数据集内 Min-Max 归一化的 **Normalized Energy**、原始自然对数 **Entropy**、按候选类数对数归一化的 **Normalized Entropy** 以及 Zero-Shot 预测正误；随后按指定分块区间宽度（默认 `0.1`）统计各区间内的样本数与平均 Zero-Shot Top-1 准确率，并为每项分箱指标自动生成 **3 张独立柱状图**与可搬移重绘包。

开始前请先完成 [准备工作](0_preparation.md)，确认 Conda 环境 `clip`、数据集（`data/raw/`）与本地权重（`models/RN50.pt`、`models/ViT-B-16.pt`）均已就绪。下文所有命令如无特别说明，均在**仓库根目录**、已执行 `conda activate clip` 的终端中运行。输出目录分层、`png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则遵循 [统一输出目录规范](output_layout.md)。

## 1. 数学定义与分箱统计协议

### 1.1 逐样本测量定义

对当前数据集的第 $i$ 张原始测试图像（总样本数记为 $N$），使用标准 CLIP 评测预处理（`Resize(224, BICUBIC) -> CenterCrop(224) -> Normalize`），在候选类别集合 $\{1,\dots,K\}$ 上前向计算带 `exp(logit_scale)` 的类别 logits $z_i \in \mathbb{R}^K$（`imagenet-a` 与 `imagenet-r` 为各自 200 个有效候选类，`imagenetv2` 与 `imagenet-sketch` 为全部 1,000 类）。CLIP 图像编码器与文本编码器均在 `float32`、关闭 AMP 且 `torch.inference_mode()` 下推理；以下全部标量指标均转为 `float64` 计算：

1. **原始 Energy（Raw Energy）**：
   $$E_i = -\tau \log \sum_{c=1}^{K} \exp(z_{i,c} / \tau)$$
   其中温度参数 $\tau > 0$ 默认取 `1.0`（仅作用于 Energy，不影响预测类别与 Entropy）。
2. **归一化 Energy（Normalized Energy）**：
   在当前任务的全部样本 $\{1,\dots,N\}$ 内执行 Min-Max 线性归一化，将取值映射到 $[0, 1]$：
   $$\widetilde{E}_i = \frac{E_i - E_{\min}}{E_{\max} - E_{\min}} \in [0, 1], \qquad E_{\min} = \min_{1 \le j \le N} E_j,\quad E_{\max} = \max_{1 \le j \le N} E_j.$$
   若极端退化情形下 $E_{\max} = E_{\min}$（如常数输入或单样本），则 $\widetilde{E}_i$ 记为 `null`（`normalized_energy_undefined_reason: "constant_energy"`），不在分箱中伪造 `0`。
3. **原始自然对数熵（Entropy）**：
   令预测概率分布 $p_i = \operatorname{softmax}(z_i)$，采用自然对数（单位 `nat`，约定 $0 \ln 0 = 0$）：
   $$H_i = -\sum_{c=1}^{K} p_{i,c} \ln p_{i,c} \in [0, \ln K].$$
   当 $K=200$ 时理论上界 $\ln 200 \approx 5.2983$；当 $K=1000$ 时理论上界 $\ln 1000 \approx 6.9078$。
4. **归一化熵（Normalized Entropy）**：
   按候选类别数理论最大熵 $\ln K$ 归一化至 $[0, 1]$：
   $$\widetilde{H}_i = \frac{H_i}{\ln K} \in [0, 1].$$
5. **Zero-Shot Top-1 正确性**：
   取 $\hat{y}_i = \operatorname{arg\,max}_{c} z_{i,c}$ 映射回全局 ImageNet 类别编号，与真实标签 $y_i$ 比较得到布尔值 `zero_shot_correct`。

### 1.2 区间划分与边界规则

给定区间分块宽度 $\Delta \in (0, 1]$（默认 `0.1`，采用十进制精确边界计算以避免二进制浮点累积误差）：

- **`normalized_energy` 与 `normalized_entropy`（值域 $[0, 1]$）**：共 $M = \lceil 1 / \Delta \rceil$ 个区间。当 $\Delta = 0.1$ 时固定为 10 个等宽区间：`[0.0, 0.1), [0.1, 0.2), ..., [0.8, 0.9), [0.9, 1.0]`；若 $\Delta$ 不能整除 `1.0`（如 `0.3`），最末区间右端点截断在 `1.0`（`[0.9, 1.0]`）。
- **`entropy`（值域 $[0, \ln K]$）**：共 $M = \lceil (\ln K) / \Delta \rceil$ 个等宽区间，上界自适应向上取整到 $\Delta$ 的整数倍（$\Delta=0.1$ 时：200 类数据集为 53 个区间 `[0.0, 0.1) ... [5.2, 5.3]`；1,000 类数据集为 70 个区间 `[0.0, 0.1) ... [6.9, 7.0]`）。
- **开闭约定与空区间处理**：前 $M-1$ 个区间严格采用**左闭右开** $[a_b, a_{b+1})$（因此边界值 `0.1` 落入 `[0.1, 0.2)`），最后一个区间采用**双侧闭区间** $[a_{M-1}, a_M]$（保证最大值 `1.0` 落入最末区间）。若某区间样本数 $n_b = 0$，保留该区间行并将 `accuracy` 与 `accuracy_percent` 记为 `null`（CSV 为空字符串），严格区分“非空区间但准确率为 `0.0%`”与“无样本空区间”。

### 1.3 每个指标生成的 3 张独立单图

遵循低饱和度科研柱状图规范（完整 `2.5 pt` 闭合坐标轴框、半透明填充 + 高不透明度描边、横向虚线主次网格、零基线、不使用双 Y 轴拼接），每个启用的分箱指标（默认 `normalized_energy`、`entropy`、`normalized_entropy` 三项，共 $3 \times 3 = 9$ 张图）各自输出：

1. `<metric>_accuracy.{png,pdf}`：各区间样本的 Zero-Shot Top-1 平均准确率柱状图（柱顶标注准确率百分比，虚线标出全集整体 Zero-Shot 准确率）。
2. `<metric>_sample_count.{png,pdf}`：各区间落入的样本数分布柱状图（柱顶标注样本数）。
3. `<metric>_accuracy_with_counts.{png,pdf}`：各区间 Zero-Shot 平均准确率柱状图，并在每个柱子内部（矮柱自动上移防重叠）标注该区间对应的样本数。

## 2. 环境与入口检查

工作流入口：[评测配置](../configs/evaluation/15_energy_entropy_accuracy.yaml) → [评测脚本](../scripts/15_evaluate_energy_entropy_accuracy.py) → `runs/15_energy_entropy_accuracy/`；绘图与重绘入口：[可视化配置](../configs/visualization/15_energy_entropy_accuracy.yaml) → [独立绘图脚本](../scripts/15_plot_energy_entropy_accuracy.py)。

在仓库根目录检查解释器、依赖与命令行参数：

```bash
conda activate clip
which python
python -c "import torch, clip, matplotlib, numpy, yaml; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
python scripts/15_evaluate_energy_entropy_accuracy.py --help
python scripts/15_plot_energy_entropy_accuracy.py --help
```

成功判据：`which python` 指向 `.../envs/clip/bin/python`，核心依赖正常导入，两个入口均完整打印支持的 CLI 参数说明。配置优先级固定为：**脚本内置默认值 < YAML 配置文件 < 显式传入的 CLI 参数**（CLI 覆盖不会修改原 YAML 文件）。

## 3. 小规模验证（Smoke test）

先运行单元测试，校验能量/熵公式、Min-Max 归一化退化保护、十进制精确分箱边界、多卡队列互斥与跨目录独立重绘包：

```bash
python -m unittest discover -s tests -p 'test_15_energy_entropy_accuracy.py' -v
```

再使用专用小规模配置 [smoke_test/15_energy_entropy_accuracy.yaml](../smoke_test/15_energy_entropy_accuracy.yaml) 运行真实 CLIP 权重端到端验证（`2 数据集 (imagenet-a, imagenet-r) × 1 模型 (ViT-B/16) × 2 种分块大小 (0.1, 0.2) = 4` 个任务，每任务限制前 `12` 张图像，默认在 `cuda:0, cuda:1` 两张卡上动态并发）：

```bash
python scripts/15_evaluate_energy_entropy_accuracy.py \
  --config smoke_test/15_energy_entropy_accuracy.yaml
```

若当前机器仅有 1 张可用 GPU（或需在 CPU 上验证），显式覆盖 `--devices`：

```bash
python scripts/15_evaluate_energy_entropy_accuracy.py \
  --config smoke_test/15_energy_entropy_accuracy.yaml \
  --devices cuda:0
```

成功判据：

- 终端依次打印 4 个任务的 `[SUCCESS]`，最终输出 `All 4 tasks completed`；
- `smoke_test/outputs/15_energy_entropy_accuracy/idea_smoke/run_<时间戳>/metadata/COMPLETED.json` 生成且 `"status": "complete"`；
- 每个任务的 `plots/png/` 与 `plots/pdf/` 各包含 9 个同名图像文件（3 项指标 × 3 类柱状图）。

> 注意：Smoke test 使用 `--limit 12` 截断样本，Min-Max 归一化与区间准确率仅用于验证执行链路和输出格式，不可作为正式实验结论引用。

## 4. 正式评测与多卡 / 多区间任务调度

### 4.1 默认四数据集 × 双模型全量运行（区间宽度 `0.1`）

仓库检入的 [configs/evaluation/15_energy_entropy_accuracy.yaml](../configs/evaluation/15_energy_entropy_accuracy.yaml) 默认启用全部 4 个 ImageNet 变体、2 个 CLIP 模型（`RN50`、`ViT-B/16`）、区间宽度 `bin_sizes: [0.1]` 与 4 张 GPU（`cuda:0`–`cuda:3`），共切分为 $4 \times 2 \times 1 \times 1 = 8$ 个独立子进程任务；`run_name: null` 每次启动自动生成唯一 `run_<时间戳>/` 目录：

```bash
python scripts/15_evaluate_energy_entropy_accuracy.py \
  --config configs/evaluation/15_energy_entropy_accuracy.yaml
```

### 4.2 扫描多种分块区间大小与指定 GPU 调度

任务按 **`dataset × model × bin_size × seed`** 切分。配置多张 GPU 时，调度器为每张 GPU 启动一个独立工作槽位并配合基于物理 GPU UUID 的跨进程文件锁：每张 GPU 同一时刻严格只执行 1 个子进程任务（子进程内通过 `CUDA_VISIBLE_DEVICES` 隔离可见设备），任务完成后立即落盘指标与图表，并从共享队列领取下一个待跑任务。

以下为常用按需覆盖示例（不同实验变体作为独立命令按需选用）：

```bash
# 示例 A：同时切分 0.05、0.1、0.2 三种分块区间（4 数据集 × 2 模型 × 3 区间 = 24 个任务），指定 2 张 GPU 并行
python scripts/15_evaluate_energy_entropy_accuracy.py \
  --config configs/evaluation/15_energy_entropy_accuracy.yaml \
  --bin-sizes 0.05 0.1 0.2 \
  --devices cuda:0 cuda:1 \
  --run-name sweep_bins_0p05_0p1_0p2
```

```bash
# 示例 B：单张 GPU 仅评测 ImageNet-A 与 ImageNet-R 上的 ViT-B/16（默认区间 0.1）
python scripts/15_evaluate_energy_entropy_accuracy.py \
  --config configs/evaluation/15_energy_entropy_accuracy.yaml \
  --datasets imagenet-a imagenet-r \
  --models ViT-B/16 \
  --devices cuda:0 \
  --run-name a_r_vit_bin0p1
```

```bash
# 示例 C：修改 Energy 温度 tau=2.0，且跳过自动出图（后续按需单独调用绘图脚本）
python scripts/15_evaluate_energy_entropy_accuracy.py \
  --config configs/evaluation/15_energy_entropy_accuracy.yaml \
  --tau 2.0 --no-plot \
  --run-name full_tau2_noplot
```

> 若显式传入 `--run-name <固定名称>`，遇到同名目录已存在时脚本会在启动前报错拒绝覆盖，重跑请更换 `--run-name` 或省略该参数以使用自动时间戳。

## 5. 输出目录结构与结果检查

设实际运行目录为 `RUN_DIR="runs/15_energy_entropy_accuracy/idea_energy_entropy_bins/run_<id>"`（`<model_slug>` 为 `rn50` 或 `vit-b-16`，`<bin_slug>` 如 `0p1`、`0p05`、`0p2`）：

```text
runs/15_energy_entropy_accuracy/idea_energy_entropy_bins/run_<id>/
├── metadata/
│   ├── resolved_config.yaml                  # 生效参数、数学定义、调度说明与脚本 SHA256
│   ├── plot_config.yaml                      # 启用绘图时的可视化配置快照
│   ├── task_plan.json                        # 计划任务全集
│   ├── task_results.json                     # 随已完成任务增量刷新的结果列表
│   ├── RUN_STATUS.json                       # 运行状态（running / complete / failed）与完成进度
│   └── COMPLETED.json                        # 全部任务及绘图成功后生成（失败则为 FAILED.json）
├── logs/
│   └── run.log                               # 运行级调度与告警日志
├── <dataset>/<model_slug>/bin_<bin_slug>/
│   ├── metadata/combination.json             # 当前参数组合身份索引
│   ├── seed_<seed>/
│   │   ├── metadata/
│   │   │   ├── task_config.json
│   │   │   ├── task_result.json
│   │   │   ├── COMPUTE_COMPLETED.json        # 逐样本测量与分箱统计已落盘
│   │   │   ├── PLOTS_COMPLETED.json          # 图包导出成功（若仅绘图失败则为 PLOTS_FAILED.json）
│   │   │   └── COMPLETED.json                # 当前任务全部完成标记
│   │   ├── logs/worker.log                   # 子进程推理与第三方库诊断日志
│   │   ├── predictions/
│   │   │   └── sample_metrics.{jsonl,json,csv} # 逐样本 Energy、Normalized Energy、Entropy、Normalized Entropy、预测正误与所属区间
│   │   ├── metrics/
│   │   │   ├── results.{json,csv,md}         # 当前任务整体 Zero-Shot 准确率与各指标均值/总体标准差（ddof=0）
│   │   │   └── bin_results.{json,csv,md}     # 当前任务全部区间的样本数、正确数与平均准确率表
│   │   └── plots/
│   │       ├── chart_data.csv                # 完整浮点精度的分箱绘图数据快照
│   │       ├── plot_config.yaml              # 相对路径可编辑样式配置
│   │       ├── plot_metadata.json            # 副标题、整体准确率与源表追踪元数据
│   │       ├── plot_energy_entropy_accuracy.py # 零仓库依赖的自包含重绘脚本
│   │       ├── manifest.json                 # 导出文件清单与分箱汇总核对
│   │       ├── png/{normalized_energy,entropy,normalized_entropy}_{accuracy,sample_count,accuracy_with_counts}.png
│   │       └── pdf/{normalized_energy,entropy,normalized_entropy}_{accuracy,sample_count,accuracy_with_counts}.pdf
│   └── summary/metrics/
│       ├── results.{json,csv,md}
│       ├── average_results.{json,csv,md}
│       ├── bin_results.{json,csv,md}
│       └── average_bin_results.{json,csv,md}
└── summary/
    ├── metadata/COMPLETED.json
    ├── reports/summary.md                    # 汇总说明与指标表索引链接
    ├── metrics/
    │   ├── results.{json,csv,md}             # 全部任务整体统计表
    │   ├── average_results.{json,csv,md}     # 按 (dataset, model, bin_size, tau) 对齐的跨 seed 汇总表
    │   ├── bin_results.{json,csv,md}         # 全部任务的完整区间统计表
    │   └── average_bin_results.{json,csv,md} # 各区间样本数与准确率的跨 seed 汇总（seed_std_ddof=1，单 seed 为 null）
    └── by_dataset/<dataset>/seed_<seed>/metrics/
        ├── results.{json,csv,md}             # 任务运行期间持续增量刷新
        └── bin_results.{json,csv,md}
```

运行完成后，可通过以下命令快速检查完成标记、整体准确率与各区间统计：

```bash
RUN_DIR="runs/15_energy_entropy_accuracy/idea_energy_entropy_bins/run_<替换为实际ID>"
cat "$RUN_DIR/metadata/COMPLETED.json"
cat "$RUN_DIR/summary/metrics/average_results.md"
head -n 25 "$RUN_DIR/imagenet-a/vit-b-16/bin_0p1/seed_42/metrics/bin_results.md"
```

## 6. 无需模型与数据集的独立重绘

重绘过程只读取已保存的 `chart_data.csv`（或 `metrics/bin_results.csv`）与样式 YAML，不加载 CLIP 权重、不读取图像数据，也不需要 GPU。设 `TASK_DIR="$RUN_DIR/imagenet-a/vit-b-16/bin_0p1/seed_42"`：

1. **调整单个任务图包样式并原位或另存重绘**：
   可编辑 `$TASK_DIR/plots/plot_config.yaml`（例如修改 `colors.normalized_energy`、`bars.face_alpha`、`count_labels.format`、`reference_line.enabled` 或 `figure.figsize`），随后在任意工作目录下直接调用图包内的独立脚本（携带整个 `plots/` 目录搬移至其他机器同样适用）：
   ```bash
   # 原位覆盖更新当前 plots/png/ 与 plots/pdf/
   python "$TASK_DIR/plots/plot_energy_entropy_accuracy.py"

   # 或输出到独立验证目录而不改动原图包图片
   python "$TASK_DIR/plots/plot_energy_entropy_accuracy.py" \
     --output-dir smoke_test/outputs/15_replot_check
   ```
2. **统一修改仓库可视化配置并批量刷新整次运行的所有已完成任务图包**：
   ```bash
   python scripts/15_plot_energy_entropy_accuracy.py \
     --run-dir "$RUN_DIR" \
     --config configs/visualization/15_energy_entropy_accuracy.yaml
   ```
3. **对启用 `--no-plot` 或绘图中断的任务单独补齐图包**：
   若某任务已生成 `metadata/COMPUTE_COMPLETED.json` 但未生成图表（或存在 `PLOTS_FAILED.json`），可直接从 `metrics/bin_results.csv` 构建完整重绘包：
   ```bash
   python scripts/15_plot_energy_entropy_accuracy.py \
     --data "$TASK_DIR/metrics/bin_results.csv" \
     --config configs/visualization/15_energy_entropy_accuracy.yaml \
     --output-dir "$TASK_DIR/plots"
   ```

## 7. 常见问题排查

- **报错 `Missing required inputs`**：核对 `models/RN50.pt`、`models/ViT-B-16.pt` 及 `data/raw/<dataset>/` 是否已按 [准备工作](0_preparation.md) 解压就位（注意 `data/raw/imagenetv2/` 下须直接为 `0`–`999` 子目录，不能多套一层归档目录）。若仅下载了单个模型权重，通过 `--models ViT-B/16` 限定模型范围。
- **报错 `Invalid device cuda:X` 或单卡机器运行默认四卡配置失败**：默认 YAML 配置了 `cuda:0`–`cuda:3`；请先通过 `nvidia-smi -L` 确认可见 GPU 数量，并用 `--devices cuda:0` 显式覆盖。
- **报错 `FileExistsError`**：固定 `--run-name` 对应的输出目录已存在；更换新的 `--run-name` 或移除该参数让脚本自动分配时间戳目录。
- **运行中途终止后如何区分有效结果**：检查 `metadata/RUN_STATUS.json`；仅有包含任务级 `metadata/COMPLETED.json`（或计算阶段 `COMPUTE_COMPLETED.json`）的任务子目录代表完整数据集统计，未完成任务的目录不可作为全集归一化结果使用。
