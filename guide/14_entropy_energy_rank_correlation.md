# 14. Entropy 与 Energy 的增广视图排序相关性

固定 zero-shot CLIP 参数，对每张原图构造包含标准原图与随机增广视图的集合，比较集合内部逐视图预测熵（Entropy）与能量（Energy）从小到大的排序一致性，为每张原图计算一个 Kendall tau-b 与一个 Spearman rho 并输出逐任务统计表和分布直方图。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录执行（切换目录时显式写出 `cd`）。

输出层级、`png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 环境、输入与入口检查

工作流入口：[评测配置](../configs/evaluation/14_entropy_energy_rank_correlation.yaml) → [评测脚本](../scripts/14_evaluate_entropy_energy_rank_correlation.py) → `runs/14_entropy_energy_rank_correlation/`；独立绘图与部分汇总入口：[单任务分布图配置](../configs/visualization/14_entropy_energy_rank_correlation.yaml)、[单任务绘图脚本](../scripts/14_plot_entropy_energy_rank_correlation.py)、[提前终止汇总脚本](../scripts/14_summarize_partial_rank_correlation.py)、[汇总柱状图配置](../configs/visualization/14_rank_correlation_summary.yaml) 与 [汇总柱状图脚本](../scripts/14_plot_rank_correlation_summary.py)。

本实验依赖 `scipy>=1.9` 计算带并列校正的秩相关系数。若复用已有 `clip` 环境，先确认或补齐依赖并检查 CLI 入口：

```bash
python -m pip install --no-build-isolation -r requirements.txt
python -c "import sys, torch, scipy, clip, matplotlib; print(sys.executable); print(scipy.__version__); print(torch.cuda.device_count())"
python scripts/14_evaluate_entropy_energy_rank_correlation.py --help
```

仓库检入的正式配置默认同时启用 **`RN50` 与 `ViT-B/16` 两个模型**、四个 ImageNet 变体与 4 张可见 GPU，因此启动前需确保 `models/RN50.pt` 与 `models/ViT-B-16.pt` 均已就绪（若仅跑单模型，可通过 `--models ViT-B/16` 覆盖）。ImageNet-A/R 使用各自的 200 个候选类别，ImageNet-V2/Sketch 使用 1,000 类。配置和 CLI 中的相对路径均以仓库根目录为基准。

## 2. 测量定义

`views`（如 `[16, 32, 64]`）定义每张图像的视图集合总大小（要求整数 $\ge 2$）：视图 `0` 固定为标准 CLIP Resize / CenterCrop / Normalize 原图视图，其余 `views - 1` 个视图使用 RandomResizedCrop + RandomHorizontalFlip + Normalize 随机增广；不做低熵筛选、不更新参数，全部 `views` 个视图共同参与排序。不同 `views` 取值作为独立任务重新采样，集合间不构成嵌套子集。

令 $z_{vc}$ 为第 $v$ 个视图在第 $c$ 个候选类别上带 `exp(logit_scale)` 的 CLIP logits：

$$
p_{vc}=\operatorname{softmax}(z_v)_c,\qquad
H_v=-\sum_{c=1}^K p_{vc}\ln p_{vc},\qquad
E_v=-\tau\log\sum_{c=1}^K\exp(z_{vc}/\tau).
$$

`tau` 为有限正实数（默认 `1.0`），仅作用于 Energy（采用带外部乘数 $\tau$ 的标准能量定义；正的外部乘数不改变同一集合内的大小顺序，而指数内的 $1/\tau$ 改变类别加权）。熵使用自然对数并约定 $0\ln 0=0$。CLIP 图像与文本前向均在 `float32`、关闭 AMP 且 `torch.inference_mode()` 下执行；$H_v$、$E_v$ 及名次计算统一使用 `float64`。

在单张原图的视图集合内，分别按升序为每个视图计算预测熵名次与能量名次（完全相等的分数采用平均名次 `method='average'`），并**在同一视图成对的两个名次向量之间**计算 Kendall tau-b（含并列校正 `variant='b'`）和 Spearman rho（注意：不能对排序后的视图索引排列 `entropy_order` 与 `energy_order` 直接求相关，否则配对关系错误；保存的两套升序索引采用 `kind='stable'` 稳定排序，仅用于审计）。

两个相关系数取值范围均为 $[-1, 1]$。若某张图像的集合内所有视图的 $H_v$ 完全相同或 $E_v$ 完全相同，则两个相关系数均未定义，JSON 记为 `null`、CSV 留空，并记录 `undefined_reason: "constant_entropy_or_energy"`。任务统计与直方图仅纳入有效图像，同时报告 `valid_count` 与 `invalid_count`（若全部未定义，仍输出两张标注 `valid = 0 / N` 的空直方图）。

每个任务绘制 Kendall tau-b 与 Spearman rho 在整个数据集上的分布直方图各一张，横轴范围 $[-1, 1]$，纵轴为原图数量（`Number of original images`）。单任务内的均值与标准差以有效原图为单位，标准差采用**总体标准差 `ddof=0`**，并在图内标注 `mean`、`std` 与 `valid / total`。

## 3. 小规模验证（Smoke test）

先运行单元测试与专用小规模配置（`smoke_test/14_rank_correlation.yaml` 设置 `2 数据集 × 2 seeds × 2 视图集合大小 (4, 8) × 1 模型 (ViT-B/16) = 8` 个任务，每任务取前 3 张原图，`devices: [cuda:0, cuda:1]`，且 `run_name: null` 自动输出到 `smoke_test/outputs/14_entropy_energy_rank_correlation/run_<时间戳>/`）：

```bash
python -m unittest discover -s tests -p 'test_14_entropy_energy_rank_correlation.py' -v
python scripts/14_evaluate_entropy_energy_rank_correlation.py \
  --config smoke_test/14_rank_correlation.yaml
```

只有 1 张可用 GPU 时，显式覆盖 `--devices cuda:0`（调试也可传 `--devices cpu`）：

```bash
python scripts/14_evaluate_entropy_energy_rank_correlation.py \
  --config smoke_test/14_rank_correlation.yaml --devices cuda:0 --num-workers 0
```

预期终端输出 `All 8 tasks completed`，运行级 `metadata/COMPLETED.json` 生成，且每个任务目录均包含两张分布图的 PNG 与 PDF。小样本分数仅验证执行流程，不代表完整数据集结论。

## 4. 正式运行与调度

仓库检入的 `configs/evaluation/14_entropy_energy_rank_correlation.yaml` 设定如下：

- 输出与标识：`output_root: runs/14_entropy_energy_rank_correlation`、`idea: rank_correlation`、`run_name: FULL`，输出目录为 `runs/14_entropy_energy_rank_correlation/idea_rank_correlation/run_FULL/`。
  > **注意**：不同于 `smoke_test/14_rank_correlation.yaml`（`run_name: null` 自动生成时间戳目录），正式 YAML 将 `run_name` 固定为 `FULL`。再次启动正式运行或通过 CLI 覆盖参数时，必须传入新的 `--run-name <new_name>`（或在 YAML 中将 `run_name` 改为 `null`），否则遇到已有 `run_FULL` 目录会触发 `FileExistsError` 拒绝覆盖。
- 默认网格与任务总数：`datasets` 为全部 4 个变体（`imagenetv2`、`imagenet-a`、`imagenet-r`、`imagenet-sketch`），`models: [RN50, ViT-B/16]`（**双模型同时启用**），`seeds: [42, 66, 123]`（3 个 seed），`views: [16, 32, 64]`（3 种集合大小），`devices: [cuda:0, cuda:1, cuda:2, cuda:3]`（4 张 GPU），共切分为 **$4\times 3\times 3\times 2 = 72$ 个独立任务**。

按默认四卡配置运行全部 72 个任务：

```bash
python scripts/14_evaluate_entropy_energy_rank_correlation.py \
  --config configs/evaluation/14_entropy_energy_rank_correlation.yaml
```

**单卡运行或按需覆盖模型 / 数据集 / 温度**：只有单张 GPU 时附加 `--devices cuda:0` 并指定新的 `--run-name`；若只需评测单个模型或自定义温度/集合大小，可通过 CLI 直接覆盖（优先级：内置默认值 < YAML < 显式 CLI，CLI 不修改 YAML）：

```bash
# 单卡运行正式网格（更换新 run_name）
python scripts/14_evaluate_entropy_energy_rank_correlation.py \
  --config configs/evaluation/14_entropy_energy_rank_correlation.yaml \
  --devices cuda:0 --run-name FULL_1gpu

# 自定义单模型、双数据集、温度 tau=2.0 与分块大小
python scripts/14_evaluate_entropy_energy_rank_correlation.py \
  --config configs/evaluation/14_entropy_energy_rank_correlation.yaml \
  --datasets imagenet-a imagenet-r --models ViT-B/16 \
  --seeds 42 123 2026 --views 8 32 64 \
  --devices cuda:0 cuda:1 --tau 2.0 \
  --inference-batch-size 16 --num-workers 2 --run-name a_r_vit_tau2
```

每张配置的 GPU 同一时刻只运行一个子进程任务，空闲后从共享队列领取下一项；本脚本沿用实验 12/13 的物理 GPU UUID 文件锁，防止这些评测入口之间重复占卡。`--inference-batch-size`（默认 32）控制单张原图的视图分块前向大小以限制显存，`--num-workers` 控制每个任务各自的数据加载进程数，`--limit` 限制原图数，`--no-plot` 关闭自动绘图。每个任务独立重置 Python、NumPy、Torch 与 DataLoader worker 的随机种子并固定 `cudnn.deterministic=True`、`cudnn.benchmark=False`。

## 5. 逐任务结果与最终汇总

正式运行输出结构如下（`<model_slug>` 对应 `rn50` 或 `vit-b-16`）：

```text
runs/14_entropy_energy_rank_correlation/idea_rank_correlation/run_<id>/
├── metadata/
│   ├── resolved_config.yaml                  # 生效参数、公式定义、精度约定与代码 SHA256
│   ├── plot_config.yaml                      # 启用绘图时的绘图配置快照
│   ├── task_plan.json                        # 全部计划任务
│   ├── task_results.json                     # 每完成一个任务即时刷新
│   ├── RUN_STATUS.json                       # 运行状态（running / complete / failed）与任务进度
│   └── COMPLETED.json                        # 全部任务成功后写入（失败则为 FAILED.json）
├── <dataset>/views_<V>/<model_slug>/
│   ├── seed_<seed>/
│   │   ├── metadata/
│   │   │   ├── task_config.json
│   │   │   ├── task_result.json
│   │   │   ├── COMPUTE_COMPLETED.json
│   │   │   ├── PLOTS_COMPLETED.json          # 启用绘图时生成（失败则为 PLOTS_FAILED.json）
│   │   │   └── COMPLETED.json                # 本任务计算与已启用绘图均完成
│   │   ├── logs/worker.log
│   │   ├── predictions/view_metrics.jsonl
│   │   ├── metrics/
│   │   │   ├── sample_scores.{json,csv,md}
│   │   │   └── results.{json,csv,md}
│   │   └── plots/
│   │       ├── sample_scores.csv
│   │       ├── plot_config.yaml
│   │       ├── plot_metadata.json
│   │       ├── plot_rank_correlation.py
│   │       ├── manifest.json
│   │       ├── png/{kendall_tau,spearman_rho}_distribution.png
│   │       └── pdf/{kendall_tau,spearman_rho}_distribution.pdf
│   └── summary/metrics/
│       ├── results.{json,csv,md}
│       └── average_results.{json,csv,md}
└── summary/
    ├── metadata/COMPLETED.json
    └── metrics/
        ├── results.{json,csv,md}
        └── average_results.{json,csv,md}
```

- **逐图与单任务表**：`view_metrics.jsonl` 每行保存一张原图的 `entropy`、`energy` 逐视图数组（下标 `0` 固定为原图）、两套稳定升序视图索引（`entropy_order`、`energy_order`）、两套平均名次（`entropy_ranks`、`energy_ranks`）及两个相关系数；`sample_scores.*` 仅保留每张原图的两个相关系数与 `undefined_reason`；`results.*` 汇总单任务的 `mean`、`std`（`std_ddof: 0`）、`valid_count` 与 `invalid_count`。
- **跨 seed 汇总口径（`average_results.*`）**：仅在全部计划任务完成后生成，按 `(dataset, model, views, tau, metric)` 严格区分，不跨模型、数据集或集合大小混合平均。其中 `mean_across_seeds` 与 `std_across_seeds` 分别为各 seed 原图均值与原图总体标准差的跨 seed 均值；`mean_seed_std` 与 `std_seed_std` 分别为这两项统计量在 seed 之间的**样本标准差（`seed_std_ddof: 1`）**，仅单个有效 seed 时为 `null`。

将实际运行目录赋给 `RUN_DIR` 后可随时查看执行状态与汇总表：

```bash
cat "$RUN_DIR/metadata/RUN_STATUS.json"
cat "$RUN_DIR/metadata/task_results.json"
cat "$RUN_DIR/summary/metrics/average_results.md"
```

任一任务失败后停止派发新任务，等待已启动任务退出，保留已完成任务结果并写入任务级与运行级 `metadata/FAILED.json`（错误详情见失败任务的 `logs/worker.log`）；若计算完成而绘图报错，则保留 `COMPUTE_COMPLETED.json` 并写入 `PLOTS_FAILED.json`。

## 6. 无需模型的独立重绘

重绘无需 GPU、CLIP 权重或原始图像。设 `TASK_DIR` 为实际任务的 `seed_<seed>` 目录，`TASK_PLOTS="$TASK_DIR/plots"`：

1. **原位重绘已有 `plots/` 图包**（可先修改 `$TASK_PLOTS/plot_config.yaml` 中的 `bins`、`figsize`、`color`、`alpha`、`edge_alpha`、`edge_width`、`spine_width`、`title` 等参数；`--bundle` 支持相对当前工作目录的路径或绝对路径）：
   ```bash
   python scripts/14_plot_entropy_energy_rank_correlation.py --bundle "$TASK_PLOTS"
   ```
2. **批量统一刷新整次运行全部已完成任务的分布图包**：修改仓库绘图配置后，可通过 `--run-dir` 一次性更新某个运行目录下所有已完成任务的 `plots/` 图包与 PNG/PDF：
   ```bash
   python scripts/14_plot_entropy_energy_rank_correlation.py \
     --run-dir "$RUN_DIR" \
     --config configs/visualization/14_entropy_energy_rank_correlation.yaml
   ```
3. **搬移图包后跨目录独立重绘**：将整个 `plots/` 目录复制到任意机器或目录后，在**任意工作目录**下直接调用包内 `plot_rank_correlation.py` 并通过 `--bundle` 指向该图包目录（仅依赖 `numpy`、`matplotlib`、`pyyaml`，无需原仓库或 `scipy`/`torch`）：
   ```bash
   python /path/to/copied_plots/plot_rank_correlation.py --bundle /path/to/copied_plots
   ```
4. **从 `sample_scores.csv` 重建缺失图包**：若任务已完成计算（存在 `COMPUTE_COMPLETED.json`）但 `plots/` 尚未生成完整，在仓库根目录运行（若在其他工作目录运行，将 `--config` 改为绝对路径）：
   ```bash
   python scripts/14_plot_entropy_energy_rank_correlation.py \
     --scores "$TASK_DIR/metrics/sample_scores.csv" \
     --config configs/visualization/14_entropy_energy_rank_correlation.yaml \
     --output-dir "$TASK_DIR/plots" --title 'Entropy / Energy view-ranking agreement'
   ```

重绘生成的 `manifest.json` 内统计值与任务 `metrics/results.json` 完全一致；手动重绘不会自动将已标记失败的整次运行改写为 `COMPLETED.json`。

## 7. 提前终止后按 Views 数与按数据集汇总已完成任务

当大规模网格运行提前停止时，使用 `scripts/14_summarize_partial_rank_correlation.py` 在不加载模型、不改动原运行目录的前提下，仅采纳具备任务级 `metadata/COMPLETED.json` 的完整任务（自动跳过中断任务的部分 `view_metrics.jsonl`），同时生成全局、**按 `views` 数分项（`by_views/views_<V>/`）**与**按数据集分项（`by_dataset/<dataset>/`）**的汇总表、可读报告与分组对比图包：

```bash
RUN_DIR="runs/14_entropy_energy_rank_correlation/idea_rank_correlation/run_FULL"
python scripts/14_summarize_partial_rank_correlation.py \
  --run-dir "$RUN_DIR" \
  [--output-dir "$RUN_DIR/partial_summary_v2"] \
  [--plot-config configs/visualization/14_rank_correlation_summary.yaml] \
  [--no-plot]
```

默认输出至 `$RUN_DIR/partial_summary/`（目标目录已存在时拒绝覆盖，需通过 `--output-dir` 指定新目录），不会创建整次运行的 `COMPLETED.json` 或 `summary/`：

- `metadata/PARTIAL_SUMMARY.json`：记录 `status: "partial"`、计划/完成/未完成任务计数、各分项范围及所读源文件 SHA-256 未改动校验（`source_files_unchanged: true`）。
- `metrics/{task_status,results,average_results,available_seed_averages}.{json,csv,md}`：计划任务状态全表、已完成单任务统计、**配置中全部 seed 均齐备组合**的严格跨 seed 汇总表（`average_results.*`），以及包含部分完成 seed 组合并显式标注 `seed_completeness` / `missing_seeds` 的参考表（`available_seed_averages.*`）。
- `by_views/views_<V>/`：每个存在已完成任务的 `views` 数各自包含独立的 `metadata/PARTIAL_SUMMARY.json`、`metrics/`、`reports/summary.md` 与跨数据集 × 模型分组柱状图包 `plots/`。
- `by_dataset/<dataset>/`：每个存在已完成任务的数据集各自包含独立的 `metadata/PARTIAL_SUMMARY.json`（含 `dataset_complete` 标记）、`metrics/`、`reports/summary.md` 与跨 `views` × 模型分组柱状图包 `plots/`；零完成任务的数据集不创建空目录，仅在 `task_status.*` 与总报告中列出。
- 任意汇总图包（如 `$RUN_DIR/partial_summary/by_views/views_16/plots`）均可原位或搬移至任意目录后独立重绘：
  ```bash
  python "$RUN_DIR/partial_summary/by_views/views_16/plots/plot_rank_correlation_summary.py" \
    --bundle "$RUN_DIR/partial_summary/by_views/views_16/plots"
  ```
