# 1. Pure CLIP Zero-shot 评测

冻结 OpenAI CLIP，使用单提示模板 `a photo of a {}.` 评测分类准确率、真实标签排名分布与排序预测概率均值。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录运行（安装项目后命令别名 `clip-evaluate` 与 `python scripts/1_evaluate_clip_zeroshot.py` 参数完全相同）。

输出层级、图片 `png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 配置与评测协议

- 评测配置：[1_clip_zero_shot.yaml](../configs/evaluation/1_clip_zero_shot.yaml)
- 绘图配置：[1_clip_zero_shot_plots.yaml](../configs/visualization/1_clip_zero_shot_plots.yaml)

当前 YAML 默认运行 4 个数据集 × 2 个模型（`RN50`、`ViT-B/16`）× 3 个样本分组（`all`、`correct`、`incorrect`）共 **24 个任务**，使用 `seed: 42`、`top_k: 10`，轮询分配至 4 张 GPU（`cuda:0–3`），输出至 `runs/1_clip_zero_shot/idea_rank_distribution/run_<id>/`。配置优先级为 `内置默认值 < YAML < 显式 CLI`，相对路径按仓库根目录解析，CLI 覆盖不改写原 YAML。

| 参数 | 含义 |
| --- | --- |
| `data_root`、`model_root` | 数据集根目录（`data/raw`）、本地权重目录（`models`） |
| `class_index`、`class_names` | ImageNet 编号/WNID 映射表、提示词类别名称 JSON |
| `output_root`、`idea` | 输出根目录；`idea` 非空时追加 `idea_<name>/`，每次执行自动新建 `run_<id>/` |
| `datasets` | 支持 `imagenetv2`、`imagenet-a`、`imagenet-r`、`imagenet-sketch`（内置默认仅 `imagenet-a`） |
| `models` | 支持 `RN50`、`ViT-B/16` |
| `batch_size`、`num_workers` | 单任务批大小（YAML 为 `512`）与 DataLoader 进程数（YAML 为 `12`；排错时设 `0`） |
| `devices` | 设备列表（YAML 为 `cuda:0–3`）；每卡串行执行所分配任务，CPU 检查用 `--devices cpu` |
| `prompt_template` | 类别提示模板，必须包含 `{}` |
| `seeds` | 默认 `[42]`；Zero-shot 无随机增强，多 seed 数值一致，仅用于统一汇总格式 |
| `top_k` | 真实标签排名与预测概率的统计上限（默认 `10`），不得超过所选数据集候选类别数 |
| `plot_config` | 绘图 YAML 路径（CLI 为 `--plot-config`） |
| `limit`、`log_file` | 每数据集样本上限（`null` 表示全量）、运行日志基础文件名 |

**推理与任务划分**：

- 图像预处理采用 checkpoint 自带的 `preprocess`；ImageNet-A/R 仅在各自 200 个候选类别上计算 softmax，ImageNet-V2/Sketch 使用全部 1000 类。
- Logits 为 $100 \times \hat{f}_{\mathrm{img}} \hat{f}_{\mathrm{txt}}^\top$，转 `float32` 后做 softmax；预测概率按降序稳定排序（并列时按候选类别全局索引升序）。
- 每组 `模型 × 数据集` 拆分为 `all`、`correct`（Top-1 预测正确）、`incorrect`（Top-1 预测错误）3 个独立分组任务；3 个任务各自扫描同一输入范围（总推理量约为单遍扫描的 3 倍，`limit` 对三组均截取前 $N$ 个样本）。每个任务完成后立即写出该组表格与图表。

## 2. 指标与图表

设当前样本分组为 $G$，真实标签排名为 $r_x \in \{1,\dots,C\}$，单样本排序后的预测概率为 $p_{(1)}(x) \ge p_{(2)}(x) \ge \cdots \ge p_{(C)}(x)$。所有比例与均值均以该组样本数 $\lvert G\rvert$ 为分母：

| 图文件名（`png/` 与 `pdf/`） | 绘图 `metrics` 键 / CSV 列 | 定义 |
| --- | --- | --- |
| `true_label_rank` | `exact` / `exact_ratio` | 真实标签恰好排第 $m$ 名：$\#\{x\in G:r_x=m\}/\lvert G\rvert$ |
| `top_k_accuracy` | `cumulative` / `cumulative_ratio` | 真实标签位于前 $m$ 名：$\#\{x\in G:r_x\le m\}/\lvert G\rvert = \sum_{j=1}^{m}\text{exact\_ratio}_j$ |
| `mean_probability_by_rank` | `mean_probability` / `mean_probability` | 第 $m$ 大预测概率均值：$\mu_m=\sum_{x\in G}p_{(m)}(x)/\lvert G\rvert$ |
| `top_k_probability_sum` | `cumulative_probability` / `cumulative_mean_probability` | 前 $m$ 大预测概率均值累和：$S_m=\sum_{j=1}^{m}\mu_j$（不再除以 $m$） |

前两张图刻画真实标签覆盖率，后两张图刻画模型置信度分布（不同样本的第 $m$ 大概率可对应不同类别）。以两个样本排序概率 `[0.6, 0.3, 0.1]`（真实标签排第 1）和 `[0.5, 0.3, 0.2]`（真实标签排第 3）为例：

| 指标 | m=1 | m=2 | m=3 |
| --- | ---: | ---: | ---: |
| `exact_ratio` | 50% | 0% | 50% |
| `cumulative_ratio`（Top-m） | 50% | 50% | 100% |
| `mean_probability` | 55% | 30% | 15% |
| `cumulative_mean_probability` | 55% | 85% | 100% |

统计边界约定：

- 概率使用 `float64` 按样本逐一累加后除以 $\lvert G\rvert$，避免末尾不满批带来的权重偏差；截取前 $k$ 项后**不**重新归一化。
- 真实标签排在 `top_k` 之外的样本仍计入分母 $\lvert G\rvert$，并在 `outside_top_k_count` 中单独记录，因此前 $k$ 项 `exact_ratio` 之和可小于 100%。
- 分组性质：`correct` 组的精确第 1 名恒为 100%（累计各项恒为 100%）；`incorrect` 组的第 1 名恒为 0%，但其第 1 大预测概率均值仍可能较高；若某分组样本数为 0，Markdown 记 `N/A`、JSON 记 `null`、CSV 留空，不作 `0%` 处理。

## 3. 小规模验证（Smoke test）

使用单张 GPU、8 张样本验证模型推理、三类分组统计、图表生成及汇总索引：

```bash
python scripts/1_evaluate_clip_zeroshot.py \
  --config configs/evaluation/1_clip_zero_shot.yaml \
  --models ViT-B/16 --datasets imagenet-a \
  --devices cuda:0 --seeds 42 \
  --batch-size 4 --num-workers 0 --limit 8 \
  --idea smoke --output-root smoke_test/outputs/1_clip_zero_shot
```

成功判据（设生成目录为 `smoke_test/outputs/1_clip_zero_shot/idea_smoke/run_<id>/`）：

- 终端依次打印 3 个分组的 `[RESULT]`、最终 `[AVERAGE] ViT-B/16 imagenet-a: ...` 与 `[INFO] summary: ...`；
- 运行根目录生成 `metadata/COMPLETED.json`，三个分组目录 `imagenet-a/<all|correct|incorrect>/ViT-B-16/metadata/COMPLETED.json` 全部存在；
- 每个分组的 `plots/png/` 与 `plots/pdf/` 下各生成 4 张图，且 `summary/reports/overview.md` 链接可正常对应（8 张样本的数值仅验证流程，不代表正式精度）。

## 4. 正式评测

运行默认全量评测（4 数据集 × 2 模型）：

```bash
python scripts/1_evaluate_clip_zeroshot.py \
  --config configs/evaluation/1_clip_zero_shot.yaml
```

> **GPU 数量说明**：默认 YAML 启动时会校验 `cuda:0–3` 共 4 张 GPU。若在单卡或双卡机器上运行全量实验，显式追加 `--devices cuda:0`（或 `--devices cuda:0 cuda:1`）即可。

临时指定设备、模型/数据集子集并使用独立实验名：

```bash
python scripts/1_evaluate_clip_zeroshot.py \
  --config configs/evaluation/1_clip_zero_shot.yaml \
  --devices cuda:0 cuda:1 --models RN50 \
  --datasets imagenet-a imagenet-r --top-k 10 \
  --idea baseline_recheck
```

`idea: null` 时输出至 `<output_root>/run_<id>/`；非空时输出至 `<output_root>/idea_<name>/run_<id>/`，重跑不会覆盖历史 `run_<id>/`。整次运行以根目录出现 `metadata/COMPLETED.json` 为完成标志。

## 5. 输出结构与读取

```text
<output_root>/[idea_<name>/]run_<id>/
├── metadata/                                  # resolved_config.yaml、task_assignments.json、COMPLETED.json
├── logs/                                      # run_<timestamp>.log
├── <dataset>/<all|correct|incorrect>/<model>/ # 模型目录将 ViT-B/16 转为 ViT-B-16
│   ├── metadata/                              # COMPUTE_COMPLETED.json、PLOTS_COMPLETED.json、COMPLETED.json
│   ├── metrics/                               # rank_distribution.*、prediction_probability.*（all 另含 results.{json,csv}）
│   └── plots/                                 # 单任务独立重绘包 + png/、pdf/
├── task_<model>__<dataset>__<hash>/           # 按模型×数据集切分的组合级索引视图
│   ├── metadata/combination.json
│   └── summary/metrics/
└── summary/
    ├── metrics/                               # 全任务汇总表与跨 seed 统计
    ├── reports/overview.md                    # 按数据集/分组/模型组织的汇总导航表
    └── plots/                                 # 运行级独立重绘包（启用绘图时生成）
```

| 路径（相对 `run_<id>/`） | 内容与格式说明 |
| --- | --- |
| `summary/reports/overview.md` | 各数据集/分组/模型的样本数、标签前 $k$ 覆盖率、第 1 大平均概率、前 $k$ 项概率累和及跳转链接 |
| `summary/metrics/results.{json,csv}` | `all` 分组的样本数、正确数、Top-1 准确率（`0–1` 完整精度）与候选类别数；单模型对应记录另存于 `<dataset>/all/<model>/metrics/results.{json,csv}` |
| `summary/metrics/average_results.{json,csv,md}` | 按模型×数据集汇总跨 seed 均值、总体标准差（`pstdev`）、最值（Markdown 表格显示百分比，如 `51.4700%`） |
| `summary/metrics/rank_distribution.{json,csv,md}` | 逐排名计数、`exact_ratio`、`cumulative_ratio` 及 `outside_top_k_count`（CSV/JSON 同时含概率均值列；单任务同名文件位于任务 `metrics/`） |
| `summary/metrics/prediction_probability.{json,csv,md}` | 各名次 `probability_sum`、`mean_probability`、`cumulative_mean_probability`（JSON 含 `"complete"` 状态位区分中间更新与最终完成） |
| `metadata/resolved_config.yaml`、`metadata/task_assignments.json` | 本次运行最终生效配置、各 GPU 队列分配清单 |

若绘图阶段异常中断，已完成的统计表仍保留在 `metrics/` 中，并在对应任务记录 `metadata/PLOTS_FAILED.json`，可直接用下节命令重绘而无需重新跑 CLIP 推理。

## 6. 绘图与独立重绘

评测默认自动调用绘图（在绘图 YAML 中设 `enabled: false` 可跳过）。默认统一柱色 `#BA6580`，支持调整 `metrics`、`layout`（默认 `"dataset_task_model"`，单目录平铺用 `"flat"`）、`figsize`、`dpi`、`pdf`、`transparent`、`bar_width`、`face_alpha`、`edge_alpha`、`edge_width`、`spine_width`、`font_size`、`value_labels`、`value_format`、`ylim`、`grid`、`title`（支持 `{metric_title}`、`{dataset}`、`{model}`、`{population}`、`{population_label}`、`{seed}`、`{samples}` 占位符）。只重绘概率图时可将 `metrics` 设为 `["mean_probability", "cumulative_probability"]` 并传入 `prediction_probability.csv`。

**场景 A：在仓库根目录基于汇总 CSV 重绘整次运行**

```bash
python scripts/1_plot_clip_rank_distribution.py \
  --config configs/visualization/1_clip_zero_shot_plots.yaml \
  --data runs/1_clip_zero_shot/idea_rank_distribution/run_<id>/summary/metrics/rank_distribution.csv \
  --output-root runs/1_clip_zero_shot/idea_rank_distribution/run_<id>
```

**场景 B：使用 `plots/` 独立重绘包就地重绘（无需 Torch / CLIP / 数据集）**

每个单任务 `<dataset>/<分组>/<model>/plots/` 及运行级 `summary/plots/` 均打包了 `rank_distribution_data.csv`、`rank_distribution_config.json` 和独立脚本 `plot_clip_rank_distribution.py`（仅依赖 Python 与 `matplotlib`，读取 `.yaml` 时另需 `PyYAML`）。修改包内 JSON 配置或整体搬移目录后：

```bash
# 重绘单个分组任务的 4 张图
cd <run_dir>/imagenet-a/all/ViT-B-16/plots
python plot_clip_rank_distribution.py --config rank_distribution_config.json

# 从运行级重绘包一次性恢复整次运行的全部任务图表（默认写回 ../../<dataset>/<分组>/<model>/plots/）
cd <run_dir>/summary/plots
python plot_clip_rank_distribution.py --config rank_distribution_config.json
```

若仅单独拷走了 `summary/plots/` 目录而未保留上层 `run_<id>/`，执行时追加 `--output-root <目标输出目录>` 即可。
