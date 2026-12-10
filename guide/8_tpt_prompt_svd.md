# 8. TPT 前后的 prompt 奇异值分析

逐样本运行标准 episodic TPT，采集更新前后原始 prompt 嵌入矩阵（可学习 context 或完整 77-token 类别输入）的完整奇异值谱与标准原图 Top-k 分类正确率。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录执行（切换目录时显式写出 `cd`）。

**评测与输出约定**：TPT 更新使用增广及低熵筛选视图，最终评测的 loss、预测概率与准确率一律使用标准原图视图 `views[:1]`（$p_0=\mathrm{softmax}(z(x_0;\theta))$）。输出层级、`png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 测量定义

每个测试样本重置相同的初始可学习提示词，新建独立 `AdamW` 与 AMP `GradScaler`；在初始提示词下选择单视图熵最低的 $M=\max(1,\lfloor\text{views}\times\text{selection\_fraction}\rfloor)$ 个视图，最小化平均预测分布熵执行 `tta_steps` 步更新（多步更新沿用首次筛选的视图）。真实标签仅用于分类评估与结果记录，不参与优化或 `full_prompt` 类别选择。

`matrix_scope` 支持两种互斥设定：

| 配置值 | 矩阵形状（RN50 / ViT-B/16，$D=512$） | 矩阵内容 |
| --- | --- | --- |
| `context`（默认） | `n_ctx × D` | 唯一可训练参数 `prompt_learner.ctx`，所有候选类别共享 |
| `full_prompt` | `77 × D` | 某一固定类别的完整输入 token embedding（SOT + context + 类别词 + 句号 + EOT + padding） |

`full_prompt_class_index` 指定 ImageNet 全局类别编号 `0..999`（仅 `full_prompt` 生效，`context` 模式必须为 `null`），且必须属于当前数据集的候选类别集；设为 `null` 时自动选取当前数据集第 1 个候选类别，并将实际全局编号与类别名写入 `metadata/task_config.json` 及结果表。同一任务内所有图像的更新前后均使用该固定类别；不同数据集自动选取的首个候选类可能不同，跨数据集比较或多个类别对照时请显式指定类别并以不同 `idea` / `run_name` 运行。

SVD 直接作用于**未中心化、未归一化、未加位置编码**的原始 token embedding 矩阵（并非文本 Transformer 隐藏状态）：先将矩阵复制到 CPU 转为 `float64`，调用 `torch.linalg.svdvals` 保存全部 $\min(\text{token 数}, D)$ 个按降序排列的奇异值（保留零值与近零值；模型训练参数本身仍为 FP32）。

- 当前评测 YAML 设置 `prompt_init: "this is a photo of"`，对应 **5 个 context token**，`context` 模式谱长为 **5**；若改用脚本内置默认 `"a photo of a"`，则对应 **4 个 context token**，谱长为 **4**。
- `full_prompt` 模式谱长为 **77**；绘图配置默认 `top_k: 50` 最多展示前 50 阶（`context` 自动展示全部 5 或 4 阶），完整谱始终保存在数据文件中。完整 prompt 含大量冻结 token 与重复 padding，固定主成分较大且尾部常含近零奇异值。

数据集均值谱定义为每个降序阶次 $j$ 上的逐样本算术平均（而非对平均后的 prompt 矩阵做 SVD）：

$$
\bar\sigma_j^{\mathrm{after}} = \frac{1}{N}\sum_{i=1}^{N}\sigma_j\!\left(P_i^{\mathrm{after}}\right),\qquad
\bar\sigma_j^{\mathrm{before}} = \sigma_j\!\left(P^{\mathrm{before}}\right).
$$

因为每张图像均重置回同一初始矩阵，更新前奇异值谱对全集恒定，只需计算一次并写入每条样本记录。同一阶次 $j$ 仅代表幅值排序位置，不保证更新前后对应同一奇异向量方向。

同时在标准原图视图 `views[:1]` 上比较更新前（复用首次 TPT 前的原图预测）与更新后（额外一次无梯度原图前向）的分类预测：先将数据集内局部候选列映射回 ImageNet 全局类别编号，再统计 Top-1 至 Top-k（评测配置 `top_k: 5`，与绘图配置的奇异值显示阶数 `plot.top_k: 50` 相互独立）。

## 2. 输入与配置

复用本地 `models/RN50.pt`、`models/ViT-B-16.pt` 与 `data/raw/<dataset>/`，不自动联网下载权重。

- 评测配置：[8_tpt_prompt_svd.yaml](../configs/evaluation/8_tpt_prompt_svd.yaml)
- 绘图配置：[8_tpt_prompt_svd.yaml](../configs/visualization/8_tpt_prompt_svd.yaml)

| 字段 | 当前评测 YAML 值 | 脚本内置默认值 / 说明 |
| --- | --- | --- |
| `output_root`、`idea` | `runs/8_tpt_prompt_svd`、`longer_3_steps_prompt_spectrum` | 脚本默认 `idea: null` |
| `run_name` | `4_datasets_2_arc_3_seeds`（**固定名称**） | 脚本默认 `null`（时间戳）；重跑或改参必须传 `--run-name <新名称>` 或改为 `null`，否则触发 `FileExistsError` |
| `datasets` | `imagenetv2`、`imagenet-a`、`imagenet-r`、`imagenet-sketch` | 脚本默认仅 `["imagenet-a"]` |
| `models` | `["RN50", "ViT-B/16"]` | 脚本默认 `["ViT-B/16"]` |
| `devices` | `["cuda:0", "cuda:1", "cuda:2"]`（3 张卡） | 脚本默认 `["cuda:0"]`；少于 3 卡需传 `--devices cuda:0` |
| `seeds` | `[11, 42, 123]` | 脚本默认 `[123]`；按 seed 顺序逐轮完成全部 `model × dataset` 任务 |
| `views`、`selection_fraction` | `64`、`0.1` | 选 6 个低熵视图 |
| `tta_steps`、`learning_rate`、`weight_decay` | `3`、`0.005`、`0.01` | 脚本默认 `tta_steps: 1` |
| `prompt_init` | `"this is a photo of"`（5 个 token，谱长 5） | 脚本默认 `"a photo of a"`（4 个 token，谱长 4） |
| `matrix_scope`、`full_prompt_class_index` | `context`、`null` | 可切换 `full_prompt`（谱长 77） |
| `num_workers`、`limit`、`top_k`、`print_frequency` | `2`、`null`、`5`、`100` | `limit: null` 为全量样本；`top_k` 为分类评估阶数上限 |
| `plot.enabled`、`plot.config` | `true`、`configs/visualization/8_tpt_prompt_svd.yaml` | 绘图默认抽样 `sample_count: 5`、`sample_seed: 42`、`top_k: 50` |

配置优先级为**脚本内置默认值 < YAML < CLI**；相对路径以仓库根目录解析，不改写源 YAML。每个任务在独立 spawn 子进程中重新加载模型并重置 Python、NumPy、Torch 与 CUDA RNG，关闭 `cudnn.benchmark`（不承诺所有 CUDA 算子逐位确定）。

## 3. 小规模验证（Smoke test）

由于 `configs/evaluation/8_tpt_prompt_svd.yaml` 配置了固定的 `run_name: 4_datasets_2_arc_3_seeds`、`tta_steps: 3` 与 5 词 `prompt_init`，运行 smoke test 时请显式传入 `--config`、`--run-name` 及所需的步数和提示词：

1. **单元测试**（无需图像与 CLIP 权重）：

```bash
python -m unittest discover -s tests -p 'test_8_tpt_prompt_svd.py' -v
```

2. **验证 `context` 模式、多步更新与多 seed**（使用 `"a photo of a"`，预期谱长为 4；若保留 YAML 的 `"this is a photo of"` 则谱长为 5）：

```bash
python scripts/8_evaluate_tpt_prompt_svd.py \
  --config configs/evaluation/8_tpt_prompt_svd.yaml \
  --devices cuda:0 --models ViT-B/16 --datasets imagenet-a \
  --seeds 42 11 --num-workers 0 --views 4 --selection-fraction 0.5 \
  --tta-steps 2 --prompt-init "a photo of a" --limit 2 --matrix-scope context \
  --output-root smoke_test/outputs/8_tpt_prompt_svd \
  --idea context --run-name smoke_context
```

3. **验证 `full_prompt` 模式、双模型并发与 DataLoader worker**（单卡环境请将 `--devices cuda:0 cuda:1` 改为 `--devices cuda:0`）：

```bash
python scripts/8_evaluate_tpt_prompt_svd.py \
  --config configs/evaluation/8_tpt_prompt_svd.yaml \
  --devices cuda:0 cuda:1 --models RN50 ViT-B/16 --datasets imagenet-a \
  --seeds 123 --num-workers 1 --views 4 --selection-fraction 0.5 \
  --tta-steps 1 --prompt-init "a photo of a" --limit 2 --matrix-scope full_prompt \
  --output-root smoke_test/outputs/8_tpt_prompt_svd \
  --idea full_prompt --run-name smoke_full_prompt
```

两项验证分别输出至 `smoke_test/outputs/8_tpt_prompt_svd/idea_context/run_smoke_context/` 与 `smoke_test/outputs/8_tpt_prompt_svd/idea_full_prompt/run_smoke_full_prompt/`。核对顶层 `metadata/COMPLETED.json`、各任务的 `predictions/sample_spectra.{jsonl,csv}`、`metrics/mean_spectrum.{json,csv,md}` 与 `plots/`（`context` 谱长为 4，`full_prompt` 谱长为 77；`sample_count=5` 而仅有 2 个样本时自动绘制全部 2 个样本）。Smoke 结果仅用于验证流程。

## 4. 正式评测

当前 YAML 运行 4 个数据集 × 2 个模型 × 3 个 seed（共 24 个任务），3 步 TPT，5 词初始化 `"this is a photo of"`（谱长 5），默认使用 3 张 GPU（`cuda:0`–`cuda:2`），输出写入 `runs/8_tpt_prompt_svd/idea_longer_3_steps_prompt_spectrum/run_4_datasets_2_arc_3_seeds/`：

```bash
# 默认按 YAML 使用 cuda:0–2 三卡运行
python scripts/8_evaluate_tpt_prompt_svd.py \
  --config configs/evaluation/8_tpt_prompt_svd.yaml

# 单卡环境显式覆盖 --devices
python scripts/8_evaluate_tpt_prompt_svd.py \
  --config configs/evaluation/8_tpt_prompt_svd.yaml \
  --devices cuda:0
```

> **固定运行名防冲突**：YAML 中 `run_name: 4_datasets_2_arc_3_seeds` 非空，目标目录已存在时脚本会直接抛出 `FileExistsError` 拒绝覆盖。重跑、调参或切换 `full_prompt` 时，必须在 CLI 指定新的 `--run-name <new_name>`，或将 YAML 中 `run_name` 改为 `null` 以自动生成时间戳：

```bash
# 切换完整 77-token prompt 分析（显式指定新 --idea 与 --run-name）
python scripts/8_evaluate_tpt_prompt_svd.py \
  --config configs/evaluation/8_tpt_prompt_svd.yaml \
  --matrix-scope full_prompt --idea full_prompt --run-name 4_datasets_2_arc_3_seeds_full
```

追加 `--no-plot` 可关闭自动绘图并保留全部谱与统计表；追加 `--save-prompt-matrices` 可额外导出 FP32 参数矩阵与逐 token 向量（专用工作流详见 [实验 9](9_tpt_prompt_matrix.md)）。

## 5. 输出与完整性

```text
runs/8_tpt_prompt_svd/idea_<idea>/run_<id>/
├── metadata/
│   ├── resolved_config.yaml
│   ├── provenance.json
│   └── COMPLETED.json                          # 或失败时为 FAILED.json
├── logs/
│   └── run_<timestamp>.log                     # 主进程调度日志（无 worker.log、plots.log 或 reports/）
├── <model_slug>__<dataset>/                    # 模型目录前缀为 rn50 或 vit-b-16
│   ├── metadata/combination.json
│   ├── seed_<seed>/
│   │   ├── metadata/                           # task_config.json、COMPUTE_COMPLETED.json、PLOTS_COMPLETED.json、COMPLETED.json
│   │   ├── logs/task.log                       # 单任务进度与告警日志
│   │   ├── predictions/                        # sample_spectra.{jsonl,csv}、sample_predictions.csv
│   │   ├── metrics/                            # results.{json,csv,md}、accuracy_results.{json,csv,md}、mean_spectrum.{json,csv,md}
│   │   └── plots/                              # 任务重绘包（含 sample_spectra.jsonl）、{png,pdf}/mean_spectrum_01.* 及 samples/{png,pdf}/sample_<06d>.*
│   └── summary/metrics/                        # 本组合跨 seed 切片：results.*、accuracy_results.*、average_accuracy_results.*、average_results.*、mean_spectrum.*
└── summary/
    ├── metrics/                                # 全运行汇总：results.*、accuracy_results.*、average_accuracy_results.*、average_results.*、mean_spectrum.*
    ├── plots/                                  # 跨 seed 总均值重绘包及 {png,pdf}/mean_spectrum_<01..G>.*（不含 sample_spectra.jsonl 与 samples/）
    └── by_seed/seed_<seed>/
        ├── metadata/COMPLETED.json
        ├── metrics/                            # 该 seed 汇总：results.*、accuracy_results.*、average_accuracy_results.*、mean_spectrum.*
        └── plots/                              # 该 seed 均值重绘包及 {png,pdf}/mean_spectrum_<01..G>.*（不含 sample_spectra.jsonl）
```

- **增量写入与完成判据**：`predictions/sample_spectra.{jsonl,csv}` 与 `predictions/sample_predictions.csv` 每完成一张图像即追加刷盘；同一轮 seed 内每完成一个任务就会增量刷新 `summary/by_seed/seed_<seed>/metrics/{results,accuracy_results}.{json,csv,md}`。任务中断或报错会写顶层 `metadata/FAILED.json` 并保留已完成文件；仅当任务级 `metadata/COMPUTE_COMPLETED.json`、`metadata/COMPLETED.json` 与顶层 `metadata/COMPLETED.json` 存在时才代表完整成功。
- **跨 seed 奇异值汇总口径**：JSON 与 CSV 保存完整浮点精度（仅 `.md` 格式化为 8 位有效数字）。`summary/metrics/average_results.*`（及同名导出的 `mean_spectrum.*`）按 `(model, dataset, matrix_scope, full_prompt_class_index)` 分组，对各 seed 的数据集均值谱按阶次**等权平均**；`before_seed_std` / `after_seed_std` 为跨 seed 均值的样本标准差（`ddof=1`，单 seed 为 `null`/空值，均值曲线图中不绘误差带）；`samples` 字段为各 seed 样本记录累加总数而非独立图像数。
- **分类准确率口径**：`metrics/accuracy_results.*` 记录 `zero_shot_top{1..k}_correct_count`、`tpt_top{1..k}_correct_count` 及对应 `*_accuracy_percent`（单位为 `%`，非 `0–1` 比例）。`summary/metrics/average_accuracy_results.*` 按完整超参数身份与分类阶次 `rank=1..k` 分行，对各 seed 百分比准确率等权求均值、增益（`gain_percentage_points`，百分点）及跨 seed 样本标准差（`ddof=1`，单 seed 为 `null`）。

## 6. 不重新运行 TPT 的绘图

`scripts/8_plot_tpt_prompt_svd.py` 仅依赖已落盘的 CSV/JSONL、NumPy、Matplotlib 与 PyYAML，不导入 Torch 或 CLIP：

1. **对单个已完成任务调整抽样数 $m$、抽样种子或显示阶数 $k$ 另存新图**：

```bash
TASK='runs/8_tpt_prompt_svd/idea_longer_3_steps_prompt_spectrum/run_<id>/vit-b-16__imagenet-a/seed_123'
python scripts/8_plot_tpt_prompt_svd.py \
  --data-dir "$TASK" --output-dir "$TASK/plots/m8_seed7" \
  --sample-count 8 --sample-seed 7 --top-k 50
```

抽样前先按 `sample_id` 字典序稳定排序，再用独立 `np.random.default_rng(sample_seed)` 无放回抽样（与 DataLoader 顺序无关；数据集均值曲线始终基于任务全集，不受 `sample_count` 影响）：
- `--sample-count 0`（或配置 `sample_count: 0`）：仅绘制数据集均值谱，不生成 `samples/`。
- `--all-samples`（或配置 `sample_count: null`，与 `--sample-count` 互斥）：为每张图像生成单样本对比图（全量数据集文件极多，慎用）。
- `m` 大于可用样本数时自动绘制全部样本；`top_k` 大于谱长时自动绘制全部可用阶次。
- 若只需重绘均值图，`--data-dir` 也可直接指向 `<run_dir>/summary/by_seed/seed_<seed>` 或 `<run_dir>/summary`（注意目标 `--output-dir` 内不可残留任务级的 `sample_spectra.jsonl`）。

2. **整次 run 批量重绘**（自动遍历所有含 `metadata/COMPUTE_COMPLETED.json` 的任务、`by_seed` 与顶层 `summary` 并原地更新各自的 `plots/`）：

```bash
python scripts/8_plot_tpt_prompt_svd.py \
  --config configs/visualization/8_tpt_prompt_svd.yaml \
  --run-dir <run_dir>
```

（将 `<run_dir>` 替换为实际运行目录，例如 `runs/8_tpt_prompt_svd/idea_longer_3_steps_prompt_spectrum/run_4_datasets_2_arc_3_seeds`。）

3. **使用可搬移 `plots/` 重绘包独立出图**：
   每个 `plots/` 目录内保存 `mean_spectrum.csv`、任务级 `sample_spectra.jsonl`（仅任务级 `plots/` 包含，`summary` 层级无此文件）、选中样本谱 `selected_spectra.csv`、`selected_samples.json`、`plot_config.yaml` / `plot_config.json`、`plot_manifest.json` 及独立脚本 `plot_prompt_svd.py`；均值图位于 `plots/{png,pdf}/mean_spectrum_01.{png,pdf}`（汇总目录按组合序号递增），单样本图位于 `plots/samples/{png,pdf}/sample_<06d>.{png,pdf}`。默认配色为 Before TPT `#5E887E`（绿）、After TPT `#BA6580`（玫红），300 DPI 透明背景，可在 `plot_config.json` 或 `plot_config.yaml` 中调整后直接运行：

```bash
# 场景 A：任意工作目录下指定包内配置文件与新输出目录
python /path/to/copied/plots/plot_prompt_svd.py \
  --config /path/to/copied/plots/plot_config.json \
  --output-dir /tmp/prompt_svd_redraw --sample-count 3 --sample-seed 123 --top-k 20

# 场景 B：进入 plots/ 目录原地重绘（修改 sample_count / sample_seed 时建议改用新 --output-dir 以免旧样本图残留）
cd /path/to/copied/plots
python plot_prompt_svd.py --config plot_config.json
```
