# TPT 前后的 prompt 奇异值分析

工作流：本 guide → `configs/evaluation/10_tpt_prompt_svd.yaml` → `scripts/10_evaluate_tpt_prompt_svd.py` → 本地 ImageNet 变体与 CLIP 权重 → 独立 run 的逐样本谱与均值 → 自动绘图 / `scripts/10_plot_tpt_prompt_svd.py` 独立重绘。

## 1. 测量定义

每个测试样本从相同的初始 prompt 开始，运行标准 episodic TPT，再保存更新后的奇异值。每张图像重新创建 AdamW 和 AMP scaler；选用最低 entropy 的 `max(1, floor(views × selection_fraction))` 个视图，后续 TTA steps 沿用第一次选择的视图。目标标签仅用于分类正确率评估和结果记录，不参与更新或完整 prompt 的类别选择。

`matrix_scope` 支持两种互斥设定：

| 配置 | 矩阵 | 说明 |
| --- | --- | --- |
| `context`（默认） | `n_ctx × D` | 实际可学习的 context 参数 `prompt_learner.ctx`，所有候选类别共享 |
| `full_prompt` | `77 × D`（标准 CLIP） | 某个固定类别的完整文本输入 embedding：SOT、context、类别 token、句号、EOT、padding |

`full_prompt_class_index` 是 ImageNet 的全局类别编号 `0..999`，必须属于当前数据集的候选类别；`null` 自动选择该数据集第一个候选类别，并将实际编号与名称保存到 `task_config.json` 和结果表。同一任务内，所有图像的 before/after 使用同一个类别。不同数据集的自动选择可能不同，跨数据集比较时应留意这一点。需要比较多个固定类别时，以不同 `idea` 或 `run_name` 分别运行。

SVD 对原始 token embedding 矩阵直接计算，不中心化、不归一化、不添加位置编码，也不是对文本 Transformer 的隐藏状态做 SVD。矩阵从模型复制到 CPU，转换为 float64 后调用 `torch.linalg.svdvals`；输入参数本身仍是模型的 FP32 精度。保存全部 `min(token 数, D)` 个奇异值，按从大到小排列，不丢弃零值或近零值。

默认 `prompt_init: "a photo of a"` 对应现有实现的 **4 个 context token**，所以 `context` 模式只有 4 个奇异值。`top_k: 50` 会显示实际可用的 4 项；`full_prompt` 模式通常有 77 项，默认显示前 50 项。完整 prompt 包含大量固定 token 和重复 padding，较大的固定成分可能掩盖 context 的变化，后部也可能有接近零的奇异值。

数据集平均曲线定义为每个 rank 的逐样本算术平均：

\[
\bar\sigma_j^{\mathrm{after}} = \frac{1}{N}\sum_{i=1}^{N}\sigma_j(P_i^{\mathrm{after}}).
\]

before 曲线使用同样的定义；由于每张图像重置到同一个初始 prompt，before 谱相同，只需计算一次，再写入每个样本记录。这里不是先平均 prompt matrix 再做 SVD。相同 rank 表示大小排序位置，不保证更新前后对应相同奇异向量。

同时在**同一原图的 canonical center crop** 上比较初始 CLIP zero-shot 与 TPT 更新后的分类结果，记录 Top-1 到 Top-k（评测配置 `top_k` 默认 5）。初始 logits 复用首次 TPT 更新前对原图的预测；更新后额外执行一次不计算梯度的原图推理。类别预测先从数据集内候选位置映射回 ImageNet 全局类别编号，再与标签比较；ImageNet-A/R 仍只在各自候选类别中分类。分类的 `top_k` 与绘图配置中的奇异值 `top_k: 50` 相互独立。

## 2. 输入与配置

依赖和数据准备见 [准备工作](0_preparation.md)。复用本地 `models/RN50.pt`、`models/ViT-B-16.pt` 和 `data/raw/<dataset>/`，不自动下载权重。

采集与绘图使用独立 YAML：

- [评测配置](../configs/evaluation/10_tpt_prompt_svd.yaml)：模型、数据集、设备、seeds、TPT 参数、矩阵定义、输出位置。
- [绘图配置](../configs/visualization/10_tpt_prompt_svd.yaml)：`sample_count`（m）、`sample_seed`、`top_k`（k，默认 50）、颜色和图像规格。

优先级为内置默认值 < YAML < 显式 CLI。评测配置及其中的相对路径以仓库根目录为基准；不改写原 YAML。未知字段、无效数值、重复 seed/device、设备别名重复等会在模型加载前报错。

`seeds` 按配置顺序执行，每个 seed 完成所有模型 × 数据集任务后再进入下一个 seed。一个设备同时至多执行一个完整任务；每个任务重新加载模型并重置 Python、NumPy、Torch 和 CUDA RNG。关闭 cuDNN benchmark，但不承诺所有 CUDA 算子逐位确定。`num_workers` 为每个任务的 DataLoader worker 数。

`limit: null` 处理完整数据集；正整数只取按路径排序的前 N 张，用于调试。绘图抽样与之不同：它在已保存的全部样本中无放回随机选取，不影响 TPT 数据范围或全数据均值。

## 3. 小规模验证（smoke test）

以下命令从仓库根目录执行，使用当前 Python 环境。先验证 context 模式、多步更新和两个 seed：

```bash
python scripts/10_evaluate_tpt_prompt_svd.py \
  --devices cuda:0 --models ViT-B/16 --datasets imagenet-a \
  --seeds 42 11 --num-workers 0 --views 4 --selection-fraction 0.5 \
  --tta-steps 2 --limit 2 --matrix-scope context \
  --output-root smoke_test/outputs/10_tpt_prompt_svd --idea context
```

验证完整 prompt、多模型调度和 DataLoader 子进程：

```bash
python scripts/10_evaluate_tpt_prompt_svd.py \
  --devices cuda:0 cuda:1 --models RN50 ViT-B/16 --datasets imagenet-a \
  --seeds 123 --num-workers 1 --views 4 --selection-fraction 0.5 \
  --limit 2 --matrix-scope full_prompt \
  --output-root smoke_test/outputs/10_tpt_prompt_svd --idea full_prompt
```

应生成 `COMPLETED.json`、每个任务的 `sample_spectra.jsonl/.csv`、`mean_spectrum.*` 和 `plots/`。context 谱长为 4；完整 prompt 谱长为 77。m=5 而只有 2 个样本时会绘制全部 2 个样本。此类小规模结果只检查流程，不用于正式报告。

## 4. 正式运行

```bash
python scripts/10_evaluate_tpt_prompt_svd.py \
  --config configs/evaluation/10_tpt_prompt_svd.yaml
```

默认是 ImageNet-A、ViT-B/16、seed 123、64 views、最低 entropy 的 10%、一步 AdamW、LR 0.005、weight decay 0.01。默认采集整个数据集。切换完整 prompt：

```bash
python scripts/10_evaluate_tpt_prompt_svd.py \
  --config configs/evaluation/10_tpt_prompt_svd.yaml \
  --matrix-scope full_prompt --idea full_prompt
```

也可以在 YAML 中设置 `matrix_scope` 与 `full_prompt_class_index`。`--no-plot` 关闭自动绘图，但仍保存全部谱和统计。每次执行创建独立的 `run_<timestamp>/`；`--run-name <name>` 改用 `run_<name>/`，目录存在时拒绝覆盖。

## 5. 输出与完整性

```text
runs/10_tpt_prompt_svd/idea_<idea>/run_<id>/
  resolved_config.yaml        # 最终设置，含实际输出路径
  provenance.json             # Git commit/dirty 状态、命令、软件版本、确定性说明
  run_<timestamp>.log         # 已解析设置与 seed/model/dataset/device 分配
  seed_<seed>/
    results.{json,csv,md}     # 完成一个任务就更新一次
    <model>__<dataset>/
      task_config.json        # 实际矩阵形状、固定类别和 TPT 参数
      task.log
      sample_spectra.jsonl    # 每张图像一条：路径、标签、完整 before/after 数组
      sample_spectra.csv      # 每张图像 × 每个 rank 一行：before、after、delta
      sample_predictions.csv # 每张图像一行：前后 Top-k 全局预测与 Top-1..k 正确性
      results.{json,csv,md}   # 任务元数据、样本数、完整均值数组
      accuracy_results.{json,csv,md} # 分类统计表，省略长谱数组
      mean_spectrum.{json,csv,md}
      COMPUTE_COMPLETED.json
      plots/                 # m 张逐样本图 + 一张数据集均值图，默认 PNG/PDF
    summary/
      results.{json,csv,md}
      accuracy_results.{json,csv,md}
      average_accuracy_results.{json,csv,md}
      mean_spectrum.{json,csv,md}
      plots/                 # 每个 model/dataset 一张均值图
    COMPLETED.json
  summary/
    results.{json,csv,md}     # 收集所有逐 seed 任务记录
    average_results.{json,csv,md}
    accuracy_results.{json,csv,md}
    average_accuracy_results.{json,csv,md}
    mean_spectrum.{json,csv,md}
    plots/                   # 每个 model/dataset 一张跨 seed 均值图
  COMPLETED.json
```

模型目录名为 `rn50` 或 `vit-b-16`。JSONL 与长格式 CSV 每处理一个样本就追加写入，因此失败时仍保留已完成样本。未完成任务的文件不能当作完整数据集；失败会写 `FAILED.json` 并停止，已经完成的 seed/task 结果保留。`COMPUTE_COMPLETED.json` 只表示采集完成；顶层 `COMPLETED.json` 在要求的汇总和自动绘图全部成功后才写入。只有 `summary/` 目录不代表成功。

均值使用完整精度，只有 Markdown 的显示值舍入。跨 seed 汇总按 model、dataset、matrix scope 和固定类别分组，对各 seed 的逐 rank 数据集均值等权平均。`samples` 为样本-seed 记录总数，不是独立图像数；不会合并不同数据集。`before_seed_std` / `after_seed_std` 是 seed 均值之间的样本标准差（ddof=1），单 seed 为 null/CSV 空白；图中只画均值，不画误差带。未知/缺失/重复 seed 不会生成完整跨 seed 汇总。

分类结果的读取方式：

- `sample_spectra.jsonl` 同时包含 `zero_shot_topk_predictions`、`tpt_topk_predictions` 和 `zero_shot_top1_correct` / `tpt_top1_correct` 等逐 rank 布尔值；`sample_predictions.csv` 保存相同的预测信息，便于单独分析。
- 任务、seed 和 summary 的 `results.*` / `accuracy_results.*` 包含 `zero_shot_top1_correct_count`、`tpt_top1_correct_count`、`zero_shot_top1_accuracy_percent`、`tpt_top1_accuracy_percent`，以及直到 Top-k 的同类字段。百分数单位为 `%`，不是 0–1 比例。
- `summary/average_accuracy_results.*` 每个协议 × Top-k rank 一行，记录跨 seed 的 zero-shot/TPT 百分比均值、增益（百分点）和各自 seed 样本标准差（ddof=1；单 seed 为 null）。按 seed 等权，不把多个 seed 的图像当成独立 seed；模型、数据集、矩阵设定、LR、steps、views、筛选比例、weight decay、初始化、resolution、limit 和分类 k 不同的任务分开统计。
- 终端和 `task.log` 的阶段性进度显示当前 Top-1 正确率；`seed_<seed>/accuracy_results.*` 在每个任务完成后更新。

**历史 run 的限制：** 加入分类记录之前的 run（例如 `run_20261124_192256_131426`）只有谱和标签，没有预测或适应后的 context 参数。仅凭奇异值无法重建类别预测，因此无法通过重绘或聚合补出正确率。需要按原设置重新运行 TPT，并写入新的独立 run；旧谱和图仍可继续使用。

本流程默认保存谱，不保存每张图像的完整 prompt matrix 或奇异向量。可用 `--save-prompt-matrices` 额外保存实际优化的 context；专用入口和读取方式见 [实验 11](11_tpt_prompt_matrix.md)。任务日志收集详细 warning；已知 `pkg_resources` 弃用提示仅写文件，其他 warning 保持终端可见。非交互终端禁用动态进度条，按 `print_frequency` 打印进度。

## 6. 不重新运行 TPT 的绘图

令 `TASK` 指向一个任务目录，例如：

```bash
TASK='runs/10_tpt_prompt_svd/idea_prompt_spectrum/run_<id>/seed_123/vit-b-16__imagenet-a'
python scripts/10_plot_tpt_prompt_svd.py \
  --data-dir "$TASK" --output-dir "$TASK/plots_m8_seed7" \
  --sample-count 8 --sample-seed 7 --top-k 50
```

每张逐样本图有 before/after 两条线：横轴为降序 rank（从 1 开始），纵轴为奇异值。数据集均值图同样只有两条对比曲线；均值始终使用整个任务已处理的数据，和 m 无关。抽样先按 `sample_id` 排序，使用独立 NumPy RNG，保证相同输入与 `sample_seed` 的选择可以复现，不受记录顺序影响。

- `sample_count: null` / `--all-samples`：每个数据点都出一张图。
- `sample_count: 0` / `--sample-count 0`：只画数据集均值。
- m 大于样本数：显示全部样本，不重复抽样。
- k 大于谱长：显示全部可用 rank；保存的原始谱始终完整。

全部数据点出图可能生成大量文件，默认只绘制 m=5；逐点完整分布始终可从 JSONL/CSV 读取。要重画全数据均值，`--data-dir` 也可以指向 `seed_<seed>/summary` 或顶层 `summary`，无需逐样本 JSONL。

按当前项目绘图配置重绘一个 run 的所有任务、逐 seed 均值与总均值图：

```bash
python scripts/10_plot_tpt_prompt_svd.py \
  --config configs/visualization/10_tpt_prompt_svd.yaml \
  --run-dir runs/10_tpt_prompt_svd/idea_prompt_spectrum/run_20261124_192256_131426
```

`--run-dir` 从保存的任务/summary 表读取数值，更新对应的 `plots/`，不执行模型计算；m、k 和抽样 seed 使用所传绘图配置或 CLI 覆盖值。

默认风格采用 `plot-training-curves` 与 `plot-bar-charts` 的用户配色：Before TPT 为绿色 `#5E887E`，After TPT 为红色 `#BA6580`。四边框完整显示，宽度为 2.5 pt；线宽 2.0 pt、alpha 0.92；marker 填充 alpha 0.6、边缘 alpha 0.95、边缘宽 1.35 pt。背景透明，PNG 为 300 DPI，PDF 使用可编辑字体；仅 y 轴显示浅色虚线网格，较长曲线稀疏显示 marker，不对谱做平滑。

所有设置均可在绘图配置调整：`colors` 控制两条曲线颜色，`line` 控制线条和 marker，`spines` 控制边框，`axis` 控制主次刻度、网格、轴范围与留白，`text` 控制文字和字体，`legend` 控制图例；`figure.transparent`、`figure.dpi`、`figure.pdf` 控制输出。

每个 `plots/` 是可搬移的重绘包：包含完整精度 `mean_spectrum.csv`、任务级完整 `sample_spectra.jsonl`、本次选中样本的完整长格式 `selected_spectra.csv`、有效配置 `plot_config.json` / `plot_config.yaml`、独立 `plot_prompt_svd.py`、`selected_samples.json` 和 `plot_manifest.json`。两份配置记录相同设置，任选一份编辑并通过 `--config` 指定；不传参数时优先读取 JSON。包内相对路径以所传配置文件所在目录为基准。可只搬移这个目录到另一台安装了 NumPy、Matplotlib、PyYAML 的机器：

```bash
python /path/to/copied/plots/plot_prompt_svd.py \
  --config /path/to/copied/plots/plot_config.json \
  --output-dir /tmp/prompt_svd_redraw --sample-count 3 --sample-seed 123 --top-k 20
```

独立重绘不导入 Torch/CLIP，不读取模型或数据集。`selected_samples.json` 记录实际选中的样本；`plot_manifest.json` 记录本次生成的图像和实际 k。更改 m/seed 后建议选择新的输出目录，避免旧图文件干扰浏览。
