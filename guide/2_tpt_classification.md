# 2. TPT 图像分类

冻结 CLIP 图像与文本编码器，对每张测试图像独立更新可训练 prompt context token 并评测分类准确率。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录执行（切换目录时显式写出 `cd`）。

**评测与输出约定**：TPT 更新使用增广及低熵筛选视图，最终评测的 loss、预测概率与准确率一律使用标准原图视图 `views[:1]`（$p_0=\mathrm{softmax}(z(x_0;\theta))$）。输出层级、`png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 实验协议

每张测试图像独立执行以下步骤：

1. 生成 1 个标准原图视图 `views[:1]`（CLIP Resize + CenterCrop + Normalize，无随机增强）和 `views - 1` 个随机裁剪与随机水平翻转视图（`augment: false` 时仅生成 1 个标准原图视图）。
2. 前向计算全部视图 logits，保存初始 prompt 在标准原图视图 `views[:1]` 上的 zero-shot logits。
3. 首步按初始单视图预测熵升序选出最低熵视图（多步更新固定复用首步选出的视图索引），使用 AdamW（CUDA 下启用 FP16 AMP `GradScaler`）最小化所选视图平均预测分布的熵 $L_{\mathrm{EM}}=-\sum_c \bar{p}_c\log \bar{p}_c$，其中 $\bar{p}=\frac{1}{|S|}\sum_{i\in S}\mathrm{softmax}(z_i)$。
4. 用更新后的 prompt 对标准原图视图 `views[:1]` 分类，随后重置 prompt 参数与 optimizer state。原图评测熵为 $H(p_0)$，评测交叉熵为 $-\log p_{0,y}$；筛选视图目标仅用于反向传播更新，不当作原图评测 loss。

ImageNet-A 与 ImageNet-R 分别在各自 200 个候选类别上预测，ImageNet-V2 与 ImageNet-Sketch 使用完整 1000 类；类别名称来自 `configs/evaluation/imagenet_classes_tpt.json`。同时记录 TPT 与更新前 zero-shot 的 Top-1 至 `top_k` 正确数和准确率，固定字段 Top-1 / Top-5 始终保留。

## 2. 配置

评测配置：[2_tpt_classification.yaml](../configs/evaluation/2_tpt_classification.yaml)。配置优先级为 `内置默认 < YAML < CLI`；相对路径按仓库根目录解析，CLI 覆盖不改写 YAML。

| 参数 | 含义与约束 |
| --- | --- |
| `data_root`、`model_root` | 数据集父目录、本地 CLIP 权重目录（`RN50.pt`、`ViT-B-16.pt`） |
| `class_index`、`class_names` | ImageNet 1000 类编号/WNID 映射、prompt 类别名称文件 |
| `output_root`、`idea` | 基础输出目录；`idea` 非空时追加 `idea_<name>/`，每次运行新建 `run_<id>/` |
| `datasets`、`models`、`seeds` | 数据集（`imagenetv2`、`imagenet-a`、`imagenet-r`、`imagenet-sketch`）、模型（`RN50`、`ViT-B/16`）与无重复整数随机种子列表 |
| `devices`、`workers_per_gpu`、`num_workers` | 调度设备列表（启动前校验全部设备可用）、单张 GPU 并发任务槽位数（默认 `1`，大显存卡如 49G/96G 可设 `--workers-per-gpu 2`～`3`）与每任务 DataLoader worker 数（进程入口默认限制单进程 OpenMP 线程以避免多进程抢核） |
| `views` | 总视图数（含标准原图视图；`augment: true` 时至少为 `2`，否则至少为 `1`） |
| `selection_fraction`、`selection_fractions`、`fraction_options` | 按比例筛选最低熵视图。YAML 可设单值 `selection_fraction`（未设 `fraction_options` 时自动转为单元素列表）或 `selection_fractions: true` 配合 `fraction_options`；CLI `--selection-fraction <f>` 或 `--selection-fractions <f1> ...` 自动切为比例模式。实际选择 `max(1, int(views × fraction))` 个视图，要求 `0 < fraction ≤ 1` 且 `int(views × fraction) ≥ 1` |
| `selection_counts`、`count_options` | 按数量筛选最低熵视图，与 `selection_fractions` 必须恰有一个为 `true`；CLI `--selection-counts <c1> ...` 自动切为数量模式 |
| `augment`、`only_origin`、`gpu_augment` | 是否生成随机增强视图、是否在 `augment: true` 时额外加入仅用标准原图更新的对照任务、是否启用 GPU `torchvision.transforms.v2` 多视图增强（CLI `--gpu-augment` / `--no-gpu-augment`，默认 `false` 走原版 CPU PIL 路径以严格对齐历史随机流；同一组对比实验内请保持同一设置） |
| `top_k` | 记录 Top-1 至 Top-k（正整数；固定字段 Top-1/Top-5 始终保留） |
| `tta_steps` / `tta_step_options` | 单个更新步数 / 无重复正整数步数列表；YAML 与 CLI（`--tta-steps` / `--tta-step-options`）均二选一。当配置多个步数时，单次任务会自动合并为一条 `max(steps)` 轨迹并在各目标步数记录原图指标 |
| `learning_rate` / `learning_rates` | 单个 AdamW 学习率 / 无重复有限正数列表；YAML 与 CLI（`--learning-rate` / `--learning-rates`）均二选一 |
| `weight_decay` | AdamW 权重衰减系数（有限非负数，默认 `0.01`，`0.0` 表示关闭） |
| `prompt_init` | context 初始化文本（非空字符串或无重复非空字符串列表）；下划线转为空格，分词词数决定 context token 数。CLI `--prompt-init`（单条）与 `--prompt-inits`（多条列表）互斥 |
| `resolution`、`print_frequency`、`log_file`、`limit`、`subset_ratio` | 模型输入分辨率（默认 `224`）、进度日志间隔、带时间戳日志基础名、前 N 张样本截断（仅用于 smoke test）、按类别均匀抽样快筛比例 `subset_ratio`（`(0, 1]`，与 `limit` 互斥；`< 1.0` 时自动追加 `_subset<比例>` 隔离输出目录） |
| `plot.enabled`、`plot.kind`、`plot.config` | 是否在评测后自动绘图（CLI `--plot` / `--no-plot`）、绘图类型（`auto` 自动识别、`ablation` 一维消融图或 `lr_steps` 二维联合图，CLI `--plot-kind`）、绘图配置路径（CLI `--plot-config`） |

任务按 `models × datasets × prompt_init × 筛选设置 × learning_rate × tta_steps × seeds` 展开（`augment: true` 且 `only_origin: true` 时，再按 `models × datasets × prompt_init × learning_rate × tta_steps × seeds` 追加原图任务），按 `devices` 顺序轮询进入各卡串行队列，单个任务不跨卡拆分。可消融参数清单与 `only_origin` 细则见 [TPT 超参数消融](3_tpt_ablations.md#2-可消融参数清单与协议约束)。

## 3. 小规模验证（Smoke test）

```bash
python scripts/2_evaluate_tpt.py \
  --config configs/evaluation/2_tpt_classification.yaml \
  --models ViT-B/16 --datasets imagenet-a \
  --devices cuda:0 --seeds 42 --num-workers 0 \
  --views 8 --selection-fraction 0.25 --limit 8 \
  --output-root smoke_test/outputs/2_tpt_classification --idea smoke
```

完成检查：终端输出 `[INFO] scheduling 1 TPT jobs...`、`[RESULT] cuda:0 ...` 与 `[INFO] wrote seed-specific TPT results under ...`；核对 `smoke_test/outputs/2_tpt_classification/idea_smoke/run_<id>/` 下的运行完成标记 `metadata/COMPLETED.json`、任务完成标记 `task_<参数组合>/seed_42/metadata/COMPLETED.json`（及 `COMPUTE_COMPLETED.json`）、逐 seed 记录 `seed_42/metrics/results.csv`，以及汇总表 `summary/metrics/average_results.csv`、`summary/metrics/selection_fraction_chart_data.csv`。小样本指标仅用于验证流程，不能作为实验结论。

验证多卡调度时，将上例改为 `--devices cuda:0 cuda:1 --seeds 42 123 --idea multigpu_smoke`，将生成 2 个任务分别在两张 GPU 上运行，输出位于 `smoke_test/outputs/2_tpt_classification/idea_multigpu_smoke/run_<id>/`，同样检查两份任务级 `metadata/COMPLETED.json` 与运行根目录 `metadata/COMPLETED.json`。测试吞吐时可将 `--limit` 改为 `500`，固定其余参数比较 `--num-workers 0`、`2`、`4` 的耗时（仍输出至 `smoke_test/outputs/2_tpt_classification/`）。

## 4. 正式评测

```bash
python scripts/2_evaluate_tpt.py \
  --config configs/evaluation/2_tpt_classification.yaml
```

当前 `2_tpt_classification.yaml` 默认设置 `idea: prompt_4`、`devices: [cuda:1]`、`models: [ViT-B/16]`、`datasets: [imagenet-a]`、`seeds: [123]`、`prompt_init: photo of`、`views: 64`、`fraction_options: [0.1]`、`plot.enabled: false`，共 1 个任务，输出写入 `runs/2_tpt_classification/idea_prompt_4/run_<id>/`。

**单卡主机（仅 `cuda:0`）必须显式覆盖设备**（否则启动校验 `cuda:1` 会报错退出）：

```bash
python scripts/2_evaluate_tpt.py \
  --config configs/evaluation/2_tpt_classification.yaml \
  --devices cuda:0
```

如需隔离实验分组，追加 `--idea entropy_v1`，结果写入 `runs/2_tpt_classification/idea_entropy_v1/run_<id>/`。正式运行完成后，终端输出全部任务的 `[RESULT]` 行与末尾 `[INFO] wrote seed-specific TPT results under ...`，并确认运行根目录 `metadata/COMPLETED.json`、各任务目录 `task_<参数组合>/seed_<seed>/metadata/COMPLETED.json` 与 `summary/metrics/average_results.md` 已生成。

## 5. 输出

```text
<output_root>/[idea_<name>/]run_<id>/
├── metadata/
│   ├── resolved_config.yaml
│   └── COMPLETED.json
├── logs/
│   └── run_<timestamp>.log
├── seed_<seed>/
│   ├── logs/run_<timestamp>.log
│   └── metrics/results.{json,csv}
├── task_<model>__<dataset>__<hash>/
│   ├── metadata/combination.json
│   ├── seed_<seed>/
│   │   ├── metadata/{task_result,COMPUTE_COMPLETED,COMPLETED}.json
│   │   ├── metrics/{results,average_results,selection_fraction_results}.{json,csv,md}
│   │   ├── metrics/selection_fraction_chart_data.csv
│   │   └── plots/                 # 仅 plot.enabled=true 时生成（另含 metadata/task_plot_config.json）
│   └── summary/
│       └── metrics/{results,average_results,selection_fraction_results}.{json,csv,md}
└── summary/
    ├── metrics/
    │   ├── results.{json,csv}
    │   ├── average_results.{json,csv,md}
    │   ├── selection_fraction_results.{json,csv,md}
    │   └── selection_fraction_chart_data.csv
    └── plots/                     # 默认 plot.enabled=false 不创建；启用时保存 PNG/PDF 与独立重绘包
```

- **扩展名差异**：顶层 `seed_<seed>/metrics/results.{json,csv}` 与 `summary/metrics/results.{json,csv}` 仅导出 `.json` 和 `.csv`（无 `.md`）；`average_results`、`selection_fraction_results`（以及 `task_<...>/seed_<seed>/metrics/results` 和 `task_<...>/summary/metrics/results`）均同时导出 `.{json,csv,md}`。
- **跨 seed 聚合**：每个任务完成时立即写入 `task_<...>/seed_<seed>/` 并刷新对应 `seed_<seed>/metrics/results.{json,csv}`；全部任务完成后，按 `(model, dataset, prompt_init, selection_fraction/only_origin, learning_rate, tta_steps)` 分组计算跨 seed 算术均值与总体标准差（`ddof=0`；单 seed 标准差为 `0.0`），不同提示词、LR 或步数严格分开汇总。
- **核心字段**：逐任务记录包含 `evaluation_view: "original"`、`learning_rate`、`tta_steps`、`weight_decay`、`prompt_init`，以及 `[0, 1]` 范围的 `topk_accuracy`、`zero_shot_topk_accuracy` 列表；`selection_fraction_chart_data.csv` 保存全精度百分比指标供绘图脚本直接读取。
- **自动绘图说明**：`2_tpt_classification.yaml` 默认 `plot.enabled: false`，因此不生成 `plots/`；当 `plot.enabled: true` 时（默认 `plot.kind: ablation`），使用实验 3 绘图器 `3_plot_tpt_ablations.py` 生成图像与便携重绘包，详见 [绘图与独立重绘](3_tpt_ablations.md#6-绘图与独立重绘)。
