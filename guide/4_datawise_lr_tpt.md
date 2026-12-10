# 4. Data-wise Learning-rate Selection TPT

对每张测试图像在候选学习率集合上无监督选择使所选低熵视图最终预测熵最低的学习率，再用对应更新后的 prompt 对标准原图分类。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录执行（切换目录时显式写出 `cd`）。

**评测与输出约定**：TPT 更新使用增广及低熵筛选视图，最终评测的 loss、预测概率与准确率一律使用标准原图视图 `views[:1]`（$p_0=\mathrm{softmax}(z(x_0;\theta))$）。输出层级、`png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 方法

每张测试图像独立执行以下步骤（冻结 CLIP 图像与文本编码器，ImageNet-A/R 使用各自 200 候选类，ImageNet-V2/Sketch 使用 1000 类）：

1. 生成 1 个标准中心裁剪原图视图 `views[:1]` 和 `views - 1` 个随机增强视图，用初始 prompt 前向并固定最低熵视图索引 `selected_indices`。
2. 所有候选 LR 均从同一初始 prompt $\theta_0$、空 AdamW state 与同一批所选视图出发（最终熵并列最低时取 `candidate_lrs` 中排名靠前的较小 LR）。
3. **一步设置（`tta_steps == 1`）**：各候选共享一次初始反向传播梯度 $g$，按首步偏置修正 AdamW 闭式公式 $\theta(\eta)=\theta_0(1-\eta\lambda)-\eta\,\frac{g}{|g|+\epsilon}$ 构造候选 prompt，无梯度前向评估所选视图最终平均预测熵；选定最优 LR 后回到 $\theta_0$ 执行一次真实 `optimizer.step()`（内置校验闭式结果与 `optimizer.step()` 一致）。
4. **多步设置（`tta_steps >= 2`）**：多步无法跨 LR 共享梯度，为每个候选 LR（`lr > 0`）独立运行固定 LR 的完整 `tta_steps` 轨迹，比较所选视图最终平均预测熵并采用最优 prompt（开销约随 `候选数 × tta_steps` 增长，例如 9 个 LR × 3 步需 27 次候选反向传播）。
5. 用选中的 prompt 对标准原图视图 `views[:1]` 前向分类，随后重置 prompt 进入下一张图像。测试标签仅用于 Top-k 评测统计，不参与视图或 LR 选择。CUDA AMP 梯度溢出时自动降低 scale 并从同一初始状态重算该步，重试次数与最终 scale 记入日志和逐样本记录。

## 2. 配置与调度

评测配置：[4_datawise_lr_tpt.yaml](../configs/evaluation/4_datawise_lr_tpt.yaml)。配置优先级为 `内置默认 < YAML < CLI`；相对路径按仓库根目录解析，CLI 不改写 YAML。

| 字段 | 含义与约束 |
| --- | --- |
| `data_root`、`model_root`、`class_index`、`class_names` | 数据集父目录、CLIP 权重目录、ImageNet 类别编号映射与类名文件 |
| `output_root`、`idea`、`run_name` | 输出根目录、可选 `idea_<name>/`、运行目录后缀 `run_<run_name>`；`run_name: null` 时用时间戳，同名运行目录拒绝覆盖 |
| `datasets`、`models`、`seeds` | 无重复的数据集（`imagenetv2`、`imagenet-a`、`imagenet-r`、`imagenet-sketch`）、模型（`RN50`、`ViT-B/16`）与整数随机种子列表 |
| `devices`、`num_workers` | GPU 任务设备列表（启动前校验全部可用）与每任务 DataLoader CPU worker 数（`num_workers` 不增加 GPU 并发） |
| `views` | 每张图像的总视图数（含标准原图视图，至少为 `2`） |
| `selection_fractions`、`fraction_options` | fraction 模式开关及候选比例，实际选 `int(views × fraction)` 个视图且须 `≥ 1`；CLI `--selection-fractions` 自动切为该模式 |
| `selection_counts`、`count_options` | count 模式开关及候选数量（位于 `[1, views]`），与 `selection_fractions` 必须恰有一个为 `true`；CLI `--selection-counts` 自动切为该模式 |
| `candidate_lrs` | 非空、**严格升序**、无重复、有限非负候选 LR 列表（CLI `--candidate-lrs`）；仅包含 `0.0` 时才允许选择“不更新” |
| `tta_steps` / `tta_step_options` | 单个正整数更新步数 / 无重复正整数步数列表；YAML 与 CLI（`--tta-steps` / `--tta-step-options`）均二选一 |
| `weight_decay`、`prompt_init`、`top_k` | 所有候选共用的有限非负 AdamW 权重衰减、初始提示词文本、记录 Top-1 至 Top-k（固定保留 Top-1/Top-5） |
| `resolution`、`print_frequency`、`limit`、`log_file` | 输入分辨率（`224`）、进度日志间隔、每任务前 N 个样本上限（`null` 为全量）、日志基础名 |
| `plot.enabled`、`plot.config` | 自动绘图开关与绘图配置路径；CLI 支持 `--plot` / `--no-plot` 显式开关自动绘图 |

完整任务按 `models × datasets × 筛选设置 × tta_step_options × seeds` 展开，`candidate_lrs` 在单图内部搜索而不展开为多任务。任务按配置顺序轮询分配到 `devices` 队列，每张 GPU 串行执行完整任务，不跨卡拆分；任务数少于设备数时仅使用排在前面的设备。启动行 `N tasks (S seeds, M tasks/seed)` 中 `tasks` 含 seed 维度、`tasks/seed` 不含；已启动进程不会自动热加载代码或调度改动，修改后需重新启动运行。

## 3. 小规模验证（Smoke test）

一步流程验证：

```bash
python scripts/4_evaluate_datawise_lr_tpt.py \
  --config configs/evaluation/4_datawise_lr_tpt.yaml \
  --models ViT-B/16 --datasets imagenet-a \
  --devices cuda:0 --seeds 42 --num-workers 0 \
  --views 8 --selection-counts 1 \
  --candidate-lrs 0.001 0.005 --tta-steps 1 --limit 2 \
  --output-root smoke_test/outputs/4_datawise_lr_tpt --idea smoke
```

一步验证输出位于 `smoke_test/outputs/4_datawise_lr_tpt/idea_smoke/run_<id>/`。在同一命令上替换以下参数即可分别验证多步分支与多卡调度：

| 检查项 | 替换参数 | 预期终端日志与文件检查 |
| --- | --- | --- |
| 多步分支 | 将 `--selection-counts 1 --tta-steps 1 --idea smoke` 替换为 `--selection-counts 1 2 --tta-step-options 1 2 --idea multistep_smoke` | `[INFO] data-wise LR TPT: 4 tasks (1 seeds, 4 tasks/seed)`；`smoke_test/outputs/4_datawise_lr_tpt/idea_multistep_smoke/run_<id>/` 下生成 4 个 `<参数组合>/seed_42/metadata/COMPLETED.json` 与顶层 `metadata/COMPLETED.json` |
| 多卡调度 | 将 `--devices cuda:0 --seeds 42 --idea smoke` 替换为 `--devices cuda:0 cuda:1 --seeds 42 123 --idea multigpu_smoke` | `[INFO] data-wise LR TPT: 2 tasks (2 seeds, 1 tasks/seed), devices=cuda:0, cuda:1`；`smoke_test/outputs/4_datawise_lr_tpt/idea_multigpu_smoke/run_<id>/` 下生成 `summary/by_seed/seed_{42,123}/` 与 `summary/metrics/average_results.csv` |

完成检查：终端输出 `[SUCCESS] seed=...`、`[SUCCESS] generated ... plot artifacts` 与 `[SUCCESS] results written to ...`；核对对应 `run_<id>/` 下的 `metadata/COMPLETED.json`、`vit-b-16__imagenet-a__count_1__steps_1/seed_42/predictions/sample_lr_selection.{jsonl,json,csv}`、`summary/reports/summary.md` 以及 `summary/plots/ViT-B-16_imagenet-a/count_1/{png,pdf}/`。小样本运行仅用于验证执行、汇总和绘图流程。

## 4. 正式评测

```bash
python scripts/4_evaluate_datawise_lr_tpt.py \
  --config configs/evaluation/4_datawise_lr_tpt.yaml
```

当前 `4_datawise_lr_tpt.yaml` 配置 `idea: entropy_min_imagenet_a_2_seeds`、`devices: [cuda:0, cuda:1]`、`models: [ViT-B/16]`、`datasets: [imagenet-a]`、`seeds: [42, 123]`、`views: 64`、`count_options: [1]`、`tta_step_options: [1]`、9 个候选 LR（`0.0005`–`0.05`）与 `weight_decay: 0.01`，共 2 个任务在 `cuda:0`、`cuda:1` 上并行执行，结果写入 `runs/4_datawise_lr_tpt/idea_entropy_min_imagenet_a_2_seeds/run_<id>/`。

**单卡主机（仅 `cuda:0`）必须显式覆盖设备**：

```bash
python scripts/4_evaluate_datawise_lr_tpt.py \
  --config configs/evaluation/4_datawise_lr_tpt.yaml \
  --devices cuda:0
```

多步实验可追加 `--tta-step-options 1 2 3 --idea entropy_min_steps_1_2_3`（建议全量运行前先完成上节多步 smoke 验证）。完成检查：终端输出全部任务的 `[SUCCESS] seed=...`、`[SUCCESS] generated ... plot artifacts` 与 `[SUCCESS] results written to ...`，且运行根目录生成 `metadata/COMPLETED.json`、各任务目录生成 `<参数组合>/seed_<seed>/metadata/{COMPUTE_COMPLETED,PLOTS_COMPLETED,COMPLETED}.json`。

## 5. 输出、统计与结果解释

```text
<output_root>/[idea_<name>/]run_<id>/
├── metadata/{resolved_config.yaml, COMPLETED.json}
├── logs/run_<timestamp>.log
├── <model_slug>__<dataset>__<selection>__steps_<steps>/
│   ├── metadata/combination.json
│   ├── seed_<seed>/
│   │   ├── metadata/{task_result,COMPUTE_COMPLETED,PLOTS_COMPLETED,COMPLETED}.json
│   │   ├── logs/task.log
│   │   ├── predictions/sample_lr_selection.{jsonl,json,csv}
│   │   ├── metrics/{results,summary_results}.{json,csv,md}
│   │   ├── metrics/lr_distribution.{json,md}
│   │   ├── metrics/{accuracy,lr_distribution}_plot_data.csv
│   │   ├── reports/summary.md
│   │   └── plots/                 # 单任务 PNG/PDF 与独立重绘包（plot.enabled=true）
│   └── summary/
│       └── metrics/{results,average_results,lr_distribution}.{json,csv,md}
├── seed_<seed>/
│   └── metrics/results.{json,csv,md}
└── summary/
    ├── metrics/{results,average_results}.{json,csv,md}
    ├── metrics/lr_distribution.{json,md}
    ├── metrics/{accuracy,lr_distribution}_plot_data.csv
    ├── reports/summary.md
    ├── plots/                     # 跨 seed 图表与便携重绘包（plot.enabled=true）
    └── by_seed/seed_<seed>/
        ├── metrics/{results,summary_results}.{json,csv,md}
        ├── metrics/lr_distribution.{json,md}
        ├── metrics/{accuracy,lr_distribution}_plot_data.csv
        ├── reports/summary.md
        └── plots/
```

- **单 seed 与跨 seed 表名区分**：单 seed 作用域（`<参数组合>/seed_<seed>/metrics/` 与 `summary/by_seed/seed_<seed>/metrics/`）统计表命名为 `summary_results.{json,csv,md}`；跨 seed 作用域（`<参数组合>/summary/metrics/` 与 `summary/metrics/`）统计表命名为 `average_results.{json,csv,md}`。`summary/reports/summary.md` 同时汇总逐任务结果、跨 seed 统计与 LR 选择分布。
- **统计与完成标记**：`predictions/sample_lr_selection.jsonl` 每处理完 1 张图立即追加，任务结束后导出同目录 `.json`/`.csv` 并写入 `metadata/COMPUTE_COMPLETED.json`，单任务绘图成功后写入 `metadata/PLOTS_COMPLETED.json` 和 `metadata/COMPLETED.json`；整次运行的 `metadata/COMPLETED.json` 在全部任务、汇总与绘图均成功后才写入。跨 seed 均值按相同 `(model, dataset, selection_mode, selection_value, tta_steps)` 计算（LR 比例先在各 seed 内算 `count / samples`，再跨 seed 求均值），不确定性统一使用**样本标准差（`ddof=1`）**；单 seed 时标准差未定义，JSON 为 `null`，CSV 留空，Markdown 显示 `n/a`。
- **结果解释**：
  - 筛选视图预测熵最低不保证分类正确，应联合检查候选 LR 选择分布、原图熵减少量、预测翻转（`prediction_changed`）与 Top-1/Top-5 准确率。若大量样本集中在 `candidate_lrs` 上下边界，应先扩展或平移候选区间再解释“最优学习率”。
  - **搜索诊断熵与原图评测熵严格分离**：记录均携带 `evaluation_view: "original"` 与 `lr_selection_objective_view: "selected"`。其中 `candidate_entropies`、`optimizer_initial_entropy`、`optimizer_selected_entropy` 在所选低熵视图上计算，仅反映无监督 LR 搜索目标；`initial_entropy`、`selected_entropy`（选定 LR 后的原图熵）、`entropy_reduction` 及其 `average_*` 汇总均在标准原图 `views[:1]` 上计算，因此选出的 LR 可能降低筛选视图熵的同时令原图熵升高。

## 6. 绘图与独立重绘

自动绘图配置：[4_datawise_lr_tpt_plots.yaml](../configs/visualization/4_datawise_lr_tpt_plots.yaml)。在 `summary/plots/`、`summary/by_seed/seed_<seed>/plots/` 与各任务的 `plots/` 下，图表按 `<model>_<dataset>/<selection>/{png,pdf}/` 分组保存——其中 `<model>` 将 `/` 替换为 `-` 并保留大小写，`<selection>` 将小数点替换为 `p`（例如 `ViT-B-16_imagenet-a/count_1/`）：

```text
<plots_root>/
├── accuracy_plot_data.csv
├── lr_distribution_plot_data.csv
├── datawise_lr_tpt_plots_config.json
├── 4_plot_datawise_lr_tpt.py
└── <model>_<dataset>/<selection>/
    ├── png/{lr_selection_distribution,accuracy_bar,accuracy_line}.png
    └── pdf/{lr_selection_distribution,accuracy_bar,accuracy_line}.pdf
```

| 图名（`png/` 与 `pdf/`） | 内容 |
| --- | --- |
| `lr_selection_distribution` | 各候选 LR 被选中的样本百分比（多 `tta_steps` 时分组并列展示，多 seed 含样本标准差误差棒） |
| `accuracy_bar`、`accuracy_line` | `CLIP zero-shot` 与各更新步数下 Data-wise LR 的 Top-1 / Top-5 准确率柱状图与折线图 |

**场景 A：在仓库根目录独立重绘**

默认读取 `4_datawise_lr_tpt.yaml` 输出目录下最近一次已完成（含 `metadata/COMPLETED.json`）运行的 `summary/metrics/`，输出到 `summary/plots/`：

```bash
python scripts/4_plot_datawise_lr_tpt.py \
  --config configs/visualization/4_datawise_lr_tpt_plots.yaml
```

重绘指定 `run_<id>/`（若仅重绘单个 seed，将三处 `summary/` 替换为 `summary/by_seed/seed_42/`）：

```bash
python scripts/4_plot_datawise_lr_tpt.py \
  --config configs/visualization/4_datawise_lr_tpt_plots.yaml \
  --accuracy-data runs/4_datawise_lr_tpt/idea_entropy_min_imagenet_a_2_seeds/run_<id>/summary/metrics/accuracy_plot_data.csv \
  --distribution-data runs/4_datawise_lr_tpt/idea_entropy_min_imagenet_a_2_seeds/run_<id>/summary/metrics/lr_distribution_plot_data.csv \
  --output-dir runs/4_datawise_lr_tpt/idea_entropy_min_imagenet_a_2_seeds/run_<id>/summary/plots
```

**场景 B：使用便携重绘包离线重绘**

每个 `plots/` 根目录保存了全精度 `accuracy_plot_data.csv`、`lr_distribution_plot_data.csv`、`datawise_lr_tpt_plots_config.json` 与 `4_plot_datawise_lr_tpt.py`。复制整个 `plots/` 目录或修改 JSON 配置后，进入该目录直接运行即可重绘（终端输出 `[SUCCESS] generated <N> data-wise LR TPT figures`，无需数据集、权重或重新评测）：

```bash
cd <run_root>/summary/plots
python 4_plot_datawise_lr_tpt.py --config datawise_lr_tpt_plots_config.json
```
