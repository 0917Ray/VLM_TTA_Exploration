# 3. TPT 超参数消融

基于共享评测引擎 `evaluate_tpt.py`，使用**单一配置文件** [3_tpt_ablations.yaml](../configs/evaluation/3_tpt_ablations.yaml) 与统一入口 `scripts/3_evaluate_tpt_ablations.py` 完成 TPT 的各类超参数消融实验。不同消融实验只需在该配置文件中修改列表项并自定义 `idea` 实验名，绘图器会根据本次实际扫描的维度自动匹配一维柱状/折线图、提示词配对柱状图或 `LR × steps` 二维热力图。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录执行（切换目录时显式写出 `cd`）。标准单配置协议细节见 [2. TPT 图像分类](2_tpt_classification.md)。

**评测与输出约定**：TPT 更新使用增广及低熵筛选视图，最终评测的 loss、预测概率与准确率一律使用标准原图视图 `views[:1]`（$p_0=\mathrm{softmax}(z(x_0;\theta))$）。输出层级、`png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 单配置消融工作流

每次开展新的消融实验，按以下三步操作：

1. **自定义实验名**：在 [3_tpt_ablations.yaml](../configs/evaluation/3_tpt_ablations.yaml) 中修改 `idea: <实验名>`（例如 `count_ablation`、`fraction_ablation`、`prompt_init`、`one_step_lr`、`lr_steps`），产物自动隔离至 `runs/3_tpt_ablations/idea_<实验名>/run_<id>/`。
2. **编辑目标消融参数的候选列表**：用 YAML 列点（`- ...`）放开目标消融维度的多个候选值，其余非目标消融维度保持单元素列表，避免无意触发高维笛卡尔积。
3. **启动评测与自动出图**：运行 `python scripts/3_evaluate_tpt_ablations.py`。默认 `plot.kind: auto` 会按实际变化的维度自动选用 [3_tpt_ablations_plots.yaml](../configs/visualization/3_tpt_ablations_plots.yaml)（一维）或 [3_tpt_lr_steps_plots.yaml](../configs/visualization/3_tpt_lr_steps_plots.yaml)（二维 `LR × steps`）。

任务展开规模由各列表长度的笛卡尔积决定，并按 `devices` 顺序轮询分配（每张 GPU 同一时刻串行运行 1 个子任务，启动前严格校验 `devices` 中列出的全部 GPU）：

$$\text{总任务数} = |\text{models}| \times |\text{datasets}| \times |\text{prompt\_init}| \times \bigl(|\text{筛选列表}| + \mathbb{I}[\text{augment}\land\text{only\_origin}]\bigr) \times |\text{learning\_rates}| \times |\text{tta\_step\_options}| \times |\text{seeds}|$$

配置优先级为 `内置默认 < YAML < CLI`（CLI 临时覆盖不改写 YAML 文件）。

## 2. 可消融参数清单与协议约束

### 2.1 支持在单次运行内用列表（`- ...`）展开消融的参数

以下参数均可在 [3_tpt_ablations.yaml](../configs/evaluation/3_tpt_ablations.yaml) 中直接配置为多元素列表：

| 消融维度 | YAML 参数与列点写法 | 取值约束与互斥规则 | CLI 覆盖标志 | 单轴/二维扫描自动生成图表（`plot.kind: auto`） |
| --- | --- | --- | --- | --- |
| 低熵视图数量 | `selection_counts: true` + `count_options` 列点（可配合 `only_origin: true`） | 与 `selection_fractions` 必须恰有一个为 `true`；元素须为 `[1, views]` 内无重复整数 | `--selection-counts 1 2 3 ...`（自动切为数量模式） | `selection_fraction_{bar,line}.{png,pdf}`（横轴 `selection_count`） |
| 低熵视图比例 | `selection_fractions: true`（`selection_counts: false`）+ `fraction_options` 列点 | 元素须为 `(0, 1]` 内无重复浮点数，且满足 `int(views × f) ≥ 1` | `--selection-fractions 0.02 0.05 0.1`（单值 `--selection-fraction`） | `selection_fraction_{bar,line}.{png,pdf}`（横轴 `selection_percent`） |
| 初始提示词 | `prompt_init` 列点（如 `- a photo of a`、`- a picture of a`） | 非空无重复字符串列表；下划线 `_` 转为空格，按空格分词的词数决定可学习 token 数 `n_ctx` | `--prompt-inits "..." "..."`（与单条 `--prompt-init` 互斥） | `prompt_init_bar.{png,pdf}`（逐模板并排配对 `Zero-shot` 与 `TPT` Top-1/Top-5 柱，关闭折线与跨模板零样本混算） |
| 学习率（LR） | `learning_rates` 列点（如 `- 0.001`、`- 0.005`） | 无重复有限正数列表；YAML 中与单值 `learning_rate` 二选一 | `--learning-rates 0.001 0.005 ...`（与 `--learning-rate` 互斥） | `learning_rate_{bar,line}.{png,pdf}`（折线图自动用五角星标出最优 LR） |
| 更新步数 | `tta_step_options` 列点（如 `- 1`、`- 2`、`- 5`） | 无重复正整数列表；YAML 中与单值 `tta_steps` 二选一 | `--tta-step-options 1 2 5`（与 `--tta-steps` 互斥） | `tta_steps_{bar,line}.{png,pdf}`（折线图自动用五角星标出最优步数） |
| `LR × steps` 联合网格 | 同时在 `learning_rates` 与 `tta_step_options` 中列多个值（其余消融轴保持单值） | 过滤后的 `LR × steps` 网格须完整无缺失 | `--learning-rates ... --tta-step-options ...` | 自动切换至 `summary/plots/lr_steps/`，输出热力图、逐 LR 最优步数/最优准确率图与逐 LR 步数曲线 |
| 模型与数据集 | `models` 列点（`ViT-B/16`、`RN50`）、`datasets` 列点（`imagenet-a`、`imagenetv2`、`imagenet-r`、`imagenet-sketch`） | 非空无重复合法名称列表 | `--models ...`、`--datasets ...` | 单 `(model, dataset)` 直接写入 `summary/plots/`；多组合自动按 `<dataset>/<model_slug>/` 分目录出图 |
| 随机种子 | `seeds` 列点（如 `- 11`、`- 42`、`- 123`） | 非空无重复整数列表 | `--seeds 11 42 123` | 不增加横轴刻度，自动跨 seed 计算均值与总体标准差（`ddof=0`）并绘制误差棒 |

### 2.2 通过分次运行（自定义不同 `idea`）对比的单值控制参数

以下参数在单次运行内取单一全局值；需对其消融时，修改参数值并同步更改 `idea`（或通过 CLI 覆盖）分次运行对比：

- **`views`**：每张图像生成的总视图数（含 1 张标准原图视图，默认 `64`；`augment: true` 时须 `≥ 2`）。例如对比 `views: 16 / 32 / 64 / 128`。
- **`augment` 与 `only_origin`**：
  - `augment: true` 且 `only_origin: true`：保留多视图增广扫描，同时额外跑一组仅用单张标准原图更新的 `Only origin` 对照组；
  - `augment: false`（或 CLI `--no-augment`，会自动置 `only_origin: true`）：关闭随机增强、每图仅生成 1 张原图视图，此时 `count_options` 只能为 `[1]`、`fraction_options` 只能为 `[1.0]`。
- **`weight_decay`**：AdamW 权重衰减系数（`≥ 0`，默认 `0.01`，`0.0` 关闭衰减；CLI `--weight-decay`）。
- **`class_names` 与 `resolution`**：提示词类别词表 JSON（CLI `--class-names`）与图像输入分辨率（默认 `224`，CLI `--resolution`）。

### 2.3 多维自定义组合、高吞吐调度与快筛加速

- **轨迹自动合并与冻结特征复用（无损提速）**：每张测试图像的冻结视觉编码仅在 Step 0 计算一次；当 `tta_step_options` 含多个步数（如 `1..10`）时，同一 `(model, dataset, prompt, selection, lr, seed)` 会自动合并为 **1 条 `max(steps)` 轨迹**并在各目标步数记录原图指标（7 个 LR × 10 个步数仅需跑 **7 个轨迹任务**，结果与拆成 70 个独立任务一致）。
- **大显存单卡多路并发（`workers_per_gpu` / `--workers-per-gpu`）**：单个 TPT 任务仅占约 `4.4 GB` 显存。在 49G（RTX 5880 Ada）或 96G（PRO 6000）大显存服务器上可设 `--workers-per-gpu 2`（如 `--devices cuda:0 cuda:1 --workers-per-gpu 2` 用 2 张卡跑 4 路并发，腾出其余显卡）。
- **分层均匀子集快筛（`subset_ratio` / `--subset-ratio`）**：大网格初筛可传 `--subset-ratio 0.2`（按每个类别固定种子均匀抽取 20% 样本，覆盖全部候选类，避免 `--limit` 仅截取字典序前几个类别的偏置；与 `--limit` 互斥）。开启 `< 1.0` 时输出目录自动追加 `_subset0p2` 后缀与正式全量结果物理隔离。
- **可选 GPU 多视图增强（`gpu_augment` / `--gpu-augment`）**：默认 `false` 保持原版 CPU PIL 增强随机流；大规模扫参探索可开启 `--gpu-augment` 改用 GPU `torchvision.transforms.v2` 生成随机视图（同一张对比表或逐样本配对实验请保持同一 `gpu_augment` 设置）。
- **提示词零样本防混算与三维以上切片出图**：`x_column: auto` 识别到 `prompt_init` 扫描时自动绘制逐模板配对柱状图并拦截跨模板零样本混算；若同时放开两个及以上非 `(LR, steps)` 超参数轴，汇总统计表均完整落盘，`plot.kind: auto` 会提示在 [3_tpt_ablations_plots.yaml](../configs/visualization/3_tpt_ablations_plots.yaml) 中通过 `data.<维度>` 筛选任意一维切片独立出图。

## 3. 小规模验证（Smoke test）

在单张 GPU 上基于同一份配置文件通过 CLI 快速验证一维消融（数量、提示词、学习率）与二维 `LR × steps` 网格的执行及自动绘图链路：

```bash
# 1. 低熵视图数量消融（count=1,2 + Only origin 共 3 任务 -> 自动输出 selection_fraction_{bar,line}）
python scripts/3_evaluate_tpt_ablations.py \
  --views 8 --selection-counts 1 2 \
  --devices cuda:0 --seeds 42 --num-workers 0 --limit 2 \
  --output-root smoke_test/outputs/3_tpt_ablations --idea smoke_selection

# 2. 初始提示词消融（2 任务 -> 自动输出逐模板 Zero-shot vs TPT 配对柱图 prompt_init_bar）
python scripts/3_evaluate_tpt_ablations.py \
  --views 8 --selection-counts 1 \
  --prompt-inits "a photo of a" "a picture of a" \
  --devices cuda:0 --seeds 42 --num-workers 0 --limit 2 \
  --output-root smoke_test/outputs/3_tpt_ablations --idea smoke_prompt

# 3. 单步学习率消融（2 任务 + Only origin 视 YAML 而定；CLI 也可直接测纯 LR 扫描）
python scripts/3_evaluate_tpt_ablations.py \
  --views 8 --selection-counts 1 --learning-rates 0.001 0.005 \
  --devices cuda:0 --seeds 42 --num-workers 0 --limit 2 \
  --output-root smoke_test/outputs/3_tpt_ablations --idea smoke_lr

# 4. LR × steps 二维联合消融（在 YAML 将 only_origin 设为 false 或仅测二维切片时自动输出热力图）
python scripts/3_evaluate_tpt_ablations.py \
  --plot-kind lr_steps --plot-config configs/visualization/3_tpt_lr_steps_plots.yaml \
  --views 8 --selection-counts 1 --learning-rates 0.002 0.005 --tta-step-options 1 2 \
  --devices cuda:0 --seeds 42 --num-workers 0 --limit 2 \
  --output-root smoke_test/outputs/3_tpt_ablations --idea smoke_lr_steps
```

> 说明：[3_tpt_ablations.yaml](../configs/evaluation/3_tpt_ablations.yaml) 默认 `only_origin: true`。若仅通过 CLI 在默认 YAML 上覆盖 `--learning-rates`（未修改 YAML 中的 `only_origin: false`），运行会额外包含 `Only origin` 对照任务（使筛选轴也有 2 个取值）；正式做纯 `LR`、`prompt_init` 或 `LR × steps` 消融时，在 YAML 中将 `only_origin` 设为 `false`、`count_options` 保留 `[- 1]` 即可让 `plot.kind: auto` 全自动识别。

成功判据：每次运行均打印全部任务的 `[RESULT]` 行与末尾 `[INFO] wrote seed-specific TPT results under ...`；对应 `smoke_test/outputs/3_tpt_ablations/idea_smoke_<类型>/run_<id>/` 下生成 `metadata/COMPLETED.json`、各子任务 `task_<...>/seed_42/metadata/{COMPUTE_COMPLETED,PLOTS_COMPLETED,COMPLETED}.json` 及 `summary/plots/` 下的 PNG/PDF 图表。小样本指标仅用于验证链路。

## 4. 正式评测

修改 [3_tpt_ablations.yaml](../configs/evaluation/3_tpt_ablations.yaml) 中的 `idea` 与目标消融列表后，直接执行：

```bash
python scripts/3_evaluate_tpt_ablations.py
```

单卡或少卡机器（YAML 默认列出 `cuda:0`–`cuda:3`）可通过 CLI 覆盖可用 GPU：

```bash
python scripts/3_evaluate_tpt_ablations.py --devices cuda:0
```

常见消融在 [3_tpt_ablations.yaml](../configs/evaluation/3_tpt_ablations.yaml) 中的配置改法示例：

- **默认：低熵视图数量消融**：`idea: count_ablation`，`only_origin: true`，`selection_counts: true`，`count_options: [1..10]`，`prompt_init: [a photo of a]`，`learning_rates: [0.005]`，`tta_step_options: [1]`（共 11 个任务）。
- **初始提示词消融**：改 `idea: prompt_ablation`，`only_origin: false`，`count_options: [1]`，在 `prompt_init:` 下用 `- ...` 列出多条候选提示词。
- **单步学习率消融**：改 `idea: one_step_lr`，`only_origin: false`，`count_options: [1]`，在 `learning_rates:` 下取消注释候选学习率列表。
- **学习率 × 更新步数二维消融**：改 `idea: lr_steps`，`only_origin: false`，`count_options: [1]`，同时在 `learning_rates:` 与 `tta_step_options:` 下用 `- ...` 列出多组候选值（例如 7 个 LR × 10 个步数 = 70 个任务，可按需调整 `weight_decay: 0.05`）。

## 5. 输出结构、统计口径与结果解释

设 `<run_root>` 为 `runs/3_tpt_ablations/idea_<idea>/run_<id>/`：

```text
<run_root>/
├── metadata/{resolved_config.yaml, COMPLETED.json}
├── logs/run_<timestamp>.log
├── seed_<seed>/
│   ├── logs/run_<timestamp>.log
│   └── metrics/results.{json,csv}
├── task_<model>__<dataset>__<hash>/
│   ├── metadata/combination.json
│   ├── seed_<seed>/
│   │   ├── metadata/{task_result,task_plot_config,COMPUTE_COMPLETED,PLOTS_COMPLETED,COMPLETED}.json
│   │   ├── metrics/{results,average_results,selection_fraction_results}.{json,csv,md}
│   │   ├── metrics/selection_fraction_chart_data.csv
│   │   └── plots/                     # 单任务即时 PNG/PDF 与独立重绘包
│   └── summary/metrics/
└── summary/
    ├── metrics/
    │   ├── results.{json,csv}
    │   ├── average_results.{json,csv,md}
    │   ├── selection_fraction_results.{json,csv,md}
    │   └── selection_fraction_chart_data.csv
    └── plots/                         # 一维消融直接输出于此（多模型/多数据集按 <dataset>/<model>/ 分目录）
        ├── png/<图名>.png
        ├── pdf/<图名>.pdf
        ├── selection_fraction_plot_data.csv
        ├── selection_fraction_plots_config.json
        ├── 3_plot_tpt_ablations.py
        └── lr_steps/                  # 二维 LR × steps 消融输出于该子目录
            ├── png/{best_steps_by_lr_*, best_accuracy_by_lr_*, *_lr_steps_heatmap}.png
            ├── pdf/{best_steps_by_lr_*, best_accuracy_by_lr_*, *_lr_steps_heatmap}.pdf
            ├── per_learning_rate/{png,pdf}/lr_<lr_slug>_steps_{line,bar}.{png,pdf}
            ├── best_steps_and_accuracy.csv
            ├── lr_steps_plot_data.csv
            ├── lr_steps_plots_config.json
            └── 3_plot_tpt_lr_steps_ablation.py
```

- **量纲区分**：`average_results.{json,csv}` 使用 `[0, 1]` 比例列 `average_topN_accuracy`、`std_topN_accuracy`（跨 seed 总体标准差 `ddof=0`）；`selection_fraction_results.{json,csv}` 与 `selection_fraction_chart_data.csv` 使用 `[0, 100]` 百分比列 `topN_accuracy_percent`、`topN_std_percent` 及对应 `zero_shot_` 列。
- **二维 `lr_steps` 图表说明**（`<lr_slug>` 将小数点替换为 `p`，如 `lr_0p005`）：`per_learning_rate/` 为各固定 LR 随步数变化曲线/柱图；`best_steps_by_lr_*` 与 `best_accuracy_by_lr_*`（配套 `best_steps_and_accuracy.csv`）汇总各 LR 最优步数（并列最高取较小步数）及准确率；`{top1,top5}_lr_steps_heatmap.*` 为完整二维热力图（全局最高单元格标注五角星）。
- **方法学注意**：比较不同 `prompt_init` 时须区分静态 zero-shot 差异与 TPT 适应净增益；在测试集网格上直接读取最优 LR 或最优 `(LR, steps)` 含事后选择偏差，报告时应完整展示扫描曲线/热力图，或在独立开发集选定超参数后迁移至目标测试集。

## 6. 绘图与独立重绘

评测可通过 `--no-plot`（或 YAML `plot.enabled: false`）跳过自动出图，也可通过 `--plot-kind {auto,ablation,lr_steps}`、`--plot-config <YAML>` 显式指定绘图模式。

**场景 A：在仓库根目录重绘最新或指定历史 `run_<id>/`**

```bash
# 按当前 3_tpt_ablations.yaml 中的 idea 自动定位最近一次 run_<id>/ 并自动识别一维/二维出图
python scripts/3_plot_tpt_ablations.py \
  --config configs/visualization/3_tpt_ablations_plots.yaml

# 显式指定任意自定义 idea 历史运行的 CSV 与输出目录（一维与二维均会自动识别）
python scripts/3_plot_tpt_ablations.py \
  --config configs/visualization/3_tpt_ablations_plots.yaml \
  --data runs/3_tpt_ablations/idea_<自定义名>/run_<id>/summary/metrics/selection_fraction_chart_data.csv \
  --output-dir runs/3_tpt_ablations/idea_<自定义名>/run_<id>/summary/plots

# 自定义调整二维 LR × steps 热力图样式后重绘
python scripts/3_plot_tpt_lr_steps_ablation.py \
  --config configs/visualization/3_tpt_lr_steps_plots.yaml \
  --data runs/3_tpt_ablations/idea_<自定义名>/run_<id>/summary/metrics/selection_fraction_chart_data.csv \
  --output-dir runs/3_tpt_ablations/idea_<自定义名>/run_<id>/summary/plots/lr_steps
```

**场景 B：使用独立 `plots/` 便携重绘包离线重绘（无需 Torch / CLIP / 数据集）**

```bash
# 一维消融便携包（JSON 中已固化本次自动识别出的具体横轴、标题与系列配置）
cd <run_root>/summary/plots
python 3_plot_tpt_ablations.py --config selection_fraction_plots_config.json

# 二维消融（lr_steps）便携包
cd <run_root>/summary/plots/lr_steps
python 3_plot_tpt_lr_steps_ablation.py --config lr_steps_plots_config.json
```
