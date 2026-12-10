# 5. TPT 预测与 Loss 状态转移统计

统计单步 TPT 更新前后测试图像在标准原图上的预测正误转移及预测熵（EM）、监督交叉熵（CE）的方向与九状态联合转移，并自动输出 11 张统计图。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录执行（切换目录时显式写出 `cd`）。

**评测与输出约定**：TPT 更新使用增广及低熵筛选视图，最终评测的 loss、预测概率与准确率一律使用标准原图视图 `views[:1]`（$p_0=\mathrm{softmax}(z(x_0;\theta))$）。输出层级、`png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 实验协议

每张测试图像独立重置 prompt 与优化器状态，生成 1 个标准原图视图 `views[:1]`（CLIP Resize + CenterCrop + Normalize，无随机增强）与 `views - 1` 个随机增强视图。初始 prompt 按单视图熵升序选出最低熵的 `max(1, int(views × selection_fraction))` 个视图，以所选视图平均预测分布的熵为无监督目标执行**一步** AdamW 更新（CUDA 下启用 FP16 AMP，梯度溢出时自动降 scale 重算）。真实标签仅用于原图 CE 计算与正误统计，不参与视图选择或参数更新；ImageNet-A/R 使用各自 200 候选类，ImageNet-V2/Sketch 使用 1000 类。

更新前后分别以同一单原图 `views[:1]` 前向（转为 float32），预测正误及两种评测 loss 均仅由原图计算：

$$
p=\operatorname{softmax}(z_{\mathrm{original}}),\qquad
L_{\mathrm{EM}}=-\sum_c p_c\log p_c,\qquad
L_{\mathrm{CE}}=-\log p_y.
$$

记原始差值 $d=L_{\mathrm{after}}-L_{\mathrm{before}}$，分类阈值 $\delta$ 由 `loss_tolerance` 配置（CLI `--delta` 或 `--loss-tolerance`，默认 `1e-8`）：

- $d = 0$ 或 $|d| < \delta$ 归为**持平**（`equal`，含 $\delta=0$ 时的精确相等）；
- 其余非零差值按符号归为**上升**（$d > 0$，`up`）或**下降**（$d < 0$，`down`），恰好满足 $|d|=\delta>0$ 时按符号归类；
- $\delta$ **仅用于方向分类**，不裁剪、舍入或改变落盘的原始 loss、差值、预测概率与模型更新。

四种预测转移固定顺序为 `correct_to_correct`（CC）、`correct_to_wrong`（CW）、`wrong_to_wrong`（WW，错误类别本身可能改变）、`wrong_to_correct`（WC）。

## 2. 全部统计与图表

设 $N$ 为总样本数，$N_g$ 为某预测转移组 $g$ 的样本数，$n_{s,g}$ 为联合 loss 状态 $s$ 与预测转移组 $g$ 的交叉样本数：

| 统计项 | 分母与定义 | 图文件名（均输出 PNG 和 PDF） |
| --- | --- | --- |
| 四种预测正误转移比例 | 各组计数 / $N$，合计 100% | `accuracy_transitions` |
| 纠正率（Correction rate） | $\mathrm{WC}/(\mathrm{WW}+\mathrm{WC})$，分母为初始错误数 | `rates` 第 1 根柱 |
| 损害率（Damage rate） | $\mathrm{CW}/(\mathrm{CC}+\mathrm{CW})$，分母为初始正确数 | `rates` 第 2 根柱 |
| 净准确率增益（Net accuracy gain） | $(\mathrm{WC}-\mathrm{CW})/N$，图中以百分点（pp）展示 | `rates` 第 3 根柱 |
| 全部样本 EM 上升 / 下降 / 持平 | 各方向计数 / $N$，合计 100% | `em` |
| 全部样本 CE 上升 / 下降 / 持平 | 各方向计数 / $N$，合计 100% | `ce` |
| 九种 EM / CE 联合状态比例 | 各状态计数 / $N$，九状态合计 100% | `loss_transitions` |
| 四预测转移组内 EM 上升 / 下降 / 持平 | 方向计数 / $N_g$，横轴四组，每组三柱 | `em_by_transition` |
| 四预测转移组内 CE 上升 / 下降 / 持平 | 方向计数 / $N_g$，横轴四组，每组三柱 | `ce_by_transition` |
| 联合状态 × 预测转移：组内比例 | $n_{s,g}/N_g$，每个非空转移组的九状态合计 100% | `cross_within`、`cross_within_heatmap` |
| 联合状态 × 预测转移：总体比例 | $n_{s,g}/N$，全部 36 格合计 100% | `cross_overall`、`cross_overall_heatmap` |

每组参数共输出 **11 张图**。热力图为 9 行 × 4 列，每格同时标注样本数 `n=...` 与百分比；两张交叉柱状图横轴为九种联合状态、每状态四根预测转移柱。空预测转移组的组内条件比例及分母为 0 的纠正率/损害率在图与 Markdown 中显示 `N/A`（JSON 为 `null`、CSV 留空）；空组在总体比例图中为 `0%`。

九种联合状态在所有表格和图表中固定为以下顺序（机器键为 `entropy_<up|down|equal>_ce_<up|down|equal>`，其中 `entropy` 即原图 EM loss）：

1. EM 上升 / CE 下降（`entropy_up_ce_down`）
2. EM 上升 / CE 上升（`entropy_up_ce_up`）
3. EM 上升 / CE 持平（`entropy_up_ce_equal`）
4. EM 下降 / CE 上升（`entropy_down_ce_up`）
5. EM 下降 / CE 下降（`entropy_down_ce_down`）
6. EM 下降 / CE 持平（`entropy_down_ce_equal`）
7. EM 持平 / CE 上升（`entropy_equal_ce_up`）
8. EM 持平 / CE 下降（`entropy_equal_ce_down`）
9. EM 持平 / CE 持平（`entropy_equal_ce_equal`）

## 3. 配置与调度

评测配置：[5_tpt_transition_stats.yaml](../configs/evaluation/5_tpt_transition_stats.yaml)。配置优先级为 `内置默认 < YAML < CLI`；相对路径按仓库根目录解析，CLI 不改写 YAML。

| 字段 | YAML 默认值与约束 |
| --- | --- |
| `data_root`、`model_root`、`class_index`、`class_names` | `data/raw`、`models`、ImageNet 类别编号映射与类名文件 |
| `output_root`、`idea`、`run_name` | `runs/5_tpt_transition_stats`、`idea: null`、`run_name: null`（为空时自动生成时间戳，同名目录拒绝覆盖） |
| `datasets`、`models` | `[imagenet-a]`、`[ViT-B/16]`（无重复列表） |
| `learning_rates` | `[0.003]`；**仅支持列表字段 `learning_rates`**（CLI `--learning-rates`，不支持单值 `learning_rate` / `--learning-rate`），须为无重复有限非负数 |
| `seeds` | `[123]`（无重复整数列表，各值展开为独立任务） |
| `devices` | YAML 配置为 `[cuda:1, cuda:2, cuda:3]`（`cuda:0` 在 YAML 中被注释，不同于脚本内置默认的 `cuda:0–3`）；启动前会校验列表中所有 GPU 是否可用 |
| `views`、`selection_fraction` | `64`（至少为 `2`）、`0.1`（位于 `(0, 1]`，实际选择 `max(1, int(64 × 0.1)) = 6` 个视图） |
| `weight_decay`、`prompt_init`、`loss_tolerance` | `0.01`、`a photo of a`（CLI `--prompt-init`）、`1.0e-08`（分类阈值 $\delta$，CLI `--delta` 或 `--loss-tolerance`） |
| `resolution`、`print_frequency`、`num_workers`、`limit`、`log_file` | `224`、`100`、每任务 `2` 个 DataLoader workers、`limit: null`（全量）、`run.log` |
| `plot.enabled`、`plot.config` | `true`、`configs/visualization/5_tpt_transition_stats.yaml`；CLI 支持 `--plot` / `--no-plot` 显式开关自动绘图 |

完整任务按 `models × datasets × learning_rates × seeds` 展开，单个任务不跨卡拆分。任务按 `devices` 顺序轮询分配，同卡串行；任务数少于设备数时仅使用排在前面的设备。因 YAML 默认 `devices: [cuda:1, cuda:2, cuda:3]`，不传 `--devices` 时要求主机具备 GPU 1–3，且默认的 1 个任务运行在 **`cuda:1`** 上。

## 4. 小规模验证（Smoke test）

```bash
python scripts/5_evaluate_tpt_transition_stats.py \
  --config configs/evaluation/5_tpt_transition_stats.yaml \
  --datasets imagenet-a --models ViT-B/16 \
  --learning-rates 0.003 --seeds 123 --devices cuda:0 \
  --views 8 --selection-fraction 0.25 \
  --num-workers 0 --limit 8 --delta 1e-8 \
  --output-root smoke_test/outputs/5_tpt_transition_stats
```

该命令实际选择 `int(8 × 0.25) = 2` 个低熵视图，输出位于 `smoke_test/outputs/5_tpt_transition_stats/run_<id>/`（`idea: null` 不追加 `idea_*` 目录）。完成检查：终端输出 `[INFO] TPT transition statistics: 1 tasks, devices=cuda:0`、`[SUCCESS] seed=123 ...`、`[SUCCESS] generated ... plot artifacts` 与 `[SUCCESS] results written to ...`；核对运行完成标记 `metadata/COMPLETED.json`、任务完成标记 `vit-b-16__imagenet-a__lr_0p003/seed_123/metadata/{COMPUTE_COMPLETED,PLOTS_COMPLETED,COMPLETED}.json`、逐样本记录 `vit-b-16__imagenet-a__lr_0p003/seed_123/predictions/sample_transitions.{jsonl,json,csv}`、统计 CSV `summary/metrics/{accuracy_transition,loss_transition,statistics}_plot_data.csv`，以及 `summary/plots/vit-b-16__imagenet-a__lr_0p003/{png,pdf}/` 下的 11 张图。小样本比例仅用于验证流程。

## 5. 正式评测

```bash
python scripts/5_evaluate_tpt_transition_stats.py \
  --config configs/evaluation/5_tpt_transition_stats.yaml
```

当前 `5_tpt_transition_stats.yaml` 设置 `idea: null`、`devices: [cuda:1, cuda:2, cuda:3]`，默认 1 个任务运行在 `cuda:1`（但启动前会校验 `cuda:1–3` 全部可用），正式输出写入 `runs/5_tpt_transition_stats/run_<id>/`（若传入 `--idea <name>`，则写入 `runs/5_tpt_transition_stats/idea_<name>/run_<id>/`）。

**单卡主机（仅 `cuda:0`）必须显式传入 `--devices cuda:0`**：

```bash
python scripts/5_evaluate_tpt_transition_stats.py \
  --config configs/evaluation/5_tpt_transition_stats.yaml \
  --devices cuda:0
```

多数据集、多 LR 与多 seed 扩展：追加 `--datasets imagenet-a imagenet-r --learning-rates 0.001 0.003 --seeds 42 123` 会产生 8 个任务；若不覆盖 `--devices`，将轮询分配到 YAML 配置的 3 张 GPU（`cuda:1–3`）；若需四卡并行，显式追加 `--devices cuda:0 cuda:1 cuda:2 cuda:3`。完成检查：终端打印全部任务的 `[SUCCESS] seed=...`、`[SUCCESS] generated ... plot artifacts` 与 `[SUCCESS] results written to ...`，且运行根目录生成 `metadata/COMPLETED.json`、各任务目录生成 `<参数组合>/seed_<seed>/metadata/{COMPUTE_COMPLETED,PLOTS_COMPLETED,COMPLETED}.json`。

## 6. 输出、汇总口径与结果解释

```text
<output_root>/[idea_<name>/]run_<id>/
├── metadata/{resolved_config.yaml, COMPLETED.json}
├── logs/run_<timestamp>.log
├── <model_slug>__<dataset>__lr_<lr_slug>/
│   ├── metadata/combination.json
│   ├── seed_<seed>/
│   │   ├── metadata/{task_result,COMPUTE_COMPLETED,PLOTS_COMPLETED,COMPLETED}.json
│   │   ├── logs/task.log
│   │   ├── predictions/sample_transitions.{jsonl,json,csv}
│   │   ├── metrics/results.{json,csv,md}
│   │   ├── metrics/average_results.{json,csv}
│   │   ├── metrics/{accuracy_transition,loss_transition,statistics}_plot_data.csv
│   │   ├── reports/summary.md
│   │   └── plots/                 # 单任务 11 张图（png/、pdf/）与独立重绘包（plot.enabled=true）
│   └── summary/
│       └── metrics/{results,average_results}.{json,csv,md}
├── seed_<seed>/
│   └── metrics/results.{json,csv,md}
└── summary/
    ├── metrics/results.{json,csv,md}
    ├── metrics/average_results.{json,csv}
    ├── metrics/{accuracy_transition,loss_transition,statistics}_plot_data.csv
    ├── reports/summary.md
    ├── plots/                     # 跨 seed 汇总图与便携重绘包（plot.enabled=true）
    └── by_seed/seed_<seed>/
        ├── metrics/results.{json,csv,md}
        ├── metrics/average_results.{json,csv}
        ├── metrics/{accuracy_transition,loss_transition,statistics}_plot_data.csv
        ├── reports/summary.md
        └── plots/
```

- **文件扩展名说明**：`summary/metrics/`、`summary/by_seed/seed_<seed>/metrics/` 与 `<参数组合>/seed_<seed>/metrics/` 中的 `average_results` 仅生成 `.{json,csv}`（无 `.md`，人类可读汇总表位于同级 `reports/summary.md`）；`<参数组合>/summary/metrics/` 由运行级分区导出器生成，因此 `results` 与 `average_results` 均包含 `.{json,csv,md}`。
- **逐样本与任务统计记录**：`predictions/sample_transitions.jsonl` 逐样本实时追加，任务结束后导出 `.json`/`.csv`；包含原图更新前后的预测、正误、两种原始 loss 及未经阈值修改的差值、三向方向、九种联合状态、所选视图索引、筛选视图初始熵 `optimizer_pre_entropy` 与 AMP 状态，并标记 `evaluation_view: "original"`、`update_objective_view: "selected"`。`metadata/task_result.json` 保存三个指标、EM/CE 三向计数与比例、九状态计数与比例及完整 9×4 交叉统计（`joint_transition_counts`、`joint_transition_within_proportions`、`joint_transition_overall_proportions`）；`statistics_plot_data.csv` 逐行记录 `chart`、`category`、`series`、`count`、`denominator` 与全精度 `proportion_percent`。
- **跨 seed 汇总口径**：同一 `(model, dataset, learning_rate)` 的汇总图按**合并样本计数**除以对应合并分母计算（不同 seed 下的同一图像视为独立样本实例），严格禁止混合不同模型、数据集、LR、评测视图或 `loss_tolerance`。`accuracy_transition_plot_data.csv` 与 `loss_transition_plot_data.csv` 额外保留各 seed 比例算术均值 `seed_mean_proportion_percent` 与跨 seed 样本标准差 `proportion_percent_std`（`ddof=1`，用于误差棒而非置信区间；单 seed 时为 `null` 不画误差棒）；`average_results` 中的比例字段表示各 seed 比例均值。全部任务、汇总与绘图均成功后才写入顶层 `metadata/COMPLETED.json`。
- **结果解释**：EM 下降仅说明原图预测分布更集中，可能进一步强化错误类别；CE 下降说明真实类别概率上升，但仍不保证 Top-1 预测正确。Loss 状态转移反映有限步长单步 AdamW 更新后的函数值变化，不等价于瞬时梯度余弦相似度，也不能单独证明因果关系。CE 属于借助测试标签的事后诊断（oracle analysis），TPT 更新本身不使用标签；对比不同 LR 或数据集时应固定模型、`views`、`selection_fraction`、`loss_tolerance` 与 `seeds`。

## 7. 绘图与独立重绘

绘图配置：[5_tpt_transition_stats.yaml](../configs/visualization/5_tpt_transition_stats.yaml)。默认以低饱和红 `#BA6580`、绿 `#5E887E`、灰 `#999999` 对应上升 / 下降 / 持平，交叉图采用固定的四种预测转移配色。核心配置段包括 `figure`（常规 `figsize`、九状态宽图 `wide_figsize`、热力图 `heatmap_figsize`）、`bars`、`errorbar`（跨 seed 比例标准差误差棒开关与线型）、`annotations`（在 `accuracy` 的 `correct_to_wrong` / `wrong_to_correct` 与 `loss` 的 `entropy_down_ce_down` / `entropy_down_ce_up` 柱顶绘制叉号 `cross` / 勾号 `check` 标记及偏移、字号、配色）、`colors`、`heatmap`、`axis`、`spines`、`legend`、`titles`、`output`。

每个 `plots/` 目录结构如下（`<model_slug>` 为全小写连字符格式如 `vit-b-16`，`<lr_slug>` 将 `.` 替换为 `p` 如 `0p003`）：

```text
<plots_root>/
├── accuracy_transition_plot_data.csv
├── loss_transition_plot_data.csv
├── statistics_plot_data.csv
├── plot_config.json
├── plot_config.yaml
├── 5_plot_tpt_transition_stats.py
└── <model_slug>__<dataset>__lr_<lr_slug>/
    ├── png/{accuracy_transitions,loss_transitions,rates,em,ce,em_by_transition,ce_by_transition,cross_within,cross_within_heatmap,cross_overall,cross_overall_heatmap}.png
    └── pdf/{accuracy_transitions,loss_transitions,rates,em,ce,em_by_transition,ce_by_transition,cross_within,cross_within_heatmap,cross_overall,cross_overall_heatmap}.pdf
```

**场景 A：在仓库根目录独立重绘**

默认读取 `5_tpt_transition_stats.yaml` 输出路径下最近一次已完成（含 `metadata/COMPLETED.json`）运行的 `summary/metrics/`，输出至 `summary/plots/`：

```bash
python scripts/5_plot_tpt_transition_stats.py \
  --config configs/visualization/5_tpt_transition_stats.yaml
```

指定某次运行或单 seed 目录重绘（`--accuracy-data` 与 `--loss-data` 须同时提供；省略 `--statistics-data` 时自动读取同作用域 `metrics/statistics_plot_data.csv`）：

```bash
python scripts/5_plot_tpt_transition_stats.py \
  --config configs/visualization/5_tpt_transition_stats.yaml \
  --accuracy-data runs/5_tpt_transition_stats/run_<id>/summary/metrics/accuracy_transition_plot_data.csv \
  --loss-data runs/5_tpt_transition_stats/run_<id>/summary/metrics/loss_transition_plot_data.csv \
  --statistics-data runs/5_tpt_transition_stats/run_<id>/summary/metrics/statistics_plot_data.csv \
  --output-dir runs/5_tpt_transition_stats/run_<id>/summary/plots
```

**场景 B：使用便携重绘包离线重绘**

`plots/` 目录内保存了三个全精度绘图 CSV、`plot_config.json`（及等价的 `plot_config.yaml`）与独立脚本副本 `5_plot_tpt_transition_stats.py`。复制整个 `plots/` 目录即可脱离数据集、权重和评测代码重绘（终端输出 `[SUCCESS] generated <N> TPT transition figures`）：

```bash
cd <run_root>/summary/plots
python 5_plot_tpt_transition_stats.py --config plot_config.json
```

修改配置中的颜色、字号、画布尺寸或 `annotations` 可直接重绘；改变分类阈值 `delta` 会改变三向与九状态归类，必须重新运行评测统计，不能当作绘图样式参数使用。
