# 6. TPT Entropy 与监督 CE 梯度对齐

在同一初始 prompt 与同一组低熵筛选视图上，逐样本比较无监督熵最小化（T）与有监督交叉熵（C）的原始梯度及一步 AdamW 实际参数增量。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录执行（切换目录时显式写出 `cd`）。

**评测与输出约定**：TPT 更新使用增广及低熵筛选视图，最终评测的 loss、预测概率与准确率一律使用标准原图视图 `views[:1]`（$p_0=\mathrm{softmax}(z(x_0;\theta))$）。输出层级、`png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 单样本协议

1. 每张图像从相同初始可训练参数 $\theta_0$（`prompt_learner.ctx`）出发，生成第 0 个标准中心裁剪原图视图 `views[:1]` 与 `views - 1` 个随机增强视图（要求 `views >= 2`）。
2. 在 $\theta_0$ 下（沿用 TPT autocast）按单视图预测熵选择最低的 $M=\max(1,\lfloor\text{views}\times\text{selection\_fraction}\rfloor)$ 个视图。T 与 C 两分支共用固定筛选索引 `selected_view_indices`；真实标签映射为当前数据集候选类别内的局部索引 $y$，仅用于 C 分支及初始正误评估。
3. 在筛选视图上禁用 autocast、使用 FP32 前向，对平均预测分布分别计算损失与梯度（无 GradScaler）：

$$
\bar p(\theta)=\frac{1}{M}\sum_{j=1}^{M}\operatorname{softmax}(z_j(\theta)),\qquad
L_T(\theta)=-\sum_c\bar p_c(\theta)\log\bar p_c(\theta),\qquad
L_C(\theta)=-\log\bar p_y(\theta),
$$

$$
g_T=\nabla_\theta L_T(\theta_0),\qquad g_C=\nabla_\theta L_C(\theta_0).
$$

4. 两分支各自将参数恢复为 $\theta_0$，分别新建独立、空状态的 `AdamW`（默认 `betas=(0.9, 0.999)`、`eps=1e-8`，共用配置的 `learning_rate` 与 `weight_decay`），各执行一步更新并记录实际参数增量 $u_T=\theta_T^+-\theta_0$、$u_C=\theta_C^+-\theta_0$。
5. 丢弃两分支更新，下一张图像重新重置模型。全程仅 `prompt_learner.ctx` 可训练并按固定顺序展平；实验只配对比较 `g_T ↔ g_C`（原始损失梯度方向）与 `u_T ↔ u_C`（含 AdamW 一阶矩/二阶矩预处理及 decoupled weight decay 的实际一步位移）。

## 2. 指标与统计口径

| 设定 | T/C 范数 | 方向与内积 |
| --- | --- | --- |
| Raw gradient（$g_T, g_C$） | `raw_norm_T`、`raw_norm_C` | `raw_cosine`、`raw_dot` |
| Optimizer update（$u_T, u_C$） | `update_norm_T`、`update_norm_C` | `update_cosine`、`update_dot` |

对任意配对向量 $a,b$，`norm` 为 L2 范数，`dot` 为欧氏内积，`cosine` 定义为 $a^\top b/(\|a\|_2\|b\|_2+\epsilon)$（默认 `gradient_epsilon: 1e-12`，零向量按此式得 `0`）。出现非有限损失、梯度、更新或指标时直接抛错并标记计算失败。对两向量同时取负不改变内积与余弦，因此 `raw_cosine` / `raw_dot` 等价于两条负梯度下降方向的对齐度；`update` 固定定义为更新后减更新前（`after - before`）。

样本按更新前标准原图视图 `views[:1]` 的 Top-1 预测正误分为 `all`、`initial_correct`、`initial_wrong` 三组（不使用更新后预测分组）。每组、每个指标统计：

- `mean`、`median`、`standard_deviation`（样本标准差 `ddof=1`；有效样本数 `< 2` 时 JSON 为 `null`、CSV 留空、Markdown 为 `n/a`）、`iqr`（NumPy 默认线性分位数 `Q3 − Q1`）、`valid_count`、`nonfinite_count`。
- 符号与近零统计：`positive`（`> 0`）、`negative`（`< 0`）、`exact_zero`（`== 0`）、`near_zero`（`|x| < 1e-4`）各自的 `count` 与 `ratio`（分母均为该行 `valid_count`）。`near_zero` 与正负计数重叠，不可直接相加；范数指标的负值计数恒为 `0`。

统计分三个作用域保存：`per_task`（单任务）、`per_seed`（`summary/by_seed/seed_<seed>/`）与 `pooled`（`summary/`）。`pooled` 将相同 `(model, dataset, learning_rate)` 下所有已完成 seed 的逐样本标量记录拼接后重算均值、标准差、中位数与分位数，绝不对各任务的中位数/分位数做二次平均，也不会先跨样本平均梯度向量再算余弦。

## 3. 配置与调度

评测配置：[6_tpt_gradient_alignment.yaml](../configs/evaluation/6_tpt_gradient_alignment.yaml)；绘图配置：[6_tpt_gradient_alignment.yaml](../configs/visualization/6_tpt_gradient_alignment.yaml)。

| 字段 | 当前 YAML 值 | 说明 |
| --- | --- | --- |
| `datasets` | `imagenetv2`、`imagenet-a`、`imagenet-r`、`imagenet-sketch` | 脚本内置默认仅为 `["imagenet-a"]` |
| `models` | `["ViT-B/16"]` | 支持 `RN50`、`ViT-B/16` |
| `learning_rates`、`seeds` | `[0.003]`、`[123]` | 列表非空且无重复 |
| `devices` | `["cuda:0", "cuda:1", "cuda:2", "cuda:3"]` | 相对父进程 `CUDA_VISIBLE_DEVICES` 解析 |
| `views`、`selection_fraction` | `64`、`0.1` | 筛选 $\max(1,\lfloor 64\times 0.1\rfloor)=6$ 个视图 |
| `weight_decay`、`prompt_init`、`resolution` | `0.01`、`"a photo of a"`、`224` | 默认 4 个 context token（2048 维） |
| `num_workers`、`print_frequency` | `2`、`100` | DataLoader 子进程数与日志进度间隔 |
| `limit`、`save_vectors` | `null`、`false` | `null` 评测全量样本；默认不写完整向量 |
| `output_root`、`idea`、`run_name` | `runs/6_tpt_gradient_alignment`、`Four_Datasets`、`null` | `run_name: null` 自动生成时间戳目录 |
| `plot.enabled`、`plot.config` | `true`、`configs/visualization/6_tpt_gradient_alignment.yaml` | CLI 可用 `--plot` / `--no-plot` 覆盖 |

配置优先级为**脚本内置默认值 < YAML < CLI**；相对路径统一相对仓库根目录解析，CLI 覆盖不会改写源 YAML。

调度粒度为 `model × dataset × learning_rate × seed`。空闲 GPU 动态领取 `(model, dataset, learning_rate)` 组合，同一组合下的多个 `seeds` 在同一张卡上按配置顺序依次运行。每个任务启动独立短生命周期计算子进程，进程退出并释放 CUDA 上下文后才归还 GPU 槽位，随后立即将该任务送入 `max_workers=1` 的 CPU 后处理队列（设置 `CUDA_VISIBLE_DEVICES=""` 与单线程数值库）生成统计表与图像，GPU 无需等待画图即可开始下一任务。每张图像需执行两次 FP32 反向传播与两次 AdamW 更新，单样本耗时约为标准一步 TPT 的两倍以上。

## 4. 小规模验证（Smoke test）

1. **无需数据与权重的 CLI 及生命周期单元测试**：

```bash
python scripts/6_evaluate_tpt_gradient_alignment.py --help
python scripts/6_rebuild_tpt_gradient_alignment.py --help
python -m unittest discover -s tests -p 'test_6_tpt_gradient_alignment.py' -v
```

CPU fixture 验证子进程退出后释放槽位、GPU 互斥、同组合 seed 顺序、逐任务独立落盘与失败保留；临时目录位于 `smoke_test/outputs/test_6_lifecycle/`。

2. **独立 CPU 后处理与跨目录重绘验证**（无需 CLIP 权重与图像数据）：

```bash
python smoke_test/6_postprocess_smoke.py
```

使用 12 条模拟记录验证生成 8 张 PNG、8 张 PDF、`metadata/COMPLETED.json` 以及切换工作目录后的独立重绘，输出位于 `smoke_test/outputs/6_postprocess/run_<timestamp>/`。

3. **真实数据与单卡 CUDA 端到端验证**：

```bash
python scripts/6_evaluate_tpt_gradient_alignment.py \
  --config configs/evaluation/6_tpt_gradient_alignment.yaml \
  --datasets imagenet-a --models ViT-B/16 \
  --learning-rates 0.003 --seeds 123 --devices cuda:0 \
  --views 8 --selection-fraction 0.25 \
  --num-workers 0 --limit 8 \
  --output-root smoke_test/outputs/6_tpt_gradient_alignment --idea smoke
```

输出位于 `smoke_test/outputs/6_tpt_gradient_alignment/idea_smoke/run_<timestamp>/`。核对 8 条逐样本记录、所有指标有限、`all` 样本数等于 `initial_correct + initial_wrong`，且任务与运行级 `metadata/COMPLETED.json` 均已生成。Smoke 结果仅用于验证流程。

## 5. 正式评测

当前 `configs/evaluation/6_tpt_gradient_alignment.yaml` 设置 `idea: Four_Datasets` 与 4 张 GPU（`cuda:0`–`cuda:3`），正式输出写入 `runs/6_tpt_gradient_alignment/idea_Four_Datasets/run_<timestamp>/`（传 `--run-name <name>` 则写入 `run_<name>/`，同名目录已存在时拒绝覆盖）：

```bash
# 默认按 YAML 使用 4 张卡并行执行四个数据集
python scripts/6_evaluate_tpt_gradient_alignment.py \
  --config configs/evaluation/6_tpt_gradient_alignment.yaml

# 单卡环境显式覆盖 --devices，四个数据集按队列顺序执行
python scripts/6_evaluate_tpt_gradient_alignment.py \
  --config configs/evaluation/6_tpt_gradient_alignment.yaml \
  --devices cuda:0
```

可选开关：`--no-plot` 仅跳过绘图，仍输出全部统计与报告；`--save-vectors`（或 YAML `save_vectors: true`）会将展平后的浮点数组 `raw_gradient_T`、`raw_gradient_C`、`update_T`、`update_C` 直接内联写入每条样本记录的 `predictions/sample_gradient_metrics.{jsonl,json,csv}`（不会另存独立二进制压缩文件，JSON/CSV 体积随样本数 × prompt 参数量显著增大）。

## 6. 输出、状态与结果解释

```text
runs/6_tpt_gradient_alignment/idea_Four_Datasets/run_<timestamp>/
├── metadata/
│   ├── resolved_config.yaml
│   ├── plot_config.yaml                # 启用绘图时保存配置快照
│   └── COMPLETED.json                  # 或失败时为 FAILED.json
├── logs/
│   └── run_<timestamp>.log
├── <model_slug>__<dataset>__lr_<lr>/   # 如 vit-b-16__imagenet-a__lr_0p003
│   ├── metadata/combination.json       # 完整评测结束时由 partition_summaries 生成
│   ├── seed_<seed>/
│   │   ├── metadata/                   # task_config.json、task_result.json、COMPUTE_COMPLETED.json、COMPLETED.json
│   │   ├── logs/                       # worker.log、task.log、postprocess.log
│   │   ├── predictions/                # sample_gradient_metrics.{jsonl,json,csv}
│   │   ├── metrics/                    # results.{json,csv}、gradient_summary.{json,csv}、distribution_data.csv
│   │   ├── reports/summary.md          # 均值/中位数/Std/IQR 与正负/近零计数 Markdown 报告
│   │   └── plots/                      # 重绘包及 <model_slug>__<dataset>__lr_<lr>/{png,pdf}/
│   └── summary/metrics/                # 本组合切片：results.{json,csv,md}、gradient_summary.{json,csv,md}
└── summary/
    ├── metrics/                        # pooled 汇总：results.{json,csv}、gradient_summary.{json,csv}、distribution_data.csv
    ├── reports/summary.md
    ├── plots/                          # 运行级重绘包及各 <model_slug>__<dataset>__lr_<lr>/{png,pdf}/
    └── by_seed/seed_<seed>/            # 同 seed 跨组合汇总：metrics/、reports/summary.md、plots/
```

注意任务级、`by_seed` 与顶层 `summary/` 的 `metrics/` 下保存 `results.{json,csv}`、`gradient_summary.{json,csv}` 和长格式 `distribution_data.csv`，对应的可读表格始终写入同层级的 `reports/summary.md`；仅 `<combination>/summary/metrics/`（由 `partition_summaries` 在评测收尾时切分导出）在 `metrics/` 内附带 `.md` 表。

### 状态标记与日志

| 路径（相对各自所属目录） | 含义 |
| --- | --- |
| `<task>/metadata/COMPUTE_COMPLETED.json` | 该任务逐样本指标与 `metadata/task_result.json` 已落盘；主进程等待计算子进程退出后再提交 CPU 后处理 |
| `<task>/metadata/COMPLETED.json` | 该任务的统计表、报告与所请求的图已完成（`--no-plot` 时记录 `plot_status: disabled`） |
| `<task>/metadata/COMPUTE_FAILED.json` / `POSTPROCESS_FAILED.json` | 计算或后处理阶段失败；其余独立任务继续执行，整次运行结束时以非零码退出并写 `<run>/metadata/FAILED.json` |
| `<run>/metadata/COMPLETED.json` | 全部预期任务、逐 seed 汇总与顶层 pooled 汇总/绘图均已完成 |
| `<task>/logs/worker.log` / `postprocess.log` | 计算子进程 / CPU 后处理子进程的完整 stdout 与 stderr（本实验无 `plots.log`） |
| `<task>/logs/task.log`、`<run>/logs/run_<timestamp>.log` | 单任务样本进度与耗时日志（可 `tail -f` 查看）、运行级调度日志 |

### 结果解释

- **局部一步对齐**：结论仅刻画同一初始点 $\theta_0$、同一组低熵筛选视图上的局部一步关系。C 分支依赖真实标签作为监督对照，T 分支及视图筛选完全无标签。
- **原图分组 vs 筛选视图目标**：`initial_prediction` 与 `initial_correct` 来自标准原图视图 `views[:1]`（记录标注 `evaluation_view: original`）；而 `T_loss` 与 `C_loss` 是产生梯度与一步更新的筛选视图目标（记录标注 `gradient_objective_view: selected`），仅作优化诊断，不能当作原图评测损失。
- **优化器效应与汇报要素**：`update_*` 包含 AdamW 动量/二阶矩缩放与 decoupled weight decay；汇报时需明确区分 `raw` 与 `update`、`all` / `initial_correct` / `initial_wrong`、`per_seed` 与 `pooled`，并同时给出 cosine、dot、样本标准差（`ddof=1`）、线性分位数 IQR 及比例分母 `valid_count`。

## 7. 图表、独立重绘与重建

每个任务、`summary/by_seed/seed_<seed>/` 与顶层 `summary/` 的 `plots/` 目录结构一致：根目录保存 `distribution_data.csv`、`plot_config.yaml` 与独立脚本 `6_plot_tpt_gradient_alignment.py`，并按参数组合生成子目录 `<plots_dir>/<model_slug>__<dataset>__lr_<lr>/{png,pdf}/`（如 `vit-b-16__imagenet-a__lr_0p003/{png,pdf}/`）。

每个组合对 `raw` 与 `update` 各输出 1 张 3×3 九宫格总览图（行：`all` / `initial_correct` / `initial_wrong`；列：`norm` / `cosine` / `dot`）和 3 张 1×3 单指标横向三联图，即 `{raw,update}_gradient_alignment{,_norm,_cosine,_dot}.{png,pdf}`，共 **8 张 PNG 与 8 张 PDF**。`norm` 面板叠加绘制 T（绿色 `#4F7C65`）与 C（玫红 `#A75B73`）；`cosine` 与 `dot` 面板以零线为界将负值区染为玫红、正值区染为绿色，并在面板上方标注占全体有效样本的正/负比例（横轴默认取 `[0.005, 0.995]` 分位数留白）。

### 仅修改样式重绘（`6_plot_tpt_gradient_alignment.py`）

不加载模型或数据集，仅需 `distribution_data.csv`、Matplotlib、NumPy 与 PyYAML：

- **场景 A（在仓库根目录指定分布 CSV 重绘）**：

```bash
python scripts/6_plot_tpt_gradient_alignment.py \
  --config configs/visualization/6_tpt_gradient_alignment.yaml \
  --distribution /path/to/run/summary/metrics/distribution_data.csv \
  --output-dir /path/to/run/summary/plots
```

- **场景 B（进入可搬移 `plots/` 目录编辑 `plot_config.yaml` 后原地重绘）**：

```bash
cd /path/to/run/summary/plots
python 6_plot_tpt_gradient_alignment.py \
  --config plot_config.yaml --distribution distribution_data.csv --output-dir .
```

### 从逐样本记录独立重建统计与图表（`6_rebuild_tpt_gradient_alignment.py`）

无需 GPU 重算，直接从已保存的 `metadata/task_result.json` 与 `predictions/sample_gradient_metrics.json` 校验样本数、任务身份与 `sample_id` 唯一性后重算统计表、报告与图表（兼容无完成标记的旧任务）：

- **单任务补图或预览**（其他任务仍在运行时可指定独立 `--output-dir` 只读预览；省略 `--output-dir` 则写回原任务目录以修复失败的后处理）：

```bash
python scripts/6_rebuild_tpt_gradient_alignment.py \
  --task-dir /path/to/run/vit-b-16__imagenet-a__lr_0p003/seed_123 \
  --output-dir /path/to/run/task_previews/vit-b-16__imagenet-a__lr_0p003
```

- **整次 run 重建**（按 `metadata/resolved_config.yaml` 校验全部预期任务，缺任务时拒绝汇总，需改用 `--task-dir`；可通过 `--plot-config` 指定新样式）：

```bash
python scripts/6_rebuild_tpt_gradient_alignment.py \
  --run-dir /path/to/run \
  --plot-config configs/visualization/6_tpt_gradient_alignment.yaml
```

整次重建会更新所有任务目录、`summary/by_seed/seed_<seed>/` 与顶层 `summary/`，写入 `<run>/metadata/COMPLETED.json` 并清除 `metadata/FAILED.json`；但不会调用 `partition_summaries` 重新生成 `<combination>/summary/metrics/`。切勿对同一输出目录并发运行多个后处理或重建进程。
