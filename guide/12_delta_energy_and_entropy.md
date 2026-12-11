# 12. Delta Energy 与 Delta Entropy

对每张图像执行一步标准 episodic AdamW TPT，在更新前（CLIP zero-shot）与更新后（After TPT）分别计算原图的原始值（$E_0$ / $H_0$）、top-$n$ 置零/重分配值（$E_1$ / $H_1$）及差值（$\Delta E=E_1-E_0$、$\Delta H=H_1-H_0$），并按预测正确性与转移类别输出统计表和柱状图。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录执行（切换目录时显式写出 `cd`）。

**评测与输出约定**：TPT 更新使用增广及低熵筛选视图，最终评测的 loss、预测概率与准确率一律使用标准原图视图 `views[:1]`（$p_0=\mathrm{softmax}(z(x_0;\theta))$）。输出层级、`png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 定义与评测协议

令 $s\in\mathbb{R}^K$ 为原图经 CLIP 输出、送入 softmax 前的类别 logits（已包含模型自带的 `exp(logit_scale)`），$r_c$ 为 $s$（或预测概率）按降序排列的第 $c$ 大类别下标。TPT 更新前后分别独立排名，并列值按候选类别原始顺序稳定打破（`stable=True`）；每个 $c\in\{1,\dots,n\}$ 均从原始向量独立修改，**不累计移除**前 $c$ 类。

**Energy 与 $\Delta E$**（额外缩放温度 $\tau>0$ 默认 `1.0`，公式外不再乘 $\tau$）：

$$
E_0=-\log\sum_{i=1}^K\exp(s_i/\tau),\qquad
E_c=-\log\left[1+\sum_{i\ne r_c}\exp(s_i/\tau)\right],
$$

$$
E_1=\frac1n\sum_{c=1}^n E_c,\qquad \Delta E=E_1-E_0.
$$

每次仅将第 $c$ 大类别的 **logit 置为 0**，保留该项的 $\exp(0)=1$，$E_0$ 与 $E_c$ 均取负 `logsumexp`。

- **top-$n$ 作用范围与数值例子**：先从 $K$ 个候选类别中选出 logit 最大的 $n$ 个下标 $r_1,\dots,r_n$，仅对这 $n$ 个下标计算 $E_c$ 并对 $n$ 项求算术平均（外层均值严格只有 $n$ 项，不计算第 $n$ 名之后的 $E_c$；每个 $E_c$ 内部的 `logsumexp` 仍覆盖全部 $K$ 类，即置零类贡献 $1$、其余 $K-1$ 类保持原值，既不把内层求和缩小为 $n$ 类，也不使用 $-\log\sum\log(\cdot)$）。例如 $s=(1,4,-2,3,0.5)$、$n=2$，选中的 0 基下标为 $(1,3)$，则 $E_1$ 仅平均 $-\mathrm{logsumexp}((1,0,-2,3,0.5)/\tau)$ 与 $-\mathrm{logsumexp}((1,4,-2,0,0.5)/\tau)$，两次均从原始 $s$ 独立置零，保存的 `Ec` 与 `top_class_indices` 长度均为 2。

**Entropy 与 $\Delta H$**（使用原始预测概率 $p=\mathrm{softmax}(s)$，**不使用**额外温度 $\tau$）：

$$
H_0(p)=-\sum_{i=1}^K p_i\log p_i.
$$

对第 $c$ 大概率类别 $r_c$，将其概率置零，并把其原有概率质量均分给其余 $K-1$ 个类别：

$$
q^{(c)}_{r_c}=0,\qquad q^{(c)}_i=p_i+\frac{p_{r_c}}{K-1}\quad(i\ne r_c),
$$

$$
H_c(p)=-\sum_{i=1}^K q^{(c)}_i\log q^{(c)}_i,\qquad
H_1(p)=\frac1n\sum_{c=1}^n H_c(p),\qquad
\Delta H=H_1-H_0.
$$

“其余类别”包含除 $r_c$ 外的全部 $K-1$ 类，重分配后概率和仍为 1。例如 $p=(0.6,0.3,0.1)$：$c=1$ 时 $q^{(1)}=(0,0.6,0.4)$；$c=2$ 时从原分布独立得到 $q^{(2)}=(0.75,0,0.25)$。对数采用自然对数（单位 `nat`），约定 $0\log 0=0$；$\Delta H$ 可正可负。Energy 与 Entropy 指标均转为 FP64 计算；Entropy 要求候选类数 $K\ge 2$，且 $1\le n\le K$。

**单样本 TPT 与分组统计协议**：每张图像先重置上下文为 `a photo of a {class}.` 得到 zero-shot 预测；在增广视图中筛选预测熵最低的 `max(1, int(views * selection_fraction))` 个视图，执行一步 episodic AdamW 更新（含 AMP 动态缩放与最多 16 次梯度溢出重试）。更新前后的类别预测与两类指标均在原图第 0 视图 `views[:1]` 上测量。$\tau$ 与 $n$ 仅用于指标计算，不影响预测、视图筛选或梯度更新；同时启用 `energy` 与 `entropy` 时共用同一次推理和 TPT 更新。ImageNet-A/R 使用 200 个候选类，ImageNet-V2/Sketch 使用 1000 类；真实标签仅用于准确率与分组。

每个启用的指标分别对原始值（`energy_0` / `entropy_0`）、重对齐值（`energy_1` / `entropy_1`）与差值（`delta_energy` / `delta_entropy`）绘制两阶段柱状图，因此单指标生成 **6 张图**，双指标生成 **12 张图**：

- **CLIP zero-shot（更新前）**：`All`、`Correct`、`Wrong` 三柱，统计更新前的 $E_0,E_1,\Delta E$ 或 $H_0,H_1,\Delta H$。
- **After TPT（更新后）**：`All`、`Correct → Correct`、`Correct → Wrong`、`Wrong → Wrong`、`Wrong → Correct` 五柱，统计**更新后当时**的 $E_0,E_1,\Delta E$ 或 $H_0,H_1,\Delta H$（不是更新前后之差）。

柱高为组内图像的算术均值，图中误差线按实验定义为 **`mean ± population variance`（跨图像总体方差，`ddof=0`）**，表格同时保存总体标准差 `std`（`ddof=0`）。单样本组方差为 `0`；空组 `count=0`，统计量为 `null`，图中标注 `n=0 / undefined`。跨 seed 的样本标准差（`ddof=1`）另存于汇总表，不作为单任务柱状图的误差线。

## 2. 准备与入口检查

工作流入口：[评测配置](../configs/evaluation/12_delta_energy_and_entropy.yaml) → [评测脚本](../scripts/12_evaluate_delta_energy_and_entropy.py) → `runs/12_delta_energy_and_entropy/`；绘图与重建入口：[绘图配置](../configs/visualization/12_delta_energy_and_entropy.yaml)、[绘图脚本](../scripts/12_plot_delta_energy_and_entropy.py)、[重建脚本](../scripts/12_rebuild_delta_energy_and_entropy.py)。

运行前检查核心依赖与 CLI 选项：

```bash
python -c "import torch, clip, matplotlib, yaml; print(torch.__version__, torch.cuda.device_count())"
python scripts/12_evaluate_delta_energy_and_entropy.py --help
```

配置与 CLI 中的相对路径均以仓库根目录为基准；参数优先级为：内置默认值 < YAML < 显式 CLI（CLI 不改写 YAML 文件）。

## 3. 默认配置与任务网格

仓库检入的 `configs/evaluation/12_delta_energy_and_entropy.yaml` 设定如下：

- 输出与标识：`output_root: runs/12_delta_energy_and_entropy`、`idea: top-n-sweap`、`run_name: ImageNet-A-ViT-entropy`，默认输出到 `runs/12_delta_energy_and_entropy/idea_top-n-sweap/run_ImageNet-A-ViT-entropy/`。
  > **注意**：YAML 中 `run_name` 为固定名称 `ImageNet-A-ViT-entropy`。启动新实验或用 CLI 覆盖参数时，请务必传 `--run-name <新名称>`（或在 YAML 中将 `run_name` 设为 `null` 以自动生成 `run_<时间戳>`），否则遇到已有同名目录会触发 `FileExistsError`。
- 默认任务范围：`datasets: [imagenet-a]`（其余三个变体已注释）、`models: [ViT-B/16]`（`RN50` 已注释）、`seeds: [123]`（`42` 已注释）、`learning_rates: [0.003]`、`n: [1, 3, 5]`，共 $1\times 1\times 3\times 1\times 1 = 3$ 个任务。
- 默认指标与设备：`metrics: [entropy]`（`energy` 在 YAML 中注释；传 `--metrics energy entropy` 或取消注释即可同时计算两项）、`tau: 1.0`、`views: 64`、`selection_fraction: 0.1`、`weight_decay: 0.01`、`devices: [cuda:0, cuda:1, cuda:2, cuda:3]`（4 张 GPU）、`num_workers: 2`。

如需扩展为多数据集、多模型、多 seed 与双指标扫描，可在 YAML 中使用列表形式或通过 CLI 覆盖：

```yaml
metrics: [energy, entropy]
datasets: [imagenet-a, imagenet-r]
models: [RN50, ViT-B/16]
seeds: [42, 123]
n: [1, 3, 5]
learning_rates: [0.003]
devices: [cuda:0, cuda:1]
```

任务按 **`dataset × seed × n × model × learning_rate`** 切分（`metrics` 列表不增加任务数）。由于参数 $n$ 仅作用于更新前后的原图指标切片而不影响一步 TPT 适应，配置多个 $n$（如 `[1, 3, 5]`）时同一 `(dataset, seed, model, learning_rate)` 会在**单次 GPU 遍历内同时写出全部 `n_<n>/` 任务目录**，无需重复跑多遍模型。空闲设备槽位从共享队列动态领取任务（默认 `workers_per_gpu: 1`，大显存卡可通过 `--workers-per-gpu 2` 单卡并发多槽位；支持 `--subset-ratio 0.2` 分层快筛与 `--gpu-augment` 可选 GPU 增强）。本脚本与实验 13/14 共用基于物理 GPU UUID 的多槽位文件锁（`/tmp/delta_energy_gpu_locks_<uid>/`），兼容 `CUDA_VISIBLE_DEVICES` 映射。

参数校验在创建目录前执行：`n` 不得重复且不超过候选类别数（含 `imagenet-a` / `imagenet-r` 时上限为 200，否则为 1000；兼容旧标量写法 `n: 3`）；重复的模型、seed、指标或设备别名均直接拒绝。任一任务失败后停止派发新任务，等待已启动子进程退出，保留已完成任务结果并在运行及失败任务目录写入 `metadata/FAILED.json`。

## 4. 小规模验证（Smoke test）

先运行单元测试验证公式与调度逻辑：

```bash
python -m unittest discover -s tests -p 'test_12_delta_energy_and_entropy.py' -v
```

运行 16 个组合任务的小规模真实模型验证（2 数据集 × 2 模型 × 2 seeds × 2 个 $n$，同时启用 `energy` 与 `entropy`，每任务 2 张图；需已准备 `models/RN50.pt` 与 `models/ViT-B-16.pt`）：

```bash
python scripts/12_evaluate_delta_energy_and_entropy.py \
  --config configs/evaluation/12_delta_energy_and_entropy.yaml \
  --datasets imagenet-a imagenet-r --models RN50 ViT-B/16 \
  --devices cuda:0 cuda:1 cuda:2 cuda:3 --seeds 42 123 --n 1 2 \
  --metrics energy entropy --views 8 --selection-fraction 0.25 \
  --num-workers 0 --limit 2 --print-frequency 1 \
  --output-root smoke_test/outputs/12_delta_energy_and_entropy \
  --idea entropy_extension --run-name combined_grid
```

- **单卡覆盖**：若只有 1 张可用 GPU，将 `--devices cuda:0 cuda:1 cuda:2 cuda:3` 改为 `--devices cuda:0`；若仅准备了 `ViT-B-16.pt`，可同时改为 `--models ViT-B/16`；重跑时更换 `--run-name`。
- **预期产物**：终端输出 `[SUCCESS]`，运行级 `metadata/COMPLETED.json` 生成；每个任务包含 48 行统计（2 类指标 × 3 种 quantity × 8 个分组）及 24 个图像文件（12 张图的 PNG 与 PDF）：

```bash
cat smoke_test/outputs/12_delta_energy_and_entropy/idea_entropy_extension/run_combined_grid/metadata/COMPLETED.json
head -n 6 smoke_test/outputs/12_delta_energy_and_entropy/idea_entropy_extension/run_combined_grid/summary/metrics/average_results.csv
```

## 5. 正式评测

同时测量 `energy` 与 `entropy`，按 YAML 中的数据集与 `n: [1, 3, 5]` 运行（显式传入新的 `--run-name`，输出至 `runs/12_delta_energy_and_entropy/idea_top-n-sweap/run_<run_name>/`）：

```bash
python scripts/12_evaluate_delta_energy_and_entropy.py \
  --config configs/evaluation/12_delta_energy_and_entropy.yaml \
  --metrics energy entropy \
  --run-name ImageNet-A-ViT-energy-entropy
```

- **单卡运行**：默认 YAML 配置了 `cuda:0..3` 四张卡；单卡环境附加 `--devices cuda:0`：

```bash
python scripts/12_evaluate_delta_energy_and_entropy.py \
  --config configs/evaluation/12_delta_energy_and_entropy.yaml \
  --devices cuda:0 --metrics energy entropy \
  --run-name ImageNet-A-ViT-energy-entropy-1gpu
```

以下为按需选用的**替代命令**（加 `--no-plot` 可跳过自动绘图）：

```bash
# 仅测量 Entropy（沿用 YAML 默认 metrics: [entropy]）
python scripts/12_evaluate_delta_energy_and_entropy.py \
  --config configs/evaluation/12_delta_energy_and_entropy.yaml \
  --n 1 3 5 --run-name entropy_only_01

# 仅测量 Energy，并覆盖温度 tau 与双模型列表
python scripts/12_evaluate_delta_energy_and_entropy.py \
  --config configs/evaluation/12_delta_energy_and_entropy.yaml \
  --metrics energy --tau 2.0 --models RN50 ViT-B/16 --run-name energy_tau2_01
```

仅被选中的指标写入 `zero_shot` / `tpt` 测量字段并出图；逐样本记录中的 `optimizer_entropy` 始终保留作为筛选视图上的优化诊断量，与原图评测的 $H_0 / H_1$ 不同。

## 6. 结果结构与解释

运行输出位于 `runs/12_delta_energy_and_entropy/idea_top-n-sweap/run_<id>/`（若修改或清空 `idea`，则为 `runs/12_delta_energy_and_entropy/[idea_<name>/]run_<id>/`）：

```text
runs/12_delta_energy_and_entropy/[idea_<name>/]run_<id>/
├── metadata/
│   ├── resolved_config.yaml                  # 生效参数、公式定义、调度协议与代码 SHA256
│   ├── plot_config.yaml                      # 启用绘图时的绘图配置快照
│   ├── task_plan.json                        # 计划任务全集
│   ├── task_results.json                     # 已完成任务列表（随任务完成增量刷新）
│   └── COMPLETED.json                        # 全部任务与已启用绘图成功后生成（失败则为 FAILED.json）
├── <dataset>/n_<n>/[<model>__lr_<lr>/]       # 单模型且单 LR 时省略 [<model>__lr_<lr>/] 层
│   ├── metadata/combination.json             # 当前参数组合索引（整次运行汇总后生成）
│   ├── seed_<seed>/
│   │   ├── metadata/
│   │   │   ├── task_config.json
│   │   │   ├── task_result.json
│   │   │   ├── COMPUTE_COMPLETED.json
│   │   │   ├── PLOTS_COMPLETED.json          # 启用绘图时生成（失败则为 PLOTS_FAILED.json）
│   │   │   └── COMPLETED.json                # 保存完整任务指标、候选类映射与完成状态
│   │   ├── logs/worker.log
│   │   ├── predictions/sample_metrics.{jsonl,json,csv}
│   │   ├── metrics/results.{json,csv,md}
│   │   └── plots/
│   │       ├── chart_data.csv
│   │       ├── plot_config.json
│   │       ├── plot_delta_energy_and_entropy.py
│   │       ├── png/{zero_shot,tpt}_{delta_energy,energy_0,energy_1,delta_entropy,entropy_0,entropy_1}.png
│   │       └── pdf/{zero_shot,tpt}_{delta_energy,energy_0,energy_1,delta_entropy,entropy_0,entropy_1}.pdf
│   └── summary/metrics/
│       ├── results.{json,csv,md}
│       └── average_results.{json,csv,md}
└── summary/
    ├── metrics/
    │   ├── results.{json,csv,md}             # 全部任务的完整分组统计
    │   └── average_results.{json,csv,md}     # 跨 seed 汇总（仅全部任务完成后生成）
    └── by_dataset/<dataset>/seed_<seed>/metrics/
        └── results.{json,csv,md}             # 随已完成任务持续刷新的增量表
```

- **逐样本记录（`sample_metrics.*`）**：`jsonl` 逐图落盘；`json` 保留嵌套字典 `zero_shot` / `tpt`（含各自启用的 `E0, E1, Ec, delta_energy` 和/或 `H0, H1, Hc, delta_entropy` 及本地候选下标 `top_class_indices`，全局 ImageNet 类号映射见任务 `COMPLETED.json` 的 `candidate_class_indices`），`csv` 将两阶段展平为 `zero_shot_*` 与 `tpt_*` 列，并记录预测类别、正确性、`accuracy_transition` 与 `selected_view_indices`。
- **统计与跨 seed 口径（`results.*` / `average_results.*`）**：`results.*` 按 `metric`（`energy` / `entropy`）、`quantity`（`delta`、`0`、`1`）、`stage`（`zero_shot` / `tpt`）与 `group` 组织，每种启用指标固定 24 行，直接从各分量的逐图值计算 `mean`、`variance`（`ddof=0`）与 `std`（`ddof=0`）。`average_results.*` 按 `model, dataset, learning_rate, tau, n, metric, quantity, stage, group` 对齐全部配置 seed，报告 `mean`、`variance`、`std` 各自的跨 seed 均值 `*_across_seeds`、跨 seed 样本标准差 `*_seed_std`（`ddof=1`，单有效 seed 时为 `null`）与有效 seed 数 `*_defined_seed_count`，绝不跨指标、跨 $n$ 或跨模型混合平均。

## 7. 独立重绘与重建

### 独立重绘

每个任务的 `plots/` 目录是自包含重绘包（仅依赖 `matplotlib`、`numpy`、`pyyaml`，无需模型、图像或原仓库）。包内 `plot_delta_energy_and_entropy.py` 的 `--config` 默认指向脚本同目录的 `plot_config.json`，且配置内的相对输入（`chart_data.csv`）与输出路径均以 `plot_config.json` 所在目录为基准，因此复制整个 `plots/` 后可在**任意工作目录**下直接运行：

```bash
# 直接使用同目录默认 plot_config.json 原地重绘
python /path/to/plots/plot_delta_energy_and_entropy.py

# 或显式指定配置与新的输出目录
python /path/to/plots/plot_delta_energy_and_entropy.py \
  --config /path/to/plots/plot_config.json --output-dir /path/to/redrawn
```

也可在仓库根目录调用 `scripts/12_plot_delta_energy_and_entropy.py`，用统一可视化 YAML 将任意单任务的 `metrics/results.csv`（或 `chart_data.csv`）重绘到指定目录：

```bash
python scripts/12_plot_delta_energy_and_entropy.py \
  --config configs/visualization/12_delta_energy_and_entropy.yaml \
  --data '<run>/<dataset>/n_1/seed_123/metrics/results.csv' \
  --output-dir /path/to/redrawn
```

`text.ylabels` 分别控制 `energy`、`entropy`、`energy_0`、`energy_1`、`entropy_0`、`entropy_1` 六类纵轴标签（`text.ylabel` 非空时统一覆盖）；`errorbar.metric` 默认为 `variance`（保持 `mean ± variance, ddof=0` 口径），也可显式改为 `std`。

### 从逐样本记录无推理重建

若需从已保存的逐样本 `sample_metrics.*`（兼容历史 `sample_energy.*`）重新汇总 `delta / 0 / 1` 统计表并刷新全套图包，运行：

```bash
python scripts/12_rebuild_delta_energy_and_entropy.py \
  --run-dir '<run_1>' ['<run_2>' ...] \
  [--backup-root smoke_test/outputs/12_delta_energy_and_entropy_backups]
```

重建前先将各输入 run 打包备份至 `<backup_root>/run_<时间戳>/metadata/backups/<序号>_<run名>.tar.gz`；随后由保存的 $E_0, E_1, E_c$ 与 $H_0, H_1, H_c$ 幂等地重算 $\Delta E=E_1-E_0$、$\Delta H=H_1-H_0$（仅当旧 `resolved_config.yaml` 明确标记正号 `Ec` 时才翻转一次历史符号），更新统计表、组合分区与已有 `plots/`，并写入 `metadata/delta_energy_and_entropy_rebuild.json` 及 `resolved_config.yaml` 的 `postprocessing` 记录。未完成的 run 仅更新已有任务记录，保持未完成状态不变；仅含 Energy 的历史运行不会凭空生成 Entropy（需启用 `entropy` 重新推理）。
