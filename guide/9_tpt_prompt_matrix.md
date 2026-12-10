# 9. 标准 TPT 的实际优化矩阵

运行标准 episodic TPT，完整落盘优化器实际更新的 FP32 context 参数矩阵、逐 token 向量及其更新前后变化与正交性统计。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录执行（切换目录时显式写出 `cd`）。

**评测与输出约定**：TPT 更新使用增广及低熵筛选视图，最终评测的 loss、预测概率与准确率一律使用标准原图视图 `views[:1]`（$p_0=\mathrm{softmax}(z(x_0;\theta))$）。本实验默认关闭绘图（显式传 `--plot` 时才创建 `plots/` 并按 `png/` 与 `pdf/` 分目录保存）；输出层级及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 矩阵是什么

标准 TPT 中唯一可训练的参数是 `prompt_learner.ctx`，所有候选类别共享同一份矩阵，形状为 `[n_ctx, D]`（不含类别或图像 batch 维度）：

- `n_ctx` 由 `PromptLearner` 按 `prompt_init.replace("_", " ").split()` 的词数决定（沿用空格分词初始化逻辑，不按 BPE 子词重算行数）；`D` 为 CLIP 文本 token embedding 宽度，`RN50` 与 `ViT-B/16` 均为 `512`。
- 默认 `prompt_init: "a photo of a"` 对应 `[4, 512]`（共 2048 个 FP32 参数）；`"this is a photo of"` 对应 `[5, 512]`（共 2560 个 FP32 参数）。运行时从模型参数直接读取实际形状、dtype 与参数量，打印至终端与 `logs/task.log` 并写入 `metadata/task_config.json`。
- 完整类别输入张量形状为 `[候选类别数, 77, D]`，包含冻结的 SOT、类别名称 token、句号、EOT 与 padding；本实验只保存被优化器直接更新的 `prompt_learner.ctx`。

**位置编码与更新量定义**：保存与分析的对象是**未加位置编码的可训练 context 参数**。前向文本编码时会叠加冻结的位置编码，反向传播的梯度经由包含位置信息的文本 Transformer 回传至 `ctx`。因此默认 `"a photo of a"` 中第 1、4 个 token 虽然同为 `"a"`、初始向量完全相同，各自收到的梯度通常不同，更新后会彼此分离。本实验仅保存初始参数与完成全部 `tta_steps` 后的参数，不保存梯度快照、多步中间参数、加位置编码后的输入或 Transformer 隐藏状态；下文所有 `update` 均定义为 `adapted - initial`（受 AdamW 预处理与 weight decay 共同作用，不等同于原始梯度）。

## 2. 标准 TPT 协议

执行入口 `scripts/9_evaluate_tpt_prompt_matrix.py` 复用实验 8 的模型、适应与分类评估管线（默认加载 `configs/evaluation/9_tpt_prompt_matrix.yaml`，开启 `save_prompt_matrices: true` 并设 `plot.enabled: false`）。

每张测试图像独立重置为相同初始 `ctx`，新建空状态的 `AdamW`（默认 `learning_rate: 0.005`、`weight_decay: 0.01`）与 AMP `GradScaler`；生成第 0 个标准原图中心裁剪视图 `views[:1]` 与 `views - 1` 个随机增强视图（默认 `views: 64`），在初始 prompt 下选取单视图熵最低的 $\max(1,\lfloor\text{views}\times\text{selection\_fraction}\rfloor)$ 个视图（默认 `selection_fraction: 0.1`，即 6 个视图），最小化所选视图平均预测分布熵更新 `tta_steps` 步（默认 `1` 步；多步更新沿用首次筛选视图）。真实标签仅用于原图 Top-1 至 Top-5 评估与样本索引，不参与更新；矩阵快照仅在 CPU 端拷贝参数，不改变模型更新或随机数状态。

## 3. 小规模验证（Smoke test）

1. **逐 token 导出与余弦统计单元测试**（无需图像与 CLIP 权重）：

```bash
python -m unittest discover -s tests -p 'test_9_tpt_prompt_tokens.py' -v
```

2. **真实图像端到端验证**：

```bash
python scripts/9_evaluate_tpt_prompt_matrix.py \
  --config configs/evaluation/9_tpt_prompt_matrix.yaml \
  --models RN50 ViT-B/16 --datasets imagenet-a --devices cuda:0 \
  --seeds 123 --views 4 --selection-fraction 0.5 --tta-steps 2 \
  --limit 2 --num-workers 0 \
  --output-root smoke_test/outputs/9_tpt_prompt_matrix --idea smoke
```

输出位于 `smoke_test/outputs/9_tpt_prompt_matrix/idea_smoke/run_<timestamp>/`。核对每个模型任务均生成 `[4, 512]` 的 `predictions/initial_context.npy`、`[2, 4, 512]` 的 `predictions/adapted_contexts.npy`、2 行 `predictions/adapted_context_samples.jsonl`、`predictions/token_vectors/COMPLETED.json` 以及运行级 `metadata/COMPLETED.json`。Smoke 结果仅用于验证流程。

## 4. 正式评测

配置文件：[9_tpt_prompt_matrix.yaml](../configs/evaluation/9_tpt_prompt_matrix.yaml)（默认 `idea: prompt_matrix`、`datasets: ["imagenet-a"]`、`models: ["RN50", "ViT-B/16"]`、`devices: ["cuda:0"]`、`seeds: [123]`、`num_workers: 0`、`limit: null` 全量样本），每次执行自动生成时间戳目录 `runs/9_tpt_prompt_matrix/idea_prompt_matrix/run_<timestamp>/`（传 `--run-name <name>` 则使用 `run_<name>/`，同名已存在时拒绝覆盖）：

```bash
# 默认单卡（cuda:0）顺序执行 RN50 与 ViT-B/16
python scripts/9_evaluate_tpt_prompt_matrix.py \
  --config configs/evaluation/9_tpt_prompt_matrix.yaml

# 双卡环境可并行运行两个模型任务
python scripts/9_evaluate_tpt_prompt_matrix.py \
  --config configs/evaluation/9_tpt_prompt_matrix.yaml \
  --devices cuda:0 cuda:1
```

配置优先级为**脚本内置默认值 < YAML < CLI**；相对路径以仓库根目录为基准，CLI 不改写源 YAML。可通过 `--datasets imagenetv2 imagenet-a imagenet-r imagenet-sketch` 或 `--seeds 11 42 123` 扩展任务（按 seed 顺序逐轮执行）。`--no-save-prompt-matrices` 可临时关闭矩阵落盘以作对照；`--plot` 可开启 context 奇异值谱绘图。

## 5. 输出与读取

```text
runs/9_tpt_prompt_matrix/idea_prompt_matrix/run_<timestamp>/
├── metadata/
│   ├── resolved_config.yaml
│   ├── provenance.json
│   └── COMPLETED.json                          # 或失败时为 FAILED.json
├── logs/
│   └── run_<timestamp>.log                     # 主进程调度日志（无 worker.log、plots.log 或 reports/）
├── <model_slug>__<dataset>/                    # 如 rn50__imagenet-a、vit-b-16__imagenet-a
│   ├── metadata/combination.json
│   ├── seed_<seed>/
│   │   ├── metadata/                           # task_config.json、COMPUTE_COMPLETED.json、COMPLETED.json（未开 --plot 时无 PLOTS_*）
│   │   ├── logs/task.log
│   │   ├── predictions/
│   │   │   ├── initial_context.npy             # [n_ctx, D]，FP32
│   │   │   ├── adapted_contexts.npy            # [N, n_ctx, D]，FP32 memmap
│   │   │   ├── adapted_context_samples.jsonl   # 行号 matrix_index -> sample_id, label
│   │   │   ├── sample_spectra.{jsonl,csv}
│   │   │   ├── sample_predictions.csv
│   │   │   └── token_vectors/                  # 逐 token 向量与变化/余弦统计（见第 6 节）
│   │   └── metrics/                            # results.{json,csv,md}、accuracy_results.{json,csv,md}、mean_spectrum.{json,csv,md}
│   └── summary/metrics/                        # 本组合跨 seed 切片表
└── summary/
    ├── metrics/                                # 全运行汇总：results.*、accuracy_results.*、average_accuracy_results.*、average_results.*、mean_spectrum.*
    └── by_seed/seed_<seed>/
        ├── metadata/COMPLETED.json
        └── metrics/                            # 同 seed 跨模型/数据集汇总表（仅在开启 --plot 时才生成各层级的 plots/）
```

由于每张图像都从同一初始 `ctx` 出发，`predictions/initial_context.npy` 每个任务只存一份；`predictions/adapted_contexts.npy` 使用 NumPy `open_memmap` 流式写入磁盘，不驻留 GPU 或主机内存（默认 `4 × 512` FP32 每张图像占 `8192` 字节，50,000 张图像约 `391 MiB`）。

按样本索引读取矩阵示例：

```python
import json
from pathlib import Path
import numpy as np

task = Path("runs/9_tpt_prompt_matrix/idea_prompt_matrix/run_<timestamp>/rn50__imagenet-a/seed_123")
initial = np.load(task / "predictions/initial_context.npy")
adapted = np.load(task / "predictions/adapted_contexts.npy", mmap_mode="r")
with (task / "predictions/adapted_context_samples.jsonl").open(encoding="utf-8") as stream:
    first = json.loads(next(stream))

i = first["matrix_index"]  # 与 predictions/sample_spectra.jsonl 中的 sample_index 一致
prompt_for_image = adapted[i]          # [n_ctx, D], float32
update_for_image = prompt_for_image - initial
```

`adapted_contexts.npy` 在任务启动时按目标样本总数预分配形状，每隔 `print_frequency` 张图像及任务退出时自动 flush；若运行被中断，只有 `predictions/adapted_context_samples.jsonl` 中已有记录的行属于有效样本。正式分析前请同时核对任务级 `metadata/COMPUTE_COMPLETED.json` 与运行级 `metadata/COMPLETED.json`。分类准确率与奇异值汇总口径与实验 8 完全一致（百分比单位为 `%`，跨 seed 等权均值与样本标准差 `ddof=1`，单 seed 为 `null`，不对 prompt 参数矩阵本身跨样本或跨 seed 求平均），详见 [实验 8](8_tpt_prompt_svd.md)。

## 6. 单独保存 token 向量与正交性分析

开启 `save_prompt_matrices: true` 时，每个任务在 TPT 循环结束后自动调用导出逻辑生成 `<任务>/predictions/token_vectors/`。若已有保存好矩阵的已完成任务（含 `metadata/COMPUTE_COMPLETED.json`），也可在不加载模型、无需 GPU 的情况下直接补导出：

```bash
python scripts/9_analyze_tpt_prompt_tokens.py --data-dir <任务目录或整个run目录>
```

导出目录结构（位于 `<任务>/predictions/token_vectors/`）：

```text
<任务>/predictions/token_vectors/
├── token_01/
│   ├── initial.npy             # [512]，FP32，第 1 个 context token 初始向量
│   └── adapted.npy             # [N, 512]，FP32 memmap，各测试样本适应后的第 1 个 token 向量
├── token_02/                   # 同上
├── token_03/
├── token_04/                   # 目录数随初始化的 context token 数 n_ctx 自动变化
├── samples.jsonl               # adapted.npy 第 i 行对应 matrix_index=i 的样本映射
├── token_changes.csv           # 每张图像 × 每个 token 的范数与方向变化
├── token_pair_cosines.csv      # 每张图像 × 每对无序 token 的 before / after / update 余弦
├── summary.json                # 初始余弦矩阵，以及 before / after / update 非对角绝对余弦统计
└── COMPLETED.json
```

token 目录按 `1..n_ctx` 编号，样本 `matrix_index` 从 `0` 开始。各 `initial.npy` / `adapted.npy` 保持原始 FP32 切片（不归一化、不中心化、不加位置编码），统计计算则统一转为 `float64`：

```python
before = np.load(task / "predictions/token_vectors/token_01/initial.npy")               # [512]
after = np.load(task / "predictions/token_vectors/token_01/adapted.npy", mmap_mode="r") # [N, 512]
delta_i = after[i].astype(np.float64) - before.astype(np.float64)
```

- **`token_changes.csv`**：逐样本、逐 token 记录 `before_norm`、`after_norm`、更新量范数 `update_norm`（$\|\Delta p_i\|_2$）、相对更新量 `relative_update_norm`（$\|\Delta p_i\|_2 / \|p_i^{\mathrm{before}}\|_2$）以及同一 token 更新前后夹角余弦 `before_after_cosine`。
- **`token_pair_cosines.csv` 与 `summary.json`**：对每张图像枚举全部 $\binom{n_{\mathrm{ctx}}}{2}$ 个无序非对角 token 对（4 个 token 共 6 对），分别计算更新前向量、更新后向量及更新增量 $\Delta p_i = p_i^{\mathrm{after}} - p_i^{\mathrm{before}}$ 的两两余弦：

$$
\cos(u,v)=\frac{u^\top v}{\|u\|_2\|v\|_2}.
$$

余弦绝对值越接近 `0` 越接近正交，接近 `1` / `-1` 分别表示同向 / 反向；若任一向量范数为 `0`（例如零更新），余弦按未定义处理（JSON 写 `null`、CSV 留空，绝不当作 `0` 计入正交）。`summary.json` 保存完整的 `before_cosine_matrix`，并对非对角有效配对统计 `mean_abs_cosine` 与 `max_abs_cosine`（`before` 对初始 token 对统计一次；`after` 与 `update` 汇总当前任务内全部样本 × 非对角 token 对，不跨任务或跨 seed 混合）。

注意默认 `"a photo of a"` 中 `token_01` 与 `token_04` 均初始化为 `"a"`，初始余弦恒为 `1`，因此四个初始 token 并非两两正交；即使 TPT 更新增量 $\Delta p_i$ 之间余弦较小，也不能直接推出更新后的 token 向量 $p_i^{\mathrm{after}}$ 本身接近正交。
