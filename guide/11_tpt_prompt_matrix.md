# 实验 11：标准 TPT 的实际优化矩阵

工作流：本 guide → [竖排配置](../configs/evaluation/11_tpt_prompt_matrix.yaml) → [执行入口](../scripts/11_evaluate_tpt_prompt_matrix.py) → 本地数据和 CLIP 权重 → 独立 run 的参数矩阵、分类结果与汇总。

## 1. 矩阵是什么

优化器直接更新的是 `prompt_learner.ctx`，所有类别共享，形状为 `n_ctx × D`，没有类别或图像 batch 维度。`n_ctx` 由现有 `PromptLearner` 按 `prompt_init.replace("_", " ").split()` 的长度确定，`D` 是 CLIP 文本 token embedding 宽度。RN50 和 ViT-B/16 的 `D` 都是 512；与视觉特征或最终图文投影的维度无关。

默认 `prompt_init: "a photo of a"` 对应 `4 × 512`，共 2048 个 FP32 参数；`"this is a photo of"` 对应 `5 × 512`，共 2560 个参数。这里的行数遵循仓库现有的空格分词初始化逻辑，不是重新计算 CLIP BPE 长度。运行时从参数本身读取实际形状、dtype 和参数量，打印到终端与 `task.log`，并保存至 `task_config.json`。

完整类别文本输入通常是 `类别数 × 77 × D`，包含固定的 SOT、类别名称、句号、EOT 和 padding；各类别使用同一份 context。实验 11 保存优化器中的 context，不保存这些固定 token，也不保存 Transformer 隐藏状态。

## 2. 标准 TPT 协议

复用实验 10 的执行与结果汇总，直接调用已有的 `TPTClassifier`、`TPTTransform` 和 `tune_prompt`。每张图像重置相同的初始 context，新建 AdamW 和 AMP scaler；默认 64 个视图（含原图 center crop），选最低熵的 `max(1, floor(views × selection_fraction))` 个视图，最小化平均预测分布的熵。多步更新沿用首次选择的视图。标签仅用于评估与索引，不参与优化。

默认一步更新，LR 0.005，weight decay 0.01。同时记录原图 center crop 的初始和适应后 Top-1 至 Top-5 正确率；保留实验 10 的 context 谱记录，默认关闭绘图。新增的保存过程只复制参数至 CPU，不改变更新规则或随机数状态。

## 3. 小规模验证

数据、权重及依赖准备见 [准备工作](0_preparation.md)。在仓库根目录运行：

```bash
python scripts/11_evaluate_tpt_prompt_matrix.py \
  --models RN50 ViT-B/16 --datasets imagenet-a --devices cuda:0 \
  --seeds 123 --views 4 --selection-fraction 0.5 --tta-steps 2 \
  --limit 2 --num-workers 0 \
  --output-root smoke_test/outputs/11_tpt_prompt_matrix --idea smoke
```

应生成一个独立 run；每个任务保存 `[4, 512]` 的初始矩阵、`[2, 4, 512]` 的适应后数组和两条样本索引，并有顶层 `COMPLETED.json`。此处使用缩小的视图数验证流程，结果不能用于正式报告。

2026-11-25 已在现有 `clip` conda 环境完成上述验证，结果为 `smoke_test/outputs/11_tpt_prompt_matrix/idea_smoke/run_20261125_101441_387173/`。两个模型的 FP32 矩阵形状、样本映射和重算的谱均通过核对；关闭保存的同设置运行具有完全一致的逐样本预测与谱。另以 5-token 初始化、seeds 11/42、`num_workers: 1` 验证了 `[5, 512]` 参数及多 seed 流程。实验 10 的 9 项现有单元测试通过。默认 shell 环境缺少 `clip` 时，先 `conda activate clip` 再运行。

## 4. 正式运行与配置

```bash
python scripts/11_evaluate_tpt_prompt_matrix.py \
  --config configs/evaluation/11_tpt_prompt_matrix.yaml
```

默认 ImageNet-A、RN50 和 ViT-B/16、seed 123，`limit: null` 处理完整数据集。配置每项单独一行，列表逐项竖排，行尾有简短中文注释。可向 `datasets` 加入 `imagenetv2`、`imagenet-r`、`imagenet-sketch`；向 `seeds` 增加 11、42 等整数。

优先级为内置默认值 < YAML < CLI。相对路径以仓库根目录为基准，不改写源 YAML。`seeds` 按顺序运行，各 seed/task 独立重置 RNG 和模型；`devices` 可以竖排多个 GPU，每个设备同时执行至多一个任务。`num_workers` 是每个任务的 worker 数。每次运行创建新的时间戳目录，避免覆盖。

`save_prompt_matrices: true` 启用保存；`--no-save-prompt-matrices` 可以临时关闭，用于与保存版比较。`matrix_scope: context` 保持谱统计和实际参数一致，矩阵快照始终保存 context。

## 5. 输出与读取

```text
runs/11_tpt_prompt_matrix/idea_prompt_matrix/run_<timestamp>/
  resolved_config.yaml
  provenance.json
  run_<timestamp>.log
  seed_123/
    rn50__imagenet-a/                 # 另一任务为 vit-b-16__imagenet-a/
      task_config.json               # optimized_parameter_shape / numel / dtype
      initial_context.npy            # [n_ctx, D]，共享的更新前参数
      adapted_contexts.npy           # [N, n_ctx, D]，每张图像完成全部更新后的参数
      adapted_context_samples.jsonl  # matrix_index、数据集相对路径、标签
      sample_predictions.csv         # 初始/适应后预测与 Top-k 正确性
      sample_spectra.jsonl            # 复用的谱与预测记录，顺序与矩阵一致
      results.{json,csv,md}
      accuracy_results.{json,csv,md}
      COMPUTE_COMPLETED.json
      task.log
    results.{json,csv,md}
    summary/
    COMPLETED.json
  summary/                           # 所有 seed 的记录与均值/样本标准差
  COMPLETED.json
```

保存精度为 FP32，与实际被优化参数一致，不保存梯度或每一步中间状态。由于每张图像都从相同初始化开始，更新前矩阵只存一份。适应后数组采用 NumPy memory map，避免积累 GPU 参数或将全部矩阵加载进 RAM。默认 `4 × 512` 时，每张图像占 8192 字节，50,000 张图像约 391 MiB，不含其他结果文件。

读取某个任务的矩阵：

```python
import json
from pathlib import Path
import numpy as np

# 替换为实际的任务目录。
task = Path("runs/11_tpt_prompt_matrix/idea_prompt_matrix/run_<timestamp>/seed_123/rn50__imagenet-a")
initial = np.load(task / "initial_context.npy")
adapted = np.load(task / "adapted_contexts.npy", mmap_mode="r")
with (task / "adapted_context_samples.jsonl").open(encoding="utf-8") as stream:
    first = json.loads(next(stream))
i = first["matrix_index"]
print(initial.shape, adapted.shape, first["sample_id"])
prompt_for_image = adapted[i]  # [n_ctx, D]
update_for_image = prompt_for_image - initial
```

`matrix_index` 与 `sample_spectra.jsonl` 的 `sample_index` 相同。矩阵按路径排序后的处理顺序存储；使用 `limit` 时取前 N 张，类别候选集仍由完整数据集确定。

数组预分配完整形状，但只有索引中已写入的行属于已处理样本。按 `print_frequency` 和任务结束时 flush，异常退出也尝试 flush；若进程被强制杀死，最后写入部分不保证完整。仅在任务 `COMPUTE_COMPLETED.json` 与 run `COMPLETED.json` 存在时将其作为完整结果；失败保留已完成文件并写入顶层 `FAILED.json`。

分类统计沿用实验 10：百分比单位为 `%`，跨 seed 对各 seed 准确率等权平均，标准差用 `ddof=1`，单 seed 为 null；不平均 prompt 参数矩阵。更详细的汇总及可选谱绘图说明见 [实验 10](10_tpt_prompt_svd.md)。

## 6. 单独保存 token 向量与正交性分析

开启 `save_prompt_matrices` 后，每个任务完成 TPT 时自动导出以下文件。旧任务已保存矩阵时，可以直接补导出，无需加载模型或重跑 TPT：

```bash
python scripts/11_analyze_tpt_prompt_tokens.py --data-dir <任务目录或整个run目录>
```

```text
<任务>/token_vectors/
  token_01/
    initial.npy             # [512]，第 1 个 context token 的初始向量
    adapted.npy             # [N, 512]，该 token 在每个测试样本完成 TPT 后的向量
  token_02/                 # 同上
  token_03/
  token_04/                 # token 数随初始化配置变化
  samples.jsonl             # adapted 第 i 行对应 matrix_index=i 的样本
  token_changes.csv         # 每张图像 × 每个 token 的变化
  token_pair_cosines.csv    # 每张图像 × 每对 token 的 before / after / update 余弦
  summary.json              # 初始余弦矩阵；适应后及更新量的两两余弦绝对值统计
  COMPLETED.json
```

token 编号从 1 开始，对应 context 的行位置；样本 `matrix_index` 从 0 开始。每个 token 的向量保持 FP32，与原矩阵对应切片逐元素一致，不归一化、不中心化、不加位置编码。新增导出约额外占一份参数矩阵的空间；每张图像仍通过数组行号索引，避免为每个样本生成大量小文件。

```python
before = np.load(task / "token_vectors/token_01/initial.npy")   # [512]
after = np.load(task / "token_vectors/token_01/adapted.npy", mmap_mode="r")
delta_i = after[i].astype(np.float64) - before.astype(np.float64)
```

`token_changes.csv` 保存每个 token 的 before/after L2 范数、更新量 `||p_after - p_before||`、相对更新量（除以初始范数）以及同一 token 更新前后的余弦相似度。相对更新量表示变化大小；前后余弦表示方向变化，越接近 1，方向越相似。

`token_pair_cosines.csv` 对每张图像枚举所有无序 token 对（四个 token 共六对）。`before_cosine` 和 `after_cosine` 衡量 token 向量本身的方向关系，`update_cosine` 衡量两个 token 更新向量的方向关系：

\[
\cos(p_i,p_j)=\frac{p_i^\top p_j}{\|p_i\|\|p_j\|},\qquad
\Delta p_i=p_i^{\mathrm{after}}-p_i^{\mathrm{before}}.
\]

余弦绝对值越接近 0，方向越接近正交；接近 1 或 -1 分别表示同向或反向。零向量的余弦未定义，CSV 留空、JSON 使用 null，不将其当成正交。统计使用 float64，汇总只含非对角的有效 token 对，保存绝对值均值与最大值，避免正负相似度抵消。没有预设“近乎正交”的阈值，保留完整数值供比较；`after` / `update` 的均值统计范围是该任务的全部样本 × token 对，不跨 seed 混合。

默认 `a photo of a` 的第 1、4 个 token 都初始化为 `a`，初始向量完全相同，二者余弦为 1。因此四个初始 token 并非两两正交；TPT 后即使两个位置的更新向量接近正交，也不能直接推出更新后的 token 本身接近正交。
