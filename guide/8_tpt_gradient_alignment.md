# 8. TPT Entropy 与监督 CE 梯度对齐

比较 entropy（T）和监督 cross-entropy（C）的原始梯度，以及两者经 AdamW 后的实际参数变化。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`。

## 1. 单样本协议

1. 从相同初始 prompt $\theta_0$ 出发，生成标准中心裁剪和 `views - 1` 个增强视图。
2. 初始 prompt 按单视图 entropy 选择最低的 `int(views × selection_fraction)` 个视图。T/C 分支共用固定索引，标签仅用于 C 分支及评估。
3. 对所选视图平均预测分布分别求导：

$$
\bar p(\theta)=\frac{1}{M}\sum_{j=1}^{M}\operatorname{softmax}(z_j(\theta)),\qquad
L_T=-\sum_c\bar p_c\log\bar p_c,\qquad L_C=-\log\bar p_y,
$$

$$
g_T=\nabla_\theta L_T(\theta_0),\qquad g_C=\nabla_\theta L_C(\theta_0).
$$

4. 各分支恢复 $\theta_0$，建立独立、空状态的 AdamW，共用相同 LR、betas、eps 和 weight decay，各执行一步，记录 $u_T=\theta_T^+-\theta_0$、$u_C=\theta_C^+-\theta_0$。
5. 丢弃两分支更新，下一张图像重新开始。仅 prompt context 可训练，按固定顺序 flatten。

只比较 `g_T ↔ g_C` 和 `u_T ↔ u_C`，分别回答 loss 方向与优化器实际更新是否对齐。初始预测和选视图沿用 TPT autocast；固定视图后的梯度及更新使用 FP32，无 loss scaling。实际增量包含 AdamW 预处理和 weight decay。

## 2. 指标与统计口径

| 设定 | T/C 尺度 | 方向与内积 |
| --- | --- | --- |
| Raw gradient | `raw_norm_T`、`raw_norm_C` | `raw_cosine`、`raw_dot` |
| Optimizer update | `update_norm_T`、`update_norm_C` | `update_cosine`、`update_dot` |

对每对向量 $a,b$，norm 为 L2 范数，dot 为欧氏内积，cosine 为 $a^\top b/(\|a\|_2\|b\|_2+\epsilon)$，默认 `gradient_epsilon: 1e-12`。零向量的 cosine 按该公式为 0；非有限梯度/指标触发计算失败。Cosine 接近 1/0/负值分别表示一致、近似正交、冲突；dot 还受 norm 影响。同时取负不改变这些配对指标，因此 raw gradient 的对齐等价于两条下降方向的对齐；实际更新固定保存 `after - before`。

按初始标准视图的 Top-1 正误分为 `all`、`initial_correct`、`initial_wrong`，不使用更新后预测分组。每个群体、每个指标保存：

- 均值、中位数、样本标准差（`ddof=1`）、IQR（NumPy 默认线性分位数的 Q3−Q1）、`valid_count` 和 `nonfinite_count`。
- 正值（`>0`）、负值（`<0`）、精确零（`==0`）、近零（`abs(x)<0.0001`）的 count/ratio，比例均以有效样本数为分母。

近零与正负计数重叠，不能相加；norm 负值计数应为 0。有效样本不足两个时标准差为 `null`/`n/a`。

任务与 seed 汇总分别保存；顶层 pooled 汇总拼接相同模型/数据集/LR 下各 seed 的有效标量记录，再重算统计，不平均各任务的中位数或分位数。Alignment 始终先逐样本计算，再汇总标量，不能先平均向量再算 cosine。

## 3. 配置与调度

配置：[8_tpt_gradient_alignment.yaml](../configs/evaluation/8_tpt_gradient_alignment.yaml)。

| 字段 | 当前 YAML 值 |
| --- | --- |
| `datasets` | ImageNet-V2、A、R、Sketch |
| `models`、`learning_rates`、`seeds` | `[ViT-B/16]`、`[0.003]`、`[123]` |
| `devices` | `cuda:0–3` |
| `views`、`selection_fraction` | `64`、`0.1`，选择 6 个视图 |
| `weight_decay`、`prompt_init` | `0.01`、`a photo of a` |
| `limit`、`save_vectors` | `null`（全量）、`false` |
| `idea`、`run_name` | `Four_Datasets`、`null`（时间戳） |

内置默认数据集仅为 ImageNet-A，当前 YAML 扩展为四个任务。优先级为默认值 < YAML < CLI，相对路径以仓库根目录解析，CLI 不改写 YAML。

任务为模型 × 数据集 × LR × seed；模型/数据集/LR 组合由空闲 GPU 动态领取，同组合的 seeds 按配置顺序在同一张卡执行。每卡同时运行一个独立计算子进程，正常退出、释放 CUDA 上下文后才释放槽位。CPU 后处理隐藏 GPU，最多并行一个任务；GPU 可继续下一项计算，无需等待画图。

`CUDA_VISIBLE_DEVICES` 保留，配置设备编号相对父进程可见 GPU。T/C 各执行一次 FP32 backward 和 AdamW step，成本通常为单分支 TPT 的两倍以上。

## 4. 小规模验证（Smoke test）

无需数据和权重的调度单元测试：

```bash
python scripts/8_evaluate_tpt_gradient_alignment.py --help
python scripts/8_rebuild_tpt_gradient_alignment.py --help
python -m unittest discover -s tests -p 'test_8_tpt_gradient_alignment.py' -v
```

CPU fixture 验证子进程退出、GPU 槽位互斥、seed 顺序、任务独立完成和失败保留，不验证真实显存；临时文件位于 `smoke_test/outputs/test_8_lifecycle/`。

独立的 CPU 后处理 smoke test：

```bash
python smoke_test/8_postprocess_smoke.py
```

使用 12 条模拟记录检查 8 张 PNG、8 张 PDF、完成标记和跨工作目录重绘，输出到 `smoke_test/outputs/8_postprocess/<timestamp>/`。

使用真实数据和 CUDA 验证：

```bash
python scripts/8_evaluate_tpt_gradient_alignment.py \
  --config configs/evaluation/8_tpt_gradient_alignment.yaml \
  --datasets imagenet-a --models ViT-B/16 \
  --learning-rates 0.003 --seeds 123 --devices cuda:0 \
  --views 8 --selection-fraction 0.25 \
  --num-workers 0 --limit 8 \
  --output-root smoke_test/outputs/8_tpt_gradient_alignment --idea smoke
```

结果位于 `smoke_test/outputs/8_tpt_gradient_alignment/idea_smoke/run_<id>/`。检查 8 条逐样本记录、有限指标、`all_count = initial_correct_count + initial_wrong_count`，并从保存的标量独立重算统计和重绘。所有 smoke 结果仅验证流程。

## 5. 正式运行

```bash
python scripts/8_evaluate_tpt_gradient_alignment.py \
  --config configs/evaluation/8_tpt_gradient_alignment.yaml
```

全量运行保留 YAML 的 `limit: null`，移除 smoke 的少视图/单数据集等覆盖。`--save-vectors` 可额外保存完整向量，`--no-plot` 只关闭绘图，仍生成统计。

## 6. 输出与完成状态

```text
runs/8_tpt_gradient_alignment/idea_Four_Datasets/run_<id>/
  resolved_config.yaml
  plot_config.yaml                     # 开启绘图时的配置快照
  run_<timestamp>.log
  COMPLETED.json
  seed_<seed>/
    <model>__<dataset>__lr_<lr>/
      sample_gradient_metrics.{jsonl,json,csv}
      task_config.json
      task_result.json
      COMPUTE_COMPLETED.json
      COMPLETED.json
      worker.log
      postprocess.log
      task.log
      results.{json,csv}
      gradient_summary.{json,csv}
      distribution_data.csv
      summary.md
      plots/
    summary/                           # 同 seed，包含上述四类统计文件与 plots/
  summary/                             # pooled，包含上述四类统计文件与 plots/
```

`sample_gradient_metrics` 记录标量、初始正确性、任务元数据、视图索引和数值状态。完整向量默认不保存；开启后另存压缩文件，存储量约为样本数 × prompt 参数量 × 4 bytes × T/C × raw/update。

| 标记 / 日志 | 含义 |
| --- | --- |
| `COMPUTE_COMPLETED.json` | 样本数据完整；调度器仍等待计算进程正常退出再启动后处理 |
| 任务 `COMPLETED.json` | 统计和请求的图均完成；`--no-plot` 时记录 `plot_status: disabled` |
| Run `COMPLETED.json` | 全部任务与最终汇总完成 |
| `COMPUTE_FAILED.json` / `POSTPROCESS_FAILED.json` | 对应阶段失败；其他独立任务继续，run 以非零状态结束并写 `FAILED.json` |
| `worker.log` / `postprocess.log` | 计算 / CPU 后处理 stdout、stderr |
| `task.log` | 样本进度与计算耗时；可用 `tail -f` 查看 |

终端显示启动、计算进程退出、输出完成等里程碑。修改代码仅影响新启动进程。

## 7. 图表与独立重建

各任务、seed 和 pooled 汇总按模型/数据集/LR 分开出图。每种 raw/update 设定生成一张九宫格（行：三个群体；列：norm/cosine/dot）和三张横向三联图，共 8 张 PNG 与 8 张 PDF。

Norm 使用 T 绿色 `#4F7C65`、C 红色 `#A75B73`；cosine/dot 的正负区域分别为绿/红，零线两侧标注占全部有效样本的比例。标注置于绘图区外；直方图数据和配置随图保存。

单任务补图只需完整的 `task_result.json` 和 `sample_gradient_metrics.json`，兼容无完成标记的旧任务，并校验样本数、任务身份和重复样本：

```bash
python scripts/8_rebuild_tpt_gradient_alignment.py \
  --task-dir /path/to/run/seed_123/vit-b-16__imagenet-a__lr_0p003 \
  --output-dir /path/to/run/task_previews/vit-b-16__imagenet-a__lr_0p003
```

指定独立输出时只读取源任务；省略 `--output-dir` 写回任务目录，可重试失败的后处理。不要同时向同一输出目录运行多个后处理程序。

所有预期任务计算完成后，可重建整个 run 的任务、seed、pooled 统计和图片：

```bash
python scripts/8_rebuild_tpt_gradient_alignment.py --run-dir /path/to/run
```

按 `resolved_config.yaml` 核对任务集合，缺任务时拒绝完整汇总，应改用 `--task-dir`。成功后更新完成标记，无 GPU 重算；原调度器仍运行时先使用单任务独立输出，避免并发改写汇总。

只改图样式时，编辑图旁 `plot_config.yaml`，在绘图包目录执行：

```bash
python 8_plot_tpt_gradient_alignment.py \
  --config plot_config.yaml --distribution distribution_data.csv --output-dir .
```

重建统计时更换样式使用 `--plot-config configs/visualization/8_tpt_gradient_alignment.yaml`。绘图和重建均不加载模型或数据集。

## 8. 结果解释

结论限于同一初始点、同一所选视图上的局部一步关系。CE 分支有标签，T 分支及视图选择无标签；正误分组来自标准视图，而梯度来自所选增强视图。

实际更新包含 weight decay；若另研究去除 weight decay 的分量，应单独报告，主指标仍保留真实参数变化。报告时区分 raw/update、初始正误、seed/pooled，并同时给出 cosine、dot、标准差定义、IQR 方法和比例分母。
