# 13. 不同视图筛选凭据与 TPT loss function

在相同一步 episodic AdamW TPT 协议下，联合对比 **增广视图筛选凭据**（支持 `low_entropy`、`low_energy`、`high_delta_energy`、`low_delta_energy2`、`high_delta_energy2` 及反向诊断基线 `high_entropy`、`high_energy`）与 **12 种由预测熵 $H$、自由能 $E$、第一种边际能量差 $\Delta E_1$（Top-$n$ logit 硬置零）和第二种特征掩码能量差 $\Delta E_2$（Top-$p\%$ Hadamard 视觉特征掩码）构成的可微优化目标**；当实验启用 $\ge 2$ 种筛选方案（或多种 `mask_p`）时，自动计算全部候选视图（如 `64` 个视图）相对于 `low_entropy` 的 **Kendall's Tau 与 Spearman's Rho 排序一致性**，并在 `summary/metrics/` 中自动汇总各筛选方案的 **$H_{\text{sel}}$、$E_{\text{sel}}$、$\Delta E_{\text{sel}}$、纠错数 (`W→C`)、误伤数 (`C→W`)、净增样本与最终原图 TPT 准确率**。先完成 [准备工作](0_preparation.md)，在仓库根目录执行 `conda activate clip`；下文命令默认在仓库根目录执行（切换目录时显式写出 `cd`）。

**评测与输出约定**：TPT 更新使用增广及按指定凭据筛选的视图，最终评测的 loss、预测概率与准确率一律使用标准原图视图 `views[:1]`（$p_0=\mathrm{softmax}(z(x_0;\theta))$）。输出层级、`png/` 与 `pdf/` 分目录保存及逐任务即时落盘规则见 [统一输出目录规范](output_layout.md) 与 [逐任务输出与提前终止](output_layout.md#逐任务输出与提前终止)。

## 1. 视图筛选凭据、全视图排序比较与十二种 loss 的定义

### 1.1 增广视图筛选凭据（`selection_criteria`）与自动排序一致性对比

每张图像构造总数为 `views`（含下标 `0` 标准原图视图与 `views - 1` 个随机增广视图）的候选集合，在更新前用初始参数计算逐视图 logits $s^{(v)}$，在 FP64 下计算逐视图分数并选出 `selection_count` 个视图（由 `selection_fractions: true` + `fraction_options` 按 `int(views * fraction)` 确定，或由 `selection_counts: true` + `count_options` 直接指定数量；并列分数按视图下标升序 `stable=True` 稳定打破，离散索引不向筛选分数求导）：

| 编号 | `selection_criteria` 配置名 | 逐视图筛选分数（FP64） | 排序方向 | 角色 |
| :---: | --- | --- | --- | --- |
| 1 | `low_entropy` | $H_v = -\sum_{i=1}^K p_{v,i}\ln p_{v,i},\ p_v=\mathrm{softmax}(s^{(v)})$ | 升序（取最低熵前 $V$ 个） | 核心对比（基准） |
| 2 | `low_energy` | $E_v = -\tau\log\sum_{i=1}^K \exp(s_i^{(v)}/\tau)$ | 升序（取最低 Energy 前 $V$ 个） | 核心对比 |
| 3 | `high_delta_energy` | $\Delta E_{1,v} = E_{1,v} - E_{0,v} = \frac{1}{n}\sum_{c=1}^n E_{c,v} - E_{0,v}$ | 降序（取最高 $\Delta E_{1,v}$ 前 $V$ 个） | 核心对比（$\Delta E_1$） |
| 4 | `low_delta_energy2` | $\Delta E_{2,v}(p) = E_{2,v}(p) - E_{0,v}$（Top-$p\%$ 特征掩码能量差） | 升序（取最低 $\Delta E_{2,v}$ 前 $V$ 个） | 核心对比（$\Delta E_2$） |
| 5 | `high_delta_energy2` | $\Delta E_{2,v}(p) = E_{2,v}(p) - E_{0,v}$（Top-$p\%$ 特征掩码能量差） | 降序（取最高 $\Delta E_{2,v}$ 前 $V$ 个） | 核心对比（$\Delta E_2$） |
| 6 | `high_entropy` | $H_v = -\sum_{i=1}^K p_{v,i}\ln p_{v,i},\ p_v=\mathrm{softmax}(s^{(v)})$ | 降序（取最高熵前 $V$ 个） | 反向诊断基线 |
| 7 | `high_energy` | $E_v = -\tau\log\sum_{i=1}^K \exp(s_i^{(v)}/\tau)$ | 降序（取最高 Energy 前 $V$ 个） | 反向诊断基线 |

其中 $H_v$ 与 $E_v$ 的定义与 [实验 14](14_entropy_energy_rank_correlation.md#2-测量定义) 完全对齐，$\Delta E_v$ 的 top-$n$ 独立置零定义与 [实验 12](12_delta_energy_and_entropy.md#1-定义与评测协议) 及下文 1.2 节一致。

- **多选择方案自动触发全视图排序比较**：当配置项 `selection_criteria` 包含 **2 种及以上**筛选方案（如 `[low_entropy, low_energy, high_delta_energy]`）时，`adapt()` 在更新前自动对每张图像的**全部 `views`（如 64 个）候选视图**，按各方案“从最优先选中（名次 1）到最后淘汰（名次 `views`）”的偏好分数计算平均名次（`rankdata(..., method='average')`：如 `low_entropy` 对 $+H_v$ 升序排名、`low_energy` 对 $+E_v$ 升序排名、`high_delta_energy` 对 $-\Delta E_v$ 升序排名），并与 `low_entropy` 的偏好名次逐视图配对计算带并列校正的 **Kendall's Tau（$\tau_b$）** 与 **Spearman's Rho（$\rho$）**（`+1` 表示与 `low_entropy` 排序完全一致，`-1` 表示完全相反；若某张图像的分数向量为常数或 `views < 2`，记为 `null` 并排除出有效均值与 `ddof=0` 总体标准差统计）。

### 1.2 十二种可微优化目标（`loss_functions`）

所有优化目标均在当前任务选出的 $V$ 个筛选视图上执行**最小化**。设 $H$ 为标准 TPT 的边际预测熵，$E_v$ 为第 $v$ 个筛选视图的自由能，$D_v$ 为第 $v$ 个筛选视图的第一种能量差 $\Delta E_1$，$D_{2,v}(p)$ 为第 $v$ 个筛选视图的第二种特征掩码能量差 $\Delta E_2(p)$：

| 编号 | `loss_functions` 配置名 | 图表标签 | 实际最小化目标 |
| :---: | --- | :---: | --- |
| 1 | `entropy` | $H$ | $H$ |
| 2 | `entropy_minus_delta_energy` | $H - \lambda\Delta E$ | $H - \lambda\,\mathrm{mean}_v(D_v)$ |
| 3 | `entropy_plus_exp_neg_delta_energy` | $H + \lambda\exp(-\Delta E)$ | $H + \lambda\,\mathrm{mean}_v(\exp(-D_v))$ |
| 4 | `neg_delta_energy` | $-\Delta E$ | $-\mathrm{mean}_v(D_v)$ |
| 5 | `energy` | $E$ | $\mathrm{mean}_v(E_v)$ |
| 6 | `entropy_plus_energy` | $H + \lambda E$ | $H + \lambda\,\mathrm{mean}_v(E_v)$ |
| 7 | `entropy_plus_exp_energy` | $H + \lambda\exp(E)$ | $H + \lambda\,\mathrm{mean}_v(\exp(E_v))$ |
| 8 | `delta_energy2` | $\Delta E_2$ | $\mathrm{mean}_v(D_{2,v}(p))$ |
| 9 | `entropy_plus_delta_energy2` | $H + \lambda\Delta E_2$ | $H + \lambda\,\mathrm{mean}_v(D_{2,v}(p))$ |
| 10 | `neg_delta_energy2` | $-\Delta E_2$ | $-\mathrm{mean}_v(D_{2,v}(p))$ |
| 11 | `entropy_minus_delta_energy2` | $H - \lambda\Delta E_2$ | $H - \lambda\,\mathrm{mean}_v(D_{2,v}(p))$ |
| 12 | `entropy_plus_exp_neg_delta_energy2` | $H + \lambda\exp(-\Delta E_2)$ | $H + \lambda\,\mathrm{mean}_v(\exp(-D_{2,v}(p)))$ |

> **为什么删除以下两类目标**：
> 1. **删除 `H + λΔE`、`H + λ exp(ΔE)` 与 `ΔE`**：所有 TPT 训练目标均通过梯度下降执行**最小化**（$\min_\theta \mathcal{L}(\theta)$）。在 [实验 12](12_delta_energy_and_entropy.md) 中，$\Delta E = E_1 - E_0$ 度量前 $n$ 大预测类别相对于其余类别的边际能量间隔，**我们的优化目标是让 $\Delta E$ 更大，而不是更小**。最小化 $\Delta E$、$H + \lambda\Delta E$ 或 $H + \lambda\exp(\Delta E)$（$\lambda > 0$）会反向压小 $\Delta E$，因此已删除，仅保留使 $\Delta E$ 增大的 $-\Delta E$、$H - \lambda\Delta E$ 与 $H + \lambda\exp(-\Delta E)$。
> 2. **删除 `H − λE` 与 `H − λ exp(E)`（损失两部分相互冲突）**：实验测试发现，$H - \lambda E$ 与 $H - \lambda\exp(E)$（$\lambda > 0$）的第一项要求最小化预测熵 $H$（拉大主导类别 logit 并提高置信度，对应自由能 $E = -\tau\log\sum_i \exp(s_i/\tau)$ 下降），而第二项 $-\lambda E$ / $-\lambda\exp(E)$ 在最小化时却试图**抬高（最大化）$E$**（压低整体 logits 幅度）。损失的两部分在优化方向上相互冲突，实测效果不好（例如在 ImageNet-A 上 `H − λE` 会把准确率从标准 `H` 的 `55.07%` 大幅拉低至 `42.97%` / `40.37%`，跌破 Zero-Shot 基线 `47.83%`），因此已将 `H − λE` 相关的这两项损失删除，仅保留降低 $E$ 方向的 `E`、`H + λE` 与 `H + λ exp(E)`。完整实测表格与 `H ± λ exp(E)` 数值退化机理见下文 [第 9 节](#9-已记录的实验结果与机理分析)。

- **Entropy 聚合**：沿用原始 TPT 与实验 12，先对 $V$ 个筛选视图的 softmax 概率求平均，再计算平均分布的熵（而非逐视图熵的平均）：
  $$\bar p=\frac1V\sum_{v=1}^V\mathrm{softmax}(s^{(v)}),\qquad H=-\sum_{i=1}^K\bar p_i\log\bar p_i.$$
- **原始 Energy（$E_v$）聚合与可微梯度**：目标 5–7 对每个筛选视图 $v$ 采用与 1.1 节及实验 14/15 一致的自由能定义：
  $$E_v=-\tau\log\sum_{i=1}^K \exp(s_i^{(v)}/\tau),$$
  在 FP64 `logsumexp` 下完整保留 autograd 计算图，纯能量/线性目标（5–6）对 $V$ 个筛选视图取算术平均 $\mathrm{mean}_v(E_v)$，指数能量目标（7）逐视图取 $\exp(E_v)$ 后再求均值 $\mathrm{mean}_v(\exp(E_v))$。$E_v$ 本身不依赖 top-$n$ 置零，但仍纳入统一的 `n` 任务网格以便原图评测的 $\Delta E / \Delta H$ 与其余目标严格同组配对。
- **$\Delta E$（$D_v$）聚合与可微梯度**：目标 2–4 沿用实验 12，对每个筛选视图 $v$ 分别计算 $E_0^{(v)}$ 与 $E_1^{(v)}$，再取 $D_v=E_1^{(v)}-E_0^{(v)}$（默认 $\tau=1.0$ 时 $E_0^{(v)}$ 与 $E_v$ 完全一致）：
  $$E_0^{(v)}=-\log\sum_{i=1}^K e^{s_i^{(v)}/\tau},\qquad
  E_c^{(v)}=-\log\left[1+\sum_{i\ne r_c^{(v)}}e^{s_i^{(v)}/\tau}\right],$$
  $$E_1^{(v)}=\frac1n\sum_{c=1}^n E_c^{(v)},\qquad D_v=E_1^{(v)}-E_0^{(v)}.$$
  每个视图独立降序排名（并列按候选类别顺序稳定打破），每次仅将第 $c$ 大 logit 置为 `0`（保留 $\exp(0)=1$），各 $c$ 从原向量独立置零。训练实现采用 FP64 `logsumexp` 并在 $E_0^{(v)}$ 与 $E_1^{(v)}$ 两项上完整保留 autograd 计算图（排序下标作为离散选择，选定后对相应公式求导；不能复用实验 12 中 `no_grad` 的测量函数）。
- **仅对 top-$n$ 类生成 $E_c$**：每个筛选视图从 $K$ 个候选类中选出前 $n$ 大 logit 下标 $r_1^{(v)},\dots,r_n^{(v)}$，$E_1^{(v)}$ 仅对这 $n$ 项求均值；每项内部的 `logsumexp` 仍对全部 $K$ 类求和，因此排名 $n$ 之后的类别不产生额外 $E_c$，但仍通过各项内层求和参与反向传播梯度。原图评测采用完全一致的定义，详见 [实验 12 的数值例子](12_delta_energy_and_entropy.md#1-定义与评测协议)。
- **$\Delta E_2$（$D_{2,v}(p)$，特征掩码能量差）五步定义与可微梯度**：目标 8–12 不再将 Top-$c$ 相似度硬重置为 `0`，而是通过对图像特征施加 Top-$p\%$ 视觉-语言对齐掩码计算能量差（配置项 `mask_p`，默认 `[0.1]` 即 $p=10\%$，支持传入多个比例对比）：
  1. **原始相似度与 Top-1 文本特征**：设第 $v$ 个筛选视图的归一化图像特征为 $z_I(x_v)\in\mathbb{R}^D$（冻结并复用当前 episode 缓存），带可学习提示词参数 $\theta$ 的 $K$ 个闭集归一化文本特征为 $\{z_T(t_j;\theta)\}_{j=1}^K\in\mathbb{R}^{K\times D}$，CLIP 缩放系数 $\alpha=\exp(\text{logit\_scale})$，计算 $s_j(x_v)=\alpha\big(z_I(x_v)\cdot z_T(t_j;\theta)\big)$，定位最大相似度文本特征 $h_1(x_v)=z_T\big(t_{\arg\max_j s_j(x_v)};\theta\big)$。
  2. **逐元素乘积与二值掩码**：计算 Hadamard 乘积 $z_P(x_v)=z_I(x_v)\odot h_1(x_v)$，保留 $z_P(x_v)$ 中数值最大的前 $\max(1,\operatorname{round}(D\cdot p))$ 个元素为 `1`、其余置为 `0`，得到离散掩码 $m'(x_v)\in\{0,1\}^D$（离散索引与 $m'$ 本身不反传梯度）。
  3. **掩码后新相似度**：$s'_j(x_v)=\alpha\Big(\big(z_I(x_v)\odot m'(x_v)\big)\cdot z_T(t_j;\theta)\Big)$。
  4. **掩码前后能量（FP64 `logsumexp`）**：$E_0(x_v)=-\log\sum_{j=1}^K e^{s_j(x_v)/\tau}$，$E_2(x_v;p)=-\log\sum_{j=1}^K e^{s'_j(x_v)/\tau}$。
  5. **第二种能量变化量**：$D_{2,v}(p)=E_2(x_v;p)-E_0(x_v)$，在 $V$ 个筛选视图上求平均即得 $\mathcal{L}_{\Delta E_2}=\frac{1}{V}\sum_{v=1}^V [E_2(x_v;p)-E_0(x_v)]$。在 $E_0$ 与 $E_2$ 两项上均对可学习文本特征 $z_T(t_j;\theta)$ 完整保留 autograd 计算图，同时提供减小 $\Delta E_2$ 方向（`delta_energy2`、`entropy_plus_delta_energy2`，将提示词对齐集中到 Top-$p\%$ 核心通道并抑制 $(1-p)\%$ 背景通道干扰）与增大 $\Delta E_2$ 方向（`neg_delta_energy2`、`entropy_minus_delta_energy2`、`entropy_plus_exp_neg_delta_energy2`）两类目标供实验对比。
- **指数项与数值保护**：目标 3、7、12 **先对每个筛选视图分别取 $\exp(-D_v)$、$\exp(E_v)$ 或 $\exp(-D_{2,v}(p))$，再对视图求平均**（不使用 $\exp(\mathrm{mean}_v(\cdot))$），指数不做截断；若出现非有限 loss 或分量则立即报错退出（保留已完成任务），避免静默篡改目标定义。训练沿用 AMP 动态缩放及最多 16 次梯度溢出重试。
- **权重 $\lambda$ 与掩码比例 `mask_p`**：`lambdas` 为非负有限实数列表，7 个混合目标（2、3、6、7、9、11、12）扫描 `lambdas`（$\lambda=0$ 时均退化为 `entropy`），5 个纯目标（1、4、5、8、10）不含 $\lambda$ 系数（`lambda_weight: null`）。`mask_p` 为 `(0, 1]` 内的掩码保留比例列表（默认 `[0.1]`）：未使用 $\Delta E_2$ 的筛选与损失组合**不会**随多个 `mask_p` 重复运行（`mask_p: null`）；当筛选凭据与损失函数同时使用 $\Delta E_2$ 时，严格锁定 `selection_p == loss_p == mask_p`；且由于 $\Delta E_2$ 不依赖 Top-$n$ 类别置零，纯 $\Delta E_2$ 筛选/损失任务在配置多个 `n` 时会自动按相同 `mask_p` 跨 `n` 合并为 **1 次 GPU 运行**。

## 2. 与实验 12 相同的协议

每张图像先将 prompt 重置为 `a photo of a {class}.`，根据当前任务的视图规模（`fraction_<f>` 或 `count_<k>`）与 `selection_criterion` 从初始视图集合中选出对应数量的视图。在相同数据集、模型、seed、$n$、`mask_p`、视图选择规模与 `selection_criterion` 下，各优化目标共享完全相同的初始状态与 `selected_view_indices`，仅替换一步 AdamW 的反向传播目标；不同 `selection_criterion` 则使用相同随机种子采样出的同一组增广图像，仅改变筛选凭据。更新前后的预测类别、准确率和 Energy / Entropy 指标均在原图标准视图 `views[:1]` 上计算。

`tau` 同时作用于能量类视图筛选（`low_energy`、`high_energy`、`high_delta_energy`、`low_delta_energy2`、`high_delta_energy2`）、训练阶段的筛选视图 $E$ / $\Delta E_1$ / $\Delta E_2$ 和评测阶段的原图 Energy（`entropy` 的 softmax 与熵筛选不使用温度 `tau`）；`n` 同时作用于 `high_delta_energy` 视图筛选、训练阶段筛选视图 $\Delta E_1$ 和评测阶段原图 Energy / Entropy；`mask_p` 同时作用于 `low_delta_energy2` / `high_delta_energy2` 视图筛选与训练阶段筛选视图 $\Delta E_2$。当 `selection_criterion: high_delta_energy` 与含 $\Delta E_1$ 的损失函数（`entropy_minus_delta_energy`、`entropy_plus_exp_neg_delta_energy`、`neg_delta_energy`）组合时，通过 `selection_n == loss_n == task_n` 严格校验确保两侧使用完全相同的 `n`；当 `selection_criterion` 为 `low_delta_energy2` / `high_delta_energy2` 且损失函数含 $\Delta E_2$ 时，同样通过 `selection_p == loss_p == task_p` 严格锁定同一掩码保留比例。配置项 `metrics`（`energy`、`entropy`）**仅控制原图评测与单任务分组图输出**；即使 `metrics` 只保留 `entropy`，能量筛选与含 $E$、$\Delta E_1$ 或 $\Delta E_2$ 的训练目标依然正常计算。真实标签仅用于准确率和正确性分组，不进入任何训练目标或视图筛选。

## 3. 环境与入口检查

工作流入口：[评测配置](../configs/evaluation/13_tpt_loss_functions.yaml) → [评测脚本](../scripts/13_evaluate_tpt_loss_functions.py) → `runs/13_tpt_loss_functions/`；独立绘图与后处理入口：[分组图配置](../configs/visualization/13_tpt_loss_functions.yaml)、[分组图脚本](../scripts/13_plot_tpt_loss_functions.py)、[准确率图配置](../configs/visualization/13_tpt_loss_accuracy.yaml)、[准确率图脚本](../scripts/13_plot_loss_accuracy.py)、[重建脚本](../scripts/13_rebuild_tpt_loss_functions.py) 与 [部分汇总脚本](../scripts/13_summarize_partial_loss_functions.py)。

检查依赖与命令行参数：

```bash
python -c "import torch, clip, matplotlib, yaml; print(torch.__version__, torch.cuda.device_count())"
python scripts/13_evaluate_tpt_loss_functions.py --help
```

相对路径统一相对仓库根目录解析；参数优先级为：内置默认值 < YAML < 显式 CLI（CLI 不修改原 YAML）。

## 4. 默认配置与任务切分

仓库检入的 `configs/evaluation/13_tpt_loss_functions.yaml` 设定如下：

- 输出与标识：`output_root: runs/13_tpt_loss_functions`、`idea: loss_functions`。当 `run_name` 设为 `null` 时自动生成唯一时间戳目录 `runs/13_tpt_loss_functions/idea_loss_functions/run_<时间戳>/`；当前检入配置设置了显式运行名（如 `run_name: compare_3_selection_criteria_RN50`），遇到已有同名目录会直接抛出 `FileExistsError` 拒绝覆盖（重跑或改参时通过 `--run-name <新名称>` 覆盖，或在 YAML 中改回 `null`）。
- 当前检入网格：默认启用 `datasets: [imagenet-a]`、`models: [RN50]`（`ViT-B/16` 与其余三个数据集可在 YAML 解注或由 CLI 覆盖）、`devices: [cuda:0, cuda:1, cuda:2, cuda:3]`、`workers_per_gpu: 1`、`seeds: [42]`、`learning_rates: [0.003]`、`n: [1, 3, 5]`、`mask_p: [0.1]`、5 种核心 `selection_criteria`（`low_entropy`、`low_energy`、`high_delta_energy`、`low_delta_energy2`、`high_delta_energy2`）、7 种代表性 `loss_functions`（`entropy`、`entropy_minus_delta_energy`、`neg_delta_energy`、`delta_energy2`、`entropy_plus_delta_energy2`、`neg_delta_energy2`、`entropy_minus_delta_energy2`，其余 5 种自由能/指数目标可在 YAML 解注或由 `--loss-functions` 启用）及 `lambdas: [2.0, 4.0]`。
- 视图规模与设备：`views: 64`、`gpu_augment: false`，支持 `selection_fractions: true` + `fraction_options: [0.1]`（按比例）或 `selection_counts: true` + `count_options: [3, ...]`（按数量，当前检入 YAML 启用 `count_options: [3]`，二选一；CLI 对应 `--selection-fraction`、`--selection-fractions`、`--selection-count`、`--selection-counts` 互斥覆盖），`metrics: [energy, entropy]`、`tau: 1.0`、`weight_decay: 0.01`、`num_workers: 4`。

每个 **`dataset × seed × n × model × learning_rate × selection_key × selection_criterion × loss_function × 有效 lambda × 有效 mask_p`** 对应一份完整的任务产物目录（仅当筛选或损失涉及 $\Delta E_2$ 时才按 `mask_p` 展开，非 $\Delta E_2$ 组合固定 `mask_p: null` 不重复执行）；**跨多 `n` 自动合并与 `n` 无关的目标**：当配置了多个 `n`（如 `n: [1, 3, 5]`），且某个任务的视图筛选（如 `low_entropy`、`low_energy`、`low_delta_energy2`、`high_delta_energy2`）与优化目标（如 `entropy`、`energy` 系及全部 `delta_energy2` 系）均不依赖 Top-$n$ 置零时，调度器自动将该组不同 `n` 合并为 **1 次 GPU 模型前向与单步更新**（不在每个 `n` 下重复跑多次 `entropy` 或 `delta_energy2` 实验），并在该次运行内直接写出各 `n` 对应的事后原图 $\Delta E(n)/\Delta H(n)$ 诊断指标与同组基线对照（在 `accuracy_results.md` 总表中自动合并展示；`high_delta_energy` 筛选本身依赖 `n`，因此在每个 `n` 下仍独立执行）。子进程任务由空闲 GPU 槽位从共享队列动态领取；实验 13 与实验 12/14 共用基于物理 GPU UUID 的多槽位文件锁（默认 `workers_per_gpu: 1`；在 49G/96G 大显存卡上可传 `--workers-per-gpu 2`～`3` 让单卡并行跑多组 Loss）。探索大规模 Loss × $\lambda$ × `mask_p` 组合时，可先传 `--subset-ratio 0.2`（按类别均匀抽样 20% 快筛，自动隔离到 `idea_<name>_subset0p2/` 目录，与 `--limit` 互斥）及可选 `--gpu-augment`（改用 GPU `transforms.v2` 多视图增强；正式同表对比保持统一的 `gpu_augment` 设置）。交互终端进度条自动适配窗口列宽并实时展示 `Used`、`Left`、当前累计原图 TPT 准确率 `top1` 与同样本 zero-shot 准确率 `zs`。重复参数、设备别名冲突、未知筛选凭据、未知 loss、负数/非有限 $\lambda$、越界 `mask_p` 或超出数据集候选类别数的 $n$ 均在启动前报错拒绝；任一任务失败后停止派发新任务，等待运行中子进程退出并写入 `metadata/FAILED.json`，不生成运行级完成标记。

## 5. 小规模验证（Smoke test）

先运行单元测试核对 7 种视图筛选凭据、12 种目标（含 $\Delta E_1$ 与 $\Delta E_2$）的数值/梯度与调度逻辑：

```bash
python -m unittest discover -s tests -p 'test_13_*.py' -v
```

运行同时涵盖 $\Delta E_1$ 与 $\Delta E_2$ 筛选凭据及损失的小规模真实模型验证（每任务 2 张图像，产物写入 `smoke_test/outputs/`）：

```bash
python scripts/13_evaluate_tpt_loss_functions.py \
  --config configs/evaluation/13_tpt_loss_functions.yaml \
  --datasets imagenet-a --models ViT-B/16 \
  --devices cuda:0 cuda:1 --seeds 42 --n 1 3 --mask-p 0.1 0.2 \
  --selection-criteria low_entropy high_delta_energy low_delta_energy2 high_delta_energy2 \
  --loss-functions entropy entropy_minus_delta_energy entropy_plus_delta_energy2 entropy_minus_delta_energy2 \
  --lambdas 1 --metrics energy entropy \
  --views 8 --selection-fraction 0.25 --num-workers 0 --limit 2 \
  --print-frequency 1 --output-root smoke_test/outputs/13_tpt_loss_functions \
  --idea selection_and_losses --run-name gpu_smoke
```

- **单卡覆盖**：单卡环境将 `--devices cuda:0 cuda:1` 改为 `--devices cuda:0`；重跑时更换 `--run-name`。
- **预期产物**：终端输出 `[SUCCESS]`，运行级 `metadata/COMPLETED.json` 生成；每个任务包含 48 行测量统计与 24 个分组图文件，且运行级 `summary/plots/loss_accuracy/` 按每种 `selection_criterion` 分别生成跨 seed 准确率对比图：

```bash
cat smoke_test/outputs/13_tpt_loss_functions/idea_selection_and_losses/run_gpu_smoke/metadata/COMPLETED.json
head -n 8 smoke_test/outputs/13_tpt_loss_functions/idea_selection_and_losses/run_gpu_smoke/summary/metrics/average_accuracy_results.csv
```

## 6. 正式评测

按检入 YAML 运行（若同名运行目录已存在，附加 `--run-name <新名称>`）：

```bash
python scripts/13_evaluate_tpt_loss_functions.py \
  --config configs/evaluation/13_tpt_loss_functions.yaml
```

**多卡完整网格或自定义筛选凭据 / loss / $\lambda$ / `mask_p` 子集扫描**：通过 `--datasets`、`--seeds`、`--n`、`--mask-p`、`--devices`、`--selection-criteria`、`--loss-functions`、`--lambdas` 等显式覆盖，并指定新的 `--run-name`：

```bash
# 联合对比 ΔE₁（n=1,3,5）与 ΔE₂（p=10%, 50%）的筛选凭据和可微损失
python scripts/13_evaluate_tpt_loss_functions.py \
  --config configs/evaluation/13_tpt_loss_functions.yaml \
  --datasets imagenet-a --models ViT-B/16 --seeds 42 --n 1 3 5 --mask-p 0.1 0.5 \
  --selection-criteria low_entropy low_energy high_delta_energy low_delta_energy2 high_delta_energy2 \
  --loss-functions entropy entropy_minus_delta_energy neg_delta_energy delta_energy2 entropy_plus_delta_energy2 neg_delta_energy2 entropy_minus_delta_energy2 \
  --lambdas 0.5 1.0 2.0 --selection-fraction 0.1 \
  --devices cuda:0 cuda:1 cuda:2 cuda:3 \
  --run-name compare_de1_and_de2_vitb16

# 对比 low_entropy / low_energy / high_delta_energy 三种视图筛选方式（自动输出排序相关性与选择效果汇总表）
python scripts/13_evaluate_tpt_loss_functions.py \
  --config configs/evaluation/13_tpt_loss_functions.yaml \
  --selection-criteria low_entropy low_energy high_delta_energy \
  --loss-functions entropy entropy_minus_delta_energy neg_delta_energy \
  --lambdas 1 2 --n 3 --selection-fraction 0.1 \
  --devices cuda:0 cuda:1 cuda:2 cuda:3 \
  --run-name compare_3_selection_criteria

# 固定四种筛选凭据，仅比较部分 Energy / Delta Energy 目标与多个 lambda
python scripts/13_evaluate_tpt_loss_functions.py \
  --config configs/evaluation/13_tpt_loss_functions.yaml \
  --selection-criteria low_entropy high_entropy low_energy high_energy \
  --loss-functions entropy entropy_minus_delta_energy energy entropy_plus_energy \
  --lambdas 0.1 0.5 1.0 --seeds 42 123 --n 1 3 5 --metrics energy entropy \
  --devices cuda:0 cuda:1 cuda:2 cuda:3 \
  --run-name linear_energy_and_delta_sweep
```

`--no-plot` 可跳过单任务分组图和最终准确率对比图，仅保存逐样本记录与统计表；`--tau` 与 `--learning-rates` 支持覆盖温度和学习率列表。

## 7. 输出结构与统计口径

```text
runs/13_tpt_loss_functions/[idea_<name>/]run_<id>/
├── metadata/
│   ├── resolved_config.yaml                  # 生效配置、12 种公式协议与代码 SHA256
│   ├── plot_config.yaml                      # 单任务分组图样式快照（启用绘图时）
│   ├── accuracy_plot_config.yaml             # 最终准确率对比图样式快照（启用绘图时）
│   ├── task_plan.json
│   ├── task_results.json
│   └── COMPLETED.json                        # 全部任务与已启用绘图完成后生成（失败则为 FAILED.json）
├── <dataset>/n_<n>/[<model>__lr_<lr>/]       # 单模型且单 LR 时省略 [<model>__lr_<lr>/] 层
│   └── <selection_key>/                      # fraction_<value> 或 count_<k>
│       └── selection_<criterion>/            # low_entropy / low_energy / high_delta_energy / low_delta_energy2 / high_delta_energy2 / high_entropy / high_energy
│           └── loss_<name>[__lambda_<value>][__p_<mask_p>]/  # 配置多个 mask_p 时对 ΔE₂ 任务附加 __p_<slug>
│               ├── metadata/combination.json
│               ├── seed_<seed>/
│               │   ├── metadata/
│               │   │   ├── task_config.json
│               │   │   ├── task_result.json
│               │   │   ├── COMPUTE_COMPLETED.json
│               │   │   ├── PLOTS_COMPLETED.json
│               │   │   └── COMPLETED.json
│               │   ├── logs/worker.log
│               │   ├── predictions/sample_metrics.{jsonl,json,csv}
│               │   ├── metrics/
│               │   │   ├── results.{json,csv,md}
│               │   │   └── accuracy_results.{json,csv,md}
│               │   └── plots/
│               │       ├── chart_data.csv
│               │       ├── plot_config.json
│               │       ├── plot_delta_energy_and_entropy.py
│               │       ├── png/
│               │       └── pdf/
│               └── summary/metrics/
└── summary/
    ├── plots/loss_accuracy/                  # 各视图规模与筛选凭据下各 loss 最终准确率对比图与独立重绘包
    │   ├── chart_data.csv
    │   ├── plot_config.json
    │   ├── plot_loss_accuracy.py
    │   ├── png/loss_accuracy__<dataset>__<model>__<lr>__<tau>__<n>__<selection_key>__<selection_criterion>.png
    │   ├── png/loss_accuracy__<dataset>__<model>__<lr>__<tau>__<n>__<selection_key>__all_by_loss.png
    │   ├── png/loss_accuracy__<dataset>__<model>__<lr>__<tau>__<n>__<selection_key>__all_by_selection_criterion.png
    │   ├── pdf/loss_accuracy__<dataset>__<model>__<lr>__<tau>__<n>__<selection_key>__<selection_criterion>.pdf
    │   ├── pdf/loss_accuracy__<dataset>__<model>__<lr>__<tau>__<n>__<selection_key>__all_by_loss.pdf
    │   └── pdf/loss_accuracy__<dataset>__<model>__<lr>__<tau>__<n>__<selection_key>__all_by_selection_criterion.pdf
    ├── metrics/
    │   ├── results.{json,csv,md}
    │   ├── average_results.{json,csv,md}
    │   ├── accuracy_results.{json,csv,md}        # 每完成 1 个任务即实时写入：含总表、分类子表、选择方式效果表及动态加粗最优 Acc
    │   ├── average_accuracy_results.{json,csv,md}# 随已完成全部配置 seed 的方法实时刷新
    │   ├── selection_summary.{json,csv,md}       # 不同样本选择方式的 H_sel / E_sel / ΔE_sel / W→C / C→W / 净增样本 / TPT 准确率汇总
    │   ├── average_selection_summary.{json,csv,md}
    │   ├── selection_ranking_correlation.{json,csv,md}         # ≥2 种筛选方案时自动生成：全视图与 low_entropy 的 Kendall's Tau / Spearman's Rho
    │   └── average_selection_ranking_correlation.{json,csv,md} # 跨 seed 排序相关性汇总（≥2 种筛选方案时）
    └── by_dataset/<dataset>/seed_<seed>/metrics/
        ├── results.{json,csv,md}                 # 随任务完成刷新的增量测量表
        ├── accuracy_results.{json,csv,md}        # 随任务完成刷新的增量准确率表
        ├── selection_summary.{json,csv,md}       # 该数据集/seed 下的样本选择方式效果汇总
        └── selection_ranking_correlation.{json,csv,md} # ≥2 种筛选方案时自动生成
```

- **逐样本优化诊断与原图评测分离**：`sample_metrics.*` 在实验 12 字段基础上新增 `selection_criterion`、`loss_function`、`lambda_weight`、`mask_p`、`optimizer_loss`（实际反向传播总目标）、`optimizer_entropy`、`optimizer_energy`、`optimizer_delta_energy`、`optimizer_delta_energy2`（启用特征 API 时记录筛选视图平均 $\Delta E_2$）、`optimizer_energy_term`（当前目标使用的 $E$、$\exp(E)$、$\Delta E_1$、$\exp(-\Delta E_1)$、$\Delta E_2$ 或 $\exp(-\Delta E_2)$ 筛选视图均值；纯 `entropy` 下为 `0`）、`optimizer_weighted_energy_term`、`prompt_update_l2`、`amp_scale`、`amp_retries` 以及多筛选方案对比时的 `rank_kendall_tau_vs_low_entropy` / `rank_spearman_rho_vs_low_entropy`。所有 `optimizer_*` 字段均来自**更新前按 `selection_criterion` 选出的筛选视图**（纯能量类目标下 `optimizer_entropy` 仅作诊断记录，不参与反向传播）；`zero_shot` / `tpt` 测量与分类正确性则严格来自更新前后的原图 `views[:1]`。
- **实时增量写入、样本选择方式效果对比与全视图排序一致性汇总**：每当任意一个子进程任务完成，主进程立即原子刷新 `summary/metrics/` 与 `summary/by_dataset/<dataset>/seed_<seed>/metrics/` 下的两套核心对比表：
  - `accuracy_results.{json,csv,md}`（及跨 seed `average_accuracy_results.*`）：包含（1）各分组当前最优速览；（2）全部已完成任务总表；（3）按视图筛选凭据分组子表；（4）按 Loss 目标跨筛选凭据横向对比表；（5）按 Loss 分组的不同样本选择方式效果对比表（`筛选条件 | 选中视图平均熵 H_sel | 选中视图平均 Energy E_sel | 选中视图平均 ΔE_sel | 纠错数 (W→C) | 误伤数 (C→W) | 净增样本 | TPT 准确率 (%)`）；（6）当实验启用 $\ge 2$ 种筛选方案时，自动附加全视图排序一致性表（`Kendall's Tau` 与 `Spearman's Rho`），并动态**加粗**全局与组内最优 TPT Top-1。
  - `selection_summary.{json,csv,md}`（及跨 seed `average_selection_summary.*`）与 `selection_ranking_correlation.{json,csv,md}`（及跨 seed `average_selection_ranking_correlation.*`，$\ge 2$ 种筛选方案时自动触发）：独立导出的样本选择效果与全视图排序相关性结构化数据表及 Markdown 报告。
- **两类统计与图表误差线口径区分**：
  1. **单任务 Energy / Entropy 分组图（`<task>/plots/`）**：沿用实验 12，对启用的 $E_0, E_1, \Delta E, H_0, H_1, \Delta H$ 分别绘制 zero-shot 三柱与 TPT 五柱图（双指标共 12 张图）；柱高为组内图像均值，误差线为**跨图像总体方差 `ddof=0`**（`results.*` 另存 `ddof=0` 的 `std`；`average_results.*` 按完整参数与 `selection_criterion / loss_function / lambda_weight` 对齐 seed，计算跨 seed 均值与 `ddof=1` 样本标准差）。
  2. **运行级各 loss 最终准确率对比图（`summary/plots/loss_accuracy/`）**：全部任务完成后读取 `summary/metrics/average_accuracy_results.json`（表格内 `zero_shot_top1`、`tpt_top1`、`top1_gain` 以 `0..1` 比例保存），同时输出：（a）按 `(dataset, model, learning_rate, tau, n, selection_key, selection_criterion)` 分组的单凭据柱状图；（b）当同一设置包含至少 2 种 `selection_criterion` 时，额外输出两张合并分组柱状图：`loss_accuracy__...__all_by_loss.{png,pdf}`（以各 loss 为横轴分组、组内对比各筛选凭据）与 `loss_accuracy__...__all_by_selection_criterion.{png,pdf}`（以各筛选凭据为横轴分组、组内对比各 loss），默认每组最高柱使用 `#971B49` 突出显示、其余柱使用中性灰（`#9BBEC0` / `#182024`）。均拒绝混入 seed 集合、样本数或 zero-shot 基线不一致的结果，对未记录 `selection_criterion` 的历史产物自动按 `low_entropy` 兼容读取（同时保留历史运行中已删除 loss 标签的离线重绘兼容）。纵轴转换为最终 TPT top-1 准确率百分比（`%`），虚线标出同组平均 CLIP zero-shot 准确率；多 seed 柱高为均值，误差线为**跨 seed 样本标准差 `ddof=1`（百分点）**，单 seed 时不画误差线并在副标题标注 `SD undefined`。样式由 `configs/visualization/13_tpt_loss_accuracy.yaml` 控制（`axis.ylim: null` 默认从 0 起算）。

## 8. 独立重绘、重建与部分任务汇总

以下四个后处理工具均不加载 CLIP 权重或原始图像、不执行模型推理。下文用 `$RUN_DIR` 表示实际运行目录（如 `runs/13_tpt_loss_functions/idea_loss_functions/run_2_sets_2_seed_2_lambda_3_n`），`$TASK_DIR` 表示某个 `seed_<seed>` 任务目录。

### 1. 重绘单任务 Energy / Entropy 分组图

使用仓库入口将单任务 `metrics/results.csv` 重绘至指定目录，或直接运行自包含 `plots/` 包内脚本（默认读取同目录 `plot_config.json`，复制到任意位置、在任意工作目录下均可独立执行，仅需 `matplotlib`、`numpy`、`pyyaml`）：

```bash
# 仓库入口重绘到新目录
python scripts/13_plot_tpt_loss_functions.py \
  --config configs/visualization/13_tpt_loss_functions.yaml \
  --data "$TASK_DIR/metrics/results.csv" \
  --output-dir /path/to/redrawn_task

# 自包含图包原地或跨目录独立重绘
python "$TASK_DIR/plots/plot_delta_energy_and_entropy.py"
```

### 2. 重绘各 loss 最终准确率对比图

对已完成 run 重新生成 `summary/plots/loss_accuracy/`（支持 `--data` 指定 `average_accuracy_results.json`、`--output-dir` 指定输出路径），或直接运行便携图包内的 `plot_loss_accuracy.py`（默认读取同目录 `plot_config.json`，可在任意工作目录下执行）：

```bash
# 仓库入口按样式 YAML 重绘已完成 run 的准确率对比图
python scripts/13_plot_loss_accuracy.py \
  --run-dir "$RUN_DIR" \
  --config configs/visualization/13_tpt_loss_accuracy.yaml

# 便携图包独立重绘（可先编辑包内 plot_config.json 调整样式）
python "$RUN_DIR/summary/plots/loss_accuracy/plot_loss_accuracy.py"
```

### 3. 从逐样本记录完整重建 run

保留 `selection_criterion`、`loss_function` 与 `lambda_weight` 身份（亦兼容无 `selection_criterion` 字段的早期 run），从保存的 `sample_metrics.json` 重新汇总测量表、准确率表及单任务图包（若 run 已完成且启用绘图，同时重建 `summary/plots/loss_accuracy/` 并优先保留图包内已修改的 `plot_config.json`）：

```bash
python scripts/13_rebuild_tpt_loss_functions.py \
  --run-dir "$RUN_DIR" \
  [--backup-root smoke_test/outputs/13_tpt_loss_functions_backups]
```

支持一次传入多个 `--run-dir`；修改前先备份至 `<backup_root>/run_<时间戳>/metadata/backups/`，处理记录写入 `$RUN_DIR/metadata/delta_energy_and_entropy_rebuild.json`，绝不会将未完成 run 标为完成。

### 4. 提前终止后汇总已完成任务

当大规模运行提前终止时，使用 `scripts/13_summarize_partial_loss_functions.py` 仅汇总已具备任务级 `metadata/COMPLETED.json` 的完整任务（严格校验任务身份、样本数、四类转移和与准确率的一致性，排除中断任务的部分 JSONL）：

```bash
python scripts/13_summarize_partial_loss_functions.py \
  --run-dir "$RUN_DIR" \
  [--output-dir "$RUN_DIR/partial_summary_v2"] \
  [--config configs/visualization/13_tpt_loss_accuracy.yaml]
```

默认输出至 `$RUN_DIR/partial_summary/`（同名目录已存在时拒绝覆盖，需用 `--output-dir` 指定新目录），不修改原任务文件、也不创建整次运行的 `COMPLETED.json`：

- `metadata/PARTIAL_SUMMARY.json`：记录 `status: "partial"`、完成/未完成任务计数及源文件 SHA256 校验结果。
- `metrics/{task_status,accuracy_results,average_accuracy_results,accuracy_comparison,results,average_results}.{json,csv,md}`：计划任务状态全表、单 seed 准确率与排名差值表、已完成任务的 Energy/Entropy 统计，以及**仅针对配置中全部 seed 均已完成的方法**计算的跨 seed 汇总表（缺失 seed 的方法绝不填 0 或跨 seed 替补）。
- `reports/summary.md`：按固定 `(dataset, seed, model, n, selection_criterion, learning_rate, tau)` 列出已完成方法的排名、相对 zero-shot 与同组 `entropy` 基线的百分点差值（pp），并显式列出每组缺失的配置。
- `by_dataset/<dataset>/seed_<seed>/plots/loss_accuracy/` 与 `plots/loss_accuracy/`：分别输出各单 seed 已完成方法对比图包，以及全部配置 seed 齐备方法的跨 seed `mean ± sample SD (ddof=1)` 对比图包；若个别已完成任务缺失单任务分组图，则自动补画至 `partial_summary/task_plots/`。

## 9. 已记录的实验结果与机理分析

### 9.1 ImageNet-A 实测结果（`run_20261209_165831_103395`）

评测设置：`ImageNet-A`（全量 `7,500` 张测试图）、`CLIP-ViT-B/16`、`seed=42`、`n=3`、`LR=0.003`、`τ=1.0`、`views=64`、`selection_fraction=0.1`（筛选 `k=6` 个视图）、`weight_decay=0.01`，原图 **CLIP Zero-Shot Top-1 = `47.83%`**（`0.478267`）。完整产物保存于 `runs/13_tpt_loss_functions/idea_loss_functions/run_20261209_165831_103395/summary/metrics/accuracy_results.md`（下表同时保留当时参与对比、现已删除的 `H − λE` 与 `H − λ exp(E)` 实测记录）：

| 优化目标 | `loss_function` | $\lambda$ | `low_entropy` TPT Top-1 (%) | 较 Zero-Shot (pp) | 较同组 `H` (pp) | `low_energy` TPT Top-1 (%) | 较 Zero-Shot (pp) | 较同组 `H` (pp) | 状态 |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| $H$ | `entropy` | — | 55.07% | +7.24 | +0.00 | 51.37% | +3.55 | +0.00 | 保留（基线） |
| $H - \lambda\Delta E$ | `entropy_minus_delta_energy` | 1 | 55.09% | +7.27 | +0.03 | 51.75% | +3.92 | +0.37 | 保留 |
| **$H - \lambda\Delta E$** | **`entropy_minus_delta_energy`** | **2** | **55.23% ★** | **+7.40** | **+0.16** | 51.91% | +4.08 | +0.53 | 保留 |
| $H + \lambda\exp(-\Delta E)$ | `entropy_plus_exp_neg_delta_energy` | 1 | 55.00% | +7.17 | -0.07 | 51.67% | +3.84 | +0.29 | 保留 |
| $H + \lambda\exp(-\Delta E)$ | `entropy_plus_exp_neg_delta_energy` | 2 | 55.00% | +7.17 | -0.07 | 51.69% | +3.87 | +0.32 | 保留 |
| **$-\Delta E$** | **`neg_delta_energy`** | — | 55.20% | +7.37 | +0.13 | **52.48%** | **+4.65** | **+1.11** | 保留 |
| $E$ | `energy` | — | 52.45% | +4.63 | -2.61 | 51.33% | +3.51 | -0.04 | 保留 |
| $H + \lambda E$ | `entropy_plus_energy` | 1 | 53.57% | +5.75 | -1.49 | 51.75% | +3.92 | +0.37 | 保留 |
| $H + \lambda E$ | `entropy_plus_energy` | 2 | 53.12% | +5.29 | -1.95 | 51.72% | +3.89 | +0.35 | 保留 |
| $H - \lambda E$ | `entropy_minus_energy` | 1 | 42.97% | -4.85 | -12.09 | 44.92% | -2.91 | -6.45 | 已删除（方向冲突） |
| $H - \lambda E$ | `entropy_minus_energy` | 2 | 40.37% | -7.45 | -14.69 | 43.87% | -3.96 | -7.51 | 已删除（方向冲突） |
| $H + \lambda\exp(E)$ | `entropy_plus_exp_energy` | 1 | 55.07% | +7.24 | +0.00 | 51.37% | +3.55 | +0.00 | 保留 |
| $H + \lambda\exp(E)$ | `entropy_plus_exp_energy` | 2 | 55.07% | +7.24 | +0.00 | 51.37% | +3.55 | +0.00 | 保留 |
| $H - \lambda\exp(E)$ | `entropy_minus_exp_energy` | 1 | 55.07% | +7.24 | +0.00 | 51.37% | +3.55 | +0.00 | 已删除（方向冲突） |
| $H - \lambda\exp(E)$ | `entropy_minus_exp_energy` | 2 | 55.07% | +7.24 | +0.00 | 51.37% | +3.55 | +0.00 | 已删除（方向冲突） |

**核心实验结论**：
1. **增大 $\Delta E$ 的目标在两种筛选凭据下均取得最高准确率**：在 `low_entropy` 筛选下，$H - 2\Delta E$（`55.23%`）与纯 $-\Delta E$（`55.20%`）均优于标准熵最小化 $H$（`55.07%`）；在 `low_energy` 筛选下，纯 $-\Delta E$ 达到 `52.48%`（比同凭据下的 $H$ 高出 `+1.11 pp`）。
2. **`H − λE` 两部分损失严重冲突**：最小化 $H$ 需要提高主类相对置信度（对应自由能 $E$ 下降），而 $-\lambda E$ 却要求抬高 $E$；实测 $H - \lambda E$ 在两种筛选凭据下均大幅跌破 Zero-Shot 基线（最低跌至 `40.37%`，比 `H` 低 `14.69 pp`），验证了删除该类反向能量损失的必要性。
3. **视图筛选凭据对比**：除反向劣化的 `H − λE` 外，其余所有有效目标在 `low_entropy` 筛选下的最终原图准确率均显著高于 `low_energy` 筛选（差距约 `+2.7` 至 `+3.7 pp`）。

### 9.2 为什么 `H + λ exp(E)`（$\lambda = 1, 2$）和 `H − λ exp(E)`（$\lambda = 1, 2$）的准确率一模一样？

核查 `run_20261209_165831_103395` 保存的逐样本诊断记录（`predictions/sample_metrics.json`）可知，**CLIP 的原始自由能 $E$ 是绝对值约 `-29.5` 的负数，取指数后 $\exp(E) \approx 10^{-12}\text{–}10^{-13}$ 量级极小，使得能量项梯度在浮点加法中完全被 $\nabla_\theta H$ 淹没，数值上严格退化为纯 `H`**。

在 ImageNet-A 全部 `7,500` 张图像（`low_entropy` 筛选）上的实测统计量如下：

- **筛选视图预测熵 $H$（`optimizer_entropy`）**：全集均值 `1.0316`（最小值 `0.0012`，最大值 `4.1288`），量级为 $O(1)$。
- **筛选视图自由能 $E$（`optimizer_energy`）**：由于 CLIP 预训练模型的 `exp(logit_scale) = 100.0`，缩放后的主导类别 logits $s_i^{(v)} \approx 25\text{–}35$，因此 $E_v = -\log\sum_{i=1}^K \exp(s_i^{(v)})$ 为显著负数——全集均值为 **`-29.5489`**（范围 `[-35.7305, -21.3209]`）。
- **指数能量项 $\mathrm{mean}_v(\exp(E_v))$（`optimizer_energy_term`）**：全集均值仅为 **`1.7239 × 10⁻¹²`**（最小值 `3.4129 × 10⁻¹⁶`，最大值 `1.5944 × 10⁻⁹`）。
- **反向传播梯度量级对比**：
  $$\nabla_\theta\big(H \pm \lambda\exp(E)\big) = \nabla_\theta H \pm \underbrace{\lambda\exp(E)}_{\sim 10^{-12}}\nabla_\theta E.$$
  当 $\lambda \in \{1, 2\}$ 时，右侧能量梯度项系数约为 $10^{-12}$，比 $\nabla_\theta H$ 小约 **$10^{12}$ 倍**——远低于 FP32 的相对机器精度（$\varepsilon_{\text{fp32}} \approx 1.19 \times 10^{-7}$）以及 AMP FP16 反传的相对精度（$\varepsilon_{\text{fp16}} \approx 9.77 \times 10^{-4}$）。因此在浮点加法中，$\pm \lambda\exp(E)\nabla_\theta E$ 对参数更新步长不产生任何有效比特位变化：实测 `7,500` 张图像上 `H ± λ exp(E)` 与纯 `H` 的 `prompt_update_l2` 最大绝对差值为 **`0.0000e+00`**，`7,500 / 7,500` 张图像的更新后预测类别与纯 `H` 100% 一致，故 4 个配置的最终准确率均严格等于纯 `H`（`low_entropy` 下为 `55.07%`，`low_energy` 下为 `51.37%`）。（与之相对，边际能量间隔 $\Delta E = E_1 - E_0 > 0$ 消去了全局 logit 幅度偏移，取值在 $O(1)$ 量级，因此 $\exp(-\Delta E) \in (0, 1)$ 保持有效梯度贡献。）

### 9.3 专题机理分析与原论文公式核查索引

- [为什么使用自由能（Energy）筛选增广视图会导致所有 TPT 损失函数性能显著下降？](../idea/experiments_analysis/13_energy_view_selection_analysis_20261211.md)：推导自由能的文本锥共模偏移与多类累加偏置，并给出 ImageNet-A 全量 `7,500` 样本的视图重合度、$H_{\text{sel}}$ / $\Delta E_{\text{sel}}$ 退化及 `W→C` / `C→W` 状态转移实证。
- [两种 $\Delta$Energy 定义审查：当前代码实现 vs. NeurIPS 2025 原论文 (`arXiv:2510.11296`)](../idea/experiments_analysis/13_14_delta_energy_paper_vs_code_audit_20261212.md)：逐项核对 $\Delta E_1$ 与 $\Delta E_2$ 在原论文正文/附录、作者官方代码与本仓库实现中的一致性、掩码保留率 $p$ 的正负号翻转机制及指数损失 `/ 100` 缩放差异。
