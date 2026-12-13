# 13 & 14. 两种 $\Delta\text{Energy}$ 定义审查：当前代码实现 vs. NeurIPS 2025 原论文 (`arXiv:2510.11296`)

日期：2026-12-12。本报告对 NeurIPS 2025 论文 **“$\Delta\mathrm{Energy}$: Optimizing Energy Change During Vision-Language Alignment Improves both OOD Detection and OOD Generalization”**（`arXiv:2510.11296`，Zhu et al.）及其作者官方开源仓库（`https://github.com/LinLLLL/DeltaEnergy`）中的两种能量变化量定义进行逐行核查，并与本仓库实验 12、13、14 的当前实现进行数学与代码级比对（本次仅做调查记录，未修改任何项目代码）。

---

## 1. 核心审查结论（一页总览）

1. **第一种 $\Delta\text{Energy}$（记为 $\Delta E_1$，Top-$c$ / Top-$n$ 相似度硬置零）**：
   - **单样本 / 单视图核心数学定义与默认数值结果：`100% 完全一致`。**
   - 原论文采用“未缩放余弦相似度 $s_j \in [-1,1]$ + 温度 $\tau_{\text{paper}} = 0.01$”，本仓库采用“CLIP 预 softmax logit（含 $\alpha = \exp(\text{logit\_scale}) = 100.0$）+ 默认温度 $\tau_{\text{ours}} = 1.0$”。由于 $s_j / 0.01 \equiv (100 s_j) / 1.0$ 且置零项满足 $0 / 0.01 = 0 / 1.0 = 0$（对应 $e^0 = 1$），同时两者均省略外层 $\tau$ 乘子、均对前 $n$（论文记为 $c$）个最高分类别**逐一独立置零**（其余 $K-1$ 类保留原值）后对 $n$ 个新能量取**算术平均**再减去 $E_0$，因此在默认温度下**代数与浮点数值完全等价**。
   - 仅存在**超参默认值**（论文最优 $c = 2$；本仓库常用 $n \in \{1, 3, 5\}$）与**使用方式**（论文仅作为无梯度的测试期开集 OOD 检测分数；本仓库将其拓展为 TPT 多视图筛选凭据与可微单步无监督损失）的差异。

2. **第二种 $\Delta\text{Energy}$（记为 $\Delta E_2$，论文称 EBM 项 $\mathcal{L}_{\Delta E}$，Top-$p\%$ Hadamard 特征掩码能量差）**：
   - **单样本 / 单视图的 5 步计算公式：与论文正文 §3.2 式 (4)–(6) 及附录 G Algorithm 1 `100% 严格一致`**（定位预测 Top-1 文本特征 $\mathbf{h}_1$ $\to$ Hadamard 积 $\mathbf{z}_P = \mathbf{z}_I \odot \mathbf{h}_1$ $\to$ 保留前 $p$ 比例最大元素的二值掩码 $\mathbf{m}'$ $\to$ 掩码图像特征不重新 $L_2$ 归一化并与全部 $K$ 类文本特征做内积得 $s'_j$ $\to$ 计算 $E_2 - E_0$ 并在样本/视图上取均值）。
   - **但交叉比对“论文正文公式 vs. 作者官方代码 `trainers/EBM.py` vs. 本仓库 TPT 实现”后，发现 3 项关键实验设计差异与 3 处作者官方代码偏离其自身论文公式的隐藏细节**：
     1. **掩码保留比例 $p$ 的区间不同（改变 $\Delta E_2$ 的正负号与几何机制）**：论文采用 **$p \in \{0.4, 0.5, 0.6\}$（保留 $40\%\text{--}60\%$）**，恰好主要滤除 $z_{P,d} < 0$ 的负相关背景/冲突通道，使掩码后 Top-1 相似度反而升高（$s'_{\hat{y}_1} > s_{\hat{y}_1} \implies \Delta E_2 = E_2 - E_0 < 0$），从而令论文 Theorem 3.3 的正下界 $\Delta\mathrm{Energy} \ge -\mathcal{L}_{\Delta E} > 0$ 成立；而本仓库当前默认 **`mask_p = 0.1`（仅保留 $10\%$）**，会同时掩掉大量正相关前景通道，使 $s'_{\hat{y}_1} < s_{\hat{y}_1} \implies \Delta E_2 > 0$。
     2. **总损失组合形式与指数内的温度缩放不同**：论文正文式 (9) 为有监督 $\mathcal{L}_{\text{CE}} + \lambda_0 \exp(\mathcal{L}_{\Delta E})$；作者官方代码 `EBM.py` L352 为防止 $\alpha=100$ 导致 $\exp$ 梯度爆炸，实际除以了 `100`：$\mathcal{L}_{\text{CE}} + \lambda_1 \cdot \frac{1}{N}\sum_i \exp\big(\frac{E_2(\mathbf{x}_i)-E_0(\mathbf{x}_i)}{100}\big)$；本仓库实验 13 则为无监督 TPT 熵组合 $H \pm \lambda \mathcal{L}_{\Delta E_2}$、$\pm \mathcal{L}_{\Delta E_2}$ 及未除以 `100` 的 $H + \lambda\,\mathrm{mean}_v(\exp(-\Delta E_{2,v}))$。
     3. **作者官方代码 `EBM.py` 偏离论文式 (4)–(5) 的隐藏补丁**：论文正文式 (4)–(5) 与本仓库代码均用掩码特征重算**全部 $K$ 个类别**的相似度 $s'_1, \dots, s'_K$；但作者官方代码 `trainers/EBM.py` L237–240 在训练（`k=1`）时只把 **预测 Top-1 单一类别**的 logit 替换为掩码后结果，其余 $K-1$ 类仍保留未掩码的原始 logit。

### 三方逐维度对照总表

| 对比维度 | 原论文正文 / 附录 (`arXiv:2510.11296`) | 原论文官方代码 (`LinLLLL/DeltaEnergy`) | 本仓库当前实现 (`scripts/12, 13, 14`) | 是否一致 |
| --- | --- | --- | --- | --- |
| **$\Delta E_1$ 相似度与温度** | 未缩放余弦 $s_j = \mathbf{z}_I \cdot \mathbf{z}_T$，$\tau = 0.01$ | `100 * image_features @ text_features.t()` | `logits / tau`，`logits = exp(logit_scale) * z_I @ z_T^T` ($\alpha \approx 100, \tau=1.0$) | **完全等价** ($100 s_j$) |
| **$\Delta E_1$ Top-$c$/$n$ 置零方式** | 对前 $c$ 大类逐个独立令 $\tilde{s}_{\hat{y}_j} = 0$，其余 $K-1$ 类不变 | `logits_o[i, j, jj] = 0`（`mu=0`），`k` 个副本独立置零 | `scaled.scatter(1, rank[:, None], 0.)`，`n` 个秩独立置零 | **完全一致** |
| **$\Delta E_1$ 能量公式与聚合** | $E_0 = -\log\sum e^{s_j/\tau}$，$E_1 = \frac{1}{c}\sum_{j=1}^c E^{(j)}$，$\Delta E = E_1 - E_0$（无外层 $\tau$） | `energy = -logsumexp(logits, -1)`，`(energy_env - energy).mean(1)` | `e0 = -scaled.logsumexp(-1)`，`torch.stack(ec, -1).mean(-1) - e0` | **完全一致** |
| **$\Delta E_1$ 默认阶数与用途** | $c = 2$；仅作测试期无梯度开集 OOD 检测分数 | `k = 2, mu = 0`；仅在 `--eval-only` 推理阶段调用 | `n: [1, 3, 5]`；用于原图诊断 (12)、TPT 视图筛选与可微损失 (13, 14) | **超参/场景拓展** |
| **$\Delta E_2$ Top-1 定位基准** | 预测相似度最大类文本特征 $\mathbf{h}_1(\mathbf{x}_i; \theta)$（非真值标签） | `pred_label = logits.argmax(-1)`，`text_features[pred_label]` | `top1_idx = argsort(s, descending=True)[:, 0]`，`z_t[top1_idx]` | **完全一致** |
| **$\Delta E_2$ 掩码生成规则** | 保留 $\mathbf{z}_P = \mathbf{z}_I \odot \mathbf{h}_1$ 中数值最大的前 $p$ 比例置 1，其余置 0 | `data > torch.quantile(data, mp, dim=1)`（实际保留前 $1-\text{mp}$ 比例） | `argsort(z_p, descending=True)[:, :round(D*p)]` 置 1，其余置 0 | **与论文公式完全一致** |
| **$\Delta E_2$ 掩码特征归一化** | $\mathbf{z}_I \odot \mathbf{m}'$ **不重新做 $L_2$ 归一化** | `content_embd = torch.where(mask, image_features, 0)`（不归一化） | `z_i * mask`（不重新归一化） | **完全一致** |
| **$\Delta E_2$ 掩码相似度范围** | 式 (4) 与 Alg. 1：重算掩码图像特征与**全部 $K$ 类**文本特征的内积 $s'_j$ | `EBM.py` L237–240（`k=1`）**仅替换 Top-1 类 logit**，其余 $K-1$ 类用未掩码原 logit | `s_prime = alpha * ((z_i * mask) @ z_t.t())`（重算**全部 $K$ 类**） | **与论文公式一致；与官方代码不同** |
| **$\Delta E_2$ 默认掩码比例 $p$** | $p \in \{0.4, 0.5, 0.6\}$（保留 $40\%\text{--}60\%$） | `mp in [0.4, 0.5, 0.6]`（保留 $60\%, 50\%, 40\%$） | 默认 `mask_p = 0.1`（保留 $10\%$，支持列表配置） | **超参区间显著不同** |
| **$\Delta E_2$ 训练损失组合形式** | 有监督 $\mathcal{L}_{\text{CE}} + \lambda_0 \exp\!\big(\frac{1}{N}\sum_i [E_2 - E_0]\big)$ | $\mathcal{L}_{\text{CE}} + \lambda_1 \cdot \frac{1}{N}\sum_i \exp\!\big(\frac{E_2 - E_0}{100}\big)$ | 无监督 TPT：$H \pm \lambda \overline{\Delta E_2}$、$\pm \overline{\Delta E_2}$、$H + \lambda \overline{\exp(-\Delta E_2)}$ | **任务范式与组合形式不同** |

---

## 2. 第一种 $\Delta\text{Energy}$（$\Delta E_1$：Top-$c$ / Top-$n$ 相似度置零）详细核查

### 2.1 原论文公式与本仓库代码逐行对齐

- **原论文 §3.1（Notation 3.1 与式 (1)–(3)）**：
  给定归一化图像特征 $\mathbf{z}_I(\mathbf{x}_i)$ 与 $K$ 个闭集类别的归一化文本特征 $\{\mathbf{z}_T(t_j)\}_{j=1}^K$，记余弦相似度为 $s_j(\mathbf{x}_i) = \mathbf{z}_I(\mathbf{x}_i) \cdot \mathbf{z}_T(t_j)$，将最高的前 $c$ 个相似度对应类别记为 $\{\hat{y}_1, \dots, \hat{y}_c\}$，令硬置零后的相似度为 $\tilde{s}_{\hat{y}_j}(\mathbf{x}_i) = 0$（式 1），定义：

  $$
  E_0(\mathbf{x}_i) = -\log \sum_{j=1}^{K} e^{s_j(\mathbf{x}_i)/\tau}, \qquad
  E_1(\mathbf{x}_i) = -\frac{1}{c}\sum_{j=1}^{c} \log\!\left[e^{\tilde{s}_{\hat{y}_j}(\mathbf{x}_i)/\tau} + \sum_{p \neq \hat{y}_j} e^{s_p(\mathbf{x}_i)/\tau}\right],
  $$

  $$
  \Delta\mathrm{Energy}(\mathbf{x}_i) = E_1(\mathbf{x}_i) - E_0(\mathbf{x}_i).
  $$

- **本仓库对应实现**：
  - 实验 12：[12_evaluate_delta_energy_and_entropy.py](../../scripts/12_evaluate_delta_energy_and_entropy.py#L81-L105) 中的 `compute_energy`
  - 实验 13：[13_evaluate_tpt_loss_functions.py](../../scripts/13_evaluate_tpt_loss_functions.py#L498-L515) 中的 `delta_energy_per_view`
  - 实验 14：[14_evaluate_entropy_energy_rank_correlation.py](../../scripts/14_evaluate_entropy_energy_rank_correlation.py#L284-L305) 中的 `delta_energy_per_view_multi`

  三处实现逻辑完全统一：
  ```python
  scaled = logits.double() / tau
  top_n_indices = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :n]
  e0 = -scaled.logsumexp(dim=-1)
  ec = [-scaled.scatter(1, rank[:, None], 0.).logsumexp(dim=-1)
        for rank in top_n_indices.unbind(dim=1)]
  delta_energy = torch.stack(ec, dim=-1).mean(dim=-1) - e0
  ```

### 2.2 四个易混淆细节的一致性验证

1. **CLIP `logit_scale` 与温度 $\tau$ 的完全等价性**：
   原论文在 §4.1（Experimental Setup）与 §4.2（Implementation Details）中声明温度系数 $\tau_{\text{paper}} = 0.01$，作用于未乘 `logit_scale` 的纯余弦相似度 $s_j \in [-1, 1]$，故指数项为 $s_j / 0.01 = 100 s_j$（作者官方仓库 `trainers/DeltaEnergy.py` L136–137 同样直接写为 `logit_scale = 100; logits = logit_scale * image_features @ self.text_features.t()`）。本仓库输入的 `logits` 是 CLIP 标准输出 $\alpha s_j$（OpenAI CLIP ViT-B/16 的 $\alpha = \exp(\text{logit\_scale}) = 100.0000$），配合默认 $\tau_{\text{ours}} = 1.0$，指数项同样是 $100 s_j$。
   > 注：若在消融实验中扫描 $\tau_{\text{ours}} \neq 1.0$，两套参数化的精确换算关系为 $\tau_{\text{ours}} = \alpha \cdot \tau_{\text{paper}} \approx 100\,\tau_{\text{paper}}$。

2. **置零基准点 $0$ 在两套温度参数化下完全不变**：
   由于 $0 / 0.01 = 0$ 且 $0 / 1.0 = 0$，无论是在缩放前将余弦相似度置为 $0$ 再除以 $0.01$，还是在乘以 $100$ 后将 `scaled` 置为 $0.0$，被置零类别在 `logsumexp` 内部贡献的项恒为 $e^0 = 1$（而非移除该类别）。

3. **无外层 $\tau$ 缩放因子**：
   与标准自由能 $-\tau \log\sum_j e^{z_j/\tau}$（如 [13_evaluate_tpt_loss_functions.py](../../scripts/13_evaluate_tpt_loss_functions.py#L489-L495) 中的 `energy_per_view`）不同，原论文式 (2)–(3) 在定义 $E_0, E_1$ 时**没有乘外层 $\tau$**。因此当 $\tau_{\text{paper}} = 0.01$ 时，$\Delta\mathrm{Energy}$ 的量纲直接处于 `logit_scale = 100` 的对数尺度（约 $0.5 \sim 10$），本仓库 `delta_energy_per_view` 同样未乘外层 $\tau$，与论文公式完全吻合。

4. **前 $c$（$n$）项独立置零后取“算术平均”而非“同时置零”或“求和”**：
   - 原论文式 (3) 中的每个内层求和 $\sum_{p \neq \hat{y}_j}$ 仅将当前单个秩 $\hat{y}_j$ 置零，其余 $c-1$ 个高分候选类仍保留原始高分；外层乘以 $\frac{1}{c}$ 取算术平均。
   - 虽然原论文 Figure 2 左下角流程图文字简写为 `"Sum Over ΔEnergy 1 ... ΔEnergy c"`，但核查论文正文式 (3)、附录 B 式 (17) 证明过程以及官方代码 `trainers/DeltaEnergy.py` L170（`delta_env = (energy_env - energy).mean(1)`），确认实际定义确为**算术平均 `.mean()`**，与本仓库实现完全一致。

### 2.3 超参数与应用场景的差异

- **默认阶数 $c$（$n$）**：原论文附录表 9 在 ImageNet 开集 OOD 检测上消融 $c \in \{1, 2, 3, 5, 10\}$，报告 $c = 2$ 最优（官方脚本 `scripts/DeltaEnergy/test_setup1.py` L7 亦固定 `k = 2, mu = 0`）；本仓库当前配置主要扫描 `n: [1, 3, 5]`。
- **下游角色**：原论文认为直接在输出 logit 上优化 $\Delta E_1$ 无法直接约束视觉-语言特征掩码对齐与损失曲面 Hessian 一致性，因此**从未对 $\Delta E_1$ 求导训练**，仅将其作为推理阶段的开集 OOD 检测分数；本仓库实验 13/14 则将其引入无监督单样本 TPT，同时评估其作为**增广视图筛选指标**（`high_delta_energy`）与**可微 Prompt 优化损失**（$-\Delta E_1$、$H - \lambda \Delta E_1$、$H + \lambda e^{-\Delta E_1}$）的表现。

---

## 3. 第二种 $\Delta\text{Energy}$（$\Delta E_2$ / EBM $\mathcal{L}_{\Delta E}$：特征掩码能量差）详细核查

### 3.1 单视图 5 步核心公式：本仓库实现与论文正文 §3.2 完全一致

原论文 §3.2 式 (4)–(6) 及附录 G Algorithm 1（Lines 3–10）给出的单样本/批次定义如下：

1. **提取归一化特征并定位预测 Top-1 文本特征**：计算 $s_j(\mathbf{x}_i) = \mathbf{z}_I(\mathbf{x}_i) \cdot \mathbf{z}_T(t_j; \theta)$，取余弦相似度最大的类别对应的文本特征 $\mathbf{h}_1(\mathbf{x}_i; \theta) = \mathbf{z}_T(t_{\hat{y}_1}; \theta)$（注意：即使原论文是有监督微调，Algorithm 1 Line 5 明确使用的是**模型预测 Top-1 文本特征 $\mathbf{h}_1$**，而非真值标签 $y_i$）。
2. **Hadamard 积与 Top-$p$ 比例二值掩码**：计算逐元素乘积 $\mathbf{z}_P(\mathbf{x}_i) = \mathbf{z}_I(\mathbf{x}_i) \odot \mathbf{h}_1(\mathbf{x}_i; \theta)$，生成掩码 $\mathbf{m}'(\mathbf{x}_i) \in \{0, 1\}^D$——保留 $\mathbf{z}_P(\mathbf{x}_i)$ 中数值最大的前 $p$ 比例维度为 $1$，其余维度置 $0$。
3. **重算全部 $K$ 个类别的掩码相似度（掩码后不重新归一化）**：
   $$
   s'_j(\mathbf{x}_i) = \big(\mathbf{z}_I(\mathbf{x}_i) \odot \mathbf{m}'(\mathbf{x}_i)\big) \cdot \mathbf{z}_T(t_j; \theta), \qquad j = 1, \dots, K.
   $$
   （论文 Theorem 3.4 假设 $\|\mathbf{z}_I(\mathbf{x}_i) - \mathbf{z}_I(\mathbf{x}_i) \odot \mathbf{m}'(\mathbf{x}_i)\|_2 \le \varepsilon$，进一步印证掩码后特征不重投影回单位球面。）
4. **计算掩码前后的能量分数**：
   $$
   E_0(\mathbf{x}_i) = -\log \sum_{j=1}^{K} e^{s_j(\mathbf{x}_i)/\tau}, \qquad
   E_2(\mathbf{x}_i) = -\log \sum_{j=1}^{K} e^{s'_j(\mathbf{x}_i)/\tau}.
   $$
5. **求取平均能量变化**：
   $$
   \mathcal{L}_{\Delta E} = \frac{1}{N}\sum_{i=1}^{N} \big[E_2(\mathbf{x}_i) - E_0(\mathbf{x}_i)\big].
   $$

核查本仓库实验 13 的 [13_evaluate_tpt_loss_functions.py](../../scripts/13_evaluate_tpt_loss_functions.py#L518-L575)（`delta_energy2_per_view`）与实验 14 的 [14_evaluate_entropy_energy_rank_correlation.py](../../scripts/14_evaluate_entropy_energy_rank_correlation.py#L312-L358)（`delta_energy2_per_view_multi`）：
- 上述 5 个步骤与本仓库代码逐项完全对应；
- 在默认 $\alpha = \exp(\text{logit\_scale}) = 100.0$、$\tau_{\text{ours}} = 1.0$ 下，$s_j^{\text{ours}} / \tau_{\text{ours}} = 100\,\big(\mathbf{z}_I \cdot \mathbf{z}_T(t_j)\big)$ 与论文正文式 (5) 在 $\tau_{\text{paper}} = 0.01$ 下的 $s_j^{\text{paper}} / 0.01$ 完全一致；
- 梯度流方面：离散 `argmax` 索引与二值阶跃掩码 $\mathbf{m}'(\mathbf{x}_i)$ 本身几乎处处导数为零（官方 `EBM.py` 中 `logits.argmax(-1)` 与布尔比较 `data > quantile(...)` 同样不传梯度），本仓库显式置于 `torch.no_grad()` 下，使反向传播梯度干净地经由可学习文本特征 $\mathbf{z}_T(t_j; \theta)$ 同时流过 $E_2$ 与 $E_0$。

---

### 3.2 关键差异 1：掩码比例 $p$ 的区间选择（$40\%\text{--}60\%$ vs. $10\%$）会反转 $\Delta E_2$ 的符号与物理机制

这是本次调查发现的最重要机理差异：

- **原论文的 $p$ 取值**：§4.2（Implementation Details）与官方训练脚本 `scripts/EBM/run_setup1.py` L10、`run_setup2.py` L12 均将掩码比例设为 **$p \in \{0.4, 0.5, 0.6\}$（保留 $40\%\text{--}60\%$ 维度）**，PromptSRC 上更取到 $p = 0.6$。
- **本仓库当前的默认 $p$ 取值**：`mask_p = 0.1`（仅保留前 $10\%$ 维度，即在 $D=512$ 维特征中仅保留 `51` 维，置零 `461` 维）。

为什么 $p \in [0.4, 0.6]$ 与 $p = 0.1$ 会产生本质区别？考察 Top-1 类别余弦相似度的精确通道分解：

$$
s_{\hat{y}_1}(\mathbf{x}_i) = \sum_{d=1}^{D} z_{P,d}(\mathbf{x}_i)
= \underbrace{\sum_{d \in \text{Top-}p\%} z_{P,d}(\mathbf{x}_i)}_{\textstyle s'_{\hat{y}_1}(\mathbf{x}_i) > 0}
+ \underbrace{\sum_{d \notin \text{Top-}p\%} z_{P,d}(\mathbf{x}_i)}_{\textstyle s^{\text{rest}}_{\hat{y}_1}(\mathbf{x}_i)}.
$$

当 Top-1 类别主导 `logsumexp` 时，单视图 $\Delta E_2$ 近似满足：

$$
\Delta E_2(\mathbf{x}_i) = E_2(\mathbf{x}_i) - E_0(\mathbf{x}_i)
\approx \frac{s_{\hat{y}_1}(\mathbf{x}_i) - s'_{\hat{y}_1}(\mathbf{x}_i)}{\tau}
= \frac{s^{\text{rest}}_{\hat{y}_1}(\mathbf{x}_i)}{\tau}.
$$

在 CLIP 的 $D = 512$ 维归一化特征空间中，两个余弦相似度约为 $0.25 \sim 0.35$ 的图像-文本单位向量，通常约有 **$55\% \sim 60\%$ 的维度满足 $z_{P,d} > 0$（正相关前景对齐维度）**，约有 **$40\% \sim 45\%$ 的维度满足 $z_{P,d} < 0$（负相关背景/干扰维度，见原论文 §2 Figure 1B 与 Figure 3 `ZS CLIP(+)` 分析）**：

1. **原论文区间 $p \in [50\%, 60\%]$（滤除负通道区间）**：
   保留前 $55\% \sim 60\%$ 维度意味着被置零的后 $40\% \sim 45\%$ 维度**几乎全是负值项 $z_{P,d} < 0$**，因此 $s^{\text{rest}}_{\hat{y}_1} < 0$，掩码后 Top-1 相似度反而**上升**（$s'_{\hat{y}_1} > s_{\hat{y}_1}$），导致 **$E_2(\mathbf{x}_i) < E_0(\mathbf{x}_i)$，即 $\Delta E_2(\mathbf{x}_i) < 0$（负值）**！
   - 这直接解释了原论文 **Theorem 3.3（式 7）** 为什么写作 $\Delta\mathrm{Energy}(\mathbf{x}_i) \ge -\mathcal{L}_{\Delta E}(\mathbf{x}_i) = E_0(\mathbf{x}_i) - E_2(\mathbf{x}_i)$：只有当 $E_2 < E_0$（$\mathcal{L}_{\Delta E} < 0$）时，$-\mathcal{L}_{\Delta E} > 0$ 才是 $\Delta\mathrm{Energy} > 0$ 的**非平凡正下界**；此时**最小化 $+\mathcal{L}_{\Delta E} = E_2 - E_0$**（使其更负）等价于最大化正下界 $-\mathcal{L}_{\Delta E}$。

2. **本仓库当前默认 $p = 10\%$（稀疏核心通道区间）**：
   仅保留前 $10\%$ 维度会把其余 $90\%$ 维度（包含绝大多数正值前景维度 $z_{P,d} > 0$）一并置零，因此 $s^{\text{rest}}_{\hat{y}_1} > 0$，掩码后 Top-1 相似度大幅**下降**（$s'_{\hat{y}_1} < s_{\hat{y}_1}$），导致 **$E_2(\mathbf{x}_i) > E_0(\mathbf{x}_i)$，即 $\Delta E_2(\mathbf{x}_i) > 0$（正值，量级约 $+10 \sim +25$）**。
   - 在 $p = 10\%$ 下，$-\Delta E_2 < 0$ 为负，Theorem 3.3 的下界退化为平凡不等式 $\Delta E_1 > 0 > -\Delta E_2$；
   - **作为损失函数优化时**：无论 $p=10\%$ 还是 $p=60\%$，**最小化 $+\Delta E_2 = E_2 - E_0$**（对应本仓库 `delta_energy2` 与 `entropy_plus_delta_energy2` $H + \lambda \Delta E_2$）在代数上始终是在**压低非核心通道残差 $s^{\text{rest}}_{\hat{y}_1}$、迫使文本特征向最高响应的前 $p\%$ 通道集中**（与原论文优化方向一致）；反之，**最小化 $-\Delta E_2$**（对应 `neg_delta_energy2` 与 `entropy_minus_delta_energy2` $H - \lambda \Delta E_2$）则是在**放大其余 $(1-p)\%$ 通道的对齐贡献 $s^{\text{rest}}_{\hat{y}_1}$**（与原论文优化方向相反）。
   - **作为多视图筛选指标时**：在 $p = 10\%$ 下，高置信度视图的原始峰值 $s_{\hat{y}_1}$ 更高，截断 $90\%$ 通道造成的能量回升 $E_2 - E_0 \approx (1 - \eta) s_{\hat{y}_1}/\tau > 0$ 更大，故 `high_delta_energy2` 与高置信度（`low_entropy`）正相关；而在 $p = 60\%$ 下，若要挑选“剔除负通道后能量下降最多（正下界 $-\Delta E_2 = E_0 - E_2$ 最大）”的视图，对应的反而是更小的（更负的）$\Delta E_2$（即 `low_delta_energy2`）。本仓库在实验 13 和 14 中同时支持 `high_delta_energy2` 与 `low_delta_energy2` 两个方向，恰好能够完整覆盖这两种机制。

---

### 3.3 关键差异 2：总损失函数的组合形式与指数项 `/ 100` 缩放

三者在最终训练目标上的写法存在显著差异：

1. **原论文正文 §3.3 式 (9)**（有监督少样本微调，30 epochs SGD）：
   $$
   \mathcal{L}_{\text{EBM}}^{\text{paper}} = \mathcal{L}_{\text{CE}} + \lambda_0 \, e^{\mathcal{L}_{\Delta E}}
   = \mathcal{L}_{\text{CE}} + \lambda_0 \exp\!\left(\frac{1}{N}\sum_{i=1}^{N} \big[E_2(\mathbf{x}_i) - E_0(\mathbf{x}_i)\big]\right),
   \qquad \lambda_0 \in \{0.1, 0.5, 1.0, 1.5, 2.0\}.
   $$
   *论文内部尺度不一致提示*：论文正文式 (5) 在 $E_2, E_0$ 中写了 `/ \tau`（$\tau = 0.01$），但在附录 D 式 (20) 与附录 E 式 (22) 的理论推导中，作者写的是**不带 `/ \tau` 的未缩放余弦内积能量** $E_2(\mathbf{x}_i) = -\log\sum_j e^{s'_j(\mathbf{x}_i)}$（相当于 $\tau = 1$）。若不除以 `100` 直接对 $\tau = 0.01$ 尺度的 $E_2 - E_0 \in [-5, +25]$ 取 $\exp$，会产生严重的指数爆炸或梯度消失。

2. **原论文官方代码 `trainers/EBM.py` L351–353 的实际实现**：
   ```python
   loss1 = F.cross_entropy(output, label)
   loss2 = torch.exp((delta_energy_content) / 100).mean()
   loss = loss1 + self.cfg.TRAINER.EBM.lambda1 * loss2
   ```
   即官方代码实际优化的目标为：
   $$
   \mathcal{L}_{\text{EBM}}^{\text{repo}} = \mathcal{L}_{\text{CE}} + \lambda_1 \cdot \frac{1}{N}\sum_{i=1}^{N} \exp\!\left(\frac{E_2(\mathbf{x}_i) - E_0(\mathbf{x}_i)}{100}\right).
   $$
   作者在 `torch.exp(...)` 内部**手动除以了 `100`（恰好抵消 `logit_scale = 100`）**，并改为**先逐样本取指数、再对 batch 求均值**。除以 `100` 后，指数自变量回到 $O(10^{-2} \sim 10^{-1})$ 量级，此时一阶泰勒展开满足：
   $$
   \exp\!\left(\frac{\Delta E_2}{100}\right) \approx 1 + \frac{1}{100}\Delta E_2,
   $$
   在单步梯度上与**线性项 $+\tilde{\lambda}\,\Delta E_2$**（其中 $\tilde{\lambda} \approx \lambda_1 / 100$）近似成正比且数值高度平滑！

3. **本仓库实验 13 的无监督 TPT 损失族**（[13_evaluate_tpt_loss_functions.py](../../scripts/13_evaluate_tpt_loss_functions.py#L641-L661)）：
   由于 TPT 测试期无真值标签 $y_i$，基线分类损失由交叉熵 $\mathcal{L}_{\text{CE}}$ 替换为选中增广视图的边际预测熵 $H$，并构造了 5 种组合：
   - `delta_energy2`：$\overline{\Delta E_2}$
   - `entropy_plus_delta_energy2`：$H + \lambda\,\overline{\Delta E_2}$（**优化方向与论文 EBM 一致**，且线性形式天然避免了未除以 `100` 时的指数爆炸；注意因 $\Delta E_2$ 含 `logit_scale = 100`，线性权重 $\lambda$ 的有效梯度量级约为官方代码 $\lambda_1$ 的 $100$ 倍，调参时宜包含较小 $\lambda$ 如 `0.01 ~ 0.1`）
   - `neg_delta_energy2`：$-\overline{\Delta E_2}$（反方向对照）
   - `entropy_minus_delta_energy2`：$H - \lambda\,\overline{\Delta E_2}$（反方向对照）
   - `entropy_plus_exp_neg_delta_energy2`：$H + \lambda\,\frac{1}{N_{\text{sel}}}\sum_v \exp(-\Delta E_{2,v})$（注意：此处指数内为**负号 $-\Delta E_{2,v}$**，与论文 $+ \Delta E_2$ 方向相反，且未除以 `100`——在 $p=0.1$ 时 $\Delta E_{2,v} \approx +15$ 会使 $\exp(-\Delta E_{2,v}) \approx 3\times 10^{-7}$ 梯度趋近于零，退化为纯熵 $H$；在 $p=0.6$ 时 $\Delta E_{2,v} < 0$ 则可能导致 $\exp(-\Delta E_{2,v})$ 显著放大）。

---

### 3.4 关键发现 3：作者官方代码 `trainers/EBM.py` 偏离论文正文公式的 3 处隐藏细节

在审查 `https://github.com/LinLLLL/DeltaEnergy` 的 `trainers/EBM.py` 时，还发现作者开源代码与其论文正文描述存在以下三处不一致（**本仓库当前实现均严格遵循论文正文公式**）：

1. **单类替换 vs. 全类别重算（`trainers/EBM.py` L226 & L237–240）**：
   论文正文式 (4)–(5) 及附录 Algorithm 1 Line 8 明确写出：用掩码图像特征 $\mathbf{z}_I(\mathbf{x}_i) \odot \mathbf{m}'(\mathbf{x}_i)$ 与**所有 $K$ 个类别**的文本特征重新计算内积 $s'_j(\mathbf{x}_i)$（"recalculate the inner product between the masked image feature and **all** text features"）。
   但作者在 `trainers/EBM.py` L237–240（当 `k == 1`，即官方所有训练脚本 `run_setup1.py` / `run_setup2.py` 使用的分支）加入了一段覆盖代码：
   ```python
   logits_content = logit_scale * content_embd @ text_features.t()
   ...
   logits_ = logit_scale * image_features @ text_features.t()
   for i, j in enumerate(pred_label):
       logits_[i, j] = logits_content[i, j]
   logits_content = logits_
   ```
   这段代码只把**预测 Top-1 那一个类别**的 logit 替换成了掩码后的 `logits_content[i, pred_label[i]]`，其余 $K-1$ 个非 Top-1 类别仍保留**未掩码的原始 logit**！本仓库 `delta_energy2_per_view` 则严格按论文式 (4)–(5) 对全部 $K$ 类使用掩码后相似度 `s_prime`。

2. **分位数方向 `mp`（`trainers/EBM.py` L219–220）**：
   官方代码使用 `mask = (data > torch.quantile(data.float(), mp, dim=1, keepdim=True))`。由于 `torch.quantile(..., q)` 计算的是从小到大的第 $q$ 分位数，`data > quantile(data, mp)` 实际保留的是数值最大的前 **$(1 - \text{mp})$** 比例（例如 `mp = 0.4` 实际保留前 $60\%$，`mp = 0.6` 实际保留前 $40\%$）。因为作者网格搜索恰好取对称集合 `mp in [0.4, 0.5, 0.6]`，其保留比例集合 $\{0.6, 0.5, 0.4\}$ 整体未变；本仓库使用 `keep_dims = round(dim * mask_p)` 严格对应“保留前 `mask_p` 比例”。

3. **`amp` 混合精度分支遗漏正则项（`trainers/EBM.py` L341–354）**：
   官方代码默认配置 `PREC = "fp16"` 走 `else` 分支正常计算 `loss1 + lambda1 * loss2`，但其 `if prec == "amp":` 分支（L344）只写了 `loss = F.cross_entropy(output, label)` 而漏加了 `loss2`（属于作者仓库的未清理死代码，不影响其默认 `fp16` 实验）。

---

## 4. 对后续实验配置的建议（当前无需改代码即可测试的方向）

1. **在现有配置中补充论文的掩码比例区间 `mask_p: [0.1, 0.2, 0.4, 0.5, 0.6]`**：
   无需改动任何代码，直接在实验 14（排序相关性分析）与实验 13（TPT 损失函数对比）的 YAML 配置中同时测试低保留率（`0.1, 0.2`，$\Delta E_2 > 0$ 的核心前景浓缩区间）与原论文保留率（`0.4, 0.5, 0.6`，$\Delta E_2 < 0$ 的负相关背景滤除区间），即可直接观测 $\Delta E_2$ 正负号翻转前后的排序一致性（`high_delta_energy2` vs. `low_delta_energy2`）与优化方向差异（`entropy_plus_delta_energy2` vs. `entropy_minus_delta_energy2`）。
2. **在 $\Delta E_1$ 实验中可补充 `n: 2`**：
   原论文在 ImageNet 上验证 $c = 2$（即 `n = 2`）最优，可在现有 `n: [1, 3, 5]` 基础上加入 `2` 做直接对照。
3. **线性权重 $\lambda$ 的尺度选取**：
   由于本仓库 `entropy_plus_delta_energy2`（$H + \lambda \Delta E_2$）未像官方 `EBM.py` 那样在指数内除以 `100`，$\Delta E_2$ 本身带有 `logit_scale = 100` 的放大倍数（幅度约为主熵 $H$ 的 $5 \sim 20$ 倍），在实验 13 扫描 $\lambda$ 时建议纳入较小权重（如 `lambda_values: [0.01, 0.05, 0.1, 0.5, 1.0]`），防止 $\Delta E_2$ 梯度完全淹没主熵项 $H$。
4. **后续可选代码扩展（仅在需要严格对齐官方仓库 `EBM.py` 时考虑）**：
   - 若希望测试原论文官方代码的指数形式，必须引入除以 `logit_scale`（或 `100`）的归一化：$H + \lambda \cdot \frac{1}{N_{\text{sel}}}\sum_v \exp(+\Delta E_{2,v} / 100)$，否则在 $\tau = 1.0, \alpha = 100$ 下直接计算 $\exp(\pm \Delta E_{2,v})$ 会重现此前 `exp(E)` 的数值上溢或梯度下溢退化现象；
   - 若希望对比“全 $K$ 类掩码重算（论文式 4–5）”与“仅 Top-1 类掩码替换（官方 `EBM.py` L237–240）”的差异，可在此后单独作为一个开关消融项。
