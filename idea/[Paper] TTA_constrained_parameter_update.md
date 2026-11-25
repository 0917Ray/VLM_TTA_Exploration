# TTA 中的参数矩阵受限更新：SVD、固定谱、正交变换与低维子空间文献检索

整理日期：2026-11-24。核心问题：**在测试时适应（TTA）中，怎样限制参数矩阵的可更新部分，既保留预训练知识，又允许模型适应分布变化？** 特别关注：对权重做 $W_0=U_0\Sigma_0V_0^\top$，固定 $\Sigma_0$，只更新 $U,V$。

本文整理 **20 篇主要论文**，另列 1 篇容易混淆的谱正则论文。采用论文官方页面、arXiv 正文、NeurIPS/CVF 正式版本核对；检索覆盖截至整理日可访问的工作。文中“相近程度”衡量与上述问题的机制距离，不是论文质量或性能排名。未找到完全相同的 TTA 实例，不代表不存在，也不足以确认研究新颖性。

## 1. 先回答问题：有相关工作，而且有非常接近的机制

最值得先读的是以下几组：

1. **POET（NeurIPS 2025）、Pion（2026）**：直接研究保持权重全部奇异值不变、允许左右奇异向量改变。它们使用左右正交变换 $W=R_LW_0R_R^\top$，在矩阵几何上非常接近“固定 $\Sigma$，只更新 $U,V$”；但原论文不是 TTA。
2. **OFT/COFT（NeurIPS 2023）、BOFT（ICLR 2024）**：通过单侧正交变换微调预训练权重，也保持奇异值不变。它们是更成熟、较容易借用到 TTA 的近邻，但单侧旋转的表达能力通常受限于双侧旋转。
3. **IMSE（ICLR 2026）**：直接在 TTA/CTTA 中对权重做 SVD，不过采用**固定 $U,V$、只更新奇异值**的相反选择。它是比较“应更新谱幅值，还是谱方向”的重要直接参照。
4. **LCoTTA（NeurIPS 2025）、GOLD（CVPR 2026）、OoPk（2025）**：直接在 TTA/CTTA 中限制更新子空间或增量结构。其中 LCoTTA 投影参数梯度，GOLD 调整特征子空间内的坐标，OoPk 对 LoRA 增量施加软正交约束；三者均不等于固定原权重奇异值。
5. **SVFT（NeurIPS 2024）、SODA（WACV 2025）、SVDiff（ICCV 2023）**：提供 SVD 坐标中的稀疏更新、谱/方向分开优化、只调奇异值等相邻技术。

**审慎结论：本次检索未核实到一篇同时满足“标准无标签 TTA + 权重 $\Sigma$ 严格固定 + $U,V$ 双侧可训练”的直接论文；但固定谱、只改变奇异向量这一一般机制已有明确先例，不能作为全新的参数化主张。** 研究空间更可能在于其 TTA 适用条件、可靠的更新信号、旋转范围控制及与已有 TTA 谱方法的系统比较。

## 2. 必须区分的五类“约束参数更新”

以下公式用于统一比较，部分是对论文机制的概括。令 $W_0\in\mathbb R^{m\times n}$，$q=\min(m,n)$；讨论奇异值时默认完整谱，零奇异值也包括在内。

| 类型 | 代表形式 | 实际可更新变量 | 是否保持 $W$ 的全部奇异值 | 代表论文 |
| --- | --- | --- | --- | --- |
| 固定谱，改方向 | $W=R_LW_0R_R^\top$，$R_L,R_R$ 正交 | 左右旋转 | **是**，在精确正交条件下 | POET、Pion；单侧版本 OFT、BOFT |
| 固定方向，改谱 | $W=U_0\operatorname{diag}(s)V_0^\top$ | $s$ | 否 | IMSE、SVDiff |
| 固定谱基，改坐标系数 | $W=W_0+U_0MV_0^\top$ | 稀疏或结构化 $M$ | 一般否 | SVFT；任务向量谱基的 BOLT |
| 限制参数梯度子空间 | $\widetilde g=P_tg$ | 子空间内更新方向 | 一般否 | LCoTTA |
| 限制参数子集、漂移或增量结构 | 冻结部分层；Fisher 正则；低秩增量 | 层、参数子集或适配器 | 一般否 | Tent、EATA、GALA、TPT、OoPk |

另外，**对特征/预测矩阵做 SVD，并不等于对参数矩阵做 SVD**。TTAwPCA 属于特征滤波；预测矩阵奇异值惩罚属于输出正则。它们可以相关，但不能当成权重固定谱的证据。

### 2.1 为什么左右正交变换等价于一种“固定 $\Sigma$、更新 $U,V$”？

若

$$
W_0=U_0\Sigma_0V_0^\top,\qquad
R_L^\top R_L=I_m,\quad R_R^\top R_R=I_n,
$$

则

$$
W=R_LW_0R_R^\top
=(R_LU_0)\Sigma_0(R_RV_0)^\top.
$$

因此可取 $U=R_LU_0$、$V=R_RV_0$；两者仍是正交基，奇异值保持为 $\Sigma_0$。使用完整正交群时，双侧正交轨道刻画具有相同奇异值的矩阵集合；使用矩阵指数或 Cayley 参数化时，具体可达范围还受旋转连通分支与参数结构限制。

**实现上的关键条件：** 如果只是把 $U,V$ 初始化为 SVD 结果，再用普通优化器自由训练，虽然代码中冻结了名为 `Sigma` 的张量，$U,V$ 却可能失去正交性；此时它们不再是奇异向量，$W$ 的实际奇异值也可能改变。严格固定谱需要维持正交约束，或使用正交变换参数化。软正交正则只能近似鼓励这一性质。

## 3. 最接近“固定奇异值，只改奇异向量”的非 TTA 工作

### [1] POET：Reparameterized LLM Training via Orthogonal Equivalence Transformation

- **作者/出处**：Zeju Qiu et al.，NeurIPS 2025。
- **来源**：[正式页面](https://proceedings.neurips.cc/paper_files/paper/2025/hash/cde43c5d698076ae17f3838a80f5a1bc-Abstract-Conference.html)；[论文 PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/cde43c5d698076ae17f3838a80f5a1bc-Paper-Conference.pdf)。
- **机制**：将权重重参数化为 $W=RW_0P$；$W_0$ 固定，$R,P$ 为可学习正交矩阵。原文明确指出，这保持奇异值，同时允许灵活优化奇异向量。
- **与本问题的关系**：**机制非常接近**。不必在每一步重新做 SVD，也可以实现固定谱的双侧方向更新。
- **边界**：原论文主要从固定的随机初始化权重出发训练 LLM，不是“拿现成模型做无标签 TTA”。将固定基矩阵换成预训练权重，是可研究的迁移方式，而不是该论文已经验证的 TTA 结论。高效近似的数值保谱程度也应另行检查。
- **优先核对**：正文第 2 节固定谱训练、第 3 节 POET 参数化及高效近似。

### [2] Pion：A Spectrum-Preserving Optimizer via Orthogonal Equivalence Transformation

- **作者/出处**：Kexuan Shi et al.，2026；arXiv v2 的 Comments 标注 NeurIPS 2026。本文核对 **2026-11-08 的 v2**。
- **来源**：[论文页面](https://arxiv.org/abs/2605.12492)；[v2 正文](https://arxiv.org/html/2605.12492v2)。
- **机制**：直接以左右正交变换更新现有权重，而不长期维护 POET 的辅助重参数化变量。基础更新写为

$$
A_t=G_tW_t^\top-W_tG_t^\top,\qquad
B_t=W_t^\top G_t-G_t^\top W_t,
$$

$$
W_{t+1}=\exp(-\eta A_t)\,W_t\,\exp(-\eta B_t).
$$

这里 $G_t=\nabla_W\mathcal L(W_t)$；$A_t,B_t$ 都反对称，因而精确矩阵指数给出正交变换。这是基础形式，论文另外讨论动量、交替更新和高效近似。

- **与本问题的关系**：**优化器层面非常接近**。可以把问题理解为“在固定奇异值的矩阵集合上优化 TTA 代理损失”。
- **边界**：原实验涉及 LLM 预训练及微调，没有直接建立无标签 TTA 的有效性。v2 的收敛结果是受限流形上的一阶驻点保证，**不等于全参数空间最优，也不等于真实目标域分类风险下降**。实际实现若近似矩阵指数，应检查谱误差；额外的普通权重衰减会破坏严格保谱。
- **优先核对**：第 2.2–2.4 节，尤其基础式 (1)、保谱性质和收敛边界。

### [3] OFT / COFT：Controlling Text-to-Image Diffusion by Orthogonal Finetuning

- **作者/出处**：Zeju Qiu et al.，NeurIPS 2023。
- **来源**：[论文页面](https://arxiv.org/abs/2306.07280)；[v3 正文](https://arxiv.org/html/2306.07280v3)。
- **机制**：冻结预训练 $W_0$，学习单侧正交矩阵，例如按论文权重约定写作 $W=RW_0$。使用 Cayley 参数化及分块结构降低开销。COFT 进一步限制旋转离单位矩阵的偏离。
- **与本问题的关系**：由于正交左乘保持奇异值，可将其视为固定 $\Sigma_0,V_0$、只旋转 $U_0$ 的特例；在另一种权重转置约定下对应另一侧旋转。
- **边界**：单侧旋转比双侧旋转约束更强；原任务是扩散模型微调，不是 TTA。**论文的 re-scaled OFT 扩展加入可学习幅值缩放后，不能继续一概宣称严格保持奇异值**。本文关于保谱的判断针对纯正交形式。
- **优先核对**：第 3.2–3.5 节，区分 OFT、COFT 和 re-scaled OFT。

### [4] BOFT：Parameter-Efficient Orthogonal Finetuning via Butterfly Factorization

- **作者/出处**：Weiyang Liu et al.，ICLR 2024；初稿 2023。
- **来源**：[论文页面](https://arxiv.org/abs/2311.06243)；[正文](https://arxiv.org/html/2311.06243v2)。
- **机制**：将正交变换表示为具有 butterfly 结构的小型正交块的乘积，在参数效率与信息混合范围之间折中，包含 OFT 作为特例。
- **与本问题的关系**：为固定谱方向适应提供结构化、较省参数的实现路线，避免直接训练完整 $m\times m$、$n\times n$ 旋转矩阵。
- **边界**：原论文不是 TTA；结构化旋转限制可达矩阵集合。保谱性质针对纯正交变换，不包含额外可学习缩放。

**这一组的阅读顺序**：理解原理读 OFT → POET；希望直接改优化器重点读 Pion；关注参数量与在线开销重点读 BOFT。

## 4. 直接属于 TTA / CTTA 的谱与子空间约束工作

### [5] IMSE：Intrinsic Mixture of Spectral Experts Fine-tuning for Test-Time Adaptation

- **作者/出处**：Sunghyun Baek et al.，ICLR 2026；本文核对 arXiv v3。
- **来源**：[论文页面](https://arxiv.org/abs/2603.07926)；[v3 正文](https://arxiv.org/html/2603.07926v3)；[代码](https://github.com/baek85/IMSE)。
- **更新对象**：对线性层权重做 SVD，将 $u_iv_i^\top$ 解释为 spectral expert；**固定左右奇异向量，只适应奇异值/谱系数**：

$$
W_t=U_0\operatorname{diag}(s_t)V_0^\top.
$$

- **目标与配套机制**：加入基于 expert-input alignment 的多样性最大化损失，缓解熵最小化造成的专家利用集中；CTTA 版本进一步保存并检索不同域的 spectral code。
- **为何高度相关**：直接回答“在 TTA 中只允许 SVD 的一部分变化是否可行”；同时构成固定谱方向适应的必要对照。
- **信息条件**：分别研究 TTA、CTTA、Gradual CTTA；不能将带域库检索的版本与最简基础版本混为一谈。检索机制使用域描述符和谱码存储，正文还描述源域条目的初始化；严格“只有 checkpoint”场景需要进一步核对该初始化的信息来源。
- **边界**：保留固定谱基不等于固定奇异值，也不自动保证目标域真实损失改善。
- **优先核对**：第 3.1 节谱专家与损失、第 3.2 节域库检索。

### [6] LCoTTA：Lifelong Test-Time Adaptation via Online Learning in Tracked Low-Dimensional Subspace

- **作者/出处**：Dexin Duan, Rui Xu, Peilin Liu, Fei Wen，NeurIPS 2025。
- **来源**：[正式页面](https://proceedings.neurips.cc/paper_files/paper/2025/hash/1b6f528fe522a956dce80d5b98be8cd5-Abstract-Conference.html)；[论文 PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/1b6f528fe522a956dce80d5b98be8cd5-Paper-Conference.pdf)。
- **更新对象**：对近期**参数梯度构成的矩阵**做 PCA/子空间跟踪，而不是分解权重矩阵。维护梯度主子空间基 $Q_t$，更新使用

$$
\widetilde g_t=Q_tQ_t^\top g_t,\qquad
\theta_{t+1}=\theta_t-\eta\widetilde g_t.
$$

- **动机**：论文观察到，正确预测样本的熵梯度更集中，而错误却高置信样本的梯度更分散；主子空间投影可抑制部分有害分量。
- **实际参数范围**：考虑内存开销，方法限制更新归一化层的 affine 参数，并在子空间跟踪前使用熵筛选；不是为全部大权重矩阵储存梯度历史。
- **为何高度相关**：它是“限制 TTA 实际更新方向”的直接先例，尤其适合联系代理梯度质量问题。
- **边界**：理论依赖局部平衡附近、可靠梯度低维结构及错误梯度近似各向同性等假设；并非任意偏移下均保证过滤错误梯度。子空间低维不等于每层 $\Delta W$ 低秩，也不等于权重保谱。
- **优先核对**：第 4.1–4.3 节、式 (3)–(4)、第 5 节稳定性分析。

### [7] GOLD：The Golden Subspace: Where Efficiency Meets Generalization in Continual Test-Time Adaptation

- **作者/出处**：Guannan Lai et al.，CVPR 2026（arXiv 页面标注接收）。
- **来源**：[论文页面](https://arxiv.org/abs/2603.21928)；[正文](https://arxiv.org/html/2603.21928v1)；[代码](https://github.com/AIGNLAI/GOLD)。
- **更新对象**：从分类器相关的低维特征方向出发，维护子空间，将特征投影后学习紧凑 scaling vector；使用 AGOP（Average Gradient Outer Product）在线估计并跟踪相关子空间。
- **关键区别**：约束主要作用于**特征适应与轻量模块**，不是冻结每个预训练矩阵的 $\Sigma$。论文实现还涉及归一化层 affine 参数更新，不能概括成“全模型只有一个向量可训练”。
- **信息条件**：正文/附录包含离线提取源类别原型的设置；若仅有 checkpoint，需明确额外统计是否可获得。
- **边界**：单步最小特征修改的线性代数分析，不能直接外推为多步 TTA 的真实风险保证；分类器相关低维方向的结论也依赖问题结构。
- **优先核对**：第 3 节子空间推导、第 4 节在线更新、附录 C.1 实现细节。

### [8] OoPk：Orthogonal Projection Subspace to Aggregate Online Prior-knowledge for Continual Test-time Adaptation

- **作者/出处**：Jinlong Li et al.，2025 arXiv 预印本；本文不据标题推断会议归属。
- **来源**：[论文页面](https://arxiv.org/abs/2506.19022)；[正文](https://arxiv.org/html/2506.19022v1)。
- **更新对象**：冻结原权重，训练低秩增量 $W=W_0+BA$；对增量使用软正交正则。正文式 (4) 写作

$$
\mathcal L_{\mathrm{orth}}=\left\|(BA)^\top(BA)-I\right\|_2,
$$

并说明可用 l2 loss 实现；另配合遮挡增强与 EMA teacher-student 适应。

- **为何相关**：直接将低秩、正交约束与 CTTA 结合，实验包括语义分割。
- **重要边界**：它**不是** $W=RW_0$ 的硬正交重参数化，也不保证 $W$ 的奇异值不变。若 $BA\in\mathbb R^{d\times k}$ 且秩 $r<k$，则 $(BA)^\top BA$ 不可能等于 $I_k$；因此该正则不能被解释为一定可精确满足的列正交约束。
- **实验设置提醒**：表中的 `*` 变体使用额外的数据合成 warmup；与没有该准备阶段的方法比较时应分开报告。
- **优先核对**：第 3.2 节及式 (3)–(4)、第 4 节表注。

### [9] BOLT：Basis-Oriented Low-rank Transfer for Few-Shot and Test-Time Adaptation

- **作者/出处**：Junghwan Park et al.，2025 arXiv 预印本。
- **来源**：[论文页面](https://arxiv.org/abs/2512.02441)；[正文](https://arxiv.org/html/2512.02441v1)。
- **更新对象**：对多个已有微调模型的 task vectors 做 SVD，收集并正交化谱方向，得到每层固定基。新任务只学习对角系数，概括为

$$
\Delta W=\bar U\operatorname{diag}(a)\bar V^\top.
$$

- **关键区别**：分解对象是**已有任务的权重差**，不一定是当前原权重本身；固定的是迁移得到的谱基。
- **TTA 条件**：第 5.4 节明确使用无标签、**可访问完整目标 split、离线多轮适应**的设置，并使用弱强增强与伪标签一致性；不是严格逐样本在线 TTA。离线阶段还需要多个已微调源任务模型。
- **为何相关**：给出“先构造有意义的谱子空间，再只训练少量坐标”的完整路线；信息条件比只使用一个 checkpoint 更强。

### [10] TTAwPCA：Test-Time Adaptation with Principal Component Analysis

- **作者/出处**：Thomas Cordier et al.，2022 arXiv 预印本。
- **来源**：[论文页面](https://arxiv.org/abs/2209.05779)；[正文](https://arxiv.org/html/2209.05779v1)。
- **更新对象**：对某层的**源域输出特征**预先拟合 PCA；测试时学习基于谱信息的滤波器，再逆变换还原特征。原模型训练得到的参数保持冻结。
- **为何相关**：很早就在 TTA 中使用“固定谱基、低维滤波”限制适应。
- **边界**：它不分解并更新权重的 $U,V,\Sigma$；需要预先拟合 PCA，不能直接假定适用于完全没有源数据或离线统计的现成 checkpoint。

## 5. 相关但不属于 TTA 的 SVD 微调工作

### [11] SVFT：Parameter-Efficient Fine-Tuning with Singular Vectors

- **作者/出处**：Vijay Lingam et al.，NeurIPS 2024。
- **来源**：[论文页面](https://arxiv.org/abs/2405.19597)；[正文](https://arxiv.org/html/2405.19597v1)。
- **参数化**：$W=W_0+U_0MV_0^\top$，固定 $U_0,V_0$，只训练具有指定稀疏模式的 $M$。
- **为何值得精读**：对角 $M$ 是沿原奇异方向调尺度；带状或其他非对角 $M$ 引入跨方向耦合，可以逐渐放松“只改谱幅值”的限制。
- **容易误读处**：标题中的 “with Singular Vectors” **不表示直接训练 $U,V$**。非对角 $M$ 使中心矩阵不再对角，因此固定的 $U_0,V_0$ 一般也不再是适应后权重的真实奇异向量；不能把所有 SVFT 变体统称为“只更新奇异值”。
- **优先核对**：第 3.1 节、式 (1) 及 Plain/Banded/Random/Top-k 的区别。

### [12] SVDiff：Compact Parameter Space for Diffusion Fine-Tuning

- **作者/出处**：Ligong Han et al.，ICCV 2023。
- **来源**：[论文页面](https://arxiv.org/abs/2303.11305)；[CVF 正式页面](https://openaccess.thecvf.com/content/ICCV2023/html/Han_SVDiff_Compact_Parameter_Space_for_Diffusion_Fine-Tuning_ICCV_2023_paper.html)。
- **参数化**：分解预训练权重，冻结奇异向量，学习奇异值增量；使用非负处理的谱偏移形式，例如 $\Sigma_\delta=\operatorname{diag}(\operatorname{ReLU}(\sigma+\delta))$。
- **关系**：为“固定方向、只调强度”提供清晰技术先例，与 IMSE 可对照阅读。
- **边界**：原任务是扩散模型个性化，所用训练信号与无标签 TTA 不同。

### [13] SODA：Spectral Orthogonal Decomposition Adaptation for Diffusion Models

- **作者/出处**：Xinxi Zhang et al.，WACV 2025；arXiv 初稿 2024。
- **来源**：[CVF 正式页面](https://openaccess.thecvf.com/content/WACV2025/html/Zhang_SODA_Spectral_Orthogonal_Decomposition_Adaptation_for_Diffusion_Models_WACV_2025_paper.html)；[arXiv](https://arxiv.org/abs/2405.21050)；[初稿正文](https://arxiv.org/html/2405.21050v1)。arXiv 初稿标题为 *SODA: Spectrum-Aware Parameter-Efficient Fine-Tuning for Diffusion Models*，属于同一工作，不重复计数。
- **机制**：分别适应谱分量与正交基；利用 Kronecker 结构和 Stiefel 优化器降低正交方向优化的参数开销，并讨论 SVD、LQ/QR 两种分解。
- **关系**：为“谱幅值与谱方向分开控制”的设计提供直接参考，尤其适合做固定谱/固定方向/二者都可变的消融。
- **边界**：默认方法同时允许谱变化，**不是严格固定 $\Sigma$ 的论文**；其 SVD 形式也不应未经核对就概括为对称地自由训练全部 $U,V$。

### [14] PiSSA：Principal Singular Values and Singular Vectors Adaptation of Large Language Models

- **作者/出处**：Fanxu Meng, Zhaohui Wang, Muhan Zhang，NeurIPS 2024。
- **来源**：[论文页面](https://arxiv.org/abs/2404.02948)；[代码](https://github.com/GraphPKU/PiSSA)。
- **机制**：用原权重的主奇异分量初始化低秩因子，将剩余分量放入冻结残差：$W=W_{\mathrm{res}}+BA$。训练的是低秩因子。
- **关系**：代表“保留残差、优先适应主要谱分量”的路线。
- **边界**：普通因子更新不保持初始奇异值或奇异向量不变；SVD 初始化也不等于训练全过程都处于固定原谱子空间。

### [15] SoMA：Singular Value Decomposed Minor Components Adaptation for Domain Generalizable Representation Learning

- **作者/出处**：Seokju Yun et al.，CVPR 2025；arXiv 初稿 2024。
- **来源**：[CVF 正式页面](https://openaccess.thecvf.com/content/CVPR2025/html/Yun_SoMA_Singular_Value_Decomposed_Minor_Components_Adaptation_for_Domain_Generalizable_CVPR_2025_paper.html)；[arXiv](https://arxiv.org/abs/2412.04077)。
- **机制**：与 PiSSA 选择主分量不同，用较小奇异值对应的分量初始化适配器，冻结剩余权重；进一步冻结部分早期 block，配合退火 weight decay。
- **关系**：与“保护通用方向、把适应放在有限谱分量中”的动机很近，且原问题就是域泛化。
- **边界**：**DG 是训练时借助源域监督获得泛化能力，不是测试时无标签适应**。训练低秩因子也不严格保证始终停留在初始化的 minor 子空间，更不固定全部奇异值。

### [16] SORSA：Singular Values and Orthonormal Regularized Singular Vectors Adaptation of Large Language Models

- **作者/出处**：Yang Cao, Zhao Song，2024 初稿；本文核对 2025 年 v6 预印本。
- **来源**：[论文页面](https://arxiv.org/abs/2409.00055)；[v6 正文](https://arxiv.org/html/2409.00055v6)。
- **机制**：$W=W_r+U_p\operatorname{diag}(s_p)V_p^\top$，冻结残差，训练主奇异分量，并对 $U_p,V_p$ 加正交归一正则。
- **关系**：适合理解“显式拆分 $U,\Sigma,V$ 后如何优化并约束”的实现。
- **边界**：奇异值也是可训练变量；正交性通过软正则鼓励，不是严格保谱。不能仅看到 “Orthonormal Regularized” 就将其归为固定 $\Sigma$。

## 6. 更广义的 TTA 参数约束：建议保留的基础对照

| 编号 | 论文与来源 | 受限更新机制 | 与本问题的关系 |
| --- | --- | --- | --- |
| [17] | **Tent: Fully Test-time Adaptation by Entropy Minimization**，Dequan Wang et al.，ICLR 2021；[论文](https://arxiv.org/abs/2006.10726) | 更新归一化统计，并优化通道 affine 参数，冻结大量其他参数 | TTA 中限制可训练参数集的经典起点；不涉及权重 SVD |
| [18] | **Efficient Test-Time Model Adaptation without Forgetting（EATA）**，Shuaicheng Niu et al.，ICML 2022；[论文](https://arxiv.org/abs/2204.02610) | 可靠/非冗余样本选择，加 Fisher 加权的源参数锚定正则；主要更新归一化参数 | 直接限制重要参数漂移。软正则不等于硬冻结；其 Fisher 估计需要参考样本及伪标签，实验包括小量 ID 样本的准备，需按协议核对 |
| [19] | **A Layer Selection Approach to Test Time Adaptation（GALA）**，Sabyasachi Sahoo et al.，AAAI 2025；[论文](https://arxiv.org/abs/2404.03784) | 利用更新/梯度方向的一致性选择更适合适应的层，也可筛选样本 | 约束“哪些参数矩阵可以动”，与矩阵内部谱约束互补 |
| [20] | **Test-Time Prompt Tuning for Zero-Shot Generalization in Vision-Language Models（TPT）**，Manli Shu et al.，NeurIPS 2022；[论文](https://arxiv.org/abs/2209.07511) | 固定 CLIP 主干，针对单个测试样本的增强视图，只优化文本 prompt 上下文 | 对现有 CLIP/TPT 实验很有用：比较 prompt 参数化和权重方向参数化时，应控制每样本重置、增强与适应步数 |

EATA 的代表性约束可概括为

$$
\mathcal L_{\mathrm{TTA}}(\theta)
+\lambda\sum_iF_i(\theta_i-\theta_{0,i})^2.
$$

它提供的是重要性加权的软漂移限制，不保证某个矩阵的谱严格固定，也不保证每个被约束参数都完全不变。

## 7. 容易因“SVD / singular value”关键词误收的工作

**Singular Value Penalization and Semantic Data Augmentation for Fully Test-Time Adaptation**，Houcheng Su et al.，2023；[论文](https://arxiv.org/abs/2312.08378)，[正文](https://arxiv.org/html/2312.08378v1)。

这篇对**预测结果矩阵的奇异值**构造目标，鼓励置信性与类别多样性，并引入语义增强。它属于 TTA 的谱方法，但不是对权重 $W$ 做 SVD 后冻结某些因子，也不意味着参数矩阵的奇异值受到硬约束。建议只作为输出层谱正则背景，单列于上述 20 篇主要文献之外。

同理，应始终标明所分解的是 **权重矩阵、权重增量、参数梯度矩阵、特征矩阵，还是预测矩阵**；这些谱信息不能直接互换。

## 8. 对“固定 $\Sigma$、只更新 $U,V$”这一研究想法的具体判断

### 8.1 已有工作覆盖了什么？

- **参数化本身**：POET/Pion 已明确覆盖双侧变换保谱；OFT/BOFT 覆盖单侧及结构化旋转。
- **测试时谱适应**：IMSE 已覆盖权重 SVD 的受限适应，但固定方向、更新幅值。
- **测试时子空间约束**：LCoTTA/GOLD 已覆盖梯度与特征的低维方向限制。
- **软正交 + 低秩 CTTA**：OoPk 已覆盖相邻组合，但不是权重固定谱。

因此，“把权重 SVD 后只训练部分变量”作为宽泛创新点已经较拥挤。更具体的问题是：**无标签代理损失下，固定谱是否比固定方向更能保留任务信息；什么偏移适合旋转适应，什么时候必须允许谱幅值改变？**

### 8.2 为什么它仍可能值得做？

固定谱会保留每层的谱范数、Frobenius 范数和秩，使模型主要通过改变输入/输出方向适应。若某种分布变化主要表现为表示方向错位，这是一种有意义的归纳偏置。

但以下判断不能自动成立：

1. **保谱不等于保功能或保语义。** 非线性激活、其他固定层与分类头仍依赖方向；同样的奇异值可以对应完全不同的预测函数。双侧旋转通常也不保持每个神经元的范数和所有成对角度，不能直接套用单侧 OFT 的全部几何性质。
2. **固定谱不等于更新很小。** 大角度旋转可能造成大漂移，所以仍需要限制旋转范围、步数或实际权重偏移。COFT 的思路可用于构造近邻约束。
3. **只旋转未必足够。** 如果目标偏移需要改变各方向增益，固定谱会损失适应能力；IMSE/SVDiff 是相反假设下的必要比较对象。
4. **保谱不自动省参数。** 完整 $U,V$ 或完整左右旋转可能比直接训练 $W$ 还昂贵；需要分块、butterfly、Kronecker 或少量旋转平面等结构化设计。
5. **权重谱不等于 loss landscape 的谱。** $W$ 的奇异值与 Hessian 的特征值属于不同对象，不能直接把固定 $\Sigma(W)$ 解释为固定曲率或维持平坦极小值。
6. **代理损失下降不等于真实任务改善。** 即便严格满足谱约束，仍需解决无标签信号是否把模型推向正确方向的问题。

### 8.3 最小但有解释力的实验对照

下表是基于文献的研究建议，不是任何单篇论文的已有结论。建议统一目标函数、数据顺序、增强、重置协议和适应步数，并同时报告参数量与时间；完整 IMSE 等方法可另外作为端到端对照，避免把损失改动与参数化收益混在一起。

| 对照 | 参数化/更新方式 | 希望区分的问题 |
| --- | --- | --- |
| 冻结基线 | $W=W_0$ | 适应本身是否带来收益 |
| 归一化或 prompt 基线 | Tent 风格 / 当前 TPT | 谱约束是否优于已有小参数适应 |
| 只改谱 | $U_0\operatorname{diag}(s)V_0^\top$ | 幅值适应是否已足够 |
| 只改一侧方向 | $R_LW_0$ 或 $W_0R_R^\top$ | 双侧旋转是否必要 |
| 双侧固定谱 | $R_LW_0R_R^\top$ | 核心固定谱假设是否有效 |
| 稀疏谱坐标更新 | $W_0+U_0MV_0^\top$ | 是否需要跨方向耦合但无需严格保谱 |
| 相近参数预算的低秩增量 | $W_0+BA$ | 收益来自保谱结构，还是来自参数预算 |
| 梯度子空间投影 | LCoTTA 风格 | 相比从权重选方向，从测试梯度选方向是否更有效 |

推荐至少记录：目标域任务准确率/错误率、代理损失、源域或干净集性能、每层奇异值相对偏差、$\|W_t-W_0\|_F/\|W_0\|_F$、正交残差、特征/预测坍缩指标、显存与单步时延。

若使用目标标签分析梯度对齐或真实损失，应明确这些标签**只用于事后诊断**，不能用来决定测试时更新、早停或调参。TPT 的单样本重置设置与持续在线更新也应分开评价。

### 8.4 两个实现细节会影响实验结论

**第一，保留预训练起点。** 若使用截断 SVD，应保存固定残差，否则初始化就改变了模型。但“旋转一个低秩分量 + 加回不动的残差”通常**不能保证总权重谱不变**，除非同时维持两部分所需的正交结构；不能将其当作双侧整体旋转的等价省参数版本。

**第二，检查真实谱而不是变量名。** 用优化后的完整 $W_t$ 重新计算奇异值，才能验证固定谱；只检查 `Sigma.requires_grad=False` 不足以证明保谱。对大矩阵可在离线诊断时核对，避免把频繁 SVD 开销计入在线算法却未公平比较。

## 9. 阅读优先级与研究定位

### 第一组：最少六篇，先建立机制地图

1. **OFT/COFT [3]**：理解硬正交约束、单侧旋转和近邻限制。
2. **POET [1]**：确认双侧旋转与固定谱的直接先例。
3. **Pion [2]**：看如何将固定谱转化为直接优化器。
4. **IMSE [5]**：阅读 TTA 中固定方向、调谱幅值的最直接对照。
5. **LCoTTA [6]**：阅读 TTA 中由梯度统计选更新子空间的先例。
6. **SVFT [11]**：阅读固定谱基下，如何以少量非对角系数放松表达能力。

### 第二组：根据研究侧重点补读

- **在线成本和参数效率**：BOFT [4]、GOLD [7]。
- **CTTA、LoRA、遗忘**：OoPk [8]、EATA [18]。
- **谱幅值与方向的联合优化**：SODA [13]、SORSA [16]。
- **哪些谱成分应该保留**：PiSSA [14]、SoMA [15]。
- **允许离线模型库或源统计**：BOLT [9]、TTAwPCA [10]。
- **与现有实验接轨**：Tent [17]、GALA [19]、TPT [20]。

一个较准确的研究定位是：**研究固定权重奇异值的结构化方向适应在无标签 TTA 中何时有效，并比较其与谱幅值适应、梯度子空间投影的稳定性及适应能力。** 不宜将“固定谱双侧正交变换”本身宣称为首次提出。

## 10. 检索与证据说明

使用的主要检索词组包括：

- `test-time adaptation singular / singular value decomposition / spectral`
- `test-time adaptation orthogonal / low-rank / subspace`
- `fixed singular values adaptation`
- `fine-tuning singular vectors`
- `orthogonal finetuning singular values`
- `spectrum-preserving optimizer / orthogonal equivalence transformation`

发现线索使用学术索引，机制判断回到原论文。部分通用搜索入口不可用，因此本稿不构成系统综述或穷尽检索。

**机制核对依据**：POET/LCoTTA 使用 NeurIPS 正式全文；Pion、IMSE、OFT、BOFT、GOLD、OoPk、BOLT、TTAwPCA、SVFT、SODA、SoMA、SORSA 主要检查了方法正文；其余基础论文核对论文页面，并对 EATA/SVDiff 补查方法描述。会议年份与 arXiv 初稿年份分开标注；Pion 的会议归属按其 arXiv v2 作者注释标注，未冒充正式 proceedings 核验。

本文重点核对**被分解的矩阵、可训练变量、硬/软约束及适应协议**，没有复现各方法的性能，因此不跨论文拼接数值排名。文中的等价推导、风险判断和实验建议均为本稿分析，与论文自身结论作了区分。
