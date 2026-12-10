# Test-Time Adaptation 中的 Energy 文献：无源数据场景

**整理日期：2026-12-08｜修订版本：v4｜核心清单：7 篇。**

本文聚焦：**测试时只有已经训练好的任务模型和无标签目标数据，无法取得源域数据。** 每篇说明 energy 如何定义、怎样用于适应、更新什么，以及参考信息从哪里获得。优先覆盖 CVPR、ICLR、NeurIPS 等顶会及相关期刊。

本文所有条目采用相同的可用条件：**不读取源样本，不依赖源样本／源特征回放，不要求现在回到源域额外训练专用 energy 网络。** 常规任务模型已经保存的分类器权重、BN 统计可以使用；测试流自身构建的缓存也可以使用。模型需具备论文对应的输入、输出与结构，例如视频模型、音视频模型或 BN 层，并非每种方法都适用于任意 checkpoint。

**推荐先读 TEA（CVPR 2024）、AEA（ICLR 2025）、ReTTA（NeurIPS 2025 Spotlight）。** 它们分别代表对比散度、无源能量对齐、energy score matching 三条最直接的路线。

本文仅收录下列 **7 篇已核对方法正文及无源访问条件的 TTA 论文**，逐篇解释 energy 的具体用途。同一工作的预印本与正式版合并统计。

## 1. 核心论文总览

| 编号 | 论文／方法 | 发表信息 | Energy 的作用 | 测试时更新什么 | 参考／缓存的来源 |
| --- | --- | --- | --- | --- | --- |
| P1 | **TEA: Test-time Energy Adaptation** | **CVPR 2024** | 分类器自由能＋对比散度，适配输入边缘分布 | 归一化层参数 | 当前模型在线合成负样本 |
| P2 | **Adaptive Energy Alignment for Accelerating Test-Time Adaptation（AEA）** | **ICLR 2025** | Energy 幅度对齐＋logit 方向约束 | 主要为 BN 参数 | 当前目标 batch＋分类器权重 |
| P3 | **Rethinking Entropy in Test-Time Adaptation: The Missing Piece from Energy Duality（ReTTA）** | **NeurIPS 2025，Spotlight** | Sliced score matching＋entropy＋类别收敛 | BN／GN／LN 的 affine 参数 | 当前测试输入及其导数 |
| P4 | **MITA: Bridging the Gap between Model and Data for Test-time Adaptation** | arXiv 2024，正式录用未核实 | 模型 energy 适应＋输入 energy 适应 | 模型与测试输入 | 在线合成样本＋当前目标样本 |
| P5 | **Energy-guided test-time adaptation for data shifts in multi-modal perception（Eng2TTA）** | The Visual Computer 2025 | batch 平均类别概率的 energy，平滑类别分布 | 局部编码器参数＋目标缓存 | 测试流高置信特征 |
| P6 | **Test-Time Adaptation with Online Personalized Energy-Based Cache for Fine-Grained Video Expression Recognition（EB-CaP）** | arXiv 2026，正式录用未核实 | 类条件表示采样，生成个性化原型缓存 | 采样表示与缓存；识别模型冻结 | 当前目标视频＋类文本向量 |
| P7 | **Calibration-Free EEG-based Driver Drowsiness Detection with Online Test-Time Adaptation** | arXiv 2025，正式录用未核实 | 双边 energy 正则＋记忆库管理 | BN affine 参数＋目标原型 | 目标 EEG／增广＋已有模型参数 |

**范围说明。** 这里的“核心”指 energy 实际参与无源测试适应，既包括 EBM 分布学习，也包括明确以 energy 命名和构造的优化／采样／记忆机制；不表示七篇使用同一种 energy。P1–P3 是通用分类 energy-TTA 的优先引用对象，P5–P7 的任务和定义更具体。

## 2. 无源条件下，Energy 与参考信息如何得到

### 2.1 分类器自由能

给定 logits $z_\theta(x)\in\mathbb R^K$，常见自由能是

$$
E_{\theta,T}(x)=-T\log\sum_{k=1}^{K}\exp\big(z_{\theta,k}(x)/T\big),\qquad T>0.
$$

它直接来自已有模型对当前输入的前向计算，**计算 energy 本身不需要源数据**。若在输入空间定义可归一化的 EBM，则

$$
p_{\theta,T}(x)=\frac{\exp[-E_{\theta,T}(x)/T]}{Z_{\theta,T}}.
$$

$Z_{\theta,T}$ 是输入空间的配分函数。下文省略温度时默认 $T=1$。TEA、AEA、ReTTA、MITA 主要沿这条分类器自由能路线展开。

### 2.2 无源数据不等于没有参照

| 所需信息 | 无源获得方式 | 代表方法 |
| --- | --- | --- |
| 负样本 | 从当前模型能量分布在线近似生成 | TEA、MITA |
| Source-like 能量水平 | 选择当前目标 batch 的低能量子集 | AEA |
| 类别方向参照 | 利用预训练分类器的权重几何 | AEA |
| 分布局部几何 | 计算测试输入上的 $-\nabla_xE_\theta(x)$ | ReTTA |
| 类条件原型 | 从当前视频表示初始化，按类文本 energy 采样 | EB-CaP |
| 记忆库 | 只存储已经看到的目标样本及其伪标签 | Eng2TTA、EEG TTA、EB-CaP |

判断一个 cache／buffer 是否符合要求，应查它的**内容来源**。目标缓存、合成样本缓存与源样本回放的访问条件不同。

### 2.3 Energy 下降与分类改善需要分开理解

对所有 logits 加同一个偏移 $c$，有

$$
\operatorname{softmax}((z+c\mathbf1)/T)=\operatorname{softmax}(z/T),\qquad
H'=H,\quad\hat y'=\hat y,\quad E_T'=E_T-c.
$$

所以 energy 可以下降，而类别概率、熵和预测结果完全不变。文献中真正需要比较的是**适应目标与约束**：TEA 的负相、AEA 的目标参照与方向、ReTTA 的 score matching 与类别项，不能统一简化成 `loss = energy.mean()`。

## 3. 核心论文逐篇说明

### P1. TEA: Test-time Energy Adaptation

**Yige Yuan et al.｜CVPR 2024，pp. 23901–23911｜预印本首发 2023。**

[正式论文页](https://openaccess.thecvf.com/content/CVPR2024/html/Yuan_TEA_Test-time_Energy_Adaptation_CVPR_2024_paper.html) · [arXiv](https://arxiv.org/abs/2311.14402) · [代码](https://github.com/yuanyige/tea)

**概括。** 把已有判别分类器重新解释为 EBM，测试时利用无标签输入适配模型的边缘分布 $p_\theta(x)$。它补充了仅优化 $p_\theta(y\mid x)$ 置信度的 entropy minimization 路线。

**如何利用 energy。** 使用

$$
E_\theta(x)=-\log\sum_k\exp z_{\theta,k}(x).
$$

最大化测试输入的边缘似然，梯度包含目标样本项和模型样本项：

$$
\nabla_\theta\log p_\theta(x_t)
=\mathbb E_{\tilde x\sim p_\theta}\big[\nabla_\theta E_\theta(\tilde x)\big]
-\nabla_\theta E_\theta(x_t).
$$

TEA 用 SGLD 从当前模型近似生成 $\tilde x$，再进行 contrastive divergence。模型更新的作用是：**降低真实目标输入的 energy，升高合成负样本的 energy**。以采样结果作为负相时，可将参数更新理解为最小化 $E_\theta(x_t)-E_\theta(\tilde x)$；不能遗漏负样本项。

负相的意义是避免模型只把所有输入的能量一同压低。SGLD 则通过输入梯度和随机噪声探索当前模型分布，带来额外测试计算和近似误差。

**更新对象与无源条件。** 大部分模型参数冻结，主要调整归一化层。论文明确无需访问训练数据或训练过程；算法中的负样本从噪声分布初始化并在线生成，不是源域图像。已有分类器不需要额外的源域 energy 训练。

**实验与阅读价值。** 包括 CIFAR-10-C、CIFAR-100-C、TinyImageNet-C 等 corruption 适应。是理解“classifier-as-EBM 如何用于 TTA”的关键参考。研究更低成本的 energy-TTA 时，应重点比较采样成本与负相是否被合理替代。

**证据定位：【正文】** §3.1–3.3，Eq. (4)–(8)、Algorithm 1；无源声明见引言及方法总览。

### P2. Adaptive Energy Alignment for Accelerating Test-Time Adaptation（AEA）

**Wonjeong Choi et al.｜ICLR 2025。**

[正式论文页](https://proceedings.iclr.cc/paper_files/paper/2025/hash/36636f1009939960aa2f9e28d28c8a7d-Abstract-Conference.html) · [全文](https://proceedings.iclr.cc/paper_files/paper/2025/file/36636f1009939960aa2f9e28d28c8a7d-Paper-Conference.pdf) · [代码](https://github.com/wonjeongchoi/AEA)

**概括。** 研究在线 TTA 的早期适应速度。作者认为只做熵最小化，难以充分控制目标样本的能量水平；只降低能量，又缺少类别结构方向。因此同时处理**能量幅度与 logit 方向**。

**如何利用 energy。** 在 $T=1$ 时，熵可以写为

$$
H(p_\theta(\cdot\mid x))
=\sum_kp_\theta(k\mid x)E_\theta(x,k)-E_\theta(x),
\qquad E_\theta(x,k)=-z_{\theta,k}(x).
$$

AEA 在 EM 之外增加两个机制：

1. **Source-Free Energy Alignment（SFEA）。** 当前 batch 中低 energy 的目标样本被视为 source-like 子集 $\widehat B$，其平均能量作为参考：

$$
\widehat E_s=\frac1{|\widehat B|}\sum_{i\in\widehat B}E_\theta(x_i),\qquad
\mathcal L_{\rm SFEA}(x)=\operatorname{softplus}\big(E_\theta(x)-\widehat E_s\big).
$$

能量高于该参照越多，受到的惩罚越强。这里的“源参照”是**从目标样本估计的代理**，不是测试时计算真实源能量。

2. **Logit Cosine Similarity（LCS）。** 以分类器权重列 $W_{\hat y}$ 代替不可获得的同类源特征，构造虚拟源 logit $W^\top W_{\hat y}$。使可靠目标样本的 logit 向这一方向对齐，保留类别间关系。

两者与 EM 组合，不需要 TEA 式 SGLD 生成负样本。相较单纯能量下降，AEA 明确引入了目标参照和类别方向约束。

**更新对象与无源条件。** 主实验主要更新特征提取器的 BN 参数、冻结分类器。§3.1 明确是顺序到来的无标签目标 batch，源数据不可用；§3.3 进一步强调不使用源样本或源统计来估计参照。论文中源／目标样本的可视化属于分析，不是在线算法输入。

**实验与阅读价值。** 评估 CIFAR-10-C、CIFAR-100-C、TinyImageNet-C，并分析早期 batch 的适应速度。它最直接回答“看不到源域，如何谈 energy alignment”。局限是低 energy 的目标样本未必真的正确或接近源域，参照估计依赖可靠性假设。

**证据定位：【正文】** §3.1；§3.2 Eq. (2)；§3.3 Eq. (3)–(4)；§3.4 Eq. (5)–(6)；更新参数见实验设置与附录。

### P3. Rethinking Entropy in Test-Time Adaptation: The Missing Piece from Energy Duality（ReTTA）

**Mincheol Park, Heeji Won, Won Woo Ro, Suhyun Kim｜NeurIPS 2025，Spotlight。**

[正式论文页](https://proceedings.neurips.cc/paper_files/paper/2025/hash/435422305988b73c6cc00bcb29ba2531-Abstract-Conference.html) · [全文](https://proceedings.neurips.cc/paper_files/paper/2025/file/435422305988b73c6cc00bcb29ba2531-Paper-Conference.pdf) · [Spotlight 页面](https://neurips.cc/virtual/2025/poster/119386) · [OpenReview](https://openreview.net/forum?id=BKYFAutCDZ)

**概括。** 从 energy–entropy 关系重新分析熵最小化，认为条件预测置信度不能完全代表对输入边缘分布的适配。方法将能量分布适应、熵和伪标签判别目标结合，并自动平衡梯度。

**如何利用 energy。** 由负 logsumexp 构造 $E_\theta(x)$，利用输入空间的 score：

$$
s_\theta(x)=\nabla_x\log p_\theta(x)=-\nabla_xE_\theta(x).
$$

输入梯度中配分函数消失，因此可以通过 score matching 适配分布，而无需显式采样模型负样本。论文采用 **Sliced Score Matching（SSM）**，沿随机方向比较 score，避免显式计算完整 Hessian 的迹。

整体目标为

$$
\mathcal L_{\rm ReTTA}
=\mathcal L_{\rm EM}+\lambda_1\mathcal L_{\rm SSM}
+\lambda_2\mathcal L_{\rm TCC}.
$$

TCC 是将当前最可能类别作为目标的交叉熵，用于增强类别收敛。$\lambda_1$ 通过 EM 与 SSM 的多目标梯度平衡自适应调整，避免将能量项的权重固定为同一数值。

**更新对象与无源条件。** 只访问测试输入和模型；不读取源样本，不需要专用源域 energy 预训练。更新 ResNet 中 BN／GN、ViT 中 LN 的 affine 参数。主实验采用每个测试样本只观察并更新一次的 one-shot TTA。

**实验与阅读价值。** 在 ImageNet-C、多种归一化骨干及包括 label shift 在内的设置评估。适合研究 energy 与 entropy 的互补性、优化方向和梯度冲突。SSM 免去 MCMC，但仍涉及输入导数和方向性高阶导数；其 energy–entropy bands 分析也依赖指定 logit 结构，不能作为任意预测上的普遍恒等关系。

**证据定位：【正文】** §2 无源设定；§3 分析；§4.1 Eq. (11)–(15)；§4.2 TCC；§4.3 Eq. (17)–(18)；§5 更新参数与实验协议。

### P4. MITA: Bridging the Gap between Model and Data for Test-time Adaptation

**Yige Yuan et al.｜arXiv:2410.09398，2024。仅核实到预印本。**

[arXiv／全文](https://arxiv.org/abs/2410.09398)

**概括。** 面向含离群样本或混合分布的测试 batch，仅让模型适应整批统计可能损害个别样本。MITA 提出 Meet-In-The-Middle：模型向目标数据移动，同时让每个目标输入向模型更能处理的区域移动。

**如何利用 energy。** 同一分类器能量用于两个方向：

- **Model adaptation：**沿 TEA 路线，用 contrastive divergence 适配模型分布，降低目标输入能量并与在线生成样本形成对比。
- **Data adaptation：**利用更新后能量的输入梯度，通过 Langevin dynamics 修正每个测试输入。优化变量从 $\theta$ 换为 $x$，使目标输入更接近当前模型支持的区域。

两部分共享 energy 解释，但不能视为同一个参数更新步骤。模型侧照顾 batch 分布，输入侧处理单个样本的偏离。

**更新对象与无源条件。** 同时更新模型适应参数与测试输入；不需要源数据或源训练过程。负样本在线生成，输入修正从当前目标样本出发，没有源样本回放。

**实验与阅读价值。** 论文分别评估 Outlier、Mixture、Pure 三类测试场景。若研究模型／prompt 更新与输入／视图更新的组合，这是直接先例。输入能量下降本身不保证语义保持，需要结合其实际迭代与评估协议判断。

**证据定位：【正文】** 引言对无源条件的说明；方法中的 energy model construction、model adaptation 与 data adaptation。

### P5. Energy-guided test-time adaptation for data shifts in multi-modal perception（Eng2TTA）

**Yun Pei et al.｜The Visual Computer 41, 6533–6546，2025。**

[出版社全文](https://link.springer.com/article/10.1007/s00371-025-03952-3) · [DOI](https://doi.org/10.1007/s00371-025-03952-3)

**概括。** 面向音视频多模态输入受噪声、传感器退化等影响的测试偏移。先用 energy-guided loss 更新局部参数，再以测试记忆库修正低置信预测。

**如何利用 energy。** 其定义与 TEA 的样本自由能明显不同。先对当前 batch 的类别概率求平均：

$$
\bar p_c=\frac1B\sum_{b=1}^{B}\operatorname{softmax}(z_b)_c,
$$

再最小化

$$
\mathcal L_{\rm energy}=\log\sum_{c=1}^{C}\exp(\bar p_c).
$$

这是**平均类别概率上的正 logsumexp**。在类别概率和固定时，它倾向更均衡的 batch 类别分布，以抑制少数高置信伪标签主导适应。它不等于对每个目标样本最小化负 logsumexp，也不需要 EBM 负样本生成。

另一阶段维护每类高置信目标特征；对低置信输入，通过特征相似度查询缓存、融合类别证据。Energy 主要参与第一阶段参数更新，缓存主要服务第二阶段预测修正。

**更新对象与无源条件。** 在 CAV-MAE 音视频模型上更新局部编码器参数；缓存来自测试流本身。没有专用源域 energy 网络训练，也没有源样本／源特征预填充要求。

**实验与阅读价值。** 关注模态单独或同时损坏时的多模态感知。适合借鉴“batch 分布平滑＋目标缓存”，但其类别均衡倾向在真实类别比例严重不均衡时需要单独评估。不能把它与 TEA 的自由能损失作为同一公式比较。

**证据定位：【正文】** 出版社摘要；§3.2 energy-guided local parameter optimization；§3.3–3.4 记忆库与预测修正。

### P6. Test-Time Adaptation with Online Personalized Energy-Based Cache for Fine-Grained Video Expression Recognition（EB-CaP）

**Masoumeh Sharafi et al.｜arXiv:2608.06467，2026。正式录用未核实。**

[arXiv／全文](https://arxiv.org/abs/2608.06467) · [代码](https://github.com/MasoumehSharafi/EB-CaP)

**概括。** 面向视频表情识别的跨个体偏移。目标缓存容易冷启动、缺少类别或积累错误伪标签；该方法用 EBM 从当前目标视频生成个性化类别原型，再与在线目标缓存结合。

**如何利用 energy。** 用归一化视频表示 $z$ 与类文本表示 $e_c$ 定义兼容性能量：

$$
E(z,c)=-z^\top e_c.
$$

对每个类别，采样链从**当前目标视频表示**初始化，沿类别条件 energy 的负梯度加噪声更新，并进行 $\ell_2$ 归一化。生成表示放入 personalized sampled cache。方法另外维护可靠目标表示的正缓存与不确定目标表示的负缓存，通过 entropy gate 和 diversity gate 控制更新。

最终融合 CLIP、采样缓存、正缓存与负缓存的分数。Energy 在这里是**表示空间采样的势函数**，不是直接训练 CLIP 参数的 loss。

**更新对象与无源条件。** 识别模型冻结；梯度只用于采样表示，缓存在线更新。明确不保留源样本、源标签或源原型。需要已有的视频任务模型及其时序编码器；时序编码器属于部署前已经训练好的任务模型，不能将该方法直接等同于任意零样本图像 CLIP 的插件。

**实验与阅读价值。** 在 BioVid、StressID、BAH 视频任务评估。是 energy 与 CLIP／cache TTA 的直接交叉点。没有模型参数更新不代表无梯度：类条件表示采样仍有迭代计算。

**证据定位：【正文】** Personalized Sampled Cache 的 Eq. (1)–(2)；Online TTA per User Video；Cache Retrieval and Final Prediction。

### P7. Calibration-Free EEG-based Driver Drowsiness Detection with Online Test-Time Adaptation

**Geun-Deok Jang, Dong-Kyun Han, Seo-Hyeon Park, Seong-Whan Lee｜arXiv:2511.22030，2025。** arXiv 标注投稿 IEEE Transactions on Human-Machine Systems，不能据此认定录用。

[arXiv／全文与状态](https://arxiv.org/abs/2511.22030)

**概括。** 面向 EEG 驾驶疲劳检测的跨被试偏移，以流式目标信号更新 BN affine 参数和类别原型，减少新被试的有标签校准需求。

**如何利用 energy。** 有两处明确机制：

1. **Energy-bounded regularization。** 在 EM 之外，对原目标样本施加 ID 上界约束，对模拟偏移的增广目标样本施加 OOD 下界约束，形成双边 margin 正则。总目标结合 entropy 与 energy 项。
2. **记忆库管理。** 使用负 energy 与样本存留时间构造淘汰分数，使在线记忆库随输入流变化；原型再由目标记忆库更新。

论文 Eq. (5) 的温度写法为

$$
E(x;f;\tau)=-\log\sum_k\exp\big(f_k(x)/\tau^2\big),
$$

其中 energy-bounded loss 使用 $\tau=1$。这一写法与常见的 $-T\log\sum\exp(z/T)$ 温度约定不同，比较 loss、阈值和缓存规则时应保留原定义。

**更新对象与无源条件。** 固定预训练 BN 均值／方差，只更新 affine 参数。原型初始化可利用已有分类器权重；目标记忆库从当前 EEG 及其增广开始构建，不访问源被试原始信号。这里保留模型内的 BN 统计符合无源条件。

**实验与阅读价值。** 在模拟驾驶的 sustained-attention 数据集上做跨被试评估。可借鉴 energy 同时进入正则与记忆管理的设计。缓存方向应按 Eq. (8) 与 Algorithm 1 的 removal score 理解，不能直接概括成“保留 energy 最低样本”；正文说明与具体筛选方向应在实现时进一步对照。

**证据定位：【正文】** 引言的源数据访问声明；§III.C Eq. (5)–(7)；§III.D Eq. (8)；Algorithm 1。

## 4. 按研究问题选择论文

| 研究问题 | 优先阅读 | 重点比较 |
| --- | --- | --- |
| 无标签 energy 为什么能驱动模型适应？ | TEA | 输入边缘分布、配分函数、CD 正负相 |
| 没有源数据，能量参照从哪里来？ | AEA | 目标 batch 的低能量子集、分类器权重先验 |
| Energy 与 entropy 的梯度如何配合？ | AEA、ReTTA | 幅度／方向约束、多目标梯度平衡 |
| 如何避免在线生成负样本？ | AEA、ReTTA | 参照能量代理与输入 score 两种机制 |
| 能否同时修正输入与模型？ | MITA | 模型分布适应与单实例输入修正 |
| 冻结模型参数能否利用 energy？ | EB-CaP | 表示采样与目标缓存，仍有表示梯度 |
| 多模态 TTA 如何利用 energy？ | Eng2TTA | 平均概率上的 energy 与 batch 类别平滑 |
| Energy 能否管理流式缓存与更新？ | EEG TTA | 双边 margin 正则、缓存淘汰与目标原型 |

自由能实验需统一温度、logit scale、类别集合与正负号。Energy 的统计相关性、energy 下降与预测改善应分别验证，并在相同数据访问条件和计算预算下比较。

## 5. 检索与证据说明

检索词包括 `"test-time adaptation" energy`、`"test-time adaptation" "energy-based"`、`"test-time adaptation" "energy-based model"`、`"test-time adaptation" "free energy"`、`"fully test-time adaptation" energy`、`"online test-time adaptation" energy`，并结合 energy alignment、energy duality、energy minimization、energy-based cache 等机制关键词检索。

候选发现使用 OpenAlex、arXiv API、Semantic Scholar、公开会议论文列表和引文追踪；发表信息以 CVF、ICLR／NeurIPS Proceedings、OpenReview、出版社和 DOI 元数据核对。每篇均提供论文链接与方法定位。

**本文件的七篇论文均已核对方法正文及无源条件。** 核查重点是算法输入、更新对象、负样本来源与缓存初始化：在线适应使用目标数据及已有模型；生成负样本不等于回放源数据；模型已有分类器权重和 BN 统计不等于重新读取源数据。

预印本与正式发表分别标注；投稿期刊、采用会议模板不视为录用证据。本文未执行论文代码或复现实验，机制描述与结论应按各自任务和实验协议理解。
