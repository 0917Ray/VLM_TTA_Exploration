# 13. ImageNet-A：EM loss 是否具有有利于 TTA 的 landscape？

日期：2026-11-27。分析对象是已经完成的 ImageNet-A 单任务，数据来自实验 13 的逐样本配对曲率记录；没有使用仍在运行的数据集，也没有重新执行模型或更新实验参数。

## 1. 当前结论

**现有结果支持：在这一配置、初始化及选定更新方向上，EM 通常具有可下降、向上弯曲的局部一维切片；但不能据此判定它具有有利于正确分类的 TTA landscape。**

两个方面必须分开：

- **优化自身目标的局部结构：** 7,500 个样本中，EM 的正曲率比例为 **96.05%**；沿其单位 AdamW 更新方向移动 `h=0.003`，全部样本的 EM 都下降。这说明所测邻域内通常存在明确的自身目标下降趋势。
- **下降是否有利于正确分类：** 初始原图预测错误组的 EM 正曲率比例仍为 **93.33%**。进一步，只看能根据所选视图损失确定“高度自信且预测错误”的 176 个样本，它们的 EM 曲率 **全部为正**，小步 EM 探测也全部降低熵。正曲率和熵下降并不能区分正确预测与自信错误。

因此，当前最有价值的判断是：**EM 的问题可能并不主要在于“沿自身方向处处崎岖、难以下降”，而在于“容易下降的目标，未必指向正确分类”。**这是一项待交叉目标与更新后准确率实验检验的机制假设，尚不是实际 TTA 失效的因果证明。

## 2. 数据与测量对象

| 项目 | 本次实际设置 |
| --- | --- |
| 数据集 / 样本数 | ImageNet-A / 7,500 |
| 模型 / seed | CLIP ViT-B/16 / 123 |
| 初始 prompt | `a photo of a` |
| 更新参数 | 连续 context embedding；其余编码器冻结 |
| 增强 | 每张图像 64 个视图，含原图中心裁剪 |
| 视图选择 | 初始最低熵 **1 个视图**，`count_1` |
| loss | EM；标准监督 CE |
| 更新方向 | 每个 loss 独立从相同初始参数、空状态 AdamW 出发的一步位移方向 |
| AdamW | LR=0.003；weight decay=0.01；betas=(0.9,0.999)；eps=1e-8 |
| 曲率探测 | 原始参数处，沿各自单位方向 `±0.003` 的中心差分 |
| 精度 | 模型、梯度及更新 FP32；标量 loss FP64 归约 |
| 有效性 | 两个 loss 各 7,500 个 `ok`，无缺失或无效配对 |

**本次不是默认选 10% 的 6 视图 marginal entropy 实验。** 因为实际只选一个视图，marginal entropy 退化为该视图的预测熵，CE 为该视图的真实标签负对数概率。多视图平均带来的平滑、互补或一致性效果，无法从本次结果推断。

EM 和 CE 固定使用相同所选视图，probe 时不重新筛选。因此，这里测的是**固定视图目标**的局部结构；不包括参数变化时重新选择视图可能产生的离散变化。7,500 张图像中，只有 **97 张（1.29%）**选中了原图视图 `index=0`，其余选中了增强视图。

文中的 Initial Correct / Initial Wrong，均以**更新前原图中心裁剪预测**是否正确划分，分别为 3,585 / 3,915 张，初始准确率 **47.80%**。该分组不等于“所选增强视图预测正确 / 错误”，更不代表更新后的正确性。

设第 i 个样本、目标 ℓ 的初始参数为 θ₀，实际一步位移为 sℓ，单位方向为 uℓ=sℓ/‖sℓ‖₂，则

$$
\widehat\kappa_{\ell,i}(h)=\frac{L_{\ell,i}(\theta_0+h u_{\ell,i})+L_{\ell,i}(\theta_0-h u_{\ell,i})-2L_{\ell,i}(\theta_0)}{h^2}.
$$

它近似 $u_{\ell,i}^{\top}\nabla^2L_{\ell,i}(\theta_0)u_{\ell,i}$。它既不是完整 Hessian 的特征值分布，也不是对所有参数方向的曲率扫描。不同图像具有各自的 loss，不能把所有样本的曲率分布当成单个 loss 的 Hessian 谱。

原始来源：[逐样本 JSON](../runs/13_tpt_directional_curvature/idea_paired_EM_CE_curvature/run_ft32_1_count_2_datasets/seed_123/vit-b-16__imagenet-a__lr_0p003__count_1/sample_curvatures.json)、[原始统计](../runs/13_tpt_directional_curvature/idea_paired_EM_CE_curvature/run_ft32_1_count_2_datasets/seed_123/vit-b-16__imagenet-a__lr_0p003__count_1/results.json)、[运行配置快照](../runs/13_tpt_directional_curvature/idea_paired_EM_CE_curvature/run_ft32_1_count_2_datasets/resolved_config.yaml)。

## 3. 自身方向上的曲率：EM 以正曲率为主，仍有长尾与负曲率子集

| 组别 | N | EM 均值 | EM 中位数 | EM 负曲率 | CE 均值 | CE 中位数 | CE 负曲率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 7,500 | 165.35 | 118.45 | 296（3.95%） | 40.57 | 30.83 | 1,324（17.65%） |
| Initial Correct | 3,585 | 149.36 | 101.98 | 35（0.98%） | 41.79 | 23.39 | 186（5.19%） |
| Initial Wrong | 3,915 | 179.99 | 134.22 | 261（6.67%） | 39.46 | 45.38 | 1,138（29.07%） |

总体分位数如下；数值单位为 loss / prompt 参数 L2 距离平方。

| loss | 最小值 | P1 | P5 | P25 | P50 | P75 | P95 | P99 | 最大值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EM | -982.00 | -122.87 | 6.04 | 55.90 | 118.45 | 217.65 | 501.39 | 905.14 | 2,861.50 |
| CE | -1,696.63 | -663.33 | -256.21 | 4.69 | 30.83 | 103.80 | 308.84 | 574.68 | 1,458.97 |

从这些数字可以读出：

1. **EM 沿其选定方向通常是正曲率。** 7,204 张为正、296 张为负。这比 CE 的 6,176 张为正、1,324 张为负更集中在正半轴。但正曲率仅表示该切片在当前点附近向上弯，不表示已经处于局部极小值，也不证明整个邻域凸。
2. **EM 不是一个“所有样本曲率都小”的目标。** 均值 165.35 高于中位数 118.45，标准差 189.58，P99 为 905.14，最大值 2,861.50，存在明显正向长尾。不同样本的弯曲程度差异很大。这里的绝对值不能脱离参数尺度、loss 尺度和步长直接定义“尖锐”或“平坦”。
3. **错误组更不均匀，但不是普遍负曲率。** EM 在错误组的负曲率比例为 6.67%，约为正确组 0.98% 的 **6.83 倍**；EM 的 296 个负曲率样本中有 261 个来自错误组。然而错误组仍有 3,654 / 3,915 张为正曲率。负曲率可作为困难样本的一个候选诊断量，无法覆盖绝大多数原图错误样本。
4. **正曲率不等于预测可靠。** EM 正曲率样本中，仍有 3,654 / 7,204，即 **50.72%**，属于原图初始错误组。仅以 `κ_EM > 0` 接受 TTA 更新，不能从这些数据获得可靠性保证。

负曲率也不应直接解释为“坏 landscape”：在非驻点处，它可能意味着沿下降方向局部下降加速；在驻点附近，负曲率反而可能提供逃离鞍点的方向。本次未测驻点或收敛行为，所以不能把负曲率比例当作越低越好的单一评分。

[EM/CE 叠加分布](../runs/13_tpt_directional_curvature/idea_paired_EM_CE_curvature/run_ft32_1_count_2_datasets/seed_123/vit-b-16__imagenet-a__lr_0p003__count_1/plots/vit-b-16__imagenet-a__lr_0p003__h_0p003__float32__count_1/directional_curvature_combined.pdf) · [EM 单独分布](../runs/13_tpt_directional_curvature/idea_paired_EM_CE_curvature/run_ft32_1_count_2_datasets/seed_123/vit-b-16__imagenet-a__lr_0p003__count_1/plots/vit-b-16__imagenet-a__lr_0p003__h_0p003__float32__count_1/directional_curvature_EM.pdf) · [CE 单独分布](../runs/13_tpt_directional_curvature/idea_paired_EM_CE_curvature/run_ft32_1_count_2_datasets/seed_123/vit-b-16__imagenet-a__lr_0p003__count_1/plots/vit-b-16__imagenet-a__lr_0p003__h_0p003__float32__count_1/directional_curvature_CE.pdf)

## 4. 配对差值：多数样本 EM 曲率更大，但不能据此比较完整 landscape 优劣

定义同一样本的

$$
\Delta\kappa_i=\widehat\kappa_{\mathrm{EM},i}-\widehat\kappa_{\mathrm{CE},i}.
$$

| 组别 | Δκ 均值 | Δκ 中位数 | EM > CE |
| --- | ---: | ---: | ---: |
| All | 124.78 | 78.35 | 6,211/7,500（82.81%） |
| Initial Correct | 107.58 | 68.21 | 3,310/3,585（92.33%） |
| Initial Wrong | 140.54 | 95.90 | 2,901/3,915（74.10%） |

总体差值的 P5 / P95 为 **−214.66 / 602.67**，最小 / 最大为 **−1,859.25 / 4,558.13**。两个目标的符号组合如下：

| EM 曲率 | CE 曲率 | 样本数 | 占总体 |
| --- | --- | ---: | ---: |
| 正 | 正 | 5,934 | 79.12% |
| 正 | 负 | 1,270 | 16.93% |
| 负 | 正 | 242 | 3.23% |
| 负 | 负 | 54 | 0.72% |

其中“EM 正、CE 负”有 1,086 张来自原图错误组；这说明在同一个输入样本上，自身目标更新方向可以呈现很不同的局部几何。

但当前比较是

$$
u_{\mathrm{EM}}^\top H_{\mathrm{EM}}u_{\mathrm{EM}}
\quad\text{与}\quad
u_{\mathrm{CE}}^\top H_{\mathrm{CE}}u_{\mathrm{CE}},
$$

**同时改变了 loss 和方向**。因此，82.81% 的 `Δκ>0` 只能解释为“沿各自实际更新方向，EM 的原始方向曲率通常更大”，不能升级为“同一方向上 EM 比 CE 更尖锐”，更不能升级为“EM 的完整 Hessian 更大、条件数更差”。

两个曲率的总体 Pearson 相关系数为 **−0.026**，Spearman 为 **0.223**；原图正确组的 Spearman 为 **0.638**，错误组仅 **−0.022**。这些描述性相关性提示错误组的两种测量更不一致，但不能用来推断两个更新方向的夹角：**曲率值相关性与梯度/更新方向对齐是不同的量。**

另外，单独给 loss 乘一个正系数就能改变其原始曲率，尽管预测目标的极小点不变。故 `κ_EM > κ_CE` 本身既不是 EM 更差的证据，也不是 EM 更好的证据。不同 loss 的几何对照应结合尺度、方向、一阶下降和分类效果。

[逐点 EM − CE 差值分布](../runs/13_tpt_directional_curvature/idea_paired_EM_CE_curvature/run_ft32_1_count_2_datasets/seed_123/vit-b-16__imagenet-a__lr_0p003__count_1/plots/vit-b-16__imagenet-a__lr_0p003__h_0p003__float32__count_1/directional_curvature_EM_minus_CE.pdf)

## 5. 一阶下降与二阶弯曲：当前短距离探测中，一阶项更主导

利用已经保存的正负两侧 loss，可以进一步计算中心差分斜率，而不需要额外模型计算：

$$
\widehat a_{\ell,i}=\frac{L_{\ell,i}(\theta_0+h u_{\ell,i})-L_{\ell,i}(\theta_0-h u_{\ell,i})}{2h}.
$$

它近似 $\nabla L_{\ell,i}(\theta_0)^\top u_{\ell,i}$。对应一阶、二阶项分别为

$$
T_1=h\widehat a,\qquad T_2=\tfrac12h^2\widehat\kappa,
\qquad \rho=\frac{|T_2|}{|T_1|}.
$$

| 自身目标 / 自身方向 | 斜率中位数 | 斜率为负 | +h 处自身 loss 下降 | T₁ 中位数 | T₂ 中位数 | ρ 中位数 | ρ 的 P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EM | -7.9237 | 7,500/7,500 | 7,500/7,500 | -0.023771 | 0.000533 | 3.14% | 6.02% |
| CE | -4.0283 | 7,500/7,500 | 7,500/7,500 | -0.012085 | 0.000139 | 3.41% | 6.83% |

两种目标的全部样本在 `+h` 处都降低各自 loss。EM 的 `ρ` 中位数为 3.14%，最大值为 15.85%。所以在这个很短的探测距离内，正曲率通常是对下降的一项局部弯曲修正，观察到的自身 loss 减少主要对应一阶下降，而不是被二阶项控制。

这也解释了为什么“EM 大部分为正曲率”与“EM 仍能下降”完全可以同时成立：正曲率不是正斜率，非零负斜率下向上弯的曲线仍可下降。

**这个下降结果不是一个独立的强泛化证据。** 方向本来就是用该 loss 的梯度经 AdamW 构造的；沿自身方向能够小步降 loss，符合目标设计预期。CE 沿自己的方向同样全部下降，不能把 EM 的 100% 自身下降率解释为优于监督目标。

这里的 T₁ / T₂ 是用同一组三点得到的有限差分分解。`T₁+T₂=L(+h)−L(0)` 在数值上是该分解的恒等式，**小 ρ 不等于已经独立验证二阶 Taylor 近似的高阶余项很小**；后者需要其他探测距离或额外位置。

### 实际一步更新远超当前探测距离

EM、CE 的实际一步位移 L2 范数中位数分别为 **0.13576431 / 0.13576419**，大约都是 `h=0.003` 的 **45.25 倍**。

这与首次 AdamW 对各元素的梯度幅度归一化有关：在梯度非零且 eps 可忽略时，每个坐标的步长量级接近 LR，整体 L2 范数随参数维数的平方根增长。LR=0.003 不等于整个 prompt 的 L2 更新距离为 0.003；本次实测范数就是直接证据。

因此，本次测量没有覆盖整个一步位移，也没有保存实际更新点的 loss 或准确率。不能从 `+0.003u` 的 loss 下降推断 `+0.13576u` 的 loss 一定下降，不能仅凭当前曲率选择完整一步的安全 LR。最直接的补充是沿同一方向扫描到实际更新长度，观察更远处是否变陡、转弯、越过谷底或发生分类改变。

## 6. 最关键的语义证据：自信错误也能有正曲率和容易下降的熵

因为只选一个视图，可以直接从其两个中心 loss 恢复两个有用关系：

$$
H(p)=L_{\mathrm{EM}}(\theta_0),\qquad
p_y=\exp[-L_{\mathrm{CE}}(\theta_0)],\qquad
p_{\max}\geq\exp[-H(p)].
$$

最后一个不等式来自 $H(p)\geq-\log p_{\max}$。于是，若同时满足

$$
H(p)<0.1,\qquad L_{\mathrm{CE}}(\theta_0)>\log2,
$$

便有 `p_max > exp(−0.1) ≈ 0.9048` 且 `p_y < 0.5`，可以确定**所选视图的最高概率类别不是真实类别，且最高概率超过 90.48%**。这个判定使用的是所选视图的实际 loss，不依赖原图正确/错误分组。

| 所选视图条件 | 样本数 | EM 正曲率 | +h 处 EM 下降 | 其中原图初始错误 |
| --- | ---: | ---: | ---: | ---: |
| H < 0.1 且 CE > log 2 | 176 | 176（100%） | 176（100%） | 148 |
| H < 0.5 且 CE > log 2 | 1,099 | 1,098（99.91%） | 1,099（100%） | 931 |

第二行包含第一行；两行不是互斥分组。第二行也能确定所选视图预测错误，因为 `p_max > exp(−0.5) > 0.5`，而 `p_y < 0.5`。

一个可在原始记录中核对的例子：

- `sample_id`: `n02129165/0.002342_lynx _ lynx_0.9993405.JPEG`，选中增强视图 index=14，原图初始预测也错误。
- 初始 EM = **0.00176247**，初始 CE = **11.37479**，故所选视图真实类别概率约为 **1.15×10⁻⁵**，最高类别概率至少为 **0.99824**。
- EM 方向曲率 = **+5.83156**，但正向小步之后 EM 进一步降至 **0.00149738**。

这个例子说明：**初始极度自信的错误预测，也可以位于沿 EM 方向向上弯、并且能继续降低熵的局部片段上。**没有保存该 probe 的真实标签 CE 或预测类别，故不能进一步声称“这次 EM probe 已经降低真实标签概率”或“它一定强化了同一个错误类别”。要确认这种动态，必须测量 EM 方向上的 CE 与分类变化。

### 为什么这种结构在理论上并不奇怪？

用二分类的 logit 差 z 作示意，`p=σ(z)`，熵满足

$$
\frac{dH}{dz}=-z p(1-p),\qquad
\frac{d^2H}{dz^2}=p(1-p)\bigl[z(2p-1)-1\bigr].
$$

在不确定点 `z=0`，二阶导为负；在置信度很高的两端，二阶导可以转正并逐渐变小。**熵对“自信地预测真实类别”与“自信地预测错误类别”是对称的**，所以正曲率可以同时出现在两端。该二分类示意不是 CLIP prompt 空间的精确推导，但解释了为什么“正曲率 = 语义正确”缺乏理论依据。

当前数据的分组也与“置信度状态影响曲率”相符：

| 所选视图初始熵区间 | N | EM 曲率中位数 | EM 负曲率数 / 比例 |
| --- | ---: | ---: | ---: |
| [0, 0.1) | 1,355 | 35.44 | 0 / 0.00% |
| [0.1, 0.5) | 3,009 | 127.76 | 1 / 0.03% |
| [0.5, 1) | 1,773 | 195.37 | 52 / 2.93% |
| [1, ∞) | 1,363 | 136.54 | 243 / 17.83% |

低熵区间几乎没有负曲率，而高熵区间负曲率较多。这里还存在最低熵选择导致的分布偏向，不能把它当作未经筛选的所有视图或所有参数点的性质。

## 7. 当前证据的边界

1. **不能证明全局凸、没有鞍点或条件数良好。** 只测每个样本的一个方向。正的 Rayleigh 商不排除其他负曲率方向，也不能界定最小特征值、最大特征值或条件数。
2. **不能直接得出 flat-minimum / generalization 结论。** 测量在更新前、通常非驻点的参数处；不是收敛极小点。曲率大小还受参数坐标、loss 缩放影响。
3. **CE 出现负方向曲率不构成实现错误的证据。** CE 对 logits 的 Hessian 是半正定，但对非线性 prompt 参数的 Hessian 含额外项：

   $$
   H_\theta L=J_z^\top H_zL\,J_z+\sum_c\frac{\partial L}{\partial z_c}H_\theta z_c.
   $$

   第二项可产生负曲率；不过仍应排除有限差分数值误差，不能仅靠理论合理性确认每个负值。
4. **只有 FP32、一个 h、一个 seed。** 有限差分将前向误差按 `1/h²` 放大。以 EM 中位曲率为例，二阶差分分子约为 **0.001066**；对应 `|κ|=1` 时分子仅 **9×10⁻⁶**。即使标量 loss 用 FP64，也无法消除 FP32 模型前向误差。所有 `ok` 表示计算有限、探测点未与中心完全重合，不是精度证书。
5. **大多数负值并非恰好贴零，但这不足以排除误差。** 296 个 EM 负值中，275 个小于 −10、193 个小于 −50；CE 对应为 1,250 / 1,009。可优先复核近零值与负尾部。实际 probe 距离的最大相对偏差约 **4.27×10⁻⁷**，仅说明参数位移距离写入准确，不能说明 forward loss 或曲率同样准确。
6. **没有记录 EM 步后的 CE、真实更新点预测、跨目标梯度夹角。** 因此不能断言 EM 改善/损害了本次分类准确率，也不能把错误组差异解释为适应后恶化。
7. **目前是一个域、一个模型、一次随机增强。** 所有比例描述该次完整数据集测量；没有跨 seed 或跨域稳健性证据。特别是 count=1 的结论不应直接推广至常规多视图 TPT。

## 8. 后续最值得做的验证

| 优先级 | 实验 | 要回答的问题 |
| --- | --- | --- |
| 1 | 固定样本与视图，对低/中/高曲率、近零、负尾、自信错误子集用 FP64 与多个相邻 h 复核 | 正负比例与长尾是否稳定，哪些测量受数值误差影响？ |
| 2 | 在同一 EM 方向上同时测 EM、CE，并记录真实标签概率和预测；覆盖小 probe 与实际 AdamW 更新点 | 熵下降是否同时降低真实标签 CE？优化自身目标是否促进正确分类？ |
| 3 | 沿 `u_EM` 与 `u_CE` 各扫描一段 1D loss 曲线，覆盖实际位移；保持视图固定 | 当前邻域的曲率能否外推，真实一步是否越过适当步长？ |
| 4 | 测量 `g_CEᵀu_EM`、更新方向夹角，以及两个方向上的 2×2 交叉曲率表 | 失败主要来自一阶目标冲突，还是共同方向上的二阶结构？ |
| 5 | 保持总视图 64，比较 count=1 / count=6 / count=16 及多个 seeds，必要时估计极端 Hessian 特征值 | 多视图平均与选择是否改善稳定性、语义一致性和完整局部几何？ |

其中第 2 项尤其关键。沿 EM 方向，真实标签目标的局部变化应分析为

$$
\Delta L_{\mathrm{CE}}(t)\approx t\,g_{\mathrm{CE}}^\top u_{\mathrm{EM}}
+\tfrac12t^2u_{\mathrm{EM}}^\top H_{\mathrm{CE}}u_{\mathrm{EM}}.
$$

当前实验既没有其中的一阶交叉项，也没有其中的二阶交叉项。当前保存的 CE 曲率沿 `u_CE`，不能拿来代替此式的 `u_EMᵀH_CE u_EM`。

这些是建议实验，本文没有启动新的模型计算。

## 9. 可用于研究记录的表述

> 在 ImageNet-A、CLIP ViT-B/16、单最低熵视图及当前 FP32 有限差分协议下，EM 在其一步 AdamW 更新方向上的初始局部方向曲率通常为正（96.05%），且短距离探测均降低自身熵。然而，这种结构在原图初始预测错误的样本中仍普遍存在；可确定所选视图高度自信且预测错误的子集中，EM 也全部呈正方向曲率。因此，当前证据支持“EM 自身目标在所测方向上通常易于局部下降”，但不足以证明其 landscape 有利于正确分类。后续需要将相同 EM 更新方向上的监督目标变化、实际更新尺度和多视图效应纳入分析。

## 附录：数据审计与最小复算

原始 JSON 的 SHA-256：

```text
e2fd23c83de4bbe9aadd14e71c8620431174cd73401893e69a33fe3717a9f5d2
```

已逐条复核：记录无重复；两种 status 均为 `ok`；曲率与存储的三点 loss 使用相同公式重算一致；相同样本中的 EM/CE 配对相减一致。所有图的量化结论均从完整 JSON 计算，而非从显示区间截断后的直方图估读。图默认显示主体分位区间，极端值仍包括在本文的统计中。

下面命令从仓库根目录运行，仅使用 Python / NumPy 和已经保存的记录，可复算主要数字：

```python
import json
from pathlib import Path
import numpy as np

p = Path("runs/13_tpt_directional_curvature/idea_paired_EM_CE_curvature/run_ft32_1_count_2_datasets/seed_123/vit-b-16__imagenet-a__lr_0p003__count_1/sample_curvatures.json")
r = json.loads(p.read_text())
assert all(x[f"{loss}_status"] == "ok" for x in r for loss in ("EM", "CE"))
assert len({(x["sample_id"], x["seed"], x["step_size"], x["selection_key"]) for x in r}) == len(r)
e = np.array([x["EM_curvature"] for x in r])
c = np.array([x["CE_curvature"] for x in r])
H = np.array([x["EM_loss_zero"] for x in r])
C = np.array([x["CE_loss_zero"] for x in r])
correct = np.array([x["initial_correct"] for x in r])
for name, mask in (("All", np.ones(len(r), dtype=bool)),
                   ("Initial Correct", correct), ("Initial Wrong", ~correct)):
    print(name, "N", mask.sum())
    for loss, k in (("EM", e), ("CE", c)):
        print(loss, "mean", k[mask].mean(), "median", np.median(k[mask]),
              "negative", (k[mask] < 0).mean(),
              "quantiles", np.quantile(k[mask], [.01, .05, .25, .5, .75, .95, .99]))
    print("EM > CE", (e[mask] > c[mask]).mean(),
          "difference median", np.median((e-c)[mask]))
for loss in ("EM", "CE"):
    h = np.array([x["step_size"] for x in r])
    plus = np.array([x[f"{loss}_loss_plus"] for x in r])
    minus = np.array([x[f"{loss}_loss_minus"] for x in r])
    zero = np.array([x[f"{loss}_loss_zero"] for x in r])
    k = np.array([x[f"{loss}_curvature"] for x in r])
    slope = (plus-minus)/(2*h)
    ratio = np.abs(.5*h*h*k)/np.abs(h*slope)
    print(loss, "+h loss decreases", (plus < zero).sum(),
          "median rho", np.median(ratio),
          "median actual norm / h", np.median([x[f"{loss}_update_norm"]/x["step_size"] for x in r]))
mask = (H < .1) & (C > np.log(2))
print("Confident wrong selected views", mask.sum(), "EM positive", (e[mask] > 0).sum())
```
