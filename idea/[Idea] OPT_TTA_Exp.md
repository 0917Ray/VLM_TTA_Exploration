# 20261121 Idea
## Idea

在固定 CLIP 预训练权重和初始 prompt 时，cross entropy (CE) 与 entropy minimization (EM) 在连续 prompt 参数空间中的局部曲率谱，是否存在跨目标域数据子集稳定出现的差异？

## Spectral Analysis for Hessian

对相应的 Hessian 矩阵进行如下谱分析：

1. 使用基于 Hessian–vector product (HVP) 的 Lanczos 方法，分别估计代数最小和代数最大的 $k_{\mathrm{eig}}$ 个特征值，默认 $k_{\mathrm{eig}}=10$。

2. 使用随机 Lanczos 求积（stochastic Lanczos quadrature, SLQ）估计整体特征值分布。

## Experimental Protocol 1

随机采样一张原始图片 $x_i$，通过数据增广得到共 $K$ 张视图。在初始 prompt 处，筛选预测熵最低的 $k_{\mathrm{ent}}$ 张视图，记选中视图的索引集合为 $S_i$，其平均预测为：

$$
\hat{p}_i(\phi)
=
\frac{1}{k_{\mathrm{ent}}}
\sum_{v \in S_i}
p_{\phi}\bigl(\cdot \mid x_i^{(v)}\bigr),
$$

其中 $\phi$ 表示可学习的 context embedding。

基于相同的平均预测，分别定义该原始图片的 EM 和 CE 损失：

$$
L_{\mathrm{EM},i}(\phi)
=
-\sum_{c=1}^{C}
\hat{p}_{i,c}(\phi)\log \hat{p}_{i,c}(\phi),
$$

$$
L_{\mathrm{CE},i}(\phi)
=
-\log \hat{p}_{i,y_i}(\phi),
$$

其中 $C$ 为候选类别数，$y_i$ 为原始图片的真实标签。

在同一个初始 prompt $\phi_0$ 处，分别计算两个损失关于 $\phi$ 的 Hessian，并进行谱分析。选中视图及其索引集合 $S_i$ 在该次 Hessian 计算过程中保持固定。

**每张原始图片单独计算两个 Hessian，形成独立的谱分析结果。**

## Experimental Protocol 2

随机采样 $m$ 张原始图片，不进行随机数据增广。分别计算逐样本 CE 和 EM，并对样本取平均：

$$
L_{\mathrm{CE}}(\phi)
=
-\frac{1}{m}\sum_{i=1}^{m}
\log p_{\phi}(y_i \mid x_i),
$$

$$
L_{\mathrm{EM}}(\phi)
=
-\frac{1}{m}\sum_{i=1}^{m}\sum_{c=1}^{C}
p_{\phi}(c \mid x_i)
\log p_{\phi}(c \mid x_i).
$$

在同一个初始 prompt $\phi_0$ 处，分别计算两个平均损失关于 $\phi$ 的 Hessian，并进行谱分析。

**每个数据子集计算两个平均损失的 Hessian，形成一组谱分析结果。**

## Experimental Details

1. **固定模型和参数点。**

   固定图像编码器、文本编码器和 logit scale，只对可学习的 context embedding 求导。所有样本和随机种子均使用相同的初始 prompt $\phi_0$。

2. **统一 prompt 参数空间。**

   默认使用所有类别共享的 context embedding，固定类别名称 token、标点和位置编码，以保持 CE 与 EM 的参数空间完全一致。

3. **报告原始谱和归一化谱。**

   同时报告原始谱与按各自谱半径归一化后的谱。谱半径定义为：

   $$
   \rho(H)
   =
   \max\left\{
   |\lambda_{\min}(H)|,\,
   |\lambda_{\max}(H)|
   \right\}.
   $$

   当谱半径显著高于数值误差水平时，使用以下方式进行归一化：

   $$
   \widetilde{\lambda}
   =
   \frac{\lambda}{\rho(H)}.
   $$

4. **Experimental Protocol 1 的采样与结果组织。**

   一次实验使用一个随机种子采样 $N$ 张原始图片，默认 $N=20$。每张图片独立进行增广、视图筛选、Hessian 计算和谱分析，并形成单独的分析结果。

   每个样本使用独立文件夹保存，命名示例为 `sample_i_样本名`。在该文件夹中保存一张可视化图片，将原图及选中的增广视图排列在同一行。可参考 `0_preparation.md` 中“数据集可视化审阅”部分的代码。

5. **Experimental Protocol 2 的采样与结果组织。**

   一次实验使用多个随机种子。每个随机种子分别采样 $m$ 张原始图片，不进行随机数据增广，并使用同一数据子集分别计算 CE 和 EM 的 Hessian。

   每个随机种子建立独立文件夹，保存对应的谱分析结果。