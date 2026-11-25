# CLIP Prompt Tuning Spectral Analysis

## Preliminaries
谱分析 (spectral analysis) 有时泛指特征值谱和奇异值谱，二者有联系但并不相同，具体而言：
1. 特征值分析只适用于方阵，而奇异值分析适用于各种矩阵
2. $\sigma_{i}(A)^{2}=\lambda_{i}(A^{\top}A)$
3. 对于实对称矩阵 $H$，奇异值就是特征值的绝对值: $\{\sigma_{i}(H)\}=\{|\lambda_{i}(H)|\}$，因此对实对称矩阵做奇异值分析会丢失符号信息

在局部二次模型 (Local Quadratic Model) 中，损失的局部展开为
$$
\mathcal{L}(\phi+\delta)\approx\mathcal{L}(\phi)+g^{T}\delta+\frac{1}{2}\delta^{\top}H\delta,\qquad g=\nabla_{\phi}\mathcal{L}.
$$
将实对称的 Hessian 矩阵 分解为 $H=Q\Lambda Q^\top$，并令参数扰动为 $\delta=\sum_i a_iq_i$，则：
$$
\frac12\delta^\top H\delta
=
\frac12\sum_i\lambda_i a_i^2.
$$
- 大的正特征值：沿对应方向，损失向上弯曲得很快。
- 接近零的特征值：沿对应方向，二阶曲率很弱；不代表梯度也小，也不保证更大范围内仍然平坦。
- 负特征值：存在向下弯曲的方向；如果同时处于驻点，意味着它不是局部极小值。

## Prompting Tuning Formalization

设类别数为 $C$，连续 prompt 包含 $m$ 个 token，每个 token 的嵌入维度为 $d_e$：
$$
P=
\begin{bmatrix}
p_1^\top\\
p_2^\top\\
\vdots\\
p_m^\top
\end{bmatrix}
=
\begin{bmatrix}
p_{1,1} & p_{1,2} & \cdots & p_{1,d_e}\\
p_{2,1} & p_{2,2} & \cdots & p_{2,d_e}\\
\vdots & \vdots & \ddots & \vdots\\
p_{m,1} & p_{m,2} & \cdots & p_{m,d_e}
\end{bmatrix}\in\mathbb R^{m\times d_e}.
$$

假设所有类别共享同一个 $P$。类别名称仍然各不相同，完整文本输入可以简写成：
$$
s_c(P)=[\mathrm{SOS},p_1,\ldots,p_m,\operatorname{name}(c),\mathrm{EOS}].
$$
