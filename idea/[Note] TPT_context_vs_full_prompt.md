# TPT 到底更新什么：context 矩阵与完整 prompt 矩阵

记录日期：2026-11-24。以下解释对应本仓库当前实现。

**TPT 实际更新的是几个 context token 的连续向量，也就是 `prompt_learner.ctx`。完整 prompt 矩阵包含这些可学习向量，因此也会随之变化，但其中的类别 token、特殊 token 和 padding 向量保持固定。**

“prompt matrix” 在论文和讨论中有时就指可学习的 context 矩阵。我之前使用的两个名字是在区分“可学习部分”和“完整输入”，不是两种不同的 TPT 更新方法。你原先想分析的“被 TPT 更新的 prompt matrix”，在当前实现中最直接对应 `context`。

## 1. 从一句文本开始看

假设某个候选类别是 `cat`，初始化模板是：

```text
a photo of a cat.
```

CLIP 会先把文本分成 token，再把每个 token 映射成一个高维向量。对于这里的两个模型 RN50 和 ViT-B/16，文本输入的每个 token 向量都是 512 维。这里说的是文本 token embedding 的维度，不是图像特征或最终文本特征的维度。

完整输入可以示意为：

```text
位置          0      1      2      3      4       5       6      7       8 ... 76
初始含义     SOT     a    photo    of     a      cat      .     EOT      PAD ...
是否更新     固定    更新   更新   更新   更新    固定     固定   固定      固定
```

这是单 token 类别名的示意；其他类别名可能被拆成多个 token。标准 CLIP 的文本长度固定为 77，短文本末尾会补齐。SOT 和 EOT 分别是文本开始和结束标记。

TPT 只把中间 `a photo of a` 对应的四个向量设为可学习参数。优化之后，这四个向量可以偏离原来的单词 embedding，不必再对应词表中的任何单词。因此，更新后并不是把字符串改写成另一句自然语言，而是把四个 512 维向量中的数值改了。

## 2. context 矩阵：真正交给优化器的参数

将四个可学习向量按行堆起来，就是 context 矩阵：

$$
P =
\begin{bmatrix}
p_1^\top\\
p_2^\top\\
p_3^\top\\
p_4^\top
\end{bmatrix}
\in\mathbb{R}^{4\times512}.
$$

初始化时，这四行分别取自 `a`、`photo`、`of`、`a` 的 embedding。每一行是一个 token 的完整向量，四行中的全部数值都可以更新，总共有：

$$
4\times512 = 2048
$$

个可学习标量参数。

代码中这块参数就是：

```python
self.ctx = nn.Parameter(initial_context)
```

TPT 对某张图像适应后，得到：

$$
P_i^{\mathrm{after}} = P_0 + \Delta P_i.
$$

这里的下标 \(i\) 表示第 \(i\) 张测试图像。不同图像产生的更新通常不同。

需要区分：**修改从词表取出的这四个向量副本，不等于修改 CLIP 的整个 token embedding 词表。** 例如，context 中的 `a` 向量被更新，不会让所有其他文本中的 `a` 一起改变。

## 3. 完整 prompt 矩阵：把可学习部分放回文本输入

对类别 \(c\)，完整 prompt 的输入 embedding 矩阵可以写成：

$$
X_c(P)=
\begin{bmatrix}
e_{\mathrm{SOT}}^\top\\
P\\
B_c
\end{bmatrix}
\in\mathbb{R}^{77\times512}.
$$

其中：

- $e_{\mathrm{SOT}}$ 是固定的开始标记向量。
- $P$ 是刚才那块可学习的 context 矩阵。
- $B_c$ 是固定的剩余部分，包含类别名、句号、结束标记以及 padding 的 embedding。

TPT 前后的区别就是：

$$
X_c(P_0)=
\begin{bmatrix}
e_{\mathrm{SOT}}^\top\\P_0\\B_c
\end{bmatrix},
\qquad
X_c(P_i^{\mathrm{after}})=
\begin{bmatrix}
e_{\mathrm{SOT}}^\top\\P_i^{\mathrm{after}}\\B_c
\end{bmatrix}.
$$

也就是说，**完整矩阵有 77 行，但直接发生参数更新的仍然只有其中 4 行。** 其他行没有被优化器修改。

```mermaid
flowchart LR
    A[固定的 SOT embedding] --> D[完整 prompt 输入矩阵：77 × 512]
    B[可学习的 context：4 × 512] --> D
    C[固定的类别名、句号、EOT、padding] --> D
    D --> E[加上固定位置编码]
    E --> F[冻结的文本编码器]
    F --> G[类别文本特征]
```

冻结文本编码器是指它的权重不更新。输入的 context 变了，编码器输出的文本特征仍然会改变；反向传播也可以穿过冻结的编码器，把梯度传回 context。

## 4. 多个类别共用哪一块参数？

假设候选类别有 `cat`、`dog`、`car`：

```text
cat: [SOT] [同一块 P] [cat] [.] [EOT] [PAD ...]
dog: [SOT] [同一块 P] [dog] [.] [EOT] [PAD ...]
car: [SOT] [同一块 P] [car] [.] [EOT] [PAD ...]
```

当前实现让所有类别**共享同一个 context 参数矩阵**，没有为每个类别单独训练一份 `4 × 512` 的参数。

因此：

- 一个样本适应后，只有一份更新后的 $P_i^{\mathrm{after}}$。
- 把它放入各个类别的文本输入，就会得到多个完整 prompt 矩阵 $X_c(P_i^{\mathrm{after}})$。
- 不同类别的完整矩阵包含不同的类别名 embedding，因此完整矩阵的 SVD 可能不同。

实现中的 `PromptLearner.forward()` 将共享 context 扩展到所有类别，再与固定前后缀拼接；返回的整体张量形状为 `类别数 × 77 × 512`。其中每个类别切片才是一个 `77 × 512` 的完整 prompt 矩阵。

## 5. TPT 根据什么更新？哪些东西不更新？

对一张测试图像，当前流程是：

1. 将 context 重置到初始值 \(P_0\)。
2. 生成该图像的多个增强视图，用当前 CLIP 预测各类别概率。
3. 选取低熵视图，最小化这些视图的**平均类别概率分布的熵**。
4. 反向传播，用 AdamW 更新 `prompt_learner.ctx`；有多步时重复更新。
5. 保存这个样本的适应后谱；处理下一张图像时重新从 \(P_0\) 开始。

普通梯度下降可以示意写成 $P\leftarrow P-\eta\nabla_P\mathcal{L}$；本仓库实际使用 AdamW，还包含自适应梯度缩放和配置中的 weight decay，因此实际更新不直接等于 $-\eta\nabla_P\mathcal{L}$。

| 对象 | TPT 是否更新其参数 | 说明 |
| --- | --- | --- |
| context 的四个向量 `ctx` | **更新** | 优化器唯一接收的参数 |
| 类别名 token 的输入 embedding | 固定 | 例如 `cat`、`dog` |
| SOT、EOT、句号、padding 的输入 embedding | 固定 | 完整输入的其他部分 |
| 文本位置编码 | 固定 | 在文本编码器内部加入 |
| 文本 Transformer、LayerNorm、文本投影 | 固定 | 仍参与前向计算和向 context 的反向传播 |
| 图像编码器 | 固定 | 图像特征提取不训练 |
| logit scale | 固定 | 不训练温度参数 |
| 更新后的完整 prompt 和类别文本特征 | 数值会改变 | 是 context 变化产生的结果，不是额外的优化器参数 |

这个更新过程不需要测试样本的真实类别。SVD 分析中保存的标签用于标识样本，不进入 TPT 的目标函数。

## 6. 两种 SVD 分别回答什么问题？

| 配置 | 分析的对象 | 默认奇异值数量 | 回答的问题 |
| --- | --- | --- | --- |
| `matrix_scope: context` | \($P_i$\)，可学习参数本身 | 4 | TPT 如何改变被优化的四个 token 向量之间的几何结构？ |
| `matrix_scope: full_prompt` | \($X_c(P_i)$\)，固定类别的完整输入 | 77 | 这部分参数更新放回整个文本输入后，整体奇异值谱如何变化？ |

**针对你最初的想法，建议首先分析 context。** 它直接对应 TPT 真正修改的参数。完整 prompt 的分析可以作为补充，用来观察这块局部更新对整个输入结构的影响。

这里有三个容易混淆的细节：

**高维 token 不等于有很多奇异值。** 一个 `4 × 512` 矩阵只有 `min(4, 512)=4` 个奇异值；每个 token 有 512 个维度，不意味着有 512 个奇异值。把矩阵转置成 `512 × 4` 也仍然只有 4 个。

**奇异值数量不等于非零奇异值数量。** 初始短语 `a photo of a` 中两个 `a` 的原始 embedding 相同；在当前不加入位置编码的 context 矩阵里，两行相同，所以初始秩至多为 3，第四个奇异值理论上为零，数值计算中可能表现为极小值。这两行属于不同参数位置，TPT 后不要求继续相同。完整 prompt 也因为重复 padding 等原因存在大量线性相关行，因此 77 个奇异值中很多可能接近零。

**完整 prompt 中固定 token 也会影响奇异值。** 虽然它们没更新，但 SVD 是对整个矩阵一起计算的。对原始输入矩阵，有：

$$
X_c(P)^\top X_c(P)
=P^\top P+e_{\mathrm{SOT}}e_{\mathrm{SOT}}^\top+B_c^\top B_c.
$$

后两项是固定背景。加入它们之后，完整矩阵的奇异值变化一般不会等于 context 的奇异值变化；固定类别和 padding 的影响也可能让变化在图中不明显。

当前两个 SVD 模式都分析**加位置编码之前的输入 embedding**，没有中心化，也没有归一化。它们都不等于对文本 Transformer 输出的隐藏状态做 SVD。若分析隐藏状态，即使类别 token 的输入 embedding 固定，它的输出隐藏状态也可能因为注意力计算而变化，那是另一个分析对象。

另外，只看奇异值描述的是矩阵的谱如何变化；它不直接衡量损失曲率，也不能单独证明“某个方向有利于分类”。奇异值保持不变时，矩阵本身及其奇异向量也仍然可能发生变化。

## 7. 当前配置中的选择意味着什么？

```yaml
matrix_scope: context
```

表示“对真正被优化的 context 参数做 SVD”。默认会保存 4 个完整奇异值；绘图 `top_k: 50` 会自动显示实际可用的 4 项。

```yaml
matrix_scope: full_prompt
full_prompt_class_index: null
```

表示“把同一块 context 放回一个固定类别的完整输入，再对 77 行输入 embedding 做 SVD”。`null` 使用当前数据集的第一个候选类别，也可以显式指定该数据集支持的 ImageNet 全局类别编号。这个类别只用于确定 SVD 分析哪一个完整矩阵，**TPT 分类和熵损失仍然使用所有候选类别**，不会只对这个类别做适应。

两种配置采用相同的 TPT 更新过程；切换它们改变的是保存和分析的矩阵范围。

## 8. 对照代码的位置

- [现有 TPT 实现](../scripts/evaluate_tpt.py)：`PromptLearner.__init__()` 初始化 `ctx` 与固定前后缀；`PromptLearner.forward()` 拼接完整 prompt；`TPTClassifier.__init__()` 冻结全部参数后只开放 `ctx`；`tune_prompt()` 计算熵损失并更新。
- [SVD 采集入口](../scripts/11_evaluate_tpt_prompt_svd.py)：`prompt_matrix()` 选择可学习部分或完整输入；`evaluate_task()` 每张图像重置参数，并创建只接收 `[model.prompt_learner.ctx]` 的 AdamW。
- [实验配置](../configs/evaluation/11_tpt_prompt_svd.yaml)：选择 `matrix_scope` 与完整 prompt 的固定类别。
- [运行和输出说明](../guide/11_tpt_prompt_svd.md)：逐点保存、随机 m 点绘图、全数据均值和独立重绘。

本笔记用 \(P\) 表示可学习 context，用 \(X_c(P)\) 表示完整输入。已有的 [prompt tuning 笔记](%5BNote%5D%20prompt_tuning.md) 中 \(P\in\mathbb{R}^{m\times d_e}\) 也对应这里的可学习 context。
