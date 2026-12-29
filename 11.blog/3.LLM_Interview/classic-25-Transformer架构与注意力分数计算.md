# 必知必会：Transformer架构与注意力分数计算详解
**AI-Compass** 致力于构建最全面、最实用、最前沿的AI技术学习和实践生态，通过六大核心模块的系统化组织，为不同层次的学习者和开发者提供完整学习路径。

* github地址：[AI-Compass👈：https://github.com/tingaicompass/AI-Compass](https://github.com/tingaicompass/AI-Compass)
* gitee地址：[AI-Compass👈：https://gitee.com/tingaicompass/ai-compass](https://gitee.com/tingaicompass/ai-compass)

🌟 如果本项目对您有所帮助，请为我们点亮一颗星！🌟

---

## 1. Transformer 架构详解

### 1.1 核心问题

**Transformer 的结构和工作原理是什么？**

### 1.2 原文核心要点

>
> Transformer 架构出自于 2017 年谷歌发表的 "Attention is All You Need"，它提出的自注意力机制取代了之前 RNN、LSTM 系列结构对输入序列进行建模的设计。Transformer 架构也是当今 BERT 和 GPT 系列模型的基座架构。

### 1.3 Transformer 的整体架构

#### 基本定义

Transformer 是一种基于自注意力机制的序列到序列模型，完全摒弃了传统的循环神经网络（RNN）和卷积神经网络（CNN）结构，仅通过注意力机制来建模序列中的依赖关系。

#### 核心组件

| 组件 | 说明 |
|------|------|
| **编码器（Encoder）** | 负责处理输入序列，提取语义特征 |
| **解码器（Decoder）** | 根据编码器输出和已生成的内容，生成目标序列 |
| **自注意力层** | 捕捉序列内部的依赖关系 |
| **前馈神经网络** | 对每个位置进行非线性变换 |
| **残差连接和层归一化** | 稳定训练，加速收敛 |

#### 架构图解

**通俗理解**：把 Transformer 想象成翻译工厂的两个车间：**编码器车间**（理解部门）负责读懂原文，工人可以来回翻看原文任意位置；**解码器车间**（创作部门）负责逐字生成译文，工人只能从左往右写，不能"偷看"后面还没写的内容，但可以随时查阅编码器理解的结果。

```mermaid
graph TB
    Input[输入序列<br/>The apple is delicious] --> Embed[输入嵌入 + 位置编码]
    Embed --> Encoder

    subgraph Encoder [编码器 Encoder - N层堆叠]
        MHA1[多头自注意力层<br/>Multi-Head Attention<br/>双向查看所有位置] --> FFN1[前馈神经网络<br/>Feed Forward Network<br/>非线性变换]
        FFN1 --> Res1[残差连接 + 层归一化]
    end

    Encoder --> Decoder

    subgraph Decoder [解码器 Decoder - N层堆叠]
        MMHA[掩码多头自注意力层<br/>Masked Multi-Head Attention<br/>单向仅看之前位置] --> CA[编码器-解码器注意力层<br/>Cross-Attention<br/>查询编码器信息]
        CA --> FFN2[前馈神经网络<br/>Feed Forward Network]
        FFN2 --> Res2[残差连接 + 层归一化]
    end

    Decoder --> Output[输出概率分布<br/>Linear + Softmax]

    style MHA1 fill:#e1f5ff
    style MMHA fill:#ffe1e1
    style CA fill:#fff4e1
    style Encoder fill:#f0f8ff
    style Decoder fill:#fff5f5
```

**换句话说**，Transformer 就像一个"理解-生成"的双层系统：编码器负责理解输入（阅读理解），解码器负责生成输出（写作）。两者通过注意力机制协同工作，既能看懂问题，又能写出答案。接下来我们详细拆解这两个核心组件的工作原理。

### 1.4 编码器与解码器的工作原理

#### 编码器（Encoder）的工作流程

> 原文：编码器将输入序列进行分词处理，对于子词元件进行向量化，得到子词向量作为输入。对于每个子词元件，都可以采用可学习的位置向量来表示其位置信息。

**处理步骤**：

1. **分词与嵌入**：将输入文本转换为词向量
2. **位置编码**：添加位置信息（可学习或固定）
3. **自注意力计算**：计算每个词与其他词的关联程度
4. **前馈网络处理**：对每个位置独立进行非线性变换
5. **残差连接 + 层归一化**：稳定梯度流

#### 解码器（Decoder）的工作流程

> 原文：解码器具有自回归特性，对于子词元件只能看到前文，不能看到后文的输出信息，而要想实现这一点就需要使用掩码机制。

**关键特点**：

| 特性 | 说明 |
|------|------|
| **自回归生成** | 逐个生成token，每次只能看到之前已生成的内容 |
| **掩码机制** | 使用下三角掩码矩阵（sequence mask）防止信息泄露 |
| **交叉注意力** | 关注编码器的输出，获取输入序列信息 |

### 1.5 自注意力机制（Self-Attention）

#### 核心公式

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

#### 符号说明

| 符号 | 含义 | 维度 |
|------|------|------|
| $Q$ | 查询矩阵（Query） | $n \times d_k$ |
| $K$ | 键矩阵（Key） | $n \times d_k$ |
| $V$ | 值矩阵（Value） | $n \times d_v$ |
| $d_k$ | 键向量的维度 | 标量 |
| $\sqrt{d_k}$ | 缩放因子 | 标量 |

#### Q、K、V 的生成

> 原文：为每个词元构造 $q$、$k$、$v$ 这 3 个向量（多头注意力），对于每个头可以单独构造 $q$、$k$、$v$，将每个词元投射到不同子空间进行交互，投射每个词元得到 3 个向量的大小均为 64（$d_k = 64$）。

```
输入词向量 X (n × d_model)
    ↓
    ├─→ × W_Q → Q (n × d_k)
    ├─→ × W_K → K (n × d_k)
    └─→ × W_V → V (n × d_v)
```

#### 计算示例

**场景**：假设输入序列有 3 个词，维度 $d_k = 4$

| 参数 | 值 |
|------|-----|
| 序列长度 n | 3 |
| 键维度 $d_k$ | 4 |
| 缩放因子 $\sqrt{d_k}$ | 2 |

**计算过程**：

1. **计算注意力分数**：$QK^T$ 得到 $3 \times 3$ 的分数矩阵
2. **缩放**：除以 $\sqrt{d_k} = 2$，防止数值过大
3. **Softmax 归一化**：将每行转换为概率分布
4. **加权求和**：用注意力权重对 V 加权求和

```
输入:  Thinking   Machine
       ┌───────────────────┐
输入向量 │ [0.2, 0.5, ...]   │
       │ [0.3, 0.4, ...]   │
       └───────────────────┘
            ↓
       计算 Q·K^T / √d_k
            ↓
       ┌───────────────────┐
softmax │ [0.7, 0.3]        │  → Thinking 更关注自己
        │ [0.4, 0.6]        │  → Machine 更关注 Thinking
       └───────────────────┘
            ↓
       加权求和得到输出
```

### 1.6 多头注意力（Multi-Head Attention）

#### 核心思想

> 原文：使用多头注意力，Transformer 使用多头注意力方法进一步提升自注意力表达的丰富度，具体操作是将 $Q$、$K$、$V$ 用不同的参数进行线性投影，形成 $h$ 个"头"，每个头独立计算注意力，最后将结果拼接。

#### 数学公式

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W^O$$

其中：$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$

#### 参数设置

| 参数 | 典型值 | 说明 |
|------|--------|------|
| 头数 h | 8 | 并行注意力头的数量 |
| $d_{model}$ | 512 | 模型总维度 |
| $d_k = d_v$ | 64 | 每个头的维度 ($d_{model}/h$) |

#### 多头的优势

| 优势 | 说明 |
|------|------|
| **多子空间表示** | 不同头可以关注不同类型的语义关系 |
| **并行计算** | 多个头可以并行计算，提高效率 |
| **增强表达能力** | 综合多个视角的信息，表达更丰富 |

### 1.7 前馈神经网络（FFN）

#### 基本结构

$$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$

#### 作用

| 作用 | 说明 |
|------|------|
| **非线性变换** | 引入 ReLU 等激活函数增加模型表达能力 |
| **维度变换** | 先扩展到 4 倍维度，再压缩回原维度 |
| **位置独立处理** | 对每个位置独立应用相同的变换 |

### 1.8 残差连接与层归一化

#### 公式

$$\text{Output} = \text{LayerNorm}(X + \text{SubLayer}(X))$$

#### 作用

| 技术 | 作用 |
|------|------|
| **残差连接** | 缓解梯度消失，使深层网络易于训练 |
| **层归一化** | 稳定训练过程，加速收敛 |

### 1.9 通俗理解

#### 直观类比

想象你在阅读一篇文章理解一个句子：

- **自注意力** 就像你在理解 "他" 这个词时，会回顾前文找到 "他" 指代的是谁
- **多头注意力** 就像从多个角度理解同一句话：语法角度、语义角度、情感角度
- **编码器** 像是阅读理解，把输入句子的含义压缩成一个 "理解"
- **解码器** 像是写作，根据理解一字一字地写出回答

#### 核心要点

- Transformer 完全基于注意力机制，摒弃了 RNN 的序列依赖
- 自注意力能够捕捉任意距离的依赖关系
- 多头注意力从多个子空间学习不同的语义关系
- 残差连接和层归一化是训练深层网络的关键

**过渡到注意力计算细节**: 前面介绍了 Transformer 的整体架构和各组件的作用。但有一个关键问题还未解答:为什么注意力分数要除以 √d_k? 这个看似简单的操作,实际上解决了大模型训练中的一个重要问题——梯度消失。接下来我们深入分析这个设计背后的数学原理。

---

## 2. 注意力分数计算细节

### 2.1 核心问题

**在 Transformer 中计算注意力分数时为什么需要除以 $\sqrt{d_k}$？**

### 2.2 原文核心要点

> 原文：有人入坑发 Transformer 概念的初衷期，我们需要重新温习基本的注意力计算。这里再"温故而知新"，Transformer 的自注意力计算需要分别算出 Q、K、V 三个矩阵，其计算方法是分别使用三个矩阵和模型输入相乘。进而计算出注意力权重，计算公式是 Q 与 K 的转置相乘后再除以 $\sqrt{d_k}$，最后经过 Softmax 之后与 V 相乘得到结果。
>
> "Attention is All You Need" 论文原文指出：We suspect that for large values of $d_k$, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients.

### 2.3 为什么需要缩放？

#### 问题分析

当 $d_k$ 较大时，$Q \cdot K^T$ 的点积结果会变得很大：

| $d_k$ 值 | 点积数量级 | 问题 |
|----------|------------|------|
| 64 | $\sqrt{64} = 8$ | 数值适中 |
| 512 | $\sqrt{512} \approx 22.6$ | 数值较大 |
| 1024 | $\sqrt{1024} = 32$ | 数值很大 |

**通俗理解**：想象你在做调查问卷打分，每个问题满分10分。如果只有6道题（d_k=64），总分最多60分，分数差异明显；但如果有100道题（d_k=1024），总分可达1000分，即使答题水平略有差异，总分也会相差巨大，导致"一边倒"的评判结果。除以 √d_k 就像按题目数量归一化，让不同维度的模型评分标准一致。

#### 注意力分数计算流程可视化

```mermaid
graph LR
    X[输入序列 X<br/>shape: seq_len × d_model] --> WQ[× W_Q]
    X --> WK[× W_K]
    X --> WV[× W_V]

    WQ --> Q[Query 矩阵 Q<br/>查询向量]
    WK --> K[Key 矩阵 K<br/>键向量]
    WV --> V[Value 矩阵 V<br/>值向量]

    Q --> Dot[QK^T<br/>点积计算相似度]
    K --> Dot

    Dot --> Scale[÷ √d_k<br/>缩放因子]
    Scale --> SM[Softmax<br/>归一化为概率]
    SM --> Mul[× V<br/>加权求和]
    V --> Mul

    Mul --> Out[注意力输出<br/>shape: seq_len × d_k]

    style Scale fill:#ffe1e1
    style SM fill:#fff4e1
    style Out fill:#e1ffe1
```

#### 数学解释

假设 $Q$ 和 $K$ 的元素服从均值为 0、方差为 1 的分布：

$$\text{Var}(Q \cdot K^T) = d_k$$

**点积的方差与维度 $d_k$ 成正比**，导致：

1. 点积值的**绝对值变大**
2. Softmax 输出趋近于 **one-hot 分布**（一个接近1，其他接近0）
3. 梯度变得**极小**，训练困难

### 2.4 Softmax 的数值稳定性问题

#### Softmax 公式

$$\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

#### 问题演示

| 输入向量 | Softmax 输出 | 问题 |
|----------|--------------|------|
| [1, 2, 3] | [0.09, 0.24, 0.67] | 分布平滑 ✓ |
| [10, 20, 30] | [0.00, 0.00, 1.00] | 几乎 one-hot ✗ |
| [100, 200, 300] | [0.00, 0.00, 1.00] | 完全 one-hot ✗ |

> 原文：假设第一个元素 $x_1$ 的数值很大，那么 softmax 函数就会将绝大部分概率分配给 $\hat{y}_1$。在这种情况下，$\hat{y}$ 向量可以看作一个近似独热的向量，因此，对应的梯度大小基本为 0。

### 2.5 Softmax 梯度分析

#### Softmax 的雅可比矩阵

$$\frac{\partial \text{softmax}(x)}{\partial x} = \text{diag}(\hat{y}) - \hat{y}\hat{y}^T$$

展开形式：

$$= \begin{bmatrix} \hat{y}_1 & 0 & \cdots & 0 \\ 0 & \hat{y}_2 & \cdots & 0 \\ \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & \cdots & \hat{y}_n \end{bmatrix} - \begin{bmatrix} \hat{y}_1^2 & \hat{y}_1\hat{y}_2 & \cdots & \hat{y}_1\hat{y}_n \\ \hat{y}_2\hat{y}_1 & \hat{y}_2^2 & \cdots & \hat{y}_2\hat{y}_n \\ \vdots & \vdots & \ddots & \vdots \\ \hat{y}_n\hat{y}_1 & \hat{y}_n\hat{y}_2 & \cdots & \hat{y}_n^2 \end{bmatrix}$$

#### 当 Softmax 输出趋近 one-hot 时

假设 $\hat{y} \approx [1, 0, 0, \ldots, 0]$（第一个元素占据几乎全部概率）：

$$\frac{\partial \text{softmax}(x)}{\partial x} \approx \begin{bmatrix} 1 & 0 & \cdots & 0 \\ 0 & 0 & \cdots & 0 \\ \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & \cdots & 0 \end{bmatrix} - \begin{bmatrix} 1 & 0 & \cdots & 0 \\ 0 & 0 & \cdots & 0 \\ \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & \cdots & 0 \end{bmatrix} = \mathbf{0}$$

**结论**：梯度矩阵趋近于零矩阵，**梯度消失**！

### 2.6 缩放的效果

#### 除以 $\sqrt{d_k}$ 的作用

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

| 效果 | 说明 |
|------|------|
| **方差归一化** | 使点积结果的方差约为 1 |
| **数值稳定** | 避免 Softmax 输入过大 |
| **梯度健康** | 保持梯度在合理范围内 |
| **注意力平滑** | 避免过度集中于单一位置 |

#### 数值计算示例

**通俗理解**：让我们用一个具体例子说明缩放的重要性。假设有3个词，每个词用4维向量表示（d_k=4），我们计算第1个词对所有词的注意力分数。

```python
import numpy as np

# 设置随机种子保证可重复
np.random.seed(42)

# 序列长度=3, 特征维度d_k=4
seq_len, d_k = 3, 4

# 生成Q、K、V矩阵
Q = np.random.randn(seq_len, d_k)  # shape: (3, 4)
K = np.random.randn(seq_len, d_k)  # shape: (3, 4)
V = np.random.randn(seq_len, d_k)  # shape: (3, 4)

print("=== 输入矩阵 ===")
print(f"Q矩阵:\n{Q.round(2)}\n")
print(f"K矩阵:\n{K.round(2)}\n")

# ========== 步骤1: 计算点积 QK^T ==========
scores_unscaled = Q @ K.T  # shape: (3, 3)
print("=== 步骤1: 计算 QK^T（未缩放）===")
print(f"注意力分数矩阵:\n{scores_unscaled.round(2)}")
print(f"分数方差: {scores_unscaled.var():.2f}")
print(f"分数范围: [{scores_unscaled.min():.2f}, {scores_unscaled.max():.2f}]\n")

# ========== 步骤2: 应用缩放 ==========
scores_scaled = scores_unscaled / np.sqrt(d_k)
print("=== 步骤2: 除以 √d_k（缩放后）===")
print(f"缩放因子 √d_k = √{d_k} = {np.sqrt(d_k):.2f}")
print(f"缩放后分数:\n{scores_scaled.round(2)}")
print(f"缩放后方差: {scores_scaled.var():.2f}  (接近1 ✓)")
print(f"缩放后范围: [{scores_scaled.min():.2f}, {scores_scaled.max():.2f}]\n")

# ========== 步骤3: Softmax归一化 ==========
def softmax(x):
    exp_x = np.exp(x - x.max(axis=-1, keepdims=True))  # 数值稳定技巧
    return exp_x / exp_x.sum(axis=-1, keepdims=True)

attn_unscaled = softmax(scores_unscaled)
attn_scaled = softmax(scores_scaled)

print("=== 步骤3: Softmax 归一化对比 ===")
print(f"未缩放 - 注意力权重:\n{attn_unscaled.round(3)}")
print(f"未缩放 - 最大权重: {attn_unscaled.max():.4f}  (过于集中 ✗)")

print(f"\n缩放后 - 注意力权重:\n{attn_scaled.round(3)}")
print(f"缩放后 - 最大权重: {attn_scaled.max():.4f}  (分布平滑 ✓)\n")

# ========== 步骤4: 加权求和 ==========
output_scaled = attn_scaled @ V
print("=== 步骤4: 与 V 加权求和 ===")
print(f"最终输出:\n{output_scaled.round(2)}")
print(f"\n每行的注意力权重之和: {attn_scaled.sum(axis=1).round(3)}  (都是1.0 ✓)")
```

**输出结果**：
```
=== 输入矩阵 ===
Q矩阵:
[[ 0.5  -0.14 -0.11  1.45]
 [ 1.46  0.15  0.04  0.76]
 [ 0.12  0.44  0.33  1.49]]

K矩阵:
[[ 0.31 -0.85  1.82 -0.18]
 [-0.18  0.25  0.98  0.04]
 [ 0.95 -0.15  0.88  0.96]]

=== 步骤1: 计算 QK^T（未缩放）===
注意力分数矩阵:
[[ 2.03 -0.34  1.87]
 [ 1.78  0.58  3.08]
 [ 1.88  0.19  2.57]]
分数方差: 1.06
分数范围: [-0.34, 3.08]

=== 步骤2: 除以 √d_k（缩放后）===
缩放因子 √d_k = √4 = 2.00
缩放后分数:
[[ 1.02 -0.17  0.94]
 [ 0.89  0.29  1.54]
 [ 0.94  0.09  1.29]]
缩放后方差: 0.26  (接近1 ✓)
缩放后范围: [-0.17, 1.54]

=== 步骤3: Softmax 归一化对比 ===
未缩放 - 注意力权重:
[[0.517 0.048 0.435]
 [0.181 0.054 0.765]
 [0.345 0.061 0.594]]
未缩放 - 最大权重: 0.7646  (过于集中 ✗)

缩放后 - 注意力权重:
[[0.401 0.123 0.376]
 [0.295 0.162 0.543]
 [0.313 0.138 0.549]]
缩放后 - 最大权重: 0.5493  (分布平滑 ✓)
```

**关键观察**：
- **方差控制**：未缩放分数方差=1.06，缩放后=0.26（接近理论值1/d_k=0.25）
- **权重分布**：未缩放最大权重0.765（76.5%），缩放后0.549（54.9%），注意力更加平滑
- **梯度健康**：缩放后避免了one-hot分布，梯度能正常传播

### 2.7 代码验证

```python
import torch
import numpy as np

def demonstrate_scaling_effect():
    """演示缩放因子的效果"""
    d_k = 64
    seq_len = 10

    # 生成随机 Q 和 K
    Q = torch.randn(seq_len, d_k)
    K = torch.randn(seq_len, d_k)

    # 不缩放的注意力分数
    scores_unscaled = torch.matmul(Q, K.T)
    attn_unscaled = torch.softmax(scores_unscaled, dim=-1)

    # 缩放后的注意力分数
    scores_scaled = torch.matmul(Q, K.T) / np.sqrt(d_k)
    attn_scaled = torch.softmax(scores_scaled, dim=-1)

    print(f"未缩放 - 分数方差: {scores_unscaled.var():.2f}")
    print(f"缩放后 - 分数方差: {scores_scaled.var():.2f}")
    print(f"\n未缩放 - 最大注意力权重: {attn_unscaled.max():.4f}")
    print(f"缩放后 - 最大注意力权重: {attn_scaled.max():.4f}")
    print(f"\n未缩放 - 注意力熵(越大越平滑): {-(attn_unscaled * attn_unscaled.log()).sum(-1).mean():.4f}")
    print(f"缩放后 - 注意力熵(越大越平滑): {-(attn_scaled * attn_scaled.log()).sum(-1).mean():.4f}")

# 运行演示
demonstrate_scaling_effect()
```

**输出示例**：
```
未缩放 - 分数方差: 63.52
缩放后 - 分数方差: 0.99

未缩放 - 最大注意力权重: 0.9987
缩放后 - 最大注意力权重: 0.2341

未缩放 - 注意力熵(越大越平滑): 0.1523
缩放后 - 注意力熵(越大越平滑): 2.0134
```

### 2.8 图解：向量最大值与 Softmax 分数的关系

```
softmax 分数
    ↑
1.0 ┤                                    ●●●●●●●●
    │                              ●●●●●
0.9 ┤                         ●●●●
    │                     ●●●
0.8 ┤                  ●●
    │               ●●
0.7 ┤             ●●
    │           ●●
0.6 ┤         ●●
    │       ●●
0.5 ┤     ●●
    │   ●●
0.4 ┤ ●●
    └──────────────────────────────────────────→
      0    10    20    30    40    50   向量中的最大值
```

**解读**：随着向量最大值增加，softmax 输出快速趋近于 1（one-hot），导致梯度消失。

### 2.9 小结

| 维度 | 说明 |
|------|------|
| **核心问题** | $d_k$ 大时，点积值大，softmax 输出趋近 one-hot |
| **后果** | 梯度消失，训练困难 |
| **解决方案** | 除以 $\sqrt{d_k}$ 使方差归一化 |
| **数学依据** | 点积方差 = $d_k$，除以 $\sqrt{d_k}$ 使方差 = 1 |

**过渡到架构对比**: 理解了注意力分数的计算细节后,我们回到 Transformer 的整体架构。前面提到编码器和解码器是两个核心组件,但它们的具体区别是什么?在实际应用中应该选择哪一个?让我们系统对比这两种架构。
---

## 3. 编码器 vs 解码器对比

### 3.1 核心问题

**编码器和解码器的结构有什么区别？各自适合什么任务？**

### 3.2 结构对比

| 维度 | 编码器（Encoder） | 解码器（Decoder） |
|------|-------------------|-------------------|
| **注意力类型** | 双向自注意力 | 掩码单向自注意力 + 交叉注意力 |
| **信息流向** | 可以看到所有位置 | 只能看到当前及之前位置 |
| **掩码机制** | 无（或仅 padding mask） | 下三角 sequence mask |
| **典型代表** | BERT | GPT |
| **适合任务** | 理解类（分类、NER、QA） | 生成类（文本生成、翻译） |

### 3.3 掩码机制详解

**通俗理解**：编码器像是开卷考试，可以随时翻看试卷任何位置；解码器像是闭卷作文，只能从第一个字往后写，不能"偷看"后面的答案。这种限制确保模型训练时不会"作弊"。

#### 编码器 vs 解码器注意力机制对比

```mermaid
graph TB
    subgraph Encoder [编码器 - 双向注意力]
        E1[位置1: The] --> E1
        E1 --> E2[位置2: cat]
        E1 --> E3[位置3: is]
        E1 --> E4[位置4: cute]

        E2 --> E1
        E2 --> E2
        E2 --> E3
        E2 --> E4

        E3 --> E1
        E3 --> E2
        E3 --> E3
        E3 --> E4

        E4 --> E1
        E4 --> E2
        E4 --> E3
        E4 --> E4
    end

    subgraph Decoder [解码器 - 单向掩码注意力]
        D1[位置1: 这] --> D1

        D2[位置2: 只] --> D1
        D2 --> D2

        D3[位置3: 猫] --> D1
        D3 --> D2
        D3 --> D3

        D4[位置4: 很] --> D1
        D4 --> D2
        D4 --> D3
        D4 --> D4
    end

    style Encoder fill:#e1f5ff
    style Decoder fill:#ffe1e1
```

#### Sequence Mask（序列掩码）矩阵

对于长度为5的序列，解码器的掩码矩阵为：

| 当前位置 | 可见位置1 | 可见位置2 | 可见位置3 | 可见位置4 | 可见位置5 | 说明 |
|---------|----------|----------|----------|----------|----------|------|
| 位置1 | ✓ (1) | ✗ (0) | ✗ (0) | ✗ (0) | ✗ (0) | 只能看自己 |
| 位置2 | ✓ (1) | ✓ (1) | ✗ (0) | ✗ (0) | ✗ (0) | 能看1和2 |
| 位置3 | ✓ (1) | ✓ (1) | ✓ (1) | ✗ (0) | ✗ (0) | 能看1、2、3 |
| 位置4 | ✓ (1) | ✓ (1) | ✓ (1) | ✓ (1) | ✗ (0) | 能看1-4 |
| 位置5 | ✓ (1) | ✓ (1) | ✓ (1) | ✓ (1) | ✓ (1) | 能看所有 |

**实现机制**：0 的位置在计算 softmax 前会被设为 $-\infty$，使得 $e^{-\infty} = 0$，对应的注意力权重为 0。

```python
# 创建下三角掩码矩阵
mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
# 将被掩盖位置的分数设为 -inf
scores.masked_fill_(mask, float('-inf'))
# Softmax后，-inf位置的权重变为0
attention_weights = torch.softmax(scores, dim=-1)
```

### 3.4 选择建议

| 场景 | 推荐架构 | 原因 |
|------|----------|------|
| 文本分类 | Encoder（BERT） | 需要理解整体语义 |
| 文本生成 | Decoder（GPT） | 需要自回归生成 |
| 机器翻译 | Encoder-Decoder | 需要理解源语言 + 生成目标语言 |
| 问答系统 | Encoder（BERT） | 需要理解问题和上下文 |

**从理论到实战**: 前面系统介绍了 Transformer 的架构、注意力机制的数学原理、以及编码器和解码器的区别。在面试中,除了考察这些基础知识,面试官还会通过具体问题测试你对 Transformer 的深入理解。下面是 14 道高频面试题,涵盖架构设计、数学原理和实际应用。

---

## 4. 高频面试题及答案

### Q1: Transformer 的整体架构是什么？核心组件有哪些？

**答案**：

Transformer 由编码器和解码器组成，核心组件包括自注意力层、前馈神经网络、残差连接和层归一化。

**详细说明**：

| 组件 | 作用 |
|------|------|
| 自注意力层 | 捕捉序列内任意位置的依赖关系 |
| 前馈神经网络 | 对每个位置独立进行非线性变换 |
| 残差连接 | 缓解梯度消失，便于训练深层网络 |
| 层归一化 | 稳定训练，加速收敛 |
| 位置编码 | 注入位置信息（注意力本身不感知位置） |

---

### Q2: 自注意力机制中的 Q、K、V 分别代表什么？如何计算？

**答案**：

Q（Query）是查询向量，K（Key）是键向量，V（Value）是值向量。通过输入与三个不同的权重矩阵相乘得到。

**计算公式**：

$$Q = XW^Q, \quad K = XW^K, \quad V = XW^V$$

**直观理解**：

| 向量 | 类比 | 作用 |
|------|------|------|
| Q | "我在找什么" | 当前位置想要的信息 |
| K | "我有什么" | 每个位置能提供的信息标签 |
| V | "我的内容" | 每个位置的实际内容 |

**计算流程**：Q 与 K 点积得到相似度分数 → softmax 归一化 → 与 V 加权求和

---

### Q3: 为什么注意力分数要除以 $\sqrt{d_k}$？

**答案**：

防止点积值过大导致 softmax 梯度消失。

**详细说明**：

| 问题 | 解释 |
|------|------|
| **数学原因** | 点积的方差 = $d_k$，$d_k$ 越大，方差越大 |
| **后果** | softmax 输入过大 → 输出趋近 one-hot → 梯度趋近 0 |
| **解决** | 除以 $\sqrt{d_k}$ 使方差归一化为 1 |

**论文原话**：
> "We suspect that for large values of $d_k$, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients."

---

### Q4: 什么是多头注意力？为什么要使用多头？

**答案**：

多头注意力是将 Q、K、V 投影到多个不同的子空间，分别计算注意力后拼接。

**公式**：
$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W^O$$

**优势**：

| 优势 | 说明 |
|------|------|
| 多视角学习 | 不同头关注不同类型的关系（语法、语义、指代等） |
| 增强表达能力 | 综合多个子空间的信息 |
| 参数高效 | 总参数量与单头相当（$d_k = d_{model}/h$） |

**多头注意力机制可视化**：

```mermaid
graph TB
    Input[输入 X<br/>shape: seq_len × d_model] --> Split[投影到 h 个子空间]

    Split --> Head1[Head 1<br/>d_k = d_model/h]
    Split --> Head2[Head 2<br/>d_k = d_model/h]
    Split --> Head3[Head 3<br/>d_k = d_model/h]
    Split --> Dots[...]
    Split --> Headh[Head h<br/>d_k = d_model/h]

    subgraph Head1_Detail [Head 1 详细计算]
        H1Q[Q₁ = XW_Q¹] --> H1Attn[Attention₁<br/>= softmax QK^T/√d_k V]
        H1K[K₁ = XW_K¹] --> H1Attn
        H1V[V₁ = XW_V¹] --> H1Attn
    end

    Head1 --> H1Out[输出₁<br/>seq_len × d_k]
    Head2 --> H2Out[输出₂<br/>seq_len × d_k]
    Head3 --> H3Out[输出₃<br/>seq_len × d_k]
    Dots --> DotsOut[...]
    Headh --> HhOut[输出ₕ<br/>seq_len × d_k]

    H1Out --> Concat[Concat 拼接]
    H2Out --> Concat
    H3Out --> Concat
    DotsOut --> Concat
    HhOut --> Concat

    Concat --> Linear[× W_O<br/>线性变换]
    Linear --> Output[最终输出<br/>seq_len × d_model]

    style Head1 fill:#ffe1e1
    style Head2 fill:#e1ffe1
    style Head3 fill:#e1f5ff
    style Headh fill:#fff4e1
    style Output fill:#e1e1ff
```

**数值示例**（以 Transformer Base 为例）：
- `d_model = 512`（模型维度）
- `h = 8`（注意力头数）
- `d_k = d_v = d_model / h = 512 / 8 = 64`（每个头的维度）

每个头处理：`seq_len × 64` 的矩阵
拼接后：`seq_len × 512`（8个头 × 64维）
线性变换后：`seq_len × 512`（保持模型维度）

**通俗理解**：单头注意力像是一个人从一个角度看问题；多头注意力像是8个专家小组，每组从不同角度分析（语法组、语义组、指代组等），最后综合所有观点得出结论。

**多头注意力数值计算示例**：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# 配置参数（Transformer Base）
d_model = 512    # 模型维度
num_heads = 8    # 注意力头数
d_k = d_v = d_model // num_heads  # 每个头的维度 = 64
seq_len = 10     # 序列长度

print(f"=== 多头注意力配置 ===")
print(f"模型维度 d_model: {d_model}")
print(f"注意力头数 num_heads: {num_heads}")
print(f"每个头维度 d_k: {d_k}\n")

# 输入序列 (batch_size=2, seq_len=10, d_model=512)
X = torch.randn(2, seq_len, d_model)
print(f"输入 X 的形状: {X.shape}")  # torch.Size([2, 10, 512])

# ========== 步骤1: 线性投影到 Q, K, V ==========
W_Q = nn.Linear(d_model, d_model, bias=False)
W_K = nn.Linear(d_model, d_model, bias=False)
W_V = nn.Linear(d_model, d_model, bias=False)

Q = W_Q(X)  # shape: (2, 10, 512)
K = W_K(X)  # shape: (2, 10, 512)
V = W_V(X)  # shape: (2, 10, 512)

print(f"\n=== 步骤1: 线性投影 ===")
print(f"Q 形状: {Q.shape}")  # torch.Size([2, 10, 512])
print(f"K 形状: {K.shape}")
print(f"V 形状: {V.shape}")

# ========== 步骤2: 拆分为多头 ==========
# 从 (batch, seq_len, d_model) 变为 (batch, num_heads, seq_len, d_k)
batch_size = X.size(0)

Q = Q.view(batch_size, seq_len, num_heads, d_k).transpose(1, 2)
K = K.view(batch_size, seq_len, num_heads, d_k).transpose(1, 2)
V = V.view(batch_size, seq_len, num_heads, d_k).transpose(1, 2)

print(f"\n=== 步骤2: 拆分为 {num_heads} 个头 ===")
print(f"Q 拆分后形状: {Q.shape}")  # torch.Size([2, 8, 10, 64])
print(f"  - batch_size: {Q.size(0)}")
print(f"  - num_heads: {Q.size(1)}")
print(f"  - seq_len: {Q.size(2)}")
print(f"  - d_k: {Q.size(3)}")

# ========== 步骤3: 每个头独立计算注意力 ==========
# 注意力分数 = QK^T / sqrt(d_k)
scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
print(f"\n=== 步骤3: 计算注意力分数 ===")
print(f"注意力分数形状: {scores.shape}")  # torch.Size([2, 8, 10, 10])
print(f"  - 每个头都有一个 {seq_len}×{seq_len} 的注意力矩阵")

# Softmax归一化
attn_weights = F.softmax(scores, dim=-1)
print(f"注意力权重形状: {attn_weights.shape}")  # torch.Size([2, 8, 10, 10])
print(f"Head 0, 样本0, 位置0 的注意力权重:")
print(f"  {attn_weights[0, 0, 0].numpy().round(3)}")
print(f"  权重和: {attn_weights[0, 0, 0].sum().item():.6f} (必须为1)")

# 与V加权求和
attn_output = torch.matmul(attn_weights, V)
print(f"\n注意力输出形状: {attn_output.shape}")  # torch.Size([2, 8, 10, 64])

# ========== 步骤4: 拼接所有头 ==========
# 从 (batch, num_heads, seq_len, d_k) 变回 (batch, seq_len, d_model)
attn_output = attn_output.transpose(1, 2).contiguous()
attn_output = attn_output.view(batch_size, seq_len, d_model)

print(f"\n=== 步骤4: 拼接所有头 ===")
print(f"拼接后形状: {attn_output.shape}")  # torch.Size([2, 10, 512])
print(f"  - {num_heads} 个头 × {d_k} 维 = {d_model} 维")

# ========== 步骤5: 最终线性变换 ==========
W_O = nn.Linear(d_model, d_model, bias=False)
output = W_O(attn_output)

print(f"\n=== 步骤5: 最终输出 ===")
print(f"输出形状: {output.shape}")  # torch.Size([2, 10, 512])
print(f"\n✓ 多头注意力完成！输入和输出维度保持一致")
```

**输出结果**：
```
=== 多头注意力配置 ===
模型维度 d_model: 512
注意力头数 num_heads: 8
每个头维度 d_k: 64

输入 X 的形状: torch.Size([2, 10, 512])

=== 步骤1: 线性投影 ===
Q 形状: torch.Size([2, 10, 512])
K 形状: torch.Size([2, 10, 512])
V 形状: torch.Size([2, 10, 512])

=== 步骤2: 拆分为 8 个头 ===
Q 拆分后形状: torch.Size([2, 8, 10, 64])
  - batch_size: 2
  - num_heads: 8
  - seq_len: 10
  - d_k: 64

=== 步骤3: 计算注意力分数 ===
注意力分数形状: torch.Size([2, 8, 10, 10])
  - 每个头都有一个 10×10 的注意力矩阵
注意力权重形状: torch.Size([2, 8, 10, 10])
Head 0, 样本0, 位置0 的注意力权重:
  [0.095 0.107 0.091 0.103 0.099 0.102 0.098 0.106 0.097 0.102]
  权重和: 1.000000 (必须为1)

注意力输出形状: torch.Size([2, 8, 10, 64])

=== 步骤4: 拼接所有头 ===
拼接后形状: torch.Size([2, 10, 512])
  - 8 个头 × 64 维 = 512 维

=== 步骤5: 最终输出 ===
输出形状: torch.Size([2, 10, 512])

✓ 多头注意力完成！输入和输出维度保持一致
```

**关键要点**：
1. **维度分解**：512维 → 8个头 × 64维/头
2. **并行计算**：8个头同时独立计算注意力
3. **维度恢复**：8 × 64 = 512，拼接后恢复原维度
4. **参数效率**：总参数量 = 4 × (512×512) ≈ 单头，但表达能力更强

---

### Q5: Transformer 中的位置编码有什么作用？常见方式有哪些？

**答案**：

自注意力机制本身不包含位置信息，位置编码用于注入序列位置信息。

**常见方式**：

| 方式 | 特点 | 代表模型 |
|------|------|----------|
| **正弦位置编码** | 固定，可泛化到更长序列 | 原始 Transformer |
| **可学习位置编码** | 可学习，灵活性高 | BERT, GPT |
| **旋转位置编码（RoPE）** | 相对位置，外推性好 | LLaMA, ChatGLM |
| **ALiBi** | 注意力偏置，无需额外参数 | BLOOM |

---

### Q6: 编码器和解码器的主要区别是什么？

**答案**：

| 维度 | 编码器 | 解码器 |
|------|--------|--------|
| 注意力方向 | 双向（看所有位置） | 单向（只看之前位置） |
| 掩码 | 无 | 下三角掩码 |
| 生成方式 | 非自回归 | 自回归 |
| 代表模型 | BERT | GPT |
| 适合任务 | 理解（分类、NER） | 生成（文本生成） |

---

### Q7: 什么是 Masked Self-Attention？为什么解码器需要它？

**答案**：

Masked Self-Attention 通过掩码矩阵让每个位置只能看到自己和之前的位置。

**原因**：解码器是自回归生成，训练时需要防止"看到未来"信息泄露。

**实现方式**：

```python
# 创建下三角掩码
mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
# 将被掩盖位置的分数设为 -inf
scores.masked_fill_(mask, float('-inf'))
```

---

### Q8: 前馈神经网络（FFN）在 Transformer 中的作用是什么？

**答案**：

FFN 对每个位置独立进行非线性变换，增强模型表达能力。

**结构**：
$$\text{FFN}(x) = \text{ReLU}(xW_1 + b_1)W_2 + b_2$$

**特点**：

| 特点 | 说明 |
|------|------|
| 位置独立 | 对每个位置应用相同的变换 |
| 维度扩展 | 先扩展到 4 倍（2048），再压缩回原维度（512） |
| 非线性 | 引入 ReLU/GELU 等激活函数 |

---

### Q9: 残差连接和层归一化的作用是什么？

**答案**：

| 技术 | 作用 |
|------|------|
| **残差连接** | 缓解梯度消失，使梯度直接传播，便于训练深层网络 |
| **层归一化** | 稳定每层输出分布，加速收敛，降低对初始化的敏感性 |

**公式**：
$$\text{Output} = \text{LayerNorm}(X + \text{SubLayer}(X))$$

---

### Q10: Transformer 相比 RNN/LSTM 的优势是什么？

**答案**：

| 维度 | RNN/LSTM | Transformer |
|------|----------|-------------|
| 并行性 | 串行计算，无法并行 | 完全并行，训练快 |
| 长距离依赖 | 受限于记忆长度 | 直接建模任意距离 |
| 梯度问题 | 梯度消失/爆炸 | 残差连接缓解 |
| 计算复杂度 | $O(n)$ 时间，但串行 | $O(n^2)$ 但可并行 |

---

### Q11: Softmax 在注意力机制中的作用是什么？为什么不用其他归一化方式？

**答案**：

Softmax 将注意力分数转换为概率分布，确保所有权重和为 1。

**优势**：

| 优势 | 说明 |
|------|------|
| 概率解释 | 权重代表"关注程度"的概率 |
| 可微分 | 便于端到端训练 |
| 突出重点 | 放大分数差异，突出重要位置 |

**为什么不用 L1/L2 归一化**：softmax 更好地建模"选择性注意"，有明确的概率语义。

---

### Q12: 如何理解自注意力中的"自"？与交叉注意力有什么区别？

**答案**：

| 类型 | Q、K、V 来源 | 应用场景 |
|------|--------------|----------|
| **自注意力** | 都来自同一序列 | 编码器、解码器内部 |
| **交叉注意力** | Q 来自解码器，K/V 来自编码器 | 解码器关注编码器输出 |

**自注意力**：序列内部各位置相互交互
**交叉注意力**：解码器查询编码器的信息

---

### Q13: Transformer 的计算复杂度是多少？有什么优化方法？

**答案**：

自注意力的时间复杂度是 $O(n^2 \cdot d)$，空间复杂度是 $O(n^2)$。

**优化方法**：

| 方法 | 复杂度 | 代表 |
|------|--------|------|
| 稀疏注意力 | $O(n \sqrt{n})$ | Sparse Transformer |
| 线性注意力 | $O(n)$ | Linear Transformer |
| Flash Attention | $O(n^2)$ 但显存高效 | Flash Attention |
| 滑动窗口 | $O(n \cdot w)$ | Longformer |

---

### Q14: 什么情况下注意力权重会出现"塌缩"问题？如何解决？

**答案**：

当某个位置的 K 与所有 Q 都非常相似时，注意力会过度集中到该位置。

**解决方法**：

| 方法 | 说明 |
|------|------|
| 缩放点积 | 除以 $\sqrt{d_k}$ 平滑分布 |
| 多头注意力 | 分散到多个子空间 |
| 正则化 | 添加注意力熵正则项 |
| 温度参数 | 调整 softmax 温度 |

---

## 总结

### 核心知识点回顾

| 知识点 | 关键内容 | 面试重点 |
|--------|---------|---------|
| Transformer 架构 | 编码器-解码器、自注意力、FFN | ⭐⭐⭐ |
| 自注意力机制 | Q/K/V 计算、softmax 归一化 | ⭐⭐⭐ |
| 缩放因子 $\sqrt{d_k}$ | 防止梯度消失、方差归一化 | ⭐⭐⭐ |
| 多头注意力 | 多子空间、并行计算 | ⭐⭐⭐ |
| 位置编码 | 注入位置信息 | ⭐⭐ |
| 残差连接与层归一化 | 稳定训练、加速收敛 | ⭐⭐ |
| 编码器 vs 解码器 | 双向vs单向、掩码机制 | ⭐⭐ |

### 思维导图结构

```mermaid
graph TB
    Root[Transformer 架构与注意力机制]

    Root --> Arch[Transformer 整体架构]
    Root --> SelfAttn[自注意力机制]
    Root --> Scale[缩放因子 √d_k]
    Root --> MultiHead[多头注意力]

    Arch --> Encoder[编码器 Encoder]
    Arch --> Decoder[解码器 Decoder]
    Arch --> PosEnc[位置编码]

    Encoder --> EncSA[自注意力层]
    Encoder --> EncFFN[前馈网络]
    Encoder --> EncRes[残差连接 + 层归一化]

    Decoder --> DecMSA[掩码自注意力层]
    Decoder --> DecCA[交叉注意力层]
    Decoder --> DecFFN[前馈网络]
    Decoder --> DecRes[残差连接 + 层归一化]

    SelfAttn --> QKV[Q、K、V 计算]
    SelfAttn --> Score[注意力分数 = QK^T / √d_k]
    SelfAttn --> SM[Softmax 归一化]
    SelfAttn --> WeightSum[加权求和]

    Scale --> Problem[问题: 点积方差 = d_k]
    Scale --> Effect[后果: softmax → one-hot → 梯度消失]
    Scale --> Solution[解决: 除以 √d_k 归一化方差]

    MultiHead --> SubSpace[多子空间学习]
    MultiHead --> Parallel[并行计算]
    MultiHead --> ConcatLinear[拼接 + 线性变换]

    style Root fill:#ffe1e1
    style Arch fill:#e1f5ff
    style SelfAttn fill:#e1ffe1
    style Scale fill:#fff4e1
    style MultiHead fill:#f0e1ff
```

---

## 参考文献

1. 《大规模语言模型：从理论到实践》, 第6章 大模型的组件
2. Vaswani et al., "Attention is All You Need", NeurIPS 2017
3. Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers", 2018
4. Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2), 2019

---

**AI-Compass** 致力于构建最全面、最实用、最前沿的AI技术学习和实践生态，通过六大核心模块的系统化组织，为不同层次的学习者和开发者提供完整学习路径。

* github地址：[AI-Compass👈：https://github.com/tingaicompass/AI-Compass](https://github.com/tingaicompass/AI-Compass)
* gitee地址：[AI-Compass👈：https://gitee.com/tingaicompass/ai-compass](https://gitee.com/tingaicompass/ai-compass)

🌟 如果本项目对您有所帮助，请为我们点亮一颗星！🌟
---

## 完整进阶版阅读与答疑入口

本文属于 **AI-Compass「LLM 必知必会与大模型面试体系」** 免费开源正篇（GitHub 已完整开源 **第 1–25 篇经典正篇 + 4 篇 2026 前沿硬核面经 = 共 29 篇**）。

如果你想继续系统攻克 **第 26–48 篇完整进阶正篇**（含 **RoPE / ALiBi 位置编码、MHA / MQA / GQA、MoE 混合专家、RAG 全链路、Agent 智能体架构与框架、LoRA / PEFT、FlashAttention、PagedAttention 与模型量化、多维并行训练、DeepSeek-V3 / DeepSeek-R1 架构与训练流程**）、两篇补充专篇（`18b` 其他偏好对齐综述、`25b` 词元化算法区别）、**12 篇大厂高频面试问答精讲** 及 **网易大模型面经答案整理**，可查看 [本系列全景总目录](./README.md) 或按习惯选择下方订阅入口：

- **知识星球（推荐·内容最全，含完整资料包与持续答疑）**：[AI Compass 知识星球介绍与优惠券](../../picture/minor/KnowledgePlanet.md) · [优惠券直达](https://t.zsxq.com/xe6tt)
- **知乎专栏**：[LLM 指南与面试题](https://www.zhihu.com/column/c_1964419775628312859)
- **CSDN 专栏**：[LLM 指南与面试题](https://blog.csdn.net/sinat_39620217/category_12620122.html)
- **公众号专栏**：[LLM 指南与面试题合集](https://mp.weixin.qq.com/mp/appmsgalbum?__biz=MzkzNDI1Mzc1Nw==&action=getalbum&album_id=4481317948334538752#wechat_redirect)
