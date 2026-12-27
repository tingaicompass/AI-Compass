# 必知必会：GRPO算法详解

**AI-Compass** 致力于构建最全面、最实用、最前沿的AI技术学习和实践生态，通过六大核心模块的系统化组织，为不同层次的学习者和开发者提供完整学习路径。

* github地址：[AI-Compass👈：https://github.com/tingaicompass/AI-Compass](https://github.com/tingaicompass/AI-Compass)
* gitee地址：[AI-Compass👈：https://gitee.com/tingaicompass/ai-compass](https://gitee.com/tingaicompass/ai-compass)

🌟 如果本项目对您有所帮助，请为我们点亮一颗星！🌟

## 1. GRPO算法详解

### 1.1 核心问题

**GRPO算法主要解决什么问题？具体的理论依据和实现逻辑是什么？**

### 1.2 原文核心要点

> GRPO（Group Relative Policy Optimization，群体相对策略优化）由DeepSeek团队在论文"DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models"中提出，并在DeepSeek-V2、DeepSeek-V3以及DeepSeek-R1的偏好对齐训练中得到了广泛应用。

GRPO的核心创新在于：**无需评论家模型，通过对同一问题采样一组输出并进行组内归一化，直接估计优势函数**，从而在大幅降低资源消耗的同时保持在线强化学习的探索能力。

### 1.3 PPO的问题与GRPO的解决方案

#### PPO存在的问题：

| 问题 | 具体表现 |
|------|---------|
| 评论家模型开销大 | 需要额外训练一个与演员模型同等规模的评论家模型，显存翻倍 |
| 训练复杂 | 涉及演员、评论家、奖励、参考四个模型的协同训练 |
| 方差估计不稳定 | GAE依赖评论家模型的价值估计，误差会累积传播 |

#### GRPO的解决方案：

**核心思想**：对同一个问题采样 $G$ 个输出，用**组内相对奖励**替代评论家模型的价值估计，实现无评论家的在线强化学习。

**优势**：
- 移除评论家模型，显存节省约50%
- 组内归一化天然适配数学推理等有明确对错的任务
- 保留在线探索能力，泛化能力优于DPO

下图展示了PPO与GRPO训练流程的对比：

```mermaid
graph TB
    subgraph PPO流程_36Ψ显存
        A1[预训练模型] --> A2[SFT监督微调]
        A2 --> A3[训练奖励模型]
        A3 --> A4{PPO训练}
        A4 --> A5[演员模型<br/>可更新 16Ψ]
        A4 --> A6[评论家模型<br/>可更新 16Ψ]
        A4 --> A7[奖励模型<br/>冻结 2Ψ]
        A4 --> A8[参考模型<br/>冻结 2Ψ]
        A5 --> A9[最终对齐模型]
        style A4 fill:#FFB6C1
        style A9 fill:#90EE90
    end

    subgraph GRPO流程_18Ψ显存
        B1[预训练模型] --> B2[SFT监督微调]
        B2 --> B3[训练奖励模型]
        B3 --> B4{GRPO训练}
        B4 --> B5[演员模型<br/>可更新 16Ψ]
        B4 --> B6[奖励模型<br/>冻结 2Ψ]
        B4 --> B7[参考模型<br/>冻结 2Ψ]
        B5 --> B8[最终对齐模型]
        style B4 fill:#87CEEB
        style B8 fill:#90EE90
    end

    A9 -.复杂度高<br/>4个模型.-> B8
    B8 -.简洁高效<br/>3个模型<br/>无评论家.-> A9
```

上图展示了PPO需要4个模型（36Ψ显存），而GRPO移除评论家模型后仅需3个模型（18Ψ显存）。

---

**那么，GRPO是如何在技术上实现这一目标的呢？** 核心在于其巧妙的组内归一化优势估计，下面我们深入剖析GRPO的数学原理。

### 1.4 GRPO优化目标详解

#### 优势函数计算

对于每个问题 $q$，GRPO从旧策略 $\pi_{\theta_{old}}$ 中采样一组输出 $\{o_1, o_2, \cdots, o_G\}$，奖励模型对每个输出打分得到 $\{r_1, r_2, \cdots, r_G\}$，然后通过**组内归一化**计算归一化优势：

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r})}$$

其中 $\mathbf{r} = \{r_1, r_2, \cdots, r_G\}$ 为组内所有奖励。

#### 完整优化目标

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}\left[q \sim P(Q),\ \{o_i\}_{i=1}^{G} \sim \pi_{\theta_{old}}(O|q)\right] \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \mathcal{L}_{i,t}$$

其中每个词元的损失项为：

$$\mathcal{L}_{i,t} = \min\left[\frac{\pi_\theta(o_{i,t} | q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t} | q, o_{i,<t})} \hat{A}_{i,t},\ \text{clip}\left(\frac{\pi_\theta(o_{i,t} | q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t} | q, o_{i,<t})},\ 1-\epsilon,\ 1+\epsilon\right) \hat{A}_{i,t}\right] - \beta \mathbb{D}_{KL}[\pi_\theta \| \pi_{ref}]$$

#### 符号说明

| 符号 | 含义 |
|------|------|
| $\theta$ | 当前策略模型（演员模型）参数 |
| $\theta_{old}$ | 旧策略模型参数（采样时使用） |
| $q$ | 问题/提示词 |
| $P(Q)$ | 问题分布 |
| $o_i$ | 第 $i$ 个输出序列 |
| $o_{i,t}$ | 第 $i$ 个序列的第 $t$ 个词元 |
| $G$ | 组内采样数量（通常4~64） |
| $\hat{A}_{i,t}$ | 归一化优势，对组内所有输出的奖励做均值-方差归一化 |
| $\epsilon$ | PPO裁剪阈值（通常0.2） |
| $\beta$ | KL散度惩罚系数 |
| $\pi_{ref}$ | 参考模型（通常是SFT后的模型，冻结） |
| $\mathbb{D}_{KL}[\pi_\theta \| \pi_{ref}]$ | 当前策略与参考策略的KL散度 |

#### KL散度估计：K3估计器

GRPO使用**K3估计器**来计算KL散度，相比PPO使用的K1估计器，K3具有**无偏且低方差**的特性：

$$\mathbb{D}_{KL}[\pi_\theta \| \pi_{ref}] \approx \frac{\pi_{ref}(o_{i,t}|q, o_{i,<t})}{\pi_\theta(o_{i,t}|q, o_{i,<t})} - \log\frac{\pi_{ref}(o_{i,t}|q, o_{i,<t})}{\pi_\theta(o_{i,t}|q, o_{i,<t})} - 1$$

令 $r = \frac{\pi_\theta}{\pi_{ref}}$，则 K3 估计器为 $(r - 1) - \log r$，而 K1 估计器为 $\log r = \log\frac{\pi_\theta}{\pi_{ref}}$。

| 估计器 | 公式 | 无偏性 | 方差 |
|--------|------|--------|------|
| K1（PPO使用） | $\log\frac{\pi_\theta}{\pi_{ref}}$ | 无偏 | 大 |
| K3（GRPO使用） | $(r-1) - \log r$ | 无偏 | **小** |

---

### 1.5 数值计算示例

假设对同一道数学题采样 $G=4$ 个解答，$\epsilon=0.2$，$\beta=0.04$：

**步骤1：奖励模型打分**

| 样本 $i$ | 输出描述 | 奖励 $r_i$ |
|---------|---------|-----------|
| 1 | 解题过程完整，答案正确 | 0.9 |
| 2 | 思路正确但计算错误 | 0.4 |
| 3 | 部分正确 | 0.5 |
| 4 | 完全错误 | 0.2 |

**步骤2：计算组内均值和标准差**

$$\text{mean}(\mathbf{r}) = \frac{0.9 + 0.4 + 0.5 + 0.2}{4} = 0.5$$

$$\text{std}(\mathbf{r}) = \sqrt{\frac{(0.4)^2 + (-0.1)^2 + (0)^2 + (-0.3)^2}{4}} \approx 0.25$$

**步骤3：计算归一化优势**

| 样本 $i$ | 奖励 $r_i$ | 归一化优势 $\hat{A}_i$ | 含义 |
|---------|-----------|----------------------|------|
| 1 | 0.9 | $(0.9-0.5)/0.25 = \mathbf{+1.6}$ | 显著优于组内平均，**大力鼓励** |
| 2 | 0.4 | $(0.4-0.5)/0.25 = \mathbf{-0.4}$ | 略低于平均，**轻微抑制** |
| 3 | 0.5 | $(0.5-0.5)/0.25 = \mathbf{0.0}$ | 恰好等于平均，**不更新** |
| 4 | 0.2 | $(0.2-0.5)/0.25 = \mathbf{-1.2}$ | 显著低于平均，**大力抑制** |

**步骤4：计算裁剪后的策略比值（以样本1某词元为例）**

假设该词元的概率比 $\frac{\pi_\theta}{\pi_{\theta_{old}}} = 1.35$，$\hat{A}_1 = 1.6$：

$$\text{clip}(1.35,\ 0.8,\ 1.2) = 1.2$$

$$\mathcal{L}_{1,t} = \min[1.35 \times 1.6,\ 1.2 \times 1.6] = \min[2.16,\ 1.92] = 1.92$$

裁剪机制防止了策略更新步幅过大，保证训练稳定性。

**关键洞察**：
- 组内归一化使模型学会区分**相对质量**而非绝对分数
- 即使奖励模型的绝对分数存在偏差，组内比较仍然有效
- 这对数学推理任务尤其重要——同一道题的多个解法可以直接比较相对质量

---

**上面的公式看起来比较复杂**，让我们用更直观的方式理解GRPO的工作原理。

### 1.6 通俗理解GRPO

#### 直观解释

想象你在训练一批学生参加数学竞赛：

1. **传统PPO方式**：除了学生（演员模型），还需要一位专职助教（评论家模型）实时评估每道题的难度和学生的潜力，成本极高。

2. **GRPO方式**：让4个学生同时做同一道题，然后根据他们**在这组内的相对表现**打分——做得最好的大力鼓励，做得最差的重点纠正。不需要专职助教，只要在组内比出高低即可。

#### 核心机制

当进行梯度更新时：
- **增大**组内奖励高于平均的输出的生成概率（$\hat{A} > 0$）
- **减小**组内奖励低于平均的输出的生成概率（$\hat{A} < 0$）
- **KL惩罚**防止策略偏离参考模型太远

#### 与PPO的三点核心差异

```mermaid
graph LR
    subgraph PPO
        P1[优势估计] --> P2[GAE<br/>依赖评论家模型]
        P3[KL惩罚位置] --> P4[加在奖励中<br/>词元级别]
        P5[KL估计方法] --> P6[K1估计器<br/>无偏但高方差]
    end

    subgraph GRPO
        G1[优势估计] --> G2[组内归一化<br/>无需评论家]
        G3[KL惩罚位置] --> G4[加在损失中<br/>正则化项]
        G5[KL估计方法] --> G6[K3估计器<br/>无偏且低方差]
    end

    style P2 fill:#FFB6C1
    style P4 fill:#FFB6C1
    style P6 fill:#FFB6C1
    style G2 fill:#90EE90
    style G4 fill:#90EE90
    style G6 fill:#90EE90
```

下图展示了GRPO的完整计算流程：

```mermaid
flowchart TD
    A[输入: 问题q] --> B[旧策略π_old采样G个输出]
    B --> C1[输出o1]
    B --> C2[输出o2]
    B --> C3[输出o3]
    B --> C4[输出oG]

    C1 --> D[奖励模型打分]
    C2 --> D
    C3 --> D
    C4 --> D

    D --> E1[r1, r2, ..., rG]
    E1 --> F[组内归一化<br/>A_i = r_i - mean / std]

    F --> G[PPO裁剪目标<br/>min clip × A_i]
    G --> H[减去KL散度惩罚<br/>β × D_KL π_θ || π_ref]
    H --> I[GRPO损失 J_GRPO]

    style A fill:#FFE4B5
    style I fill:#90EE90
    style F fill:#87CEEB
    style H fill:#FFB6C1
```

上图展示了从问题输入到计算GRPO损失的完整数据流。

---

**理解了理论原理后**，让我们看看如何用代码实现GRPO，这有助于加深对算法细节的理解。

### 1.7 GRPO代码实现

```python
import torch
import torch.nn.functional as F

def compute_grpo_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """
    组内归一化计算优势函数。
    rewards: shape (G,)，同一问题G个输出的奖励
    """
    mean = rewards.mean()
    std = rewards.std(unbiased=True) + 1e-8  # 防止除零
    return (rewards - mean) / std

def kl_divergence_k3(
    log_prob_theta: torch.Tensor,
    log_prob_ref: torch.Tensor,
) -> torch.Tensor:
    """
    K3估计器：无偏低方差的KL散度估计。
    D_KL(π_θ || π_ref) ≈ (r - 1) - log(r)，其中 r = π_θ / π_ref
    """
    # r = π_θ / π_ref = exp(log_π_θ - log_π_ref)
    log_ratio = log_prob_theta - log_prob_ref
    r = log_ratio.exp()
    return (r - 1) - log_ratio

def grpo_loss(
    log_probs_theta: torch.Tensor,
    log_probs_theta_old: torch.Tensor,
    log_probs_ref: torch.Tensor,
    rewards: torch.Tensor,
    epsilon: float = 0.2,
    beta: float = 0.04,
) -> torch.Tensor:
    """
    计算GRPO损失。

    log_probs_theta:     当前策略对数概率，shape (G, T)
    log_probs_theta_old: 旧策略对数概率，shape (G, T)
    log_probs_ref:       参考模型对数概率，shape (G, T)
    rewards:             奖励分数，shape (G,)
    epsilon:             PPO裁剪阈值
    beta:                KL散度惩罚系数
    """
    G, T = log_probs_theta.shape

    # 1. 计算组内归一化优势，shape (G,) -> (G, 1) 广播到 (G, T)
    advantages = compute_grpo_advantages(rewards).unsqueeze(1)  # (G, 1)

    # 2. 计算策略比值 π_θ / π_θ_old
    log_ratio = log_probs_theta - log_probs_theta_old  # (G, T)
    ratio = log_ratio.exp()

    # 3. PPO裁剪目标
    clipped_ratio = ratio.clamp(1 - epsilon, 1 + epsilon)
    policy_loss = torch.min(ratio * advantages, clipped_ratio * advantages)  # (G, T)

    # 4. K3估计器计算KL散度惩罚
    kl_penalty = kl_divergence_k3(log_probs_theta, log_probs_ref)  # (G, T)

    # 5. 合并损失（最大化目标，取负号变为最小化）
    loss = -(policy_loss - beta * kl_penalty).mean()

    return loss
```

---

**有了代码实现**，我们可以进一步梳理GRPO的完整训练流程。

### 1.8 GRPO实现逻辑总结

**训练流程**：

1. **采样阶段**：对每个问题 $q$，用旧策略 $\pi_{\theta_{old}}$ 采样 $G$ 个输出 $\{o_1, \cdots, o_G\}$
2. **打分阶段**：奖励模型对每个输出打分，得到 $\{r_1, \cdots, r_G\}$
3. **归一化阶段**：组内均值-方差归一化，得到优势 $\hat{A}_i$
4. **优化阶段**：用PPO裁剪目标 + K3 KL惩罚最大化 $\mathcal{J}_{\text{GRPO}}$
5. **更新旧策略**：每隔若干步将 $\theta_{old} \leftarrow \theta$

**重要注意事项**：
- 组大小 $G$ 是关键超参数，通常取4~64；$G$ 越大方差越小，但计算开销越大
- KL惩罚系数 $\beta$ 控制策略偏离参考模型的程度，通常取0.01~0.1
- GRPO特别适合有明确对错奖励信号的任务（如数学推理、代码生成）
- 对于奖励信号稀疏或噪声大的任务，组内归一化可能放大噪声，需谨慎

---

**了解了GRPO的完整原理后**，一个自然的问题是：GRPO和PPO、DPO有什么异同？各自的优劣势在哪里？下面我们从多个维度进行系统对比。

## 2. GRPO与PPO、DPO辨析

### 2.1 核心问题

**对比GRPO、PPO和DPO，三者各有什么特点？**

### 2.2 三维度对比总览

在大模型对齐的方法中，PPO、DPO和GRPO如同三种不同的教学策略，各有其适用场景。

| 对比维度 | PPO | DPO | GRPO |
|---------|-----|-----|------|
| 计算资源 | 多（36Ψ显存） | 少（18Ψ显存） | 中（18Ψ显存） |
| 训练稳定性 | 低 | 高 | 中 |
| 泛化能力 | 强 | 较弱 | 强 |
| 学习方式 | 在线 | 离线 | 在线 |
| 评论家模型 | 需要 | 不需要 | **不需要** |
| 奖励模型 | 需要 | 不需要 | 需要 |
| 适用任务 | 通用 | 通用 | 推理/代码 |

下图展示了三种方法的架构对比：

```mermaid
graph TB
    subgraph DPO架构_18Ψ
        D1[演员模型<br/>可更新 16Ψ]
        D2[参考模型<br/>冻结 2Ψ]
        D3[偏好数据集<br/>离线]
        style D1 fill:#87CEEB
    end

    subgraph GRPO架构_18Ψ
        G1[演员模型<br/>可更新 16Ψ]
        G2[奖励模型<br/>冻结 2Ψ]
        G3[参考模型<br/>冻结 2Ψ]
        G4[在线采样G个输出]
        style G1 fill:#90EE90
        style G4 fill:#90EE90
    end

    subgraph PPO架构_36Ψ
        P1[演员模型<br/>可更新 16Ψ]
        P2[评论家模型<br/>可更新 16Ψ]
        P3[奖励模型<br/>冻结 2Ψ]
        P4[参考模型<br/>冻结 2Ψ]
        style P1 fill:#FFB6C1
        style P2 fill:#FFB6C1
    end
```

---

### 2.3 计算资源方面

假设所有模型参数量均为 $\Psi$，使用FP16/BF16精度。

#### PPO训练过程

| 模型 | 是否需要梯度更新 | 显存占用 |
|------|----------------|---------|
| 演员模型 | 是 | 16Ψ |
| 评论家模型 | 是 | 16Ψ |
| 奖励模型 | 否 | 2Ψ |
| 参考模型 | 否 | 2Ψ |
| **总计** | - | **36Ψ** |

#### GRPO训练过程

| 模型 | 是否需要梯度更新 | 显存占用 |
|------|----------------|---------|
| 演员模型 | 是 | 16Ψ |
| 奖励模型 | 否 | 2Ψ |
| 参考模型 | 否 | 2Ψ |
| **总计** | - | **20Ψ** |

> 注：实际实现中旧策略 $\pi_{\theta_{old}}$ 通常通过保存参数快照实现，不额外占用显存。

**结论**：GRPO通过移除评论家模型，将显存需求从36Ψ降至约20Ψ，**节省约44%的显存**，与DPO相当，远优于PPO。

---

### 2.4 训练稳定性方面

| 方面 | PPO | DPO | GRPO |
|------|-----|-----|------|
| 超参数数量 | 众多 | 只有 $\beta$ | 中等（$G$、$\epsilon$、$\beta$） |
| 方差控制 | GAE（依赖评论家） | 无需（离线） | 组内归一化 |
| 奖励破解风险 | 中 | 低 | 中（需监控） |
| 调参难度 | 高 | 低 | 中 |

GRPO需要调节的主要超参数：
- 组大小 $G$：控制方差与计算开销的权衡
- 裁剪阈值 $\epsilon$：控制策略更新幅度（通常0.2）
- KL惩罚系数 $\beta$：控制偏离参考模型的程度（通常0.01~0.1）

---

### 2.5 效果方面：GRPO在推理任务上的优势

**通俗理解**：PPO像是"全科家教"——什么任务都能教，但成本极高。DPO像是"刷题册"——只能从固定题目中学，遇到新题型容易懵。GRPO像是"小组竞赛"——让学生互相比较，特别适合有明确对错的数学题，但对于主观性强的任务（如写作风格）效果有限。

#### GRPO在推理任务上表现突出的原因

| 特点 | 说明 |
|------|------|
| 组内归一化天然适配 | 数学题有明确对错，同一题的多个解法可以直接比较相对质量 |
| 在线探索 | 模型自己生成解答，能探索新的推理路径 |
| 无需配对偏好数据 | 只需奖励模型打分，数据构造更简单 |
| 规则奖励友好 | 可以用规则（答案是否正确）替代奖励模型，完全避免奖励破解 |

#### GRPO的局限性

| 局限 | 原因 |
|------|------|
| 依赖奖励模型 | 奖励模型质量直接决定上限，奖励破解风险依然存在 |
| 组内方差放大 | 当奖励信号噪声大时，归一化会放大噪声 |
| 计算开销仍较高 | 每步需要采样G个输出，推理成本是DPO的G倍 |
| 主观任务效果有限 | 对于写作风格等主观任务，组内比较不如配对偏好数据直接 |

### 2.6 GRPO vs PPO vs DPO 训练流程对比

```mermaid
flowchart LR
    subgraph DPO流程
        A1[SFT模型] --> B1[参考模型-冻结]
        A1 --> C1[演员模型-可更新]
        D1[离线偏好数据集] --> E1[计算DPO损失]
        B1 --> E1
        C1 --> E1
        E1 --> F1[对齐模型]
    end

    subgraph GRPO流程
        A2[SFT模型] --> B2[参考模型-冻结]
        A2 --> C2[演员模型-可更新]
        G2[奖励模型-冻结] --> H2[在线采样G个输出]
        C2 --> H2
        H2 --> I2[组内归一化优势]
        I2 --> J2[PPO裁剪+KL惩罚]
        B2 --> J2
        J2 --> K2[对齐模型]
    end

    subgraph PPO流程
        A3[SFT模型] --> B3[参考模型-冻结]
        A3 --> C3[演员模型-可更新]
        G3[奖励模型-冻结] --> I3[PPO优化]
        B3 --> I3
        C3 --> I3
        J3[评论家模型-可更新] --> I3
        I3 --> K3[对齐模型]
    end
```

上图直观展示了三种方法的核心差异：DPO离线无奖励模型，GRPO在线无评论家，PPO在线需要全部四个模型。

---

## 3. 高频面试题及答案

### Q1: 什么是GRPO？它与PPO有什么区别？（基础）

**答案**：

GRPO（Group Relative Policy Optimization，群体相对策略优化）是DeepSeek团队提出的一种在线强化学习对齐方法，核心创新是**用组内归一化替代评论家模型**来估计优势函数。

**主要区别**：

| 方面 | PPO | GRPO |
|------|-----|------|
| 评论家模型 | 需要（额外16Ψ显存） | 不需要 |
| 优势估计 | GAE（依赖评论家） | 组内归一化 |
| KL惩罚位置 | 加在奖励中 | 加在损失中 |
| KL估计器 | K1（高方差） | K3（低方差） |
| 显存占用 | 36Ψ | ~20Ψ |
| 适用任务 | 通用 | 推理/代码尤佳 |

---

### Q2: 请解释GRPO的优势函数计算及其直观含义（进阶）

**答案**：

**优势函数**：
$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r})}$$

**直观含义**：
1. **目标**：让模型学会在同一问题的多个解答中区分相对好坏
2. **机制**：
   - 奖励高于组内平均的输出，优势为正，**增大**其生成概率
   - 奖励低于组内平均的输出，优势为负，**减小**其生成概率
3. **优点**：不依赖评论家模型，用组内相对比较替代绝对价值估计
4. **适配性**：对数学推理等有明确对错的任务天然友好

**类比理解**：就像班级考试后按排名打分，而不是按绝对分数——即使整体难度变化，组内排名仍然稳定可靠。

---

### Q3: GRPO中的K3估计器相比K1有什么优势？（进阶）

**答案**：

**K1估计器**（PPO使用）：$\log\frac{\pi_\theta}{\pi_{ref}}$

**K3估计器**（GRPO使用）：$(r-1) - \log r$，其中 $r = \frac{\pi_\theta}{\pi_{ref}}$

**优势对比**：

| 特性 | K1 | K3 |
|------|----|----|
| 无偏性 | 无偏 | 无偏 |
| 方差 | 大 | **小** |
| 数值稳定性 | 一般 | **更好** |

**为什么K3方差更小**：K3利用了KL散度的凸性，通过引入额外的 $(r-1)$ 项来抵消部分方差，在 $r \approx 1$（策略变化不大）时尤其稳定。

---

### Q4: 为什么GRPO特别适合数学推理任务？（基础）

**答案**：

**三个关键原因**：

1. **奖励信号明确**：数学题答案对错清晰，可以用规则直接判断（如答案是否等于标准答案），无需训练复杂的奖励模型，从根本上避免奖励破解。

2. **组内比较天然有效**：同一道题的多个解法可以直接比较相对质量——正确解法 vs 错误解法，完整推理 vs 不完整推理，组内归一化能准确捕捉这种差异。

3. **在线探索有价值**：数学推理存在多种正确解法，在线采样能让模型探索不同推理路径，而DPO的离线学习无法发现新解法。

**DeepSeek-R1的实践**：DeepSeek-R1在数学和代码任务上大量使用GRPO，配合规则奖励（答案正确性 + 格式规范性），取得了显著效果。

---

### Q5: GRPO中组大小G如何选择？（基础）

**答案**：

**G的作用**：控制优势估计的方差与计算开销之间的权衡。

| G的取值 | 优势估计方差 | 计算开销 | 适用场景 |
|---------|------------|---------|---------|
| G较小（4~8） | 较大 | 低 | 资源有限，快速验证 |
| G中等（16~32） | 中等 | 中 | 常规训练 |
| G较大（64+） | 较小 | 高 | 追求最佳效果 |

**选择建议**：
- 通常取值范围：4~64
- DeepSeek论文中常用 G=8 或 G=16
- 可以通过验证集上的奖励方差来判断G是否足够大
- 当奖励信号噪声大时，适当增大G以降低方差

---

### Q6: GRPO与RLOO有什么异同？（进阶）

**答案**：

两者都是基于组内采样的无评论家强化学习方法，但在基线计算上有所不同：

| 方面 | RLOO | GRPO |
|------|------|------|
| 基线计算 | 留一法：第 $i$ 个样本的基线是其余 $k-1$ 个样本的平均奖励 | 全组均值：所有 $G$ 个样本的平均奖励 |
| 归一化 | 不做方差归一化 | 做均值-方差归一化 |
| KL处理 | 通常不显式加KL惩罚 | 在损失中加K3 KL惩罚 |
| 裁剪机制 | 无PPO裁剪 | 有PPO裁剪（$\epsilon$） |

**核心差异**：GRPO在RLOO的基础上增加了方差归一化、PPO裁剪和K3 KL惩罚，训练更稳定，但超参数也更多。

---

### Q7: 如何防止GRPO训练中的奖励破解？（进阶）

**答案**：

**奖励破解**：模型找到奖励模型的漏洞，生成高奖励但实际质量差的输出。

**GRPO中的防破解机制**：

1. **KL散度惩罚**：通过 $\beta \mathbb{D}_{KL}[\pi_\theta \| \pi_{ref}]$ 约束策略不偏离参考模型太远，防止极端优化。

2. **PPO裁剪**：限制每步策略更新幅度，避免单步跳变到奖励破解区域。

3. **使用规则奖励**：对于数学、代码等任务，用规则判断答案正确性，从根本上消除奖励模型漏洞。

**实践建议**：
- 监控输出长度分布，长度异常增长往往是奖励破解的早期信号
- 定期用人工评估验证奖励模型与真实质量的相关性
- 适当增大 $\beta$ 以加强KL约束

---

### Q8: GRPO、PPO、DPO分别适用于什么场景？（综合）

**答案**：

| 场景 | 推荐方法 | 理由 |
|------|---------|------|
| 数学推理/代码生成 | **GRPO** | 规则奖励明确，组内比较天然有效 |
| 资源极度有限 | **DPO** | 无需奖励模型，显存最少 |
| 追求最佳通用效果 | **PPO** | 在线学习+评论家模型，泛化最强 |
| 快速迭代验证 | **DPO** | 实现简单，无需在线采样 |
| 偏好数据有限 | **GRPO/PPO** | 在线探索，不依赖大量配对数据 |
| 主观性强的任务 | **DPO/PPO** | 配对偏好数据更能捕捉主观偏好 |

**实践建议**：
- 数学/代码任务：优先GRPO，配合规则奖励
- 通用对话任务：DPO快速验证，PPO精调
- 资源有限时：DPO或GRPO（均比PPO省显存）

下图展示了三种方法的选择决策流程：

```mermaid
flowchart TD
    A[选择对齐方法] --> B{任务类型?}
    B -->|数学/代码<br/>有明确对错| C[优先GRPO<br/>规则奖励+组内比较]
    B -->|通用对话<br/>主观偏好| D{显存资源充足?}

    D -->|否<br/>显存<20Ψ| E[选择DPO<br/>离线偏好数据]
    D -->|是<br/>显存≥36Ψ| F{追求最佳效果?}

    F -->|否<br/>快速验证| G[选择DPO<br/>训练稳定快速]
    F -->|是<br/>生产部署| H[选择PPO<br/>在线学习泛化强]

    C --> I[实施建议:<br/>规则奖励+G=8~16]
    E --> J[实施建议:<br/>先SFT正例再DPO]
    G --> J
    H --> K[实施建议:<br/>PPO稳定训练<br/>多监控指标]

    style C fill:#90EE90
    style E fill:#87CEEB
    style G fill:#87CEEB
    style H fill:#FFE4B5
    style K fill:#FFB6C1
```

---

## 4. 大厂常见面试题

本节面试题来源于互联网公开的大厂面试真题和高频考点。

### Q9: DeepSeek-R1为什么选择GRPO而不是PPO？（进阶）

**出处**：字节跳动/百度/大模型对齐岗

**答案**：

DeepSeek-R1选择GRPO的核心原因有三：

1. **任务特性匹配**：R1主要针对数学推理和代码生成，这类任务有明确的对错奖励信号（答案是否正确），组内归一化天然有效，无需复杂的评论家模型。

2. **资源效率**：移除评论家模型后，显存节省约44%，在相同资源下可以训练更大的模型或使用更大的批次。

3. **规则奖励避免奖励破解**：R1使用规则判断答案正确性（而非神经网络奖励模型），从根本上消除了奖励破解风险，而GRPO的框架天然支持这种规则奖励。

**补充**：R1还引入了格式奖励（要求模型输出`<think>...</think>`格式的推理链），GRPO的组内比较能有效区分有推理链和无推理链的输出质量差异。

---

### Q10: 从数学角度解释GRPO为何能替代评论家模型？（进阶）

**出处**：预测题（结合PPO/GRPO知识）

**答案**：

PPO中评论家模型的作用是估计**基线** $V(s_t)$，用于计算优势函数 $A(s_t, a_t) = Q(s_t, a_t) - V(s_t)$，从而降低策略梯度的方差。

GRPO的核心洞察是：**对于序列级奖励任务（如LLM生成），同一问题的多个输出的平均奖励是基线的天然近似**。

具体地：
$$\hat{A}_i = r_i - \underbrace{\frac{1}{G}\sum_{j=1}^G r_j}_{\approx V(q)}$$

这里 $\frac{1}{G}\sum_j r_j$ 近似了状态价值 $V(q)$（即在问题 $q$ 下的期望奖励），而无需单独训练一个评论家网络来估计它。

进一步做方差归一化 $\hat{A}_i \leftarrow \hat{A}_i / \text{std}(\mathbf{r})$，使优势的量纲统一，等价于自适应调整学习率，提升训练稳定性。

---

### Q11: 在实际项目中，如何决定用GRPO还是DPO进行对齐？（综合）

**出处**：预测题

**答案**：

决策取决于四个维度的权衡：

| 决策维度 | 选GRPO | 选DPO |
|---------|--------|-------|
| 任务类型 | 数学推理、代码生成（有明确对错） | 通用对话、写作风格（主观偏好） |
| 数据形式 | 只有问题+奖励信号 | 有配对偏好数据（chosen/rejected） |
| 在线探索需求 | 需要探索新解法 | 偏好数据已足够覆盖分布 |
| 计算资源 | 有奖励模型，显存约20Ψ | 无奖励模型，显存约18Ψ |

**实践经验**：
- 数学/代码任务：GRPO + 规则奖励是目前最佳实践（DeepSeek-R1验证）
- 通用对话任务：DPO先行快速验证，效果不足再考虑GRPO/PPO
- 两者可以结合：先用DPO做初步对齐，再用GRPO在特定能力上精调

---

## 5. 总结

### 5.1 总结对比表

| 维度 | PPO | DPO | GRPO |
|------|-----|-----|------|
| **核心思想** | 显式奖励+评论家估计优势 | 隐式奖励+直接优化 | 组内归一化+无评论家 |
| **模型数量** | 4个（演员+评论家+奖励+参考） | 2个（演员+参考） | 3个（演员+奖励+参考） |
| **显存占用** | 36Ψ | 18Ψ | ~20Ψ |
| **超参数** | 多个 | 1个（β） | 中等（G、ε、β） |
| **训练稳定性** | 低 | 高 | 中 |
| **泛化能力** | 强（在线学习） | 较弱（离线学习） | 强（在线学习） |
| **KL估计** | K1（高方差） | 隐式 | K3（低方差） |
| **适用任务** | 通用 | 通用 | 推理/代码尤佳 |
| **代表应用** | InstructGPT | Llama-2-Chat | DeepSeek-R1 |

### 5.2 核心知识点回顾

| 概念 | 关键词 | 一句话总结 |
|------|--------|----------|
| GRPO核心思想 | Group Relative | 组内归一化替代评论家模型，无需额外价值网络 |
| 优势函数 | $\hat{A}_i = (r_i - \text{mean})/\text{std}$ | 组内均值-方差归一化，捕捉相对质量 |
| K3估计器 | $(r-1) - \log r$ | 无偏低方差的KL散度估计，优于K1 |
| PPO裁剪 | $\text{clip}(\cdot, 1-\epsilon, 1+\epsilon)$ | 限制策略更新幅度，防止训练不稳定 |
| 组大小G | 方差-开销权衡 | G越大方差越小，但推理开销越高 |
| 规则奖励 | 避免奖励破解 | 数学/代码任务用规则判断对错，消除奖励模型漏洞 |
| 显存对比 | ~20Ψ vs 36Ψ | GRPO比PPO节省约44%显存 |
| 在线学习 | 探索能力 | GRPO保留在线探索，泛化优于DPO |

### 5.3 思维导图结构

```
GRPO算法详解
├── 1. GRPO算法
│   ├── 核心思想：组内归一化替代评论家模型
│   ├── 优势函数：A_i = (r_i - mean) / std
│   ├── 优化目标：PPO裁剪 + K3 KL惩罚
│   ├── K3估计器：(r-1) - log(r)，无偏低方差
│   ├── 训练流程：采样G个输出 → 打分 → 归一化 → 优化
│   └── 代码实现：compute_grpo_advantages + grpo_loss
├── 2. GRPO vs PPO vs DPO对比
│   ├── 计算资源：GRPO(~20Ψ) ≈ DPO(18Ψ) << PPO(36Ψ)
│   ├── 训练稳定性：DPO > GRPO > PPO
│   ├── 泛化能力：PPO ≈ GRPO > DPO
│   └── 适用任务：GRPO(推理/代码) / DPO(通用) / PPO(通用精调)
└── 3. 实践选择
    ├── 数学/代码任务 → GRPO + 规则奖励
    ├── 资源有限/快速验证 → DPO
    └── 追求最佳通用效果 → PPO
```

---

## 参考文献

1. Shao, Z., et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." arXiv 2024.
2. DeepSeek-AI. "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning." arXiv 2025.
3. DeepSeek-AI. "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model." arXiv 2024.
4. Schulman, J., et al. "Proximal Policy Optimization Algorithms." arXiv 2017.
5. Hu, J., et al. "REINFORCE++: A Simple and Efficient Approach for Aligning Large Language Models." arXiv 2025.
6. Ahmadian, A., et al. "Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs." arXiv 2024.

**AI-Compass** 致力于构建最全面、最实用、最前沿的AI技术学习和实践生态，通过六大核心模块的系统化组织，为不同层次的学习者和开发者提供完整学习路径。

* github地址：[AI-Compass👈：https://github.com/tingaicompass/AI-Compass](https://github.com/tingaicompass/AI-Compass)
* gitee地址：[AI-Compass👈：https://gitee.com/tingaicompass/ai-compass](https://gitee.com/tingaicompass/ai-compass)

🌟 如果本项目对您有所帮助，请为我们点亮一颗星！🌟
---

## 完整进阶版阅读与答疑入口

本文属于 **AI-Compass「LLM 必知必会与大模型面试体系」** 免费开源正篇（GitHub 已完整开源 **第 1–25 篇经典正篇 + 4 篇 2026 前沿硬核面经 = 共 29 篇**）。

如果你想继续系统攻克 **第 26–48 篇完整进阶正篇**（含 **RoPE / ALiBi 位置编码、MHA / MQA / GQA、MoE 混合专家、RAG 全链路、Agent 智能体架构与框架、LoRA / PEFT、FlashAttention、PagedAttention 与模型量化、多维并行训练、DeepSeek-V3 / DeepSeek-R1 架构与训练流程**）、两篇补充专篇（`18b` 其他偏好对齐综述、`25b` 词元化算法区别）、**12 篇大厂高频面试问答精讲** 及 **网易大模型面经答案整理**，可查看 [本系列全景总目录](./README.md) 或按习惯选择下方订阅入口：

- **知识星球（推荐·内容最全，含完整资料包与持续答疑）**：[AI Compass 知识星球介绍与优惠券](../../picture/minor/KnowledgePlanet.md) · [优惠券直达](https://t.zsxq.com/Tj1eS)
- **知乎专栏**：[LLM 指南与面试题](https://www.zhihu.com/column/c_1964419775628312859)
- **CSDN 专栏**：[LLM 指南与面试题](https://blog.csdn.net/sinat_39620217/category_12620122.html)
- **公众号专栏**：[LLM 指南与面试题合集](https://mp.weixin.qq.com/mp/appmsgalbum?__biz=MzkzNDI1Mzc1Nw==&action=getalbum&album_id=4481317948334538752#wechat_redirect)
