# 必知必会：垂类监督微调详解

**AI-Compass** 致力于构建最全面、最实用、最前沿的AI技术学习和实践生态，通过六大核心模块的系统化组织，为不同层次的学习者和开发者提供完整学习路径。

* github地址：[AI-Compass👈：https://github.com/tingaicompass/AI-Compass](https://github.com/tingaicompass/AI-Compass)
* gitee地址：[AI-Compass👈：https://gitee.com/tingaicompass/ai-compass](https://gitee.com/tingaicompass/ai-compass)

🌟 如果本项目对您有所帮助，请为我们点亮一颗星！🌟

---

## 1. 垂类微调概述

### 1.1 核心问题

**在进行垂类微调时，通常是选择基座模型还是聊天模型？如何快速拿到一个可用模式化的？**

### 1.2 原文核心要点

> 大模型算法同学在入项需求使用现有模型对某场景评估效果时，通用大模型往往达不到项目要求。这时候一般会选择先经济地用少量数据对大模型进行监督微调，微调主要可分为参数高效的微调和全参数微调（全参数微调效果更好），以提升在具体垂类场景上的效果。

> 在进行垂类微调时，通常是选择基座模型还是聊天模型？如何快速拿到一个可用模式化的？

### 1.3 基座模型 vs 聊天模型的选择

> 这是垂类微调的第一个关键决策。选对模型类型可以事半功倍，选错则可能事倍功半。下面我们详细对比两种模型的特点和适用场景。

#### 基本定义

| 模型类型 | 说明 | 特点 |
|---------|------|------|
| **基座模型（Base Model）** | 仅经过预训练的原始模型 | 具有强大的语言理解能力，但缺乏指令遵循能力 |
| **聊天模型（Chat Model）** | 经过SFT+RLHF对齐的模型 | 具备良好的指令遵循和对话能力 |

#### 选择建议

| 场景 | 推荐模型 | 原因 |
|------|---------|------|
| 少量数据快速验证 | 聊天模型 | 已具备指令遵循能力，微调收敛快 |
| 大量领域数据训练 | 基座模型 | 避免对齐带来的偏置，效果上限更高 |
| 格式化输出任务 | 聊天模型 | 对输出格式的遵循更好 |

#### 模型选择决策流程

下图帮助你快速决策应该选择哪种模型类型：

```mermaid
flowchart TD
    Start[开始垂类微调] --> Q1{数据量是否<br/>充足?}
    Q1 -->|<1000条| Small[数据量较小]
    Q1 -->|>5000条| Large[数据量充足]
    Q1 -->|1000-5000条| Medium[中等数据量]

    Small --> Q2{是否需要<br/>格式化输出?}
    Q2 -->|是| ChatSmall[选择聊天模型]
    Q2 -->|否| Q3{开发周期<br/>是否紧张?}
    Q3 -->|是| ChatSmall
    Q3 -->|否| BaseSmall[选择基座模型<br/>+更多数据增强]

    Medium --> Q4{是否有<br/>通用数据混合?}
    Q4 -->|是| ChatMedium[聊天模型<br/>推荐]
    Q4 -->|否| BaseMedium[基座模型<br/>可选]

    Large --> Q5{是否追求<br/>效果上限?}
    Q5 -->|是| BaseLarge[选择基座模型]
    Q5 -->|否| ChatLarge[选择聊天模型<br/>更快收敛]

    ChatSmall --> Result1[快速验证原型]
    BaseSmall --> Result2[长期优化方案]
    ChatMedium --> Result3[平衡方案]
    BaseMedium --> Result4[深度定制方案]
    BaseLarge --> Result5[最优效果方案]
    ChatLarge --> Result6[快速上线方案]

    style Start fill:#e1f5fe
    style ChatSmall fill:#c8e6c9
    style BaseSmall fill:#fff9c4
    style ChatMedium fill:#c8e6c9
    style BaseMedium fill:#fff9c4
    style BaseLarge fill:#fff9c4
    style ChatLarge fill:#c8e6c9
```

上图展示了基于数据量、格式要求、开发周期等因素的模型选择决策树。

### 1.4 通俗理解
![基座模型与聊天模型选择类比图](https://pic1.imgdb.cn/item/69f35d3a0b8cf5f62932a084.png)
#### 直观类比

想象你要培训一个员工处理特定业务：
- **基座模型**就像一个知识渊博但从未工作过的毕业生，需要从头教起工作规范
- **聊天模型**就像一个已经有工作经验的员工，只需要教授新的业务知识

#### 核心要点

- 聊天模型已经学会了"如何回答问题"，基座模型还没有
- 数据量少时，聊天模型能更快达到可用状态
- 数据量充足时，基座模型的效果天花板可能更高

---

## 2. 垂类微调的数据构造

> 选好了模型，下一步就是准备高质量的训练数据。数据质量直接决定了微调效果的上限。

### 2.1 核心问题

**如何高质量地构造垂类微调数据？有哪些数据构造策略？**

### 2.2 原文核心要点

> 在有可能扩展至下属的某个任务时，我们还会考虑使用更多的高质量数据进行微调，以使模型在各类任务上都有较好表现。打分可以是模型自身，直接用打分的结果进行过滤或用于偏好数据进行对齐训练。

> 有不少团队声称使用了一些具体的策略来增强特定类型任务的能力，比如使用"推理能力增强"来进一步提升大模型在复杂推理上的能力，这需要构造具体类型的训练数据以增强。

### 2.3 数据构造策略

#### 策略一：模型自身打分过滤

| 步骤 | 操作 | 说明 |
|------|------|------|
| 1 | 生成候选回答 | 使用模型生成多个回答 |
| 2 | 自我评分 | 让模型对回答质量打分 |
| 3 | 过滤低质量数据 | 保留高分回答作为训练数据 |
| 4 | 构造偏好对 | 高分为chosen，低分为rejected |

#### 策略二：能力增强数据

| 能力类型 | 数据特点 | 应用场景 |
|---------|---------|---------|
| 推理能力增强 | 包含详细推理步骤 | 数学、逻辑推理任务 |
| 代码能力增强 | 代码+注释+测试用例 | 编程助手场景 |
| 知识问答增强 | 领域知识QA对 | 垂类知识问答 |

### 2.4 数据质量的重要性

> 在前面的领域和聊天数据里，已经进行了一些关于假设对问题评价时怎么处理，该选择怎么选择的问题用于大模型进行对齐训练处理的讨论。

#### 数据质量维度

| 维度 | 说明 | 检查方法 |
|------|------|---------|
| **准确性** | 答案是否正确 | 人工抽检/专家评审 |
| **完整性** | 回答是否完整 | 覆盖率检查 |
| **一致性** | 格式是否统一 | 自动化校验 |
| **多样性** | 问题类型是否丰富 | 聚类分析 |

#### 数据质量评估流程
![垂类微调数据质量评估流程图](https://pic1.imgdb.cn/item/69f35d3d0b8cf5f62932a085.png)
下图展示了垂类微调数据质量评估的完整流程：

```mermaid
flowchart LR
    Data[原始数据] --> Check1[准确性检查]
    Check1 --> Pass1{是否通过?}
    Pass1 -->|否| Filter1[过滤/修正]
    Pass1 -->|是| Check2[完整性检查]

    Check2 --> Pass2{是否通过?}
    Pass2 -->|否| Filter2[补充缺失信息]
    Pass2 -->|是| Check3[一致性检查]

    Check3 --> Pass3{是否通过?}
    Pass3 -->|否| Filter3[格式标准化]
    Pass3 -->|是| Check4[多样性检查]

    Check4 --> Pass4{覆盖是否<br/>充分?}
    Pass4 -->|否| Enhance[数据增强<br/>生成补充数据]
    Pass4 -->|是| Final[高质量训练集]

    Filter1 --> Check1
    Filter2 --> Check2
    Filter3 --> Check3
    Enhance --> Check4

    style Data fill:#e1f5fe
    style Final fill:#c8e6c9
    style Filter1 fill:#ffccbc
    style Filter2 fill:#ffccbc
    style Filter3 fill:#ffccbc
    style Enhance fill:#fff9c4
```

这个流程图说明数据质量评估是一个循环迭代的过程，每个维度都需要检查并修正。

---

## 3. 垂类微调的模型选择与对比

> 了解了数据构造策略后，我们回到模型选择的细节。不同开源模型在中英文能力、工具调用、社区支持等方面各有千秋，需要根据实际需求权衡。

### 3.1 核心问题

**如何选择合适的基座模型进行垂类微调？LLaMA、Qwen等主流模型有何区别？**

### 3.2 原文核心要点

> 这里以LLaMA、Baichuan、Qwen等众多开源大模型为例介绍，"基座模型"和"聊天模型"两种模型架构基本相同，一般是聊天模型会采用带 instruct 或者 chat 等具体后缀名进行区分。

### 3.3 主流开源模型对比

> **通俗理解模型选择**：选择开源模型就像选择学习材料——LLaMA像英文原版教材（英文资源丰富），Qwen像中英双语教材（两种语言都支持且有工具书），Baichuan像专门针对中文优化的教辅（中文效果特别好）。

| 模型 | 特点 | 适用场景 |
|------|------|---------|
| **LLaMA系列** | 英文为主，社区生态丰富 | 英文任务、研究实验 |
| **Qwen系列** | 中英双语，工具调用能力强 | 中文任务、Agent应用 |
| **Baichuan系列** | 中文优化，训练数据质量高 | 中文垂类场景 |
| **ChatGLM系列** | 中英双语，推理效率高 | 资源受限场景 |

### 3.4 模型命名规范

| 后缀 | 含义 | 示例 |
|------|------|------|
| `-base` | 基座模型 | Qwen-7B-base |
| `-chat` | 聊天模型 | Qwen-7B-chat |
| `-instruct` | 指令微调模型 | LLaMA-2-7B-instruct |

---

## 4. Offline SFT 工作流程

> 有了模型和初步数据，接下来介绍一种高效的数据构造方法——Offline SFT。它通过模型自我生成和筛选，实现数据构造的自动化和规模化。

### 4.1 核心问题

**如何使用 Offline SFT 进行垂类模型的高效微调？具体流程是什么？**

### 4.2 原文核心要点

> 我们对目标模型目前的检测和效果显示出它有一个不错的学习能力和特定垂类知识领域的提升空间，因此我们可以为这个学习能力具备优势的大模型构建一些离线训练数据。

> 具体地方这一一offline sft （离线sft 是构建离线数据训练），让模型对比当本身生成的好响应与坏响应进行学习过程。这种方式是在监督微调的基础上构造偏好学习以进一步提升效果。

### 4.3 Offline SFT 流程
![Offline SFT工作流程示意图](https://pic1.imgdb.cn/item/69f35d410b8cf5f62932a086.png)
下图展示了 Offline SFT 的完整工作流程：

```mermaid
flowchart TD
    A[准备种子问题集] --> B[使用当前模型生成多个回答]
    B --> C[对回答进行质量评估]
    C --> D{评估方式}
    D -->|模型自评| E[模型给回答打分]
    D -->|人工评估| F[人工标注质量]
    D -->|奖励模型| G[RM打分]
    E --> H[筛选高质量回答作为正样本]
    F --> H
    G --> H
    H --> I[构造训练数据]
    I --> J{是否需要偏好对?}
    J -->|是| K[构造chosen/rejected对]
    J -->|否| L[只用高质量样本]
    K --> M[进行监督微调训练]
    L --> M
    M --> N{效果是否满足?}
    N -->|否| B
    N -->|是| O[完成]
    style A fill:#e1f5fe
    style O fill:#c8e6c9
    style M fill:#fff9c4
```

上图展示了 Offline SFT 的迭代优化过程,通过模型自生成+筛选实现数据构造的自动化。

### 4.4 代码实现示例

> **通俗理解代码实现**：前面我们了解了Offline SFT的原理流程，现在通过代码来看具体如何实现。这里的核心是"让模型生成多个候选答案，然后选出最好的那个"——就像让一个学生多次作答，然后选择最好的答案作为标准答案。

#### 输入数据标签的格式

```python
# 一个简单的数据构造的代码如下所示：
def build_sft_data(questions, model, tokenizer):
    """
    构造 SFT 训练数据
    """
    sft_data = []
    for question in questions:
        # 生成多个候选回答
        responses = model.generate(
            question,
            num_return_sequences=5,
            do_sample=True,
            temperature=0.7
        )

        # 选择最佳回答（可通过打分模型或规则筛选）
        best_response = select_best_response(responses)

        sft_data.append({
            "instruction": question,
            "input": "",
            "output": best_response
        })

    return sft_data
```

#### 带有 attention_mask 的数据构造

```python
def prepare_training_batch(examples, tokenizer, max_length=2048):
    """
    准备训练批次数据，包含 attention_mask
    """
    # 拼接 instruction 和 output
    texts = [
        f"Human: {ex['instruction']}\n\nAssistant: {ex['output']}"
        for ex in examples
    ]

    # tokenize
    encodings = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt"
    )

    # 构造 labels，只计算 output 部分的 loss
    labels = encodings["input_ids"].clone()

    # 找到 Assistant: 的位置，之前的 token 设为 -100
    for i, text in enumerate(texts):
        assistant_start = text.find("Assistant:")
        assistant_token_start = len(tokenizer.encode(
            text[:assistant_start + len("Assistant: ")]
        ))
        labels[i, :assistant_token_start] = -100

    return {
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "labels": labels
    }
```

#### 设定不需要计算 loss 的输出

```python
# 对于不需要计算损失的部分，设置 label 为 -100
sentence_ids = tokenizer(sentence)["input_ids"]
labels = [-100] * len(sentence_ids)  # 不计算 loss

# 只对回答部分计算 loss
response_ids = tokenizer(response)["input_ids"]
response_labels = response_ids.copy()  # 计算 loss

# 合并
input_ids = sentence_ids + response_ids
labels = labels + response_labels
```

### 4.5 attention_mask 的作用

> **通俗理解attention_mask**：想象你在阅读一篇文章，有些部分是正文（需要认真读），有些是空白填充（可以跳过）。attention_mask就是告诉模型"哪些是正文、哪些是填充"的标记。1表示"这是有效内容，请关注"，0表示"这是填充，可以忽略"。

| 组件 | 作用 | 设置方式 |
|------|------|---------|
| `input_ids` | 输入token序列 | tokenizer编码得到 |
| `attention_mask` | 标记有效token位置 | 1=有效，0=padding |
| `labels` | 计算loss的目标 | -100=不计算loss |

---

## 5. 垂类微调的损失计算

> 理解了数据构造流程后，我们深入技术细节，探讨一个关键问题：如何正确设置损失函数。这直接影响模型学习的效率和效果。

### 5.1 核心问题

**在垂类微调时，如何正确设置损失函数？为什么只对回答部分计算loss？**

### 5.2 原文核心要点

> 在只需要大模型理解标签输入的情况下，即我们只需要其预测标签对应的输出，我们需要对 attention_mask 做出与输出不同的 mask 处理，只计算输出部分的 Loss。

### 5.3 损失计算策略

#### 为什么只对回答部分计算loss？

| 原因 | 说明 |
|------|------|
| **避免学习复述问题** | 如果对问题部分也计算loss，模型会倾向于复述问题 |
| **聚焦核心能力** | 让模型专注学习"如何回答"，而非"记住问题" |
| **提高训练效率** | 减少不必要的梯度计算 |

#### 实现方式

```python
# 方式1：使用 -100 标记
labels[instruction_part] = -100  # 不计算loss
labels[response_part] = response_ids  # 计算loss

# 方式2：使用 loss_mask
loss_mask = torch.zeros_like(input_ids)
loss_mask[response_start:response_end] = 1
loss = (ce_loss * loss_mask).sum() / loss_mask.sum()
```

#### 损失计算可视化对比
![损失计算方式对比示意图](https://pic1.imgdb.cn/item/69f35d450b8cf5f62932a087.png)
下图对比了两种loss计算方式的区别：

```mermaid
flowchart TD
    subgraph Wrong[❌ 对全部计算loss]
        W1[输入: 问题+回答] --> W2[tokenize全部内容]
        W2 --> W3[labels = input_ids]
        W3 --> W4[计算全部token的loss]
        W4 --> W5[问题: 模型学会复述问题]
        style W5 fill:#ffccbc
    end

    subgraph Right[✅ 只对回答计算loss]
        R1[输入: 问题+回答] --> R2[tokenize全部内容]
        R2 --> R3[问题部分labels = -100]
        R3 --> R4[回答部分labels = token_ids]
        R4 --> R5[只计算回答的loss]
        R5 --> R6[效果: 模型专注学习回答]
        style R6 fill:#c8e6c9
    end

    style Wrong fill:#fff3e0
    style Right fill:#e8f5e9
```

上图展示了正确设置labels的重要性。设为-100的部分会被PyTorch的CrossEntropyLoss自动忽略。

### 5.4 小结

| 维度 | 说明 |
|------|------|
| 核心概念 | 只对模型需要生成的部分计算损失 |
| 实现方式 | labels设为-100或使用loss_mask |
| 应用场景 | 所有指令微调任务 |

---

## 6. 高频面试题及答案

> 掌握了垂类微调的核心技术后，下面通过高频面试题来检验和巩固理解。题目涵盖模型选择、数据构造、训练技巧等关键知识点。

### Q1: 垂类微调时，应该选择基座模型还是聊天模型？（基础）

**答案**：

这取决于数据量和任务特点。

**详细说明**：

| 场景 | 推荐选择 | 原因 |
|------|---------|------|
| 数据量少（<1000条） | 聊天模型 | 已具备指令遵循能力，收敛快 |
| 数据量大（>10000条） | 基座模型 | 可以从头学习，效果上限更高 |
| 需要特定格式输出 | 聊天模型 | 格式遵循能力更好 |
| 需要最大化领域适配 | 基座模型 | 避免对齐阶段的偏置 |

---

### Q2: 什么是 Offline SFT？它与普通 SFT 有什么区别？（进阶）

**答案**：

Offline SFT 是一种利用模型自身生成数据进行迭代优化的微调方法。

**详细说明**：

| 维度 | 普通 SFT | Offline SFT |
|------|---------|-------------|
| 数据来源 | 人工标注 | 模型生成+筛选 |
| 数据量 | 受限于标注成本 | 可大规模生成 |
| 迭代性 | 一次性训练 | 可多轮迭代 |
| 成本 | 高（人工标注） | 低（自动化） |

**工作流程**：
1. 用当前模型生成候选回答
2. 通过评分机制筛选高质量回答
3. 用筛选后的数据继续训练
4. 重复迭代直到效果收敛

---

### Q3: 为什么 SFT 训练时只对回答部分计算 loss？（基础）

**答案**：

为了让模型专注学习"如何回答"，而非记忆问题内容。

**详细说明**：

| 如果对全部计算loss | 只对回答计算loss |
|-------------------|-----------------|
| 模型会学习复述问题 | 模型专注生成回答 |
| 浪费计算资源 | 训练更高效 |
| 可能导致重复输出 | 输出质量更高 |

**实现代码**：
```python
# 将问题部分的 label 设为 -100
labels[:question_length] = -100
# 只有回答部分参与 loss 计算
labels[question_length:] = answer_ids
```

---

### Q4: 如何评估垂类微调的效果？（进阶）

**答案**：

需要从多个维度进行评估，包括任务准确率、格式遵循度、领域知识掌握度等。

**评估维度**：

| 维度 | 指标 | 评估方法 |
|------|------|---------|
| 任务准确率 | Accuracy/F1 | 在测试集上计算 |
| 格式遵循 | 格式正确率 | 正则匹配检查 |
| 知识掌握 | 领域问答准确率 | 人工评估 |
| 生成质量 | 流畅度/相关性 | GPT-4评分 |
| 安全性 | 有害输出率 | 红队测试 |

---

### Q5: 垂类微调的数据量一般需要多少？（基础）

**答案**：

这取决于任务复杂度和基座模型能力，一般建议：

| 任务类型 | 建议数据量 | 说明 |
|---------|-----------|------|
| 简单分类任务 | 500-1000条 | 类别清晰，格式固定 |
| 知识问答 | 2000-5000条 | 需覆盖领域知识点 |
| 复杂推理 | 5000-10000条 | 需要多样化的推理链 |
| 多任务场景 | 10000条以上 | 每个任务需要足够样本 |

**提升数据效率的方法**：
- 使用高质量种子数据
- 数据增强（改写、回译）
- 模型生成+人工筛选

---

### Q6: 如何处理垂类微调中的灾难性遗忘问题？（进阶）

**答案**：

灾难性遗忘是指模型在学习新任务时忘记旧知识，可通过以下方法缓解。

**解决方案**：

| 方法 | 说明 | 优缺点 |
|------|------|--------|
| **数据混合** | 混入通用数据 | 简单有效，需调整比例 |
| **LoRA微调** | 只更新部分参数 | 保护原有知识，效果可能受限 |
| **知识蒸馏** | 用原模型约束新模型 | 效果好，计算成本高 |
| **弹性权重合并** | EWC等正则化方法 | 理论完善，实现复杂 |

**推荐实践**：
- 垂类数据:通用数据 = 7:3 或 8:2
- 优先使用LoRA等PEFT方法
- 定期在通用benchmark上评估

**数值示例 - 数据混合比例计算**：

假设有5000条垂类数据，采用8:2混合策略：

```python
# 数据混合计算
垂类数据 = 5000条
混合比例 = 0.8  # 80%垂类，20%通用

# 计算需要的通用数据量
通用数据量 = 垂类数据 × (1 - 混合比例) / 混合比例
           = 5000 × 0.2 / 0.8
           = 1250条

# 最终训练数据
总数据量 = 5000 + 1250 = 6250条
实际混合比 = 5000 / 6250 = 80%
```

**灾难性遗忘缓解策略对比**：

下图对比了四种常见方法的效果：

```mermaid
flowchart TD
    Problem[灾难性遗忘问题] --> Method1[方法1: 数据混合]
    Problem --> Method2[方法2: LoRA微调]
    Problem --> Method3[方法3: 知识蒸馏]
    Problem --> Method4[方法4: EWC正则化]

    Method1 --> M1Effect[效果: ★★★★<br/>成本: ★<br/>实现难度: ★]
    Method2 --> M2Effect[效果: ★★★<br/>成本: ★<br/>实现难度: ★]
    Method3 --> M3Effect[效果: ★★★★★<br/>成本: ★★★<br/>实现难度: ★★★]
    Method4 --> M4Effect[效果: ★★★★<br/>成本: ★★<br/>实现难度: ★★★★]

    M1Effect --> Recommend{推荐优先级}
    M2Effect --> Recommend
    M3Effect --> Recommend
    M4Effect --> Recommend

    Recommend --> First[首选: 数据混合+LoRA]
    Recommend --> Second[备选: 知识蒸馏]
    Recommend --> Third[研究: EWC等方法]

    style Problem fill:#ffccbc
    style First fill:#c8e6c9
    style M1Effect fill:#e1f5fe
    style M2Effect fill:#e1f5fe
```

上图说明**数据混合+LoRA**是性价比最高的方案，适合工业界应用。

---

### Q7: LLaMA、Qwen、Baichuan等模型在垂类微调中如何选择？（基础）

**答案**：

根据任务语言、资源限制和社区支持等因素综合考虑。

**选择指南**：

| 考虑因素 | LLaMA | Qwen | Baichuan |
|---------|-------|------|----------|
| 中文任务 | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| 英文任务 | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ |
| 工具调用 | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| 社区生态 | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| 商用友好 | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |

---

### Q8: attention_mask 和 labels 在SFT训练中分别起什么作用？（进阶）

**答案**：

两者都用于控制训练过程，但作用不同。

**对比说明**：

| 组件 | 作用 | 值的含义 |
|------|------|---------|
| `attention_mask` | 控制注意力计算范围 | 1=参与attention，0=忽略(padding) |
| `labels` | 控制loss计算范围 | token_id=计算loss，-100=不计算 |

**示例**：
```python
# attention_mask: [1,1,1,1,1,0,0,0]  # 前5个是有效token
# labels:         [-100,-100,23,45,67,-100,-100,-100]  # 只计算中间3个的loss
```

---

## 大厂常见面试题

> 以下面试题来源于互联网公开的大厂面试真题和高频考点，难度较高，需要综合运用垂类微调的多个知识点和实践经验。

### Q9: 如果你负责一个医疗领域的7B模型垂类微调项目,有5000条标注数据,应该如何设计训练策略?
![医疗垂类微调训练策略示意图](https://pic1.imgdb.cn/item/69f35d490b8cf5f62932a088.png)
**难度：★★★★★（综合）**
**出处**：阿里/大模型应用岗

**答案**:

这是一个典型的垂类微调场景,需要综合考虑模型选择、数据处理、训练策略等多个方面。

**完整训练策略**:

| 阶段 | 策略 | 理由 |
|------|------|------|
| **模型选择** | Qwen-7B-chat | 中文能力强,已具备指令遵循能力,5000条数据适合用chat模型 |
| **数据处理** | 4000训练 + 1000验证,按疾病类型分层采样 | 保证各类别覆盖,避免数据泄露 |
| **数据增强** | 医疗数据:通用数据 = 8:2混合 | 防止灾难性遗忘,保持通用能力 |
| **微调方法** | LoRA (r=16, alpha=32) | 保护基座知识,降低过拟合风险 |
| **训练参数** | lr=1e-4, epoch=2-3, bs=4, warmup=100 | 医疗领域需要谨慎,避免过拟合 |
| **loss设置** | 只对回答计算loss,问题部分设为-100 | 标准SFT做法 |
| **监控指标** | loss曲线 + 验证集准确率 + 人工抽检 | 多维度评估 |

**关键注意事项**:
1. **数据质量检查**: 医疗领域对准确性要求极高,需要医学专家审核数据
2. **早停机制**: 损失陡降或验证集效果下降时立即停止
3. **安全性测试**: 必须进行红队测试,避免生成有害医疗建议
4. **效果验证**: 在真实医疗场景中小范围试用,收集反馈

**实践建议**:
```python
# 推荐配置
training_args = {
    "model": "Qwen/Qwen-7B-Chat",
    "method": "lora",
    "lora_r": 16,
    "lora_alpha": 32,
    "learning_rate": 1e-4,
    "num_epochs": 2,
    "batch_size": 4,
    "data_mix_ratio": 0.8,  # 80%医疗数据
    "early_stopping_patience": 3
}
```

**LoRA参数量对比（数值示例）**:

以Qwen-7B为例，对比全参数微调和LoRA的参数量：

```python
# Qwen-7B模型参数
总参数量 = 7B = 7,000,000,000
hidden_size = 4096
num_layers = 32

# 全参数微调
全参数微调参数量 = 7B（全部参数都需要更新）
显存需求 ≈ 28GB（FP32）或 14GB（FP16）

# LoRA微调（r=16）
每层LoRA参数 = 2 × hidden_size × r × 4个矩阵（Q,K,V,O）
              = 2 × 4096 × 16 × 4
              = 2,097,152参数/层

LoRA总参数 = 2,097,152 × 32层
          = 67,108,864参数
          ≈ 67M

# 参数量对比
训练参数占比 = 67M / 7000M = 0.96%
显存节省 ≈ 95%
训练速度提升 ≈ 3-5倍
```

这个数值对比说明LoRA用不到1%的参数量就能达到接近全参数微调的效果。

---

### Q10: 在垂类微调时,如果发现模型在训练集上效果很好但验证集效果差,应该如何分析和解决?

**难度：★★★★★（综合）**
**出处**：字节跳动/大模型训练岗（预测题）

**答案**:

这是典型的**过拟合**问题,需要从数据、模型、训练三个维度分析。

**问题诊断流程**:

| 步骤 | 诊断方法 | 可能原因 |
|------|---------|---------|
| **1. 数据质量检查** | 分析训练/验证集分布 | 数据分布不一致、验证集有偏 |
| **2. 数据量分析** | 统计样本数量和多样性 | 训练数据量太少、样本单一 |
| **3. 模型复杂度** | 检查参数量和学习能力 | 模型太大、学习能力过强 |
| **4. 训练策略** | 查看loss曲线和epoch数 | 训练轮次过多、学习率过大 |

**解决方案矩阵**:

| 原因 | 解决方案 | 优先级 |
|------|---------|--------|
| **数据量太少** | 数据增强(回译/改写)、Offline SFT生成更多数据 | ⭐⭐⭐⭐ |
| **数据分布不一致** | 重新划分训练/验证集,确保分布一致 | ⭐⭐⭐⭐ |
| **训练轮次过多** | 减少epoch(1-2个足够)、使用早停 | ⭐⭐⭐⭐ |
| **学习率过大** | 降低学习率(1e-5)、增加warmup步数 | ⭐⭐⭐ |
| **模型容量过大** | 使用LoRA等PEFT方法、减小r值 | ⭐⭐⭐ |
| **正则化不足** | 增加dropout(0.1-0.2)、使用权重衰减 | ⭐⭐ |

**诊断示例**:
```python
# 分析训练/验证集分布
def analyze_data_distribution(train_data, val_data):
    """检查数据分布是否一致"""
    # 1. 长度分布
    train_lengths = [len(d['output']) for d in train_data]
    val_lengths = [len(d['output']) for d in val_data]

    # 2. 类型分布(如果是分类任务)
    train_types = Counter([d['type'] for d in train_data])
    val_types = Counter([d['type'] for d in val_data])

    # 3. KS检验判断分布差异
    from scipy.stats import ks_2samp
    stat, pvalue = ks_2samp(train_lengths, val_lengths)

    if pvalue < 0.05:
        print("警告: 训练集和验证集分布存在显著差异!")

    return {
        "train_mean_len": np.mean(train_lengths),
        "val_mean_len": np.mean(val_lengths),
        "distribution_diff": stat
    }
```

**优化建议**:
1. **优先解决数据问题**: 80%的过拟合源于数据质量/数量/分布
2. **渐进式调整**: 每次只改一个变量,观察效果
3. **建立基线**: 先用最简单配置(LoRA r=8, epoch=1)建立基线
4. **持续监控**: 每100步评估一次验证集,绘制train/val loss曲线

---

## 总结

### 核心知识点回顾

| 知识点 | 关键内容 | 面试重点 |
|--------|---------|---------|
| 模型选择 | 基座vs聊天模型 | ⭐⭐⭐ |
| 数据构造 | Offline SFT流程 | ⭐⭐⭐ |
| 损失计算 | 只对回答计算loss | ⭐⭐⭐⭐ |
| attention_mask | 控制注意力范围 | ⭐⭐⭐ |
| 灾难性遗忘 | 数据混合/PEFT | ⭐⭐⭐ |

### 思维导图结构

```
垂类监督微调
├── 模型选择
│   ├── 基座模型 (Base)
│   │   └── 适合大数据量训练
│   └── 聊天模型 (Chat)
│       └── 适合快速验证
├── 数据构造
│   ├── 人工标注
│   ├── 模型生成+筛选
│   └── Offline SFT
├── 训练技巧
│   ├── 只对回答计算loss
│   ├── attention_mask设置
│   └── 数据混合防遗忘
└── 评估方法
    ├── 任务准确率
    ├── 格式遵循度
    └── 领域知识掌握
```

---

## 参考文献

1. 《大语言模型》, 相关章节
2. LLaMA: Open and Efficient Foundation Language Models
3. Qwen Technical Report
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
