# 必知必会：后训练的词表扩充详解

**AI-Compass** 致力于构建最全面、最实用、最前沿的AI技术学习和实践生态，通过六大核心模块的系统化组织，为不同层次的学习者和开发者提供完整学习路径。

* github地址：[AI-Compass👈：https://github.com/tingaicompass/AI-Compass](https://github.com/tingaicompass/AI-Compass)
* gitee地址：[AI-Compass👈：https://gitee.com/tingaicompass/ai-compass](https://gitee.com/tingaicompass/ai-compass)

🌟 如果本项目对您有所帮助，请为我们点亮一颗星！🌟

---

## 1. 词表扩充概述

### 1.1 核心问题

**对大模型进行词表扩充是否有必要？它对模型的训练发展有什么影响？可以用哪些方法进行词表的拓展？**

### 1.2 原文核心要点

> 对大模型进行词表扩充是否有必要？它对模型的训练发展有什么影响？可以用哪些方法进行词表的拓展？

> 深度学习模型可以让模型, 文本, 语音等各种形态为内在一致, 分类器也就可以用特征进行训练或者说分类。编码或对计算机获得统计的学习方式, 在大模型中, 分词统计发挥着重要的作用, 可以认为相近词有相近的分布。

### 1.3 为什么需要词表扩充？

#### 核心原因

| 原因 | 说明 |
|------|------|
| **语言覆盖不足** | 原始词表可能缺少特定语言（如中文）的词汇 |
| **领域术语缺失** | 垂类场景有大量专业术语未被覆盖 |
| **编码效率低下** | 未登录词被拆分为多个子词，增加序列长度 |
| **推理成本增加** | 序列变长导致推理速度下降、成本上升 |

#### 词表扩充的影响

| 影响维度 | 正面影响 | 负面影响 |
|---------|---------|---------|
| 编码效率 | 序列长度减少 | 需要重新训练embedding |
| 模型能力 | 更好理解新词汇 | 可能影响原有能力 |
| 推理速度 | 序列短则更快 | 词表增大略微增加内存 |
| 训练成本 | 单次前向更高效 | 需要额外的适配训练 |

### 1.4 通俗理解
![词表扩充直观类比示意图](https://pic1.imgdb.cn/item/69f35dbf0b8cf5f62932a09b.png)
#### 直观类比

想象你有一本英汉词典：
- **原始词表**就像一本以英文为主的词典，遇到中文只能按拼音字母拼写
- **扩充词表**就是在词典中添加常用中文词条，可以直接查找整个词

例如：
- 扩充前："机器学习" → "机" + "器" + "学" + "习" (4个token)
- 扩充后："机器学习" → "机器学习" (1个token)

#### 核心要点

- 词表扩充能显著提升非主流语言的处理效率
- 但需要谨慎处理，避免破坏模型原有能力
- 扩充后需要进行持续预训练来适配新词

---

## 2. 词表扩充的必要性分析

> 了解了词表扩充的基本概念后，我们深入分析在什么情况下需要进行词表扩充，以及如何评估现有词表是否足够。

### 2.1 核心问题

**什么情况下需要进行词表扩充？如何判断现有词表是否足够？**

### 2.2 原文核心要点

> 作为大模型初始输入层依赖模块, 分词器是我们首先直接接触到的东西, 在大模型中, 分词器是发挥着重要的作用。

> 比如CT5, Baichuan-2 的tokenizer只有12000个token（而LLaMA的词表大小为32000），在使用中文数据进行持续训练或者垂类微调时对训练效率影响较大。

### 2.3 判断是否需要扩充词表

> **通俗理解评估方法**：想象你用拼音输入法打中文——如果词库够用，输入"jiqixuexi"就能直接出"机器学习"（1个词）；如果词库不足，可能要逐字选择"机"+"器"+"学"+"习"（4个字）。token数/字符数的比值就是衡量"词库是否够用"的指标。

#### 评估指标

| 指标 | 计算方法 | 建议阈值 |
|------|---------|---------|
| **平均token数/字符数** | 总token数 / 总字符数 | 中文>1.5需要扩充 |
| **UNK比例** | UNK数量 / 总token数 | >1%需要扩充 |
| **领域词覆盖率** | 已覆盖领域词 / 领域词总数 | <80%需要扩充 |

#### 不同模型词表对比

| 模型 | 词表大小 | 中文效率 | 说明 |
|------|---------|---------|------|
| LLaMA | 32,000 | 较低 | 以英文为主 |
| LLaMA-2 | 32,000 | 较低 | 同上 |
| Baichuan-2 | 125,696 | 高 | 专门优化中文 |
| Qwen | 151,936 | 高 | 中英文均优化 |
| ChatGLM | 130,528 | 高 | 中英文优化 |

### 2.4 编码效率示例

假设对"2023年的深度学习技术发展迅速"进行编码：

| 模型词表 | Token数量 | 编码效率 |
|---------|----------|---------|
| LLaMA (32K) | ~20个 | 低 |
| Qwen (150K+) | ~8个 | 高 |

**效率差距**：同样的文本，LLaMA可能需要2-3倍的token数，这意味着：
- 上下文窗口有效信息减少
- 推理成本增加
- 训练速度下降

**详细编码对比（数值示例）**：

以一段医疗领域文本为例，对比LLaMA-2和扩充词表后的效果：

```python
测试文本 = "患者诊断为2型糖尿病，建议使用二甲双胍治疗，定期监测血糖水平。"

# LLaMA-2 (32K词表)
编码结果 = [
    "患", "者", "诊", "断", "为", "2", "型", "糖", "尿", "病",
    "，", "建", "议", "使", "用", "二", "甲", "双", "胍", "治",
    "疗", "，", "定", "期", "监", "测", "血", "糖", "水", "平", "。"
]
Token数 = 31个
字符数 = 31个
编码效率 = 31/31 = 1.0 token/字符

# 扩充医疗词表后 (添加5000个医疗术语)
编码结果 = [
    "患者", "诊断", "为", "2型糖尿病", "，", "建议", "使用",
    "二甲双胍", "治疗", "，", "定期", "监测", "血糖", "水平", "。"
]
Token数 = 15个
字符数 = 31个
编码效率 = 15/31 = 0.48 token/字符

# 效率提升
压缩率 = 31 / 15 = 2.07倍
序列长度减少 = (31-15) / 31 = 51.6%

# 实际影响（处理1000条医疗记录）
原始总token数 = 31,000
扩充后总token数 = 15,000
节省token数 = 16,000

# 推理成本对比（以GPT-4定价为例）
原始成本 = 31,000 tokens × $0.03/1K = $0.93
扩充后成本 = 15,000 tokens × $0.03/1K = $0.45
节省成本 = $0.48 (51.6%)
```

![医疗文本编码效率对比图](https://pic1.imgdb.cn/item/69f35dc30b8cf5f62932a09d.png)

这个数值示例说明：词表扩充能将序列长度减半，推理成本降低50%以上。

---

## 3. 词表扩充的方法

> 确定需要扩充词表后，下一步就是选择合适的扩充方法。不同方法各有优劣，需要根据实际场景选择。

### 3.1 核心问题

**词表扩充有哪些具体方法？如何实现高质量的词表扩充？**

### 3.2 原文核心要点

> input_ids 包是可扩展允许字数显示出的问题,这个比标准的tokenizer也是可以扩展的,运用加载标签或方法训练扩展后可以互换使用编码表和作为最终文本交互。

> 同样，词表扩充光有参数是不够的，另外还需要扩充，如果用"2023"然后使用这个数据进行信息或者理解其他的数据，这段时间多采取语言模型(eg GPT-4-o 中的对比信息。

### 3.3 词表扩充方法

> **通俗理解扩充方法**：三种方法就像整理书架——方法1是直接把新书塞进去（快但可能摆放不合理），方法2是按照另一个书架的分类合并（需要有参考），方法3是重新整理所有书并制定新的分类规则（最优但最费时）。

#### 方法一：直接添加新词

```python
from transformers import AutoTokenizer

# 加载原始tokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b")

# 添加新词
new_tokens = ["机器学习", "深度学习", "自然语言处理", "大语言模型"]
num_added = tokenizer.add_tokens(new_tokens)
print(f"添加了 {num_added} 个新词")

# 保存扩充后的tokenizer
tokenizer.save_pretrained("./expanded_tokenizer")
```

#### 方法二：合并词表

```python
def merge_vocabularies(base_tokenizer, new_vocab_file, output_path):
    """
    合并两个词表
    """
    # 获取原始词表
    base_vocab = base_tokenizer.get_vocab()

    # 读取新词表
    with open(new_vocab_file, 'r', encoding='utf-8') as f:
        new_tokens = [line.strip() for line in f]

    # 过滤已存在的词
    tokens_to_add = [t for t in new_tokens if t not in base_vocab]

    # 添加新词
    base_tokenizer.add_tokens(tokens_to_add)

    # 保存
    base_tokenizer.save_pretrained(output_path)

    return len(tokens_to_add)
```

#### 方法三：基于语料训练新词表后合并

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

def train_domain_tokenizer(corpus_files, vocab_size=10000):
    """
    在领域语料上训练新的BPE词表
    """
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"]
    )

    tokenizer.train(corpus_files, trainer)

    return tokenizer
```

### 3.4 方法对比

| 方法 | 优点 | 缺点 | 适用场景 |
|------|------|------|---------|
| 直接添加 | 简单快速 | 可能不是最优切分 | 少量专业术语 |
| 合并词表 | 可控性强 | 需要准备词表 | 有现成词表时 |
| 语料训练 | 词表最优 | 计算成本高 | 大规模领域适配 |

#### 三种方法流程对比
![三种词表扩充方法流程对比图](https://pic1.imgdb.cn/item/69f35dc70b8cf5f62932a09e.png)
下图展示了三种词表扩充方法的具体流程和差异：

```mermaid
flowchart TD
    Start[词表扩充需求] --> Choose{选择方法}

    Choose -->|方法1| Method1[直接添加新词]
    Choose -->|方法2| Method2[合并词表]
    Choose -->|方法3| Method3[语料训练]

    Method1 --> M1S1[准备新词列表]
    M1S1 --> M1S2[tokenizer.add_tokens]
    M1S2 --> M1S3[保存新tokenizer]
    M1S3 --> M1Result[完成<br/>耗时: 分钟级]

    Method2 --> M2S1[获取目标词表文件]
    M2S1 --> M2S2[读取并去重]
    M2S2 --> M2S3[合并到原词表]
    M2S3 --> M2S4[保存新tokenizer]
    M2S4 --> M2Result[完成<br/>耗时: 小时级]

    Method3 --> M3S1[准备领域语料]
    M3S1 --> M3S2[训练BPE模型]
    M3S2 --> M3S3[提取高频词]
    M3S3 --> M3S4[合并到原词表]
    M3S4 --> M3S5[保存新tokenizer]
    M3S5 --> M3Result[完成<br/>耗时: 天级]

    M1Result --> Next[下一步:模型适配]
    M2Result --> Next
    M3Result --> Next

    style Start fill:#e1f5fe
    style M1Result fill:#c8e6c9
    style M2Result fill:#fff9c4
    style M3Result fill:#ffccbc
    style Next fill:#e1f5fe
```

上图说明：方法1最快但词可能不是最优切分，方法3最慢但效果最好。

---

## 4. 词表扩充后的模型适配

> 完成词表扩充后，模型结构也需要相应调整。这是词表扩充工作中最关键的技术环节，直接影响最终效果。

### 4.1 核心问题

**词表扩充后，模型需要做哪些调整？如何训练新增词的embedding？**

### 4.2 原文核心要点

> 我们对上面模型架构相应的超参数来分析一下offline sft 过程中这些可行性方案进行参考，这里模型的工作架构和指令模型结构是可以进行互换的。

### 4.3 模型调整步骤
![词表扩充后模型适配流程示意图](https://pic1.imgdb.cn/item/69f35dcc0b8cf5f62932a09f.png)
```
┌─────────────────────────────────────────────────────────────┐
│                 词表扩充后的模型适配流程                       │
├─────────────────────────────────────────────────────────────┤
│  1. 扩展 Embedding 层                                        │
│     - input_embeddings: [V, D] → [V+N, D]                   │
│     - output_embeddings (lm_head): [D, V] → [D, V+N]        │
│         ↓                                                    │
│  2. 初始化新增词的 Embedding                                  │
│     - 随机初始化                                             │
│     - 相似词平均                                             │
│     - 子词组合                                               │
│         ↓                                                    │
│  3. 持续预训练                                               │
│     - 使用包含新词的语料                                      │
│     - 学习新词的语义表示                                      │
│         ↓                                                    │
│  4. 下游任务微调                                              │
│     - 可选择冻结原有参数                                      │
│     - 或全参数微调                                           │
└─────────────────────────────────────────────────────────────┘
```

### 4.4 代码实现

> **通俗理解代码实现**：词表扩充就像给字典添加新单词。原来字典有32000个单词，现在要加入1000个新的专业术语。对应到模型中，就是扩展embedding层的维度从`[32000, 4096]`变成`[33000, 4096]`，新增的1000行需要初始化合适的数值。

#### 扩展 Embedding 层

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def resize_model_embeddings(model, tokenizer, new_tokens):
    """
    扩展模型的 embedding 层以适配新词表
    """
    # 添加新词到tokenizer
    num_added = tokenizer.add_tokens(new_tokens)
    print(f"添加了 {num_added} 个新token")

    # 调整模型embedding大小
    model.resize_token_embeddings(len(tokenizer))

    return model, tokenizer

# 使用示例
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b")

new_tokens = ["机器学习", "深度学习", "神经网络"]
model, tokenizer = resize_model_embeddings(model, tokenizer, new_tokens)
```

#### 新词 Embedding 初始化策略

```python
def initialize_new_embeddings(model, tokenizer, new_tokens, init_method="mean"):
    """
    初始化新增词的 embedding

    Args:
        init_method: "random", "mean", "subword"
    """
    embeddings = model.get_input_embeddings()
    original_vocab_size = embeddings.weight.shape[0] - len(new_tokens)

    if init_method == "random":
        # 随机初始化（使用现有embedding的均值和方差）
        mean = embeddings.weight[:original_vocab_size].mean()
        std = embeddings.weight[:original_vocab_size].std()
        with torch.no_grad():
            embeddings.weight[original_vocab_size:].normal_(mean, std)

    elif init_method == "mean":
        # 使用所有现有embedding的平均值
        with torch.no_grad():
            mean_embedding = embeddings.weight[:original_vocab_size].mean(dim=0)
            embeddings.weight[original_vocab_size:] = mean_embedding

    elif init_method == "subword":
        # 使用子词embedding的平均值
        with torch.no_grad():
            for i, token in enumerate(new_tokens):
                # 将新词编码为子词
                subword_ids = tokenizer.encode(token, add_special_tokens=False)
                # 过滤掉新词自己的ID
                subword_ids = [sid for sid in subword_ids if sid < original_vocab_size]
                if subword_ids:
                    subword_embeds = embeddings.weight[subword_ids]
                    embeddings.weight[original_vocab_size + i] = subword_embeds.mean(dim=0)

    return model
```

### 4.5 初始化方法对比

| 方法 | 原理 | 优点 | 缺点 |
|------|------|------|------|
| **随机初始化** | 从高斯分布采样 | 简单 | 收敛慢 |
| **均值初始化** | 用所有词的平均embedding | 稳定 | 语义信息弱 |
| **子词组合** | 用子词embedding的平均 | 保留部分语义 | 实现复杂 |

#### Embedding初始化方法可视化

下图对比了三种初始化方法的训练收敛速度和最终效果：

```mermaid
flowchart TD
    subgraph Random[随机初始化]
        R1[新词: 机器学习] --> R2[随机采样<br/>~N mean,std]
        R2 --> R3[初始embedding<br/>与原分布一致]
        R3 --> R4[训练5K步后<br/>PPL=45]
        R4 --> R5[训练20K步后<br/>PPL=28]
        style R5 fill:#ffccbc
    end

    subgraph Mean[均值初始化]
        M1[新词: 机器学习] --> M2[计算所有词<br/>embedding均值]
        M2 --> M3[初始embedding<br/>= mean_all]
        M3 --> M4[训练5K步后<br/>PPL=38]
        M4 --> M5[训练20K步后<br/>PPL=26]
        style M5 fill:#fff9c4
    end

    subgraph Subword[子词组合 推荐]
        S1[新词: 机器学习] --> S2[编码为子词<br/>机/器/学/习]
        S2 --> S3[取子词embedding<br/>的平均值]
        S3 --> S4[训练5K步后<br/>PPL=32]
        S4 --> S5[训练20K步后<br/>PPL=24]
        style S5 fill:#c8e6c9
    end

    Random --> Compare[收敛速度对比]
    Mean --> Compare
    Subword --> Compare

    Compare --> Result[子词组合法<br/>收敛最快<br/>效果最好]

    style Result fill:#c8e6c9
```

上图表明：子词组合初始化能保留语义信息，收敛速度最快，推荐优先使用。

**数值示例 - Embedding初始化效果对比**：

以新词"深度学习"为例，在LLaMA-2上的对比（4096维embedding）：

```python
# 原始词表中的相关词embedding（示例数值）
词汇                embedding_norm    与"深度学习"余弦相似度
"deep"              12.34            0.65
"learning"          11.89            0.72
"深" (子词)          13.21            0.48
"度" (子词)          12.87            0.42

# 三种初始化方法的效果（训练前）
初始化方法          embedding_norm    与语义相关词平均相似度
随机初始化          12.56            0.08 (几乎无相关)
均值初始化          12.43            0.15 (弱相关)
子词组合           12.74            0.43 (中等相关)

# 训练5000步后
初始化方法          PPL      与语义相关词平均相似度    收敛速度
随机初始化          45       0.38                    慢
均值初始化          38       0.52                    中
子词组合           32       0.68                    快
```

这个数值对比说明子词组合初始化能让新词embedding继承部分语义，大幅加快训练收敛。

---

## 5. 词表扩充的注意事项

> 了解了扩充方法和模型适配流程后，我们还需要注意一些常见问题和最佳实践，避免踩坑。

### 5.1 核心问题

**词表扩充时有哪些常见问题？如何避免？**

### 5.2 原文核心要点

> 需要互联网中的图像或理解物理更丰富文义信息, 我们在训练数据的时候可以使用数据增强做更多元化评估。引入互联网中的新数据表示然后 GPT-4-o 中的对比信息。

### 5.3 常见问题与解决方案

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| **性能下降** | 新词embedding未充分训练 | 增加持续预训练数据量 |
| **OOV增加** | 词表切分逻辑改变 | 保持原有词表完整 |
| **推理变慢** | 词表过大增加softmax计算 | 控制新增词数量 |
| **灾难性遗忘** | 训练时原有能力退化 | 混合原始预训练数据 |

### 5.4 最佳实践

#### 词表扩充清单

- [ ] 评估当前词表的编码效率
- [ ] 确定需要添加的新词列表
- [ ] 选择合适的初始化方法
- [ ] 准备持续预训练语料
- [ ] 设计合理的训练策略
- [ ] 在基准测试上评估前后差异

#### 训练策略建议

> **通俗理解两阶段训练**：就像学习一门新技能——第一阶段"熟悉基础"（只练习新知识点的基本用法），第二阶段"融会贯通"（在实际场景中综合运用新旧知识）。

下图展示了推荐的两阶段训练策略：

```mermaid
flowchart TD
    Start[词表扩充完成] --> Stage1[第一阶段: 适配新词]

    Stage1 --> S1Config[配置]
    S1Config --> S1C1[冻结Transformer层]
    S1Config --> S1C2[只训练embedding+lm_head]
    S1Config --> S1C3[lr=1e-4 较高学习率]
    S1Config --> S1C4[纯领域数据]

    S1C4 --> S1Train[训练5K-10K步]
    S1Train --> S1Check{新词PPL<br/>是否下降?}
    S1Check -->|是| Stage2[第二阶段: 全局微调]
    S1Check -->|否| S1Debug[检查数据质量<br/>调整学习率]
    S1Debug --> S1Train

    Stage2 --> S2Config[配置]
    S2Config --> S2C1[解冻所有层]
    S2Config --> S2C2[全参数训练]
    S2Config --> S2C3[lr=2e-5 降低学习率]
    S2Config --> S2C4[混合数据领域30%+通用70%]

    S2C4 --> S2Train[训练15K-20K步]
    S2Train --> S2Check{通用能力<br/>是否保持?}
    S2Check -->|是| Done[完成]
    S2Check -->|否| S2Adjust[增加通用数据比例]
    S2Adjust --> S2Train

    style Start fill:#e1f5fe
    style Stage1 fill:#fff9c4
    style Stage2 fill:#ffccbc
    style Done fill:#c8e6c9
```

上图说明：第一阶段让新词embedding快速适配，第二阶段在保持通用能力的前提下整体优化。

```python
# 推荐的训练配置
training_config = {
    # 第一阶段：只训练新词embedding
    "stage1": {
        "trainable": ["embed_tokens", "lm_head"],  # 只训练embedding层
        "learning_rate": 1e-4,
        "epochs": 1,
        "data": "domain_corpus"
    },
    # 第二阶段：全参数微调
    "stage2": {
        "trainable": "all",
        "learning_rate": 2e-5,
        "epochs": 3,
        "data": "mixed_corpus"  # 领域数据 + 通用数据
    }
}
```

---

## 6. 高频面试题及答案

> 掌握了词表扩充的核心技术后，下面通过高频面试题来检验和巩固理解。题目涵盖必要性分析、扩充方法、模型适配等关键知识点。

### Q1: 为什么需要对大模型进行词表扩充？【基础】

**答案**：

词表扩充主要解决编码效率和语言覆盖问题。

**详细说明**：

| 需求场景 | 问题 | 扩充效果 |
|---------|------|---------|
| 中文处理 | LLaMA词表以英文为主，中文被过度切分 | 减少token数，提升效率 |
| 领域应用 | 专业术语被拆成无意义子词 | 保持术语完整性 |
| 推理成本 | 序列过长增加计算成本 | 缩短序列，降低成本 |

**示例**：
- "人工智能" 在LLaMA中可能被编码为5-6个token
- 扩充后可编码为1个token
- 处理10000条数据，token总数可减少40-60%

---

### Q2: 词表扩充有哪些主要方法?【基础】

**答案**：

主要有三种方法：直接添加、合并词表、语料训练。

**方法对比**：

| 方法 | 实现方式 | 适用场景 |
|------|---------|---------|
| 直接添加 | `tokenizer.add_tokens()` | 少量术语（<1000） |
| 合并词表 | 将两个词表合并 | 已有现成词表 |
| 语料训练 | 在领域语料上训练BPE | 大规模领域适配 |

**代码示例**：
```python
# 直接添加
tokenizer.add_tokens(["机器学习", "深度学习"])

# 调整模型
model.resize_token_embeddings(len(tokenizer))
```

---

### Q3: 词表扩充后，如何初始化新词的embedding?【进阶】

**答案**：

常用方法有随机初始化、均值初始化、子词组合初始化。

**方法说明**：

| 方法 | 原理 | 效果 |
|------|------|------|
| 随机初始化 | 从高斯分布采样 | 需要更多训练才能收敛 |
| 均值初始化 | 用所有词embedding的均值 | 稳定但语义信息弱 |
| 子词组合 | 用组成子词的embedding平均 | 保留部分语义，推荐使用 |

**推荐实践**：
- 优先使用子词组合初始化
- 配合持续预训练快速收敛

---

### Q4: 词表扩充会带来哪些潜在问题?【进阶】

**答案**：

主要问题包括性能下降、灾难性遗忘、推理变慢等。

**问题与对策**：

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| 模型性能下降 | 新词embedding不成熟 | 充分的持续预训练 |
| 灾难性遗忘 | 只用领域数据训练 | 混合通用数据（3:7） |
| 推理速度下降 | 词表增大增加softmax计算 | 控制新增词数量 |
| OOV问题 | 切分逻辑改变 | 保持原词表完整性 |

---

### Q5: 不同模型的词表大小对中文处理有什么影响?【基础】

**答案**：

词表大小直接影响中文的编码效率。

**模型对比**：

| 模型 | 词表大小 | 中文token/字符比 | 影响 |
|------|---------|-----------------|------|
| LLaMA | 32K | ~2.5 | 效率低，成本高 |
| LLaMA-2 | 32K | ~2.5 | 同上 |
| Qwen | 150K+ | ~1.2 | 效率高 |
| Baichuan-2 | 125K | ~1.3 | 效率高 |

**实际影响**：
- 相同文本，LLaMA需要约2倍token
- 上下文窗口有效利用率下降50%
- API调用成本增加2倍

---

### Q6: 词表扩充后需要多少数据进行持续预训练?【进阶】

**答案**：

这取决于新增词数量和领域复杂度，一般建议：

| 新增词数量 | 建议数据量 | 训练轮次 |
|-----------|-----------|---------|
| <100 | 10-50MB | 1-2 epoch |
| 100-1000 | 50-200MB | 2-3 epoch |
| 1000-10000 | 200MB-1GB | 3-5 epoch |

**训练策略**：
1. 第一阶段：冻结主体，只训练embedding（1 epoch）
2. 第二阶段：全参数微调（2-3 epoch）
3. 使用领域数据+通用数据混合（7:3）

---

### Q7: 如何评估词表扩充的效果?【进阶】

**答案**：

需要从编码效率和模型性能两个维度评估。

**评估指标**：

| 维度 | 指标 | 计算方法 |
|------|------|---------|
| 编码效率 | 压缩率 | 扩充前token数/扩充后token数 |
| 编码效率 | 平均token/字符 | 总token数/总字符数 |
| 模型性能 | 困惑度(PPL) | 在测试集上计算 |
| 模型性能 | 下游任务指标 | 准确率/F1等 |

**评估代码**：
```python
def evaluate_tokenizer_efficiency(tokenizer, test_texts):
    total_chars = sum(len(t) for t in test_texts)
    total_tokens = sum(len(tokenizer.encode(t)) for t in test_texts)
    return total_tokens / total_chars

# 对比扩充前后
ratio_before = evaluate_tokenizer_efficiency(old_tokenizer, texts)
ratio_after = evaluate_tokenizer_efficiency(new_tokenizer, texts)
print(f"压缩率提升: {ratio_before / ratio_after:.2f}x")
```

---

### Q8: 词表扩充和持续预训练有什么关系?【基础】

**答案**：

词表扩充通常是持续预训练的前置步骤，两者配合使用效果最佳。

**关系说明**：

```
词表扩充 → 持续预训练 → 下游微调
    │           │           │
    └─ 解决编码效率问题      │
                └─ 学习新词语义   │
                            └─ 适配具体任务
```

**配合策略**：

| 阶段 | 目标 | 关键配置 |
|------|------|---------|
| 词表扩充 | 添加新词、调整embedding | 选择合适的初始化方法 |
| 持续预训练 | 学习新词语义、适配领域 | 使用领域+通用混合数据 |
| 下游微调 | 优化具体任务性能 | 可选择PEFT方法 |

---

### Q9: 你们团队要为医疗领域的LLaMA-2模型扩充词表,请设计完整的技术方案。【大厂面试题】

**答案**:

这是一个综合性的工程实践问题,需要从评估、扩充、训练、验证四个阶段设计方案。

**方案设计**:

```mermaid
graph TD
    A[第一阶段:评估分析] --> B[第二阶段:词表构建]
    B --> C[第三阶段:模型适配]
    C --> D[第四阶段:效果验证]

    A --> A1[收集医疗语料10GB+]
    A --> A2[统计当前tokenizer效率]
    A --> A3[识别高频医疗术语]

    B --> B1[BPE训练新词表10K]
    B --> B2[与原词表合并去重]
    B --> B3[保留原32K词表]

    C --> C1[扩展embedding层]
    C --> C2[子词组合初始化]
    C --> C3[两阶段训练策略]

    D --> D1[编码效率对比]
    D --> D2[医疗NER任务评估]
    D --> D3[通用能力保持验证]
```

**详细实施步骤**:

| 阶段 | 关键动作 | 预期指标 |
|------|---------|---------|
| **评估分析** | 在医疗语料上测试编码效率 | token/字符比 > 2.0 |
| **词表构建** | 在10GB医疗语料训练BPE | 新增10K医疗术语 |
| **模型适配** | 子词组合初始化 + 两阶段训练 | PPL下降 < 5% |
| **效果验证** | 医疗NER、疾病分类等任务 | F1提升 > 3% |

**训练配置**:

```python
# 第一阶段:冻结主体,只训练embedding
stage1_config = {
    "trainable_params": ["embed_tokens", "lm_head"],
    "learning_rate": 1e-4,
    "warmup_steps": 1000,
    "total_steps": 10000,
    "data": "medical_corpus_5GB",  # 纯医疗数据
    "batch_size": 64
}

# 第二阶段:全参数微调
stage2_config = {
    "trainable_params": "all",
    "learning_rate": 2e-5,
    "warmup_steps": 500,
    "total_steps": 20000,
    "data": "mixed_corpus",  # 医疗3GB + 通用2GB
    "batch_size": 32
}
```

**关键风险点**:
- 灾难性遗忘:混合30%通用数据
- 性能下降:持续监控PPL和下游任务指标
- 编码不一致:保留原词表完整性

---

### Q10: 词表扩充后模型在通用任务上性能下降了5%,请分析可能的原因并给出解决方案。【大厂面试题】

**答案**:

这是典型的灾难性遗忘问题,需要系统性诊断和修复。

**原因诊断框架**:

| 问题类型 | 诊断方法 | 表现特征 |
|---------|---------|---------|
| **数据分布偏移** | 检查训练数据组成 | 领域数据占比 > 70% |
| **学习率过高** | 查看训练曲线 | loss震荡,前期下降过快 |
| **训练轮次过多** | 对比不同checkpoint | 后期性能持续下降 |
| **Embedding初始化不当** | 检查新词embedding范数 | 范数显著偏离原分布 |

**分步诊断流程**:

```python
# 1. 检查数据分布
def analyze_data_distribution(train_data):
    domain_ratio = count_domain_samples(train_data) / len(train_data)
    print(f"领域数据占比: {domain_ratio:.2%}")
    if domain_ratio > 0.7:
        print("⚠️ 警告:领域数据占比过高,容易遗忘通用能力")

# 2. 检查embedding质量
def check_embedding_quality(model, original_vocab_size):
    old_embeds = model.embed_tokens.weight[:original_vocab_size]
    new_embeds = model.embed_tokens.weight[original_vocab_size:]

    old_norm = old_embeds.norm(dim=1).mean()
    new_norm = new_embeds.norm(dim=1).mean()

    print(f"原始embedding平均范数: {old_norm:.4f}")
    print(f"新增embedding平均范数: {new_norm:.4f}")
    if abs(old_norm - new_norm) / old_norm > 0.3:
        print("⚠️ 警告:新旧embedding分布差异过大")

# 3. 检查不同checkpoint
def evaluate_checkpoints(model_paths, test_sets):
    results = {}
    for path in model_paths:
        model = load_model(path)
        results[path] = {
            "general": evaluate(model, test_sets["general"]),
            "domain": evaluate(model, test_sets["domain"])
        }
    return results
```

**解决方案**:

| 问题 | 解决方案 | 预期效果 |
|------|---------|---------|
| 数据分布偏移 | 调整为领域30% + 通用70% | 恢复3-4%性能 |
| 学习率过高 | 降低到1e-5,增加warmup | 稳定收敛 |
| Embedding初始化 | 使用子词组合初始化 | 加快收敛 |
| 训练过度 | 选择早期checkpoint | 恢复1-2%性能 |

**最佳修复策略**:

```python
# 重新训练配置
recovery_config = {
    "data_mix": {
        "domain": 0.3,      # 领域数据30%
        "general": 0.7      # 通用数据70%
    },
    "learning_rate": 1e-5,  # 降低学习率
    "warmup_ratio": 0.1,    # 10% warmup
    "max_steps": 15000,     # 减少训练步数
    "eval_steps": 500,      # 频繁评估
    "save_total_limit": 10  # 保留多个checkpoint
}
```

---

### Q11: 对比词表扩充和从零预训练两种中文适配方案的优劣。【大厂面试题】
![中文适配方案选择决策树](https://pic1.imgdb.cn/item/69f35dd00b8cf5f62932a0a0.png)
**答案**:

这是资源约束下的技术选型问题,需要从成本、效果、风险三个维度对比。

**方案对比**:

| 维度 | 词表扩充 + 持续预训练 | 从零预训练 | 推荐场景 |
|------|---------------------|-----------|---------|
| **计算成本** | ~5-10% GPU时 | 100% GPU时 | 资源受限选词表扩充 |
| **数据需求** | 10-50GB中文语料 | 500GB+中文语料 | 数据不足选词表扩充 |
| **效果天花板** | 受限于原模型能力 | 理论上限更高 | 追求极致选从零训练 |
| **通用能力** | 保持原模型通用能力 | 需要平衡多语言 | 保留多语言选词表扩充 |
| **技术风险** | 灾难性遗忘风险 | 训练不稳定风险 | 工程经验少选词表扩充 |
| **上线周期** | 1-2周 | 1-3个月 | 快速迭代选词表扩充 |

**详细对比**:

```
词表扩充方案:
├── 优点
│   ├── 成本低:仅需原训练5-10%的计算量
│   ├── 周期短:1-2周可完成
│   ├── 风险小:保留原模型能力
│   └── 数据少:10-50GB即可见效
├── 缺点
│   ├── 天花板低:受限于原模型架构
│   ├── 灾难性遗忘:需要混合数据训练
│   └── 编码次优:不如原生中文词表

从零预训练方案:
├── 优点
│   ├── 天花板高:可自由调整架构
│   ├── 编码最优:原生设计中文词表
│   └── 无遗忘风险:从头开始训练
├── 缺点
│   ├── 成本极高:需要千卡集群训练月余
│   ├── 数据需求大:500GB+高质量语料
│   ├── 技术门槛高:需要丰富的训练经验
│   └── 风险大:训练不稳定、效果难保证
```

**决策树**:

```mermaid
graph TD
    Start[中文适配需求] --> Q1{GPU资源充足?}
    Q1 -->|卡数<32| Solution1[词表扩充]
    Q1 -->|卡数>=128| Q2{数据量充足?}

    Q2 -->|<100GB| Solution1
    Q2 -->|>=500GB| Q3{时间允许?}

    Q3 -->|<1个月| Solution1
    Q3 -->|>=2个月| Q4{追求极致效果?}

    Q4 -->|是| Solution2[从零预训练]
    Q4 -->|否| Solution1

    Solution1 --> Feature1[快速迭代<br/>保留多语言<br/>成本可控]
    Solution2 --> Feature2[效果最优<br/>完全自主<br/>长期投入]
```

**实际案例参考**:

| 模型 | 方案 | 效果 |
|------|------|------|
| Chinese-LLaMA | 词表扩充+持续预训练 | C-Eval 38.4 |
| ChatGLM | 从零预训练(双语) | C-Eval 51.7 |
| Qwen | 从零预训练(多语言) | C-Eval 62.5 |

**推荐选择**:
- 资源受限/快速上线:词表扩充
- 长期投入/追求极致:从零预训练

---

## 总结

### 核心知识点回顾

| 知识点 | 关键内容 | 面试重点 |
|--------|---------|---------|
| 扩充必要性 | 编码效率、语言覆盖 | ⭐⭐⭐⭐ |
| 扩充方法 | 直接添加、合并、训练 | ⭐⭐⭐ |
| Embedding初始化 | 随机、均值、子词组合 | ⭐⭐⭐⭐ |
| 模型适配 | resize + 持续预训练 | ⭐⭐⭐⭐ |
| 潜在问题 | 性能下降、灾难性遗忘 | ⭐⭐⭐ |

### 思维导图结构

```
后训练词表扩充
├── 必要性分析
│   ├── 编码效率低
│   ├── 语言覆盖不足
│   └── 领域术语缺失
├── 扩充方法
│   ├── 直接添加 (add_tokens)
│   ├── 合并词表
│   └── 语料训练 (BPE)
├── 模型适配
│   ├── resize_token_embeddings
│   ├── Embedding初始化
│   │   ├── 随机
│   │   ├── 均值
│   │   └── 子词组合（推荐）
│   └── 持续预训练
└── 注意事项
    ├── 控制新词数量
    ├── 混合通用数据
    └── 评估前后效果
```

---

## 参考文献

1. 《大语言模型》, 第5章 大模型的垂类微调
2. LLaMA: Open and Efficient Foundation Language Models
3. Qwen Technical Report
4. SentencePiece: A simple and language independent subword tokenizer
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
