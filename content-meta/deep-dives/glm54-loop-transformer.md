> **核心摘要**：不涨参数量把中间 28 层跑两遍，754B 循环架构凭什么不炸残差和 1M 显存？结合官方博客与实测，拆清 GLM-5.4 门控推导、双库缓存与 780GB 部署账本。

## 1. 参数墙下的范式拐点：2026 年 12 月两家头部团队为何在 24 小时内同时转向循环深度？

过去三年，大模型能力抬升最可靠的路径一直沿着两条横轴展开：要么把稠密参数和 MoE 专家总量一路堆高，用更大的显存带宽换静态知识容量；要么在推理期放开显式思维链（Chain-of-Thought），靠输出成千上万个中间推理 token 换测试时计算（Test-Time Compute）。

这两条路径在 2026 年 12 月同时触到了物理与经济学的双重天花板。横向扩参一头撞上 HBM 显存容量与互联带宽墙——哪怕把权重压到 8-bit，千亿级以上 MoE 在单节点部署时依然捉襟见肘；单纯拉长显式思维链则把所有中间思考强行塞进串行自回归解码瓶颈，每多吐一个 token 都要完整搬运一次激活权重与 KV Cache，不仅把首字之外的端到端等待时间拉成几十秒，还让按输出 token 计费的账单呈线性暴涨。

2026 年 12 月 23 日至 24 日短短 24 小时内，行业连续抛出了两个高度一致的架构转向信号：

- **开源侧实证落子**：12 月 23 日，智谱（Z.ai）在 Hugging Face 正式开源其首个循环架构旗舰 **GLM-5.4**（主仓 `zai-org/GLM-5.4`，截至 12 月 27 日已有 1,002 Likes 与 11,852 次下载），总参数规模 **754B**。Z.ai 官方称其智能上限可比肩 **2T–3T** 参数规模的非循环模型，并在官方博客与开发者文档中披露了从 GLM-5 基座演化而来的三项核心工程改造。
- **闭源侧同向背书**：次日（12 月 24 日），埃隆·马斯克公开确认，xAI 决定放弃原定 1.7T 非循环版本，改用 **1.8T 循环模型（Looped）**作为 Grok 4.8（原话称其大幅领先 1.7T 非循环基线），目前已在强化学习阶段爬坡，计划圣诞后发布测试版，同时 **3.6T 循环模型**也已开训、预计约 20 天完成。

需要严格划定证据边界：xAI 截至目前并未公开 1.8T 与 3.6T 模型的循环次数、层结构或公开评测分数，仅能作为行业方向的交叉验证信号；真正能够被一线架构师与推理基础设施工程师逐字节核验、直接写进技术选型报告的一手样本，是已经把权重、配置文件、聊天模板和推理部署配方全部摊在台面上的 **GLM-5.4**。

在进入底层机制拆解之前，先基于 Z.ai 官方开发者文档（`docs.z.ai`）、Hugging Face `zai-org/GLM-5.4` 开源 `config.json` 与 SGLang 官方 Cookbook，对社区传闻中争议最大的三项规格做一手核验定锚：

1. **原生 1M 上下文窗口获双重实锤**：Z.ai 开发者文档明确标注 `Context Length: 1M`、`Max Output: 128K`；`config.json` 中 `max_position_embeddings` 精确值为 `1,048,576`；SGLang 官方 Cookbook 已在 Blackwell 集群上验证 `991,232` tokens 三针精确召回通过。
2. **原生图像与视频多模态输入获双重实锤，原生音频明确排除**：官方文档列出输入模态为 `Video / Image / Text / File`，输出为 `Text`；`config.json` 内置完整的 **24 层 `glm_loop_vision` 视觉编码器**（隐藏维 `1024`，投影至语言主干 `6144`，输入分辨率 `448`，`patch_size=14`，`spatial_merge_size=2`，`temporal_patch_size=2`，配合 `[8, 12, 12]` 多维旋转位置编码 MRoPE）；SGLang Cookbook 第 3.3 节亦完成图片与 MP4 视频推理实测。尽管 `chat_template.jinja` 里出现过 `emit_audio()` 宏，但 `config.json` 并无 `audio_config` 且官方文档未列音频输入，原生音频未获一手证实，工程评估阶段一律不予采信。
3. **754B 旗舰官方基准披露存在明显透明度边界**：截至 12 月 27 日，Z.ai 官方并未发布 754B 旗舰版的公开基准原分表（无官方 SWE-bench、LiveCodeBench 或 HLE 公开分），仅公布了 **30B 同构等参 5 项基准控制消融表**与 **未披露测试集规模与打分细节的 754B 相对胜率图**。本文严格区分「30B 因果消融证据」「754B 相对胜率」与「推理引擎部署精度冒烟验证」三类证据层级，绝不混用未证实的第三方零散跑分。

---

## 2. 逐字节拆解 `config.json`：78 个物理层如何跑出 106 层有效深度？

把 `zai-org/GLM-5.4` 仓库中的 `config.json` 完整解析后，GLM-5.4 的网络拓扑没有任何黑盒神秘感——它直接脱胎于 2026 年 2 月发布的 78 层 GLM-5 基座（744B 总参、MLA 低秩键值注意力叠加 DeepSeek Sparse Attention 稀疏索引），在零新增主干层数的前提下，将物理 78 层划分为三段：

| 网络分段 | 物理层序号（1-indexed） | 物理层数 | 执行轮次 | 有效计算层 | MLP 形态与专家路由 | DSA 稀疏索引器分布（`config.json` 实测） |
| --- | :---: | :---: | :---: | :---: | --- | --- |
| **视觉编码器** | ViT 0–23 | 24 层 ViT | 1 | — | 24 层 `glm_loop_vision` + MLP 投影 | `H=1024 → 6144`，支持图/视频时空合并 |
| **Prelude（前导段）** | L1–L26 | **26** | 1 | **26** | L1–L3 Dense（`I=12,288`）；L4–L26 MoE（256 选 8 + 1 共享，`I=2,048`） | L1–L2 独立 `full`（2 层）；L3–L26 分 6 组「1 `full` + 3 `shared`」（6 `full` + 18 `shared`） |
| **Loop Pass 1（循环首轮）** | L27–L54 | **28** | 第 1 轮 | **28** | 全 MoE（256 选 8 + 1 共享） | 分 7 组「1 `full` + 3 `shared`」（7 `full` + 21 `shared`）；同时将每层 KV Latent 与 Top-2048 索引写入缓存 |
| **Damp Gate 1** | 接于 Pass 1 后 | — | — | — | per-token 渐进门控 | $x_1 = x_0 + \beta_1(h_1 - x_0)$ |
| **Loop Pass 2（循环次轮）** | L27–L54（共享权重） | **0（复用）** | 第 2 轮 | **28** | 原样复用 L27–L54 MoE 权重 | **全 28 层零 Indexer**；执行 Two-Bank Sparse MLA（Pass 1 全局 Top-2048 + Pass 2 独立 **128-token 局部滑窗**） |
| **Damp Gate 2** | 接于 Pass 2 后 | — | — | — | per-token 渐进门控 | $x_2 = x_1 + \beta_2(h_2 - x_1)$ |
| **Coda（尾段）** | L55–L78 | **24** | 1 | **24** | 全 MoE（256 选 8 + 1 共享） | 分 6 组「1 `full` + 3 `shared`」（6 `full` + 18 `shared`） |
| **内置 MTP 投机层** | 物理第 79 槽 | **+1** | 投机解码 | — | 1 层 NextN MTP（`num_nextn_predict_layers=1`） | `index_share_for_mtp_iteration=true`，投机步直接复用稀疏索引 |
| **总计** | — | **78 主干 (+1 MTP)** | — | **106 有效层** | 3 Dense + 75 MoE | 全网 78 层仅 **21 `full` + 57 `shared`**；Pass 2 零增量 Indexer |

这份字节级映射顺带澄清了社区里最常见的一个口径混淆——**究竟是 32B 激活、42B 激活还是 56B 激活？**

结合 `config.json`（`hidden_size=6144`、`vocab_size=154880`、`kv_lora_rank=512`、`q_lora_rank=2048`、`n_routed_experts=256`、`num_experts_per_tok=8`、`n_shared_experts=1`）与 SGLang 官方 Cookbook 的参数拆解，可以把账本精确算清：

- **磁盘总参数 ~754B**：78 层语言解码器主干约 **743.1B（~744B）**，加上 1 层物理 NextN MTP 投机层（约 **9.9B**）和 24 层视觉编码器（约 **0.48B**），合计约 **753.5–754B**。
- **物理单次激活 ~42B（配置算术核算 ~40.9B）**：如果只按 78 个物理层各走一遍估算，单 token 激活的路由与共享专家权重约 40.9B–42B（vLLM 概述页偶见 `~32B` 表述，与配置算术不符，选型估算请勿采用）。
- **有效计算激活 ~56B（配置算术核算 ~55.1B）**：由于中间 28 层每个生成 token 都要执行两遍，展开为 106 个有效计算层之后，**单 token 等效参与前向矩阵乘的激活参数实际上是 ~56B**。

这一步算账极为关键：根据开源配置与 SGLang 实测参数口径，循环架构省的是 **HBM 中驻留的静态权重容量**（78 层存两份权重本该翻成 1.1T+，现在只存一份），**绝不是免费省下每 token 的推理浮点算力**。相对 78 层单程前向，展开 106 层让单 token 计算深度直接抬升了约 **35%**（`106 / 78 ≈ 1.359`，按激活参数 `56 / 42 ≈ 1.333`）。如果团队在容量规划时错把 Loop Transformer 当成“零成本提智”，上线后立刻会在首字之外的单词延迟（TPOT）上吃亏。

---

## 3. 为什么过去八年循环架构扩不大？GLM-5.4 填平的三道 750B 工程深坑

早在 2018 年，Universal Transformer 就已经提出权重共享循环深度，近两年学术界也有不少十亿参数级循环推理小模型。但直到 2026 年底，才首次出现真正跑通 750B 规模的开源生产权重。对照 Z.ai 官方博客与配置源码，突破并非来自某项神秘数学定理，而是踩实了四步极克制的工程拆解。

### 3.1 训练起点抉择：从零预训练跑不赢，改为基座继续训练适配

Z.ai 团队在官方博客中坦承了一项非常关键的负面实验结论：**在同等预训练计算预算下，从零随机初始化训练的循环模型，最终效果仍然落后于同等算力的非共享参数模型。**

背后的优化直觉并不难理解：在预训练早期，底层词法特征、中层句法语义与高层抽象推理尚未分化成型，强行把中间数十层绑定在同一组权重上做双轮复跑，会显著压缩模型早期表征分工的自由度，导致优化轨迹在早期探索阶段陷入低效。

GLM-5.4 采取了务实的「先分化、再循环」路径：先拿到已完成 28.5T tokens 预训练、具备成熟分层语义空间的 GLM-5（78 层）基座，再把中间 L27–L54 共 28 层封装为双轮循环块，以额外约 **10% 的训练算力**（30B 控制消融实测比例）进行继续训练适配。在押注 750B 大规模训练前，团队沿 `1B → 4B → 30B → 750B` 做了四档渐进「Scaling Correctness」验证，确认继续训练的深度复用增益能够跨量级稳定外推。

### 3.2 核心改造一：Damp Gate（Gated Progressive Updates）摁住激活范数爆炸

把一个原本按单程前向训练好的 750B 基座拆开，把中间 28 层的输出直接喂回这 28 层的输入再算一遍，第一步就会遭遇残差流崩塌：

- **病灶所在**：Transformer 的残差连接本质上是逐层累加修正量。单程 28 层走完之后，隐状态 $h_1$ 的激活范数已经到达尾段 Coda 层（L55–L78）预期的分布区间；若直接以 $x_1 = h_1$ 覆写并再叠加一次 28 层残差更新，激活范数会急剧膨胀，特征尺度与统计矩全面偏移，导致下游 Coda 层与 LM Head 彻底读不懂上游送来的表征。
- **Damp Gate 精确公式**：Z.ai 在每轮循环结束位置插入了一个逐 token 标量/向量门控（官方架构图命名为 Damp Gate）：

$$\beta_k = \sigma\bigl(\text{Linear}(\text{RMSNorm}(x_{k-1}))\bigr), \qquad x_k = x_{k-1} + \beta_k (h_k - x_{k-1})$$

其中 $x_{k-1}$ 是进入第 $k$ 轮循环前的残差状态，$h_k$ 是经过 28 层循环块后的原始输出，$\sigma$ 为 Sigmoid 激活函数。从数值结构上看，这是对 $x_{k-1}$ 与 $h_k$ 的凸组合线性插值：当 $\beta_k \to 0$ 时退化为恒等映射，直接把训练初始阶段稳定锚定在原始预训练基座的流形附近，防止继续训练伊始梯度炸毁已有知识。

Z.ai 官方博客展示的训练后门控分布，呈现出了令人意外的**涌现分工**：

1. **轮次分工**：第一轮门控 $\beta_1$ 整体数值明显偏小，采取保守写入策略，先拉齐全局上下文语境并把激活范数牢牢摁在安全区内；第二轮门控 $\beta_2$ 则显著放开，站在首轮搭好的全局表征之上做大幅度语义精修。
2. **按难度动态分配深度步长**：更细粒度的 token 级统计显示，面对常识性或低熵常规 token，第一轮门控写入幅度极克制；一旦遇到复杂逻辑转折、数学符号推导或跨文件代码依赖等困难 token，第一轮门控 $\beta_1$ 会自动调大写入比例，让难题在两轮循环中吃足渐进计算深度。

### 3.3 核心改造二：Two-Bank Sparse MLA（全局稀疏复用 + 128-token 局部滑窗）

解决完训练稳定性，接下来拦路的是 1M 长上下文推理显存墙。

在常规非循环模型中，78 层存 78 份低秩压缩 KV Latent（`kv_lora_rank=512`）。一旦中间 28 层跑两轮，如果采用朴素实现为 Pass 1 和 Pass 2 各自保存一套独立 1M 长度 KV Cache，循环段的 KV 显存占用直接翻倍，在长程编码与百万上下文场景下几乎不可承受；但如果偷懒让 Pass 2 直接沿用 Pass 1 的静态 KV、完全不存新状态，第二轮精修后的局部隐状态就无法被后续相邻 token 注意到，循环精修效果会大打折扣。

GLM-5.4 给出的工程折中叫做 **Hybrid KV Cache（SGLang 侧亦称为 Two-Bank Sparse MLA）**：

- **Bank 1（全局稀疏共享库）**：Pass 1 正常计算全部 KV Latent 并通过稀疏索引选出最多 `index_topk = 2048` 个全局关键历史位置，写入常规 Per-Layer KV Cache。到了 Pass 2，模型**直接只读复用 Bank 1 中的全局稀疏 KV**，零额外全局显存开销。
- **Bank 2（128-token 独立局部滑窗库）**：对应 `config.json` 中的 `"loop_swa_window": 128`，系统仅为 Pass 2 新算出的局部隐状态维护一个固定长度 **128 个 token** 的滑动窗口 KV 缓冲。
- **单次 Softmax 联合注意（允许位置重叠）**：Pass 2 执行注意力计算时，把 Bank 1 选出的全局稀疏条目与 Bank 2 的 128 个最新局部滑窗条目拼接进**同一个 Softmax 归一化分母**里联合加权。即便最近 128 个 token 里某些位置同时出现在 Bank 1 与 Bank 2 中，模型也刻意允许位置重叠——相当于让注意力头自行权衡“该位置在首轮粗看时的全局语义”和“在次轮精修后的最新局部表征”。

根据官方数据与 `config.json` 算一笔直观的显存账：在 1,048,576 长度上下文下，多跑一轮 28 层循环的 KV Cache 增量，从原本再增 100 万槽位压缩成了仅增 **128 个槽位**——相对 1M 总上下文长度，单层增量不到 **0.013%**，几乎抹平了双轮循环对长文显存容量的冲击。

### 3.4 核心改造三：Sparse Attention Index Reuse（Pass 2 全 28 层零索引开销）

在 DeepSeek Sparse Attention（DSA）体系里，每一层挑出 Top-2048 相关 token 都需要运行轻量 Lightning Indexer 打分器。从 `config.json` 的 `indexer_types` 实测分布可以看到，GLM-5.4 把索引开销压到了极致：

1. **物理层 1:3 共享分组**：78 个物理层中，除最前端 L1–L2 各保留独立完整索引器外，其余 L3–L78 按每 4 层为一组采用「1 层 `full` + 3 层 `shared`」，全网仅 **21 个完整 Indexer**，其余 57 层全部复用同组首层索引；
2. **Pass 2 零索引器复用**：循环第二轮的 28 层全部不设 Indexer，直接原样复用 Pass 1 对应层选出的 Top-2048 稀疏位置索引；同时 `index_share_for_mtp_iteration: true` 让内置 1 层 MTP 投机解码步也同步复用索引。Z.ai 官方实验称，复用索引与每轮重算索引在精度上几乎无差，却将次轮稀疏检索的额外算力与显存访存开销直接归零。

---

## 4. 基准实证分层拆解：30B 缩短思维链 vs 754B「马拉松式思考」

在技术选型评审里，把不同层级的实验数据混为一谈是头号大忌。我们把 GLM-5.4 全部一手可核验数据严格拆成三层来看。

### 4.1 层级 A：最具因果说服力的官方 30B 同构等参控制消融

Z.ai 官方博客给出了 30B 同构等参对照实验（与非循环 30B 基线参数量完全一致，同在 200K 长上下文下执行 SFT + Thinking，循环版多消耗约 10% 训练算力）：

| Benchmark 基准 | 评测维度 | 30B 非循环基线 | 30B + 双轮循环 | 相对基线净增益 | 平均输出长度变化 |
| --- | --- | :---: | :---: | :---: | :---: |
| **AIME25** | 高难数学竞赛 | 19.17 | **30.42** | **+11.3** | -635 tokens（**-2%**） |
| **GPQA-Diamond** | 研究生级科学推理 | 47.58 | **56.26** | **+8.7** | -2,473 tokens（**-11.7%**） |
| **AA-LCR** | 长上下文推理 | 40.33 | **47.67** | **+7.3** | -539 tokens（**-9.7%**） |
| **MMLU-Pro** | 综合知识与推理 | 71.65 | **75.05** | **+3.4** | -863 tokens（**-14.9%**） |
| **IFBench** | 复杂指令遵循 | 50.20 | **53.47** | **+3.3** | -763 tokens（**-13.0%**） |

这组等参消融揭示了 Loop Transformer 真正的适用甜点：

- **推理链越长，循环深度红利越大**：高难数学 AIME25（+11.3）、科学推理 GPQA-Diamond（+8.7）与长文推理 AA-LCR（+7.3）的相对增益，显著高于综合知识与指令遵循（+3.3 至 +3.4）。这印证了一个直觉——循环层不能凭空变出新静态知识（知识容量依然受 744B 物理权重约束），它擅长的是**在单次前向里多走几步状态演化与跨位置逻辑组合**。
- **隐式深度替代部分显式 CoT**：五项基准全部呈现“分数上升 + 输出长度缩短 2%–14.9%”的负相关剪刀差，其中 GPQA-Diamond 平均少吐 2,473 个 token 却多拿 8.7 分。部分原本必须外化为长篇显式草稿的中间推理步，被压缩进了 106 有效层的隐式表征里。

### 4.2 层级 B：754B 旗舰官方成对 Win Rate 与透明度盲区

在 Z.ai 开发者文档中，官方并未放出 754B 旗舰版的公开基准原分表，仅公布了一张内部成对胜率图（**注：官方未披露测试集题量、任务分布与裁判打分机制**）：

| 对比组合（Z.ai 官方文档成对 Win Rate） | GLM-5.4 胜（Win） | 平（Tie） | 负（Lose） | 净胜差 |
| --- | :---: | :---: | :---: | :---: |
| **GLM-5.4 vs GLM-5.3** | **51.1%** | 25.7% | 23.1% | +28.0 pp |
| **GLM-5.4 vs Kimi K3.1 Pro** | **41.8%** | 26.9% | 31.3% | +10.5 pp |
| **GLM-5.4 vs DeepSeek-V4.1-Flash-1017** | **36.6%** | 30.2% | 33.2% | +3.4 pp |

从这组数据能读出两点清醒信号：第一，相对自家上一代 GLM-5.3 净胜 28 个百分点，说明迭代升级幅度明确；第二，面对 DeepSeek-V4.1-Flash-1017 仅净胜 3.4 个百分点，远不到拉开代差的程度，且截至 12 月 27 日仍缺第三方可复现的公开基准原分表。

### 4.3 层级 C：引擎部署精度冒烟验证与「马拉松式思考」核心张力

vLLM 官方 Recipe 与 SGLang 官方 Cookbook 在验证部署核正确性时给出了精度冒烟基准（注意仅用于验证量化/引擎对齐，不等同综合能力排行）：

- SGLang Cookbook（平头哥 Zhenwu M890 MXFP4-FP8）实测：全量 GSM8K（1,319 题）达到 **97.42%**（自然停止率 100%）、AIME 2025 达到 **30/30**；Zhenwu 810E W8A8 INT8 全量 GSM8K 为 **97.57%**。
- vLLM Recipe（2×GB200 MXFP8 对比 1×GB200 NVFP4，GSM8K 限 512 输出 tokens）：MXFP8 为 **94.5%**，NVFP4 为 **93.3%**（开启内置 MTP 后为 93.6%，平均接受长度 **3.4**）；8×H200 前 200 题 GSM8K 在 BF16 KV 下为 **98.5%**、FP8 KV 下为 **98.0%**，173K 上下文针检 `3/3` 通过。

这里必须直面一个极容易让工程团队踩大坑的张力：**为什么 30B 消融缩短了思维链，754B 线上旗舰却被官方自承容易陷入「马拉松式思考」？**

原因出在后训练与默认推理配置的双重叠加：30B 消融测的是监督微调下的架构净效应，而 754B 旗舰经过大规模 Agentic 长程强化学习后，被刻意训练出反复自我验证的行为倾向；更关键的是，Z.ai 开发者文档与 SGLang Cookbook 双重证实，**GLM-5.4 的 `thinking.type` 仅支持 `enabled`，开源 `chat_template.jinja` 永不响应 `enable_thinking=False`，且默认 `reasoning_effort` 为最高档 `max`**。这意味着只要上游业务漏传 `reasoning_effort` 或没设硬性 `max_tokens` 与网关超时，一次普通代码补全就可能滑进漫长的反复自问，在 `$4.4 / 1M` 输出单价下迅速拉爆延迟与月度账单。

---

## 5. 可落地实操：配置核验脚本与生产调用预算护栏

为了方便架构与基础设施团队在接入前做自主核验，下面给出两段可直接复用的实战模板：第一段用于本地解析 Hugging Face `zai-org/GLM-5.4` 的 `config.json`，自动核算物理层、有效循环层、Indexer 分布与单 token 激活参数口径；第二段演示如何围绕不可关闭的思考模式配置生产网关预算护栏与按任务难度路由。

### 5.1 本地核验 `config.json` 循环拓扑与激活口径（Python）

```python
#!/usr/bin/env python3
"""核验 GLM-5.4 config.json 的物理层、106 有效深度、Indexer 分布与激活口径。"""

from __future__ import annotations

import json
import pathlib
import sys

def inspect_glm54_config(config_path: pathlib.Path) -> dict[str, object]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config", cfg)

    num_layers = int(text_cfg.get("num_hidden_layers", 78))
    prelude = int(text_cfg.get("loop_prelude_layers", 26))
    loop_layers = int(text_cfg.get("loop_middle_layers", 28))
    loop_cycles = int(text_cfg.get("loop_cycles", 2))
    coda = num_layers - prelude - loop_layers
    effective_layers = prelude + loop_layers * loop_cycles + coda

    swa_window = int(text_cfg.get("loop_swa_window", 128))
    max_ctx = int(text_cfg.get("max_position_embeddings", 1048576))
    indexer_types = text_cfg.get("indexer_types") or []
    full_idx = sum(1 for item in indexer_types if item == "full")
    shared_idx = sum(1 for item in indexer_types if item == "shared")

    vision_cfg = cfg.get("vision_config") or {}
    has_audio = "audio_config" in cfg and bool(cfg["audio_config"])

    return {
        "physical_layers": num_layers,
        "effective_compute_layers": effective_layers,
        "compute_depth_overhead_ratio": round(effective_layers / num_layers, 3),
        "topology": f"{prelude} Prelude + {loop_layers} Loop x{loop_cycles} + {coda} Coda",
        "loop_swa_window_tokens": swa_window,
        "kv_increment_vs_max_ctx_pct": round(swa_window / max_ctx * 100.0, 5),
        "max_context_tokens": max_ctx,
        "indexer_full_vs_shared": f"{full_idx} full + {shared_idx} shared (Pass 2 = 0)",
        "vision_layers": vision_cfg.get("depth") or vision_cfg.get("num_hidden_layers"),
        "audio_config_present": has_audio,
    }

if __name__ == "__main__":
    target = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("config.json")
    print(json.dumps(inspect_glm54_config(target), ensure_ascii=False, indent=2))
```

### 5.2 生产网关分级思考护栏（应对强制思考与马拉松式思考）

```yaml
# 生产 LLM 网关 GLM-5.4 路由与防马拉松思考预算护栏示例
glm54_gateway_policy:
  # 短问答/分类/简单提取：直接切轻量非循环模型，禁止路由至 754B 循环架构
  fast_non_loop_fallback:
    model: "glm-5.3-flash"
    trigger_intents: ["short_qa", "json_extract", "realtime_chat"]
  # 中等代码改写：显式降档 reasoning_effort，严防默认 max 拉爆 $4.4/1M 输出账单
  standard_coding:
    model: "glm-5.4"
    thinking:
      type: "enabled"          # 官方不支持 disabled，切勿传 enable_thinking=false 期待降延迟
      reasoning_effort: "low"  # 按复杂度分级使用 low / high，仅攻克疑难任务才放开 max
    max_tokens: 4096
    request_timeout_sec: 90
  # 复杂跨文件重构 / 科学推导：启用高档思考 + 缓存前缀命中优化（$0.26/1M vs $1.4/1M）
  deep_reasoning:
    model: "glm-5.4"
    thinking:
      type: "enabled"
      reasoning_effort: "high"
    max_tokens: 16384
    request_timeout_sec: 240
    prompt_cache_prefix_stable: true
```

---

## 6. 私有化硬件部署实测账本与 $1B MaaS 许可边界

许多团队看到“754B 开源权重”第一反应是拉回自家机房做私有化推理。把 Hugging Face 文件树、vLLM 官方 Recipe 与 SGLang 官方 Cookbook 的真机数字摊开算一遍，你会立刻明白为什么 **99% 的中小团队应当果断放弃自托管**。

### 6.1 权重体量与集群准入门槛（2026-12-27 实测）

| 权重版本 / 托管仓 | 精度格式 | 分片与实测磁盘体量 | 最低可行硬件配置（vLLM / SGLang 实测） | 关键坑点与限制 |
| --- | --- | :---: | --- | --- |
| `zai-org/GLM-5.4` | **MXFP8**（893 层留 BF16） | 282 分片 · **780.24 GB** (726.65 GiB) | 1×4-GPU **GB300** / 2×4-GPU **GB200** / 1×8-GPU **B300** / 8×**MI350X** | 单台 4×GB200（768 GB）**装不下**；双台 TP8 冷加载 + 编译约 **24 分钟**，须调高 `VLLM_ENGINE_READY_TIMEOUT_S=3600` |
| `zai-org/GLM-5.4-BF16` | **BF16** 全精度 | 282 分片 · **1,507.98 GB** (1,404.42 GiB) | 多机高显存研究集群 | 供二次量化与研究微调，常规在线推理显存成本过高 |
| `zai-org/GLM-5.4-FP8` | **Block-128 FP8** | 142 分片 · **756.95 GB** (704.96 GiB) | 1×8-GPU **H200**（1,128 GB）/ 2×8-GPU H100 / TPU7x | SGLang 实测 8×H200 单机有效上下文仅 **~256K–320K**（每卡 340,544 FP8 KV 槽），**跑不满 1M** |
| `Inferact` / `RadixArk` 生态版 | **NVFP4**（路由专家 FP4） | ~**434–441 GB** | 1×4-GPU **GB200** 单台可入 | GSM8K（512 输出限额）93.3% 对比 MXFP8 94.5%，轻微精度折损换单台密度 |

### 6.2 8×H200 与 Blackwell 真机性能与引擎债

从 vLLM Recipe 与 SGLang Cookbook 的真机压测结果可以提炼出四条极为真实的生产观测：

1. **8×H200 上 BF16 KV 与 FP8 KV 的吞吐/首字延迟权衡**：vLLM 在 8×H200 TP8 实测 `GLM-5.4-FP8` 时，默认 BF16 KV 仅剩 **335K** 总 KV 槽位（64 并发 1K/1K 场景下总输出吞吐 `1,386 tok/s`，中位 TPOT `44.5ms`，平均 TTFT `1.75s`）；切至 FP8 KV 后容量扩到 **568K** 槽位，但 64 并发吞吐降至 `1,197 tok/s`，平均 TTFT 直接翻倍至 `3.76s`。
2. **满血 1M 上下文强依赖 Blackwell 与持久化 JIT 缓存**：SGLang 在 RULER2 `991,232` tokens 三针召回压测中，暖 JIT 状态下 `2×4 GB300`、`8×B300`、`4×GB300` 的 TTFT 实测分别为 **`46.93s`、`49.05s`、`59.96s`**；若未挂载持久化 JIT 缓存，首次超 512K 请求会现场触发 DeepGEMM 编译停顿，冷启动阶段 FlashInfer 自动调优还会额外消耗 5–8 分钟。在 B300/GB300 采用 `4P+4D` PD 分离部署时，P50 TPOT 可压低至 `2.04ms`。
3. **预览期软件栈债重**：截至 12 月 27 日，无论 vLLM 还是 SGLang 均**没有正式发行版**支持 `glm_loop` 架构，必须拉取专用预览镜像（`vllm/vllm-openai:glm54` 或 `lmsysorg/sglang:glm-5.4`）以及 `Transformers >= 5.26.0 / 5.28.0`；在双台 GB200 开启 MTP 投机解码时，甚至必须把 `--max-num-seqs` 压低到 `16` 才能防止 OOM。
4. **API 经济性与 `$1B` MaaS 许可证边界**：Z.ai 官方 API 定价为 **$1.4 / 1M 输入（缓存命中 $0.26）、$4.4 / 1M 输出**（与 GLM-5.3 持平，比 GLM-5 贵约 37.5%–40%），官方线上速度非高峰最高 `200 tok/s`、高峰期 `70–80 tok/s`，GLM Coding Plan 周配额为 GLM-5.3 的 `1.5×`。在法务合规层面，`GLM-5.4 License` 允许免费商用、微调与分发，但第 2 条设有明确护栏——**若被许可方或其关联方经营 MaaS（Model as a Service）业务且连续 12 个月总营收超过 10 亿美元（$1B），商用前必须通过 Z.AI 的安全审查**（将模型嵌入具体端用户产品特性或纯中继调用不属 MaaS）。

---

## 7. 反方边界与工程劝退清单：四条必须前置讲透的硬约束

架构演进最怕情绪化跟风。基于全部一手实证，建议工程团队在评审会上把以下四条反方边界摆在最前面：

1. **「不涨参数」不等于「白嫖推理算力」**：根据官方配置与 SGLang 实测口径，78 物理层跑出 106 有效层，每生成 1 个 token 的等效计算激活从 ~42B 抬升至 ~56B（计算量增约 35%），还会放大算子间的访存碎片。没有底层 Kernel Fusion 与专精解码核兜底，TPOT 极易恶化。**高频低延迟对话、意图分类与简单文本抽取场景直接劝退**，老实用非循环轻量模型。
2. **强制思考模式 + 马拉松式思考的双重超时风险**：`enable_thinking=False` 无效且默认 `reasoning_effort="max"`。在 `$4.4/1M` 输出计费下，未配置分级思考档位、最大输出 token 截断与网关超时保护的业务，极易遭遇偶发长尾卡死与成本异常。
3. **754B 旗舰公开基准原分表缺位**：截至 12 月 27 日，官方仅给出 30B 同构消融与未披露测试集细节的 754B 相对胜率图，「比肩 2T–3T」尚缺公开可复现基准原分表核验。切忌靠宣传口径直接替换线上主力编码模型，务必先拿自有代码仓与业务评测集跑小流量 API A/B 实测。
4. **私有化部署硬门槛极高且软件栈仍在预览期**：780.24 GB 权重溢过单台 4×GB200、8×H200 单机上下文被锁在 ~256K–320K、冷加载编译动辄 24 分钟、引擎依赖预览镜像、且大厂云平台须关注 `$1B` MaaS 安全审查条款。绝大多数企业应优先消耗官方 API，待稳定发行版推理引擎与单机 NVFP4 精度验证成熟后再评估自建集群。

---

## 8. 工程收束

GLM-5.4 开源权重与 xAI 转向 1.8T/3.6T 循环模型的同步信号，标志着前沿大模型正式从单一的“横向堆参数”，走向**“权重静态容量（MoE）× 隐式循环深度（Loop）× 显式测试时计算（CoT）”的三维算力编排**。

真正撑起 750B 循环架构走出论文的，不是空泛概念，而是继续训练避开从零坍缩、Damp Gate 按难度渐进写回稳范数、Two-Bank 稀疏全局叠加 128-token 滑窗稳 1M 显存，以及 Pass 2 全层零索引复用四步扎实的系统工程。

回到你自己的技术栈：在下一阶段的模型选型与推理架构演进里，你更看重「向循环深度要推理上限」，还是优先优化「非循环 MoE 吞吐与显式思考预算控制」？欢迎在评论区留下你的实测经验与判断。

—— AI Compass

---

## 参考来源（精选一手档案）

1. Z.ai Official Blog — *GLM-5.4: Toward Generalized Coding with Our First Loop Transformer*（2026-11-23 首发 / 2026-12-23 开源权重）：https://z.ai/blog/glm-5.4
2. Z.ai Developer Docs — *GLM-5.4 Model Guide & Official Pricing*：https://docs.z.ai/guides/llm/glm-5.4
3. Hugging Face — `zai-org/GLM-5.4`（MXFP8 权重、`config.json`、`LICENSE`）：https://huggingface.co/zai-org/GLM-5.4
4. vLLM Project — *Official Serving Recipe: zai-org/GLM-5.4*：https://recipes.vllm.ai/zai-org/GLM-5.4
5. **AI Compass** 开源前沿周报与大模型架构专题索引：https://github.com/tingaicompass/AI-Compass
