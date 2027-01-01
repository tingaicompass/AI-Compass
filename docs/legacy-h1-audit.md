# AI-Compass 历史内嵌 H1 项目迁移清单

> 生成时间：`2027-01-01T09:29:57Z` · 涉及专题：`38` 份
>
> 说明：解析器已在遇到内嵌 `# ` H1 标题时立即终止前一个 `## ` 区块（彻底阻断跨段吞并与元数据错配）。下表记录全部历史内嵌 H1 标题，供后续独立周期分模块平滑升级为 `## `（保留兼容锚点）并纳入结构化索引。

## 概览统计

| 指标 | 数量 |
| --- | ---: |
| 涉及核心专题文件数 | 38 |
| 内嵌 H1 总数（不含文档主标题） | 375 |
| 判定为独立历史项目条目（无子 H2） | 257 |
| 其中含 GitHub 主仓库链接 | 263 |
| 含子 H2 的分组容器 H1 | 118 |

## 按专题分布汇总

| 专题 ID | 文件路径 | 内嵌 H1 总数 | 独立项目候选 | 含 GitHub 仓 | 分组容器 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1.1 | `1.1 Prompt工程/2.Prompt工程.md` | 8 | 7 | 5 | 1 |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md` | 28 | 21 | 12 | 7 |
| 10.datawhale | `10.Datawhale/Datawhale.md` | 11 | 10 | 11 | 1 |
| 10.paddle | `10.paddle/paddle1.md` | 14 | 6 | 5 | 8 |
| 10.paddle.2 | `10.paddle/paddle2.md` | 30 | 17 | 18 | 13 |
| 10.huawei | `10.华为开源/华为.md` | 1 | 0 | 0 | 1 |
| 10.alibaba | `10.阿里开源/阿里.md` | 13 | 11 | 11 | 2 |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md` | 14 | 13 | 7 | 1 |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md` | 17 | 13 | 16 | 4 |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md` | 19 | 17 | 15 | 2 |
| 2.3 | `2.3 LLM评估框架/2.LLM模型评估.md` | 9 | 7 | 8 | 2 |
| 2.4 | `2.4 RLHF/2.RLHF.md` | 5 | 3 | 5 | 2 |
| 3.0 | `3.0 MCP+A2A/3.MCP+A2A.md` | 1 | 0 | 1 | 1 |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md` | 46 | 41 | 40 | 5 |
| 3.2.1 | `3.2 Agent/3.2.1 编程Agent.md` | 7 | 6 | 7 | 1 |
| 3.2.2 | `3.2 Agent/3.2.2 GUI与浏览器操作Agent.md` | 4 | 3 | 3 | 1 |
| 3.2.3 | `3.2 Agent/3.2.3 多智能体协作.md` | 11 | 9 | 11 | 2 |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md` | 23 | 18 | 20 | 5 |
| 3.2.5 | `3.2 Agent/3.2.5 记忆工具与基础设施.md` | 3 | 2 | 3 | 1 |
| 3.2.6 | `3.2 Agent/3.2.6 研究与数据分析Agent.md` | 2 | 1 | 2 | 1 |
| 3.2.8 | `3.2 Agent/3.2.8 通用自主与个人助理Agent.md` | 9 | 7 | 8 | 2 |
| 3.3 | `3.3 DeepSearch/3.DeepSearch.md` | 7 | 6 | 6 | 1 |
| 3.4 | `3.4 GraphRAG/3.GraphRAG.md` | 10 | 9 | 9 | 1 |
| 3.5 | `3.5 NLP2SQL/3.NL2SQL.md` | 12 | 10 | 9 | 2 |
| 3.6 | `3.6 AI Popular Framework/3.AI Popular Framework.md` | 4 | 2 | 4 | 2 |
| 4.apps | `4.AI 应用/4.AI应用.md` | 14 | 1 | 5 | 13 |
| 5.products | `5.AI产品/5.AI产品.md` | 11 | 2 | 0 | 9 |
| 7.projects | `7.AI项目推荐/7.AI项目推荐.md` | 6 | 3 | 5 | 3 |
| 8.1 | `8.1 AI数据库/8.AI数据库.md` | 8 | 7 | 5 | 1 |
| 8.2 | `8.2 AI可视化/8.AI可视.md` | 1 | 0 | 0 | 1 |
| 8.3 | `8.3 ML/ML.md` | 7 | 2 | 3 | 5 |
| 8.4 | `8.4 CV/8.CV.md` | 1 | 0 | 1 | 1 |
| 8.5 | `8.5 RecommenderSystem/推荐系统.md` | 5 | 2 | 1 | 3 |
| 8.6 | `8.6 RL/RL.md` | 3 | 0 | 3 | 3 |
| 8.7 | `8.7 KnowledgeGraph/图谱.md` | 5 | 1 | 2 | 4 |
| 8.7.2 | `8.7 KnowledgeGraph/图谱2.md` | 2 | 0 | 1 | 2 |
| 8.7.3 | `8.7 KnowledgeGraph/图谱3.md` | 2 | 0 | 0 | 2 |
| 9.academic | `9.学术工具/学术工具.md` | 2 | 0 | 1 | 2 |

## 完整迁移明细

| 专题 | 文件与行号 | 标题 | 类型 | GitHub 仓库 | 主链接 |
| --- | --- | --- | --- | --- | --- |
| 1.1 | `1.1 Prompt工程/2.Prompt工程.md:68` | 0.Learning Prompt | 独立项目 | `thinkingjimmy/Learning-Prompt` | https://github.com/thinkingjimmy/Learning-Prompt |
| 1.1 | `1.1 Prompt工程/2.Prompt工程.md:92` | 1.CO-STAR提示词框架参考 | 独立项目 | - | https://zhuanlan.zhihu.com/p/701685251 |
| 1.1 | `1.1 Prompt工程/2.Prompt工程.md:115` | 1.ChainForge | 独立项目 | `ianarawjo/ChainForge` | https://github.com/ianarawjo/ChainForge |
| 1.1 | `1.1 Prompt工程/2.Prompt工程.md:141` | 1.LangGPT | 独立项目 | - | https://github.com/EmbraceAGI/LangGPT/blob/main/LangGPT_paper_cn.md |
| 1.1 | `1.1 Prompt工程/2.Prompt工程.md:168` | 1.PromptWizard | 独立项目 | `microsoft/PromptWizard` | https://github.com/microsoft/PromptWizard |
| 1.1 | `1.1 Prompt工程/2.Prompt工程.md:195` | 1.cursor.directory 提示词参考 | 独立项目 | `pontusab/cursor.directory` | https://github.com/pontusab/cursor.directory |
| 1.1 | `1.1 Prompt工程/2.Prompt工程.md:211` | 2.prompt商业产品 | 独立项目 | - | https://promptperfect.jina.ai/ |
| 1.1 | `1.1 Prompt工程/2.Prompt工程.md:238` | PromptForge | 分组容器 | `insaanimanav/prompt-forge` | https://github.com/insaanimanav/prompt-forge |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:319` | 1.豆包 | 独立项目 | - | https://team.doubao.com/zh/ |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:325` | 1.谷歌gemini | 分组容器 | - | https://ai.google.dev/ |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:357` | 1.通义千问Qwen | 独立项目 | `QwenLM/Qwen2.5-VL` | https://github.com/QwenLM/Qwen2.5-VL |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:367` | 1.字节扣子coze | 分组容器 | - | https://www.volcengine.com/product/doubao?utm_source=ai-bot.cn |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:414` | 1.anthropic | 独立项目 | - | https://www.anthropic.com/ |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:418` | 1.DeepSeek：杭州深度求索 | 独立项目 | `deepseek-ai/DeepSeek-R1` | https://github.com/deepseek-ai/DeepSeek-R1 |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:428` | 2.腾讯混元大模型 | 分组容器 | - | https://cloud.tencent.com/product/hunyuan |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:504` | 2.文心千帆 | 独立项目 | `PaddlePaddle/ERNIE` | https://cloud.baidu.com/product/wenxinworkshop |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:511` | 2.智谱清言ChatGLM | 分组容器 | `THUDM/GLM-4` | https://github.com/THUDM/GLM-4 |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:582` | 2.Grok | 独立项目 | `xai-org/grok-1` | https://github.com/xai-org/grok-1 |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:587` | 2.Mistral AI | 独立项目 | `mistralai/mistral-inference` | https://github.com/mistralai/mistral-inference |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:592` | 3.书生浦源 | 分组容器 | `InternLM/InternLM` | https://github.com/InternLM/InternLM |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:630` | 3.Skywork天工 | 分组容器 | `SkyworkAI/Skywork-R1V` | https://github.com/SkyworkAI/Skywork-R1V |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:674` | 3.月之暗面moonshot | 独立项目 | - | https://platform.moonshot.cn/console/api-keys |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:680` | 3.科大讯飞 | 独立项目 | - | https://xinghuo.xfyun.cn/sparkapi |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:685` | 3.百川大模型 | 独立项目 | - | https://platform.baichuan-ai.com/docs/api |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:689` | 3.面壁智能miniCPM | 独立项目 | `OpenBMB/MiniCPM` | https://github.com/OpenBMB/MiniCPM |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:697` | 3小红书dots.llm1 | 独立项目 | `rednote-hilab/dots.llm1` | https://github.com/rednote-hilab/dots.llm1 |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:702` | 3.Llama-meta | 独立项目 | `meta-llama/llama-recipes` | https://github.com/meta-llama/llama-recipes |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:710` | 3.minimaxi | 独立项目 | - | https://platform.minimaxi.com/ |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:715` | 3.YI零一万物 | 独立项目 | - | https://platform.lingyiwanwu.com/apikeys |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:719` | 3.360智脑 | 独立项目 | - | https://ai.360.com/open |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:723` | 3.硅基流动siliconflow | 独立项目 | - | https://cloud.siliconflow.cn/fine-tune |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:727` | 3.阶跃星辰 | 独立项目 | - | https://platform.stepfun.com/ |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:731` | 3.Blue LM蓝心大模型 | 独立项目 | `vivo-ai-lab/BlueLM` | https://github.com/vivo-ai-lab/BlueLM |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:736` | 3.序列猴子 | 独立项目 | - | https://openapi.mobvoi.com/llm |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:740` | 3.紫东太初 | 独立项目 | - | https://ai-maas.wair.ac.cn/?ref=openi.cn |
| 1.3 | `1.3 LLM合集-语言/1.LLM合集-语言.md:746` | 3.智源AI-悟道 | 分组容器 | - | https://www.baai.ac.cn/portal/article/index/cid/49/id/518.html?ref=openi.cn |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md:71` | 1.BGE | 独立项目 | `qhjqhj00/MemoRAG` | https://github.com/qhjqhj00/MemoRAG |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md:99` | 1.GTE阿里 | 独立项目 | - | https://developer.aliyun.com/article/1604964 |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md:131` | 1.Jina Reranker+Segmenter | 独立项目 | `jina-ai/jina` | https://github.com/jina-ai/jina |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md:154` | 1.Seed1.5-Embedding 字节 | 独立项目 | - | https://huggingface.co/ByteDance-Seed/Seed1.5-Embedding |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md:177` | 1.cohere | 独立项目 | `cohere-ai/cohere-python` | https://github.com/cohere-ai/cohere-python |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md:203` | 1.openai-embeding | 独立项目 | - | https://platform.openai.com/docs/models#embeddings |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md:231` | 1.qwen3-embedding | 独立项目 | `QwenLM/Qwen3-Embedding` | https://github.com/QwenLM/Qwen3-Embedding |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md:263` | 2.E5 Embedding-微软 | 独立项目 | - | https://github.com/microsoft/unilm/tree/master/e5 |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md:295` | 2.gritlm | 独立项目 | `ContextualAI/gritlm` | https://github.com/ContextualAI/gritlm |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md:322` | 2.mixedbread | 独立项目 | - | https://www.mixedbread.ai/ |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md:346` | 3.Zilliz-milvus云原生 | 独立项目 | - | https://zilliz.com.cn/ |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md:368` | 3.instructor-embedding港大 | 独立项目 | `xlang-ai/instructor-embedding` | https://github.com/xlang-ai/instructor-embedding |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md:393` | 1.Meta-chunking | 独立项目 | - | https://github.com/IAAR-Shanghai/Meta-Chunking/tree/386dc29b9cfe87da691fd4b0bd4ba7c352f8e4ed |
| 2.0 | `2.0 Embedding模型/2.Embedding模型.md:417` | 2.late-chunking | 分组容器 | `jina-ai/late-chunking` | https://github.com/jina-ai/late-chunking |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:128` | 0.ms-swift-魔塔训练框架 | 独立项目 | `modelscope/ms-swift` | https://github.com/modelscope/ms-swift |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:157` | 0.unsloth | 独立项目 | `unslothai/unsloth` | https://github.com/unslothai/unsloth |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:183` | 1. Megatron英伟达 | 独立项目 | `nvidia/megatron-lm` | https://github.com/nvidia/megatron-lm |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:210` | 1.ColossalAI | 独立项目 | `hpcaitech/ColossalAI` | https://github.com/hpcaitech/ColossalAI |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:238` | 1.DeepSpeed-微软 | 独立项目 | `microsoft/DeepSpeed` | https://github.com/microsoft/DeepSpeed |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:274` | 1.FairScale-meta | 独立项目 | `facebookresearch/fairscale` | https://github.com/facebookresearch/fairscale |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:306` | 1.Horovod | 独立项目 | `horovod/horovod` | https://github.com/horovod/horovod |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:331` | 1.LLaMA-Factory | 分组容器 | `hiyouga/LLaMA-Factory` | https://github.com/hiyouga/LLaMA-Factory?tab=readme-ov-file |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:404` | 1.axolotl 训练框架 | 独立项目 | `axolotl-ai-cloud/axolotl` | https://github.com/axolotl-ai-cloud/axolotl |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:434` | 1.xtuner-书生浦源 | 独立项目 | `InternLM/xtuner` | https://github.com/InternLM/xtuner |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:461` | 1.实验监控 | 分组容器 | `mlflow/mlflow` | https://github.com/mlflow/mlflow |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:526` | 1.模型训练-实用技巧 | 独立项目 | `Dao-AILab/flash-attention` | https://github.com/Dao-AILab/flash-attention |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:549` | 1.训练先进算法 | 分组容器 | `jiaweizzhao/GaLore` | https://github.com/jiaweizzhao/GaLore |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:617` | 2.Firefly | 独立项目 | `yangjianxin1/Firefly` | https://github.com/yangjianxin1/Firefly |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:644` | 2.MMEngine | 独立项目 | `open-mmlab/mmengine` | https://github.com/open-mmlab/mmengine |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:669` | 2.fastAI | 独立项目 | `fastai/fastai` | https://github.com/fastai/fastai |
| 2.1 | `2.1 LLM训练框架/2.大模型训练框架.md:700` | 3.openai-在线微调 | 分组容器 | - | https://blog.csdn.net/chrnhao/article/details/136797372 |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:194` | 0.FastChat-分布式部署不加速，需要配合vllm | 独立项目 | - | https://github.com/lm-sys/FastChat/tree/main |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:217` | 0.LM Studio | 独立项目 | - | https://lmstudio.ai/ |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:250` | 0.OpenLLM | 独立项目 | `bentoml/OpenLLM` | https://github.com/bentoml/OpenLLM |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:275` | 0.Xorbits Inference：模型推理 | 分组容器 | `xorbitsai/inference` | https://github.com/xorbitsai/inference |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:321` | 0.litellm | 独立项目 | `BerriAI/litellm` | https://github.com/BerriAI/litellm |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:343` | 0.ollama | 独立项目 | `ollama/ollama` | https://github.com/ollama/ollama |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:372` | 0.one-api\|Xi-api | 独立项目 | `songquanpeng/one-api` | https://github.com/songquanpeng/one-api |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:393` | 1.Jan.ai | 独立项目 | `janhq/jan` | https://github.com/janhq/jan |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:421` | 1.LocalAI | 独立项目 | `mudler/LocalAI` | https://github.com/mudler/LocalAI |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:449` | 1.Replicate大模型托管平台 | 独立项目 | - | https://replicate.com/ |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:476` | 1.SiliconFlow (北京硅基流动) | 独立项目 | - | https://siliconflow.cn/zh-cn/ |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:501` | 1.text-generation-webui | 独立项目 | `oobabooga/text-generation-webui` | https://github.com/oobabooga/text-generation-webui |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:532` | 2.DeepSpeed-MII | 独立项目 | `microsoft/DeepSpeed-MII` | https://github.com/microsoft/DeepSpeed-MII |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:560` | 2.SGLang | 独立项目 | `sgl-project/sglang` | https://github.com/sgl-project/sglang |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:583` | 2.fluxgym | 独立项目 | `cocktailpeanut/fluxgym` | https://github.com/cocktailpeanut/fluxgym |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:608` | 2.huggingface-accelerate | 独立项目 | `huggingface/accelerate` | https://github.com/huggingface/accelerate |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:633` | 2.llama-cpp-python | 独立项目 | `abetlen/llama-cpp-python` | https://github.com/abetlen/llama-cpp-python |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:660` | 2.lmdeploy-书生浦源 | 独立项目 | `InternLM/lmdeploy` | https://github.com/InternLM/lmdeploy |
| 2.2 | `2.2 LLM推理框架+部署/2.LLM训练推理加速框架+部署.md:685` | 2.vLLM-伯克利加速库 | 分组容器 | `vllm-project/vllm` | https://github.com/vllm-project/vllm |
| 2.3 | `2.3 LLM评估框架/2.LLM模型评估.md:120` | 1.CLiB中文大模型能力评测榜单 | 独立项目 | `jeinlee1991/chinese-llm-benchmark` | https://github.com/jeinlee1991/chinese-llm-benchmark |
| 2.3 | `2.3 LLM评估框架/2.LLM模型评估.md:142` | 1.opencompass司南 | 独立项目 | - | https://rank.opencompass.org.cn/home |
| 2.3 | `2.3 LLM评估框架/2.LLM模型评估.md:171` | 2.魔塔evalscope | 独立项目 | `modelscope/eval-scope` | https://github.com/modelscope/eval-scope |
| 2.3 | `2.3 LLM评估框架/2.LLM模型评估.md:207` | 1.Arize Phoenix | 独立项目 | `Arize-ai/phoenix` | https://github.com/Arize-ai/phoenix?tab=readme-ov-file |
| 2.3 | `2.3 LLM评估框架/2.LLM模型评估.md:231` | 1.DeepEval | 独立项目 | `confident-ai/deepeval` | https://github.com/confident-ai/deepeval |
| 2.3 | `2.3 LLM评估框架/2.LLM模型评估.md:258` | 1.RAGas（RAG Assessment） | 独立项目 | `explodinggradients/ragas` | https://github.com/explodinggradients/ragas |
| 2.3 | `2.3 LLM评估框架/2.LLM模型评估.md:287` | 3.RAG评估框架 | 分组容器 | `ianarawjo/ChainForge` | https://github.com/ianarawjo/ChainForge |
| 2.3 | `2.3 LLM评估框架/2.LLM模型评估.md:341` | 4.多模态AI评估框架-谷歌 | 独立项目 | `google/lmeval` | https://opensource.googleblog.com/2025/05/announcing-lmeval-an-open-ource-framework-cross-model-evaluation.html |
| 2.3 | `2.3 LLM评估框架/2.LLM模型评估.md:369` | 5.PII隐私保护 | 分组容器 | `microsoft/presidio` | https://github.com/microsoft/presidio?tab=readme-ov-file |
| 2.4 | `2.4 RLHF/2.RLHF.md:65` | 1.EasyR1 | 独立项目 | `hiyouga/EasyR1` | https://github.com/hiyouga/EasyR1 |
| 2.4 | `2.4 RLHF/2.RLHF.md:94` | 1.OpenRLHF | 独立项目 | `OpenRLHF/OpenRLHF` | https://github.com/OpenRLHF/OpenRLHF |
| 2.4 | `2.4 RLHF/2.RLHF.md:123` | 1.WorldPM | 独立项目 | `QwenLM/WorldPM` | https://github.com/QwenLM/WorldPM |
| 2.4 | `2.4 RLHF/2.RLHF.md:151` | 1.verl | 分组容器 | `volcengine/verl` | https://github.com/volcengine/verl |
| 2.4 | `2.4 RLHF/2.RLHF.md:223` | Skywork-Reward-V2 | 分组容器 | `SkyworkAI/Skywork-Reward-V2` | https://github.com/SkyworkAI/Skywork-Reward-V2 |
| 3.0 | `3.0 MCP+A2A/3.MCP+A2A.md:241` | Excel MCP Server | 分组容器 | `haris-musa/excel-mcp-server` | https://github.com/haris-musa/excel-mcp-server |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:114` | 0.RAG技术总图（模块化） | 独立项目 | `Tongji-KGLLM/RAG-Survey` | https://github.com/Tongji-KGLLM/RAG-Survey?tab=readme-ov-file#rag-readings |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:122` | 1.Anything-LLM | 独立项目 | `Mintplex-Labs/anything-llm` | https://github.com/Mintplex-Labs/anything-llm |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:161` | 1.Chatbox | 独立项目 | `Bin-Huang/chatbox` | https://github.com/Bin-Huang/chatbox |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:191` | 1.Dify.AI | 分组容器 | `langgenius/dify` | https://github.com/langgenius/dify |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:263` | 1.FastGPT | 分组容器 | `labring/FastGPT` | https://github.com/labring/FastGPT |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:371` | 1.LangBot | 独立项目 | `RockChinQ/LangBot` | https://github.com/RockChinQ/LangBot |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:395` | 1.MaxKB | 分组容器 | `1Panel-dev/MaxKB` | https://github.com/1Panel-dev/MaxKB |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:468` | 1.Ragflow | 独立项目 | - | https://github.com/infiniflow/ragflow/tree/main |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:497` | 1.kotaemon | 独立项目 | `Cinnamon/kotaemon` | https://github.com/Cinnamon/kotaemon |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:528` | 1.lobe-chat | 独立项目 | `lobehub/lobe-chat` | https://github.com/lobehub/lobe-chat |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:561` | 1.n8n | 独立项目 | `n8n-io/n8n` | https://github.com/n8n-io/n8n |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:578` | 1.字节FlowGram | 独立项目 | `bytedance/flowgram.ai` | https://github.com/bytedance/flowgram.ai |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:598` | 2.AstrBot-聊天机器人 | 独立项目 | `AstrBotDevs/AstrBot` | https://github.com/AstrBotDevs/AstrBot |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:625` | 2.AutoRAG | 独立项目 | `Marker-Inc-Korea/AutoRAG` | https://github.com/Marker-Inc-Korea/AutoRAG?tab=readme-ov-file |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:648` | 2.BISHENG毕昇 | 独立项目 | `dataelement/bisheng` | https://github.com/dataelement/bisheng |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:671` | 2.Chat-ollama | 独立项目 | - | https://github.com/sugarforever/chat-ollama/tree/main |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:695` | 2.ChatALL | 独立项目 | `ai-shifu/ChatALL` | https://github.com/ai-shifu/ChatALL |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:720` | 2.FlashRAG | 独立项目 | `RUC-NLPIR/FlashRAG` | https://github.com/RUC-NLPIR/FlashRAG |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:747` | 2.Flowise | 独立项目 | - | https://github.com/FlowiseAI/Flowise/tree/main |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:774` | 2.LangBot-即时通信机器人平台 | 独立项目 | - | https://langbot.app/ |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:800` | 2.Langchain-Chat | 分组容器 | `chatchat-space/Langchain-Chatchat` | https://github.com/chatchat-space/Langchain-Chatchat |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:843` | 2.Langflow | 独立项目 | `langflow-ai/langflow` | https://github.com/langflow-ai/langflow |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:872` | 2.Librechat | 独立项目 | `danny-avila/LibreChat` | https://github.com/danny-avila/LibreChat |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:903` | 2.NextChat (ChatGPT Next Web) | 独立项目 | - | https://github.com/ChatGPTNextWeb/ChatGPT-Next-Web/tree/main |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:932` | 2.PandaWiki | 独立项目 | `chaitin/PandaWiki` | https://github.com/chaitin/PandaWiki |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:960` | 2.QAnything-网易 | 独立项目 | `netease-youdao/QAnything` | https://github.com/netease-youdao/QAnything |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:994` | 2.Quivr开源云端知识库检索项目 | 独立项目 | `QuivrHQ/quivr` | https://github.com/QuivrHQ/quivr |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1023` | 2.VRAG-qwen 多模态 | 独立项目 | `Alibaba-NLP/VRAG` | https://github.com/Alibaba-NLP/VRAG |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1049` | 2.chat-langchain | 独立项目 | `langchain-ai/chat-langchain` | https://github.com/langchain-ai/chat-langchain |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1066` | 2.chatwoot | 独立项目 | `chatwoot/chatwoot` | https://github.com/chatwoot/chatwoot |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1091` | 2.comfyUI | 独立项目 | `comfyanonymous/ComfyUI` | https://github.com/comfyanonymous/ComfyUI |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1117` | 2.fast-wiki | 独立项目 | - | https://github.com/AIDotNet/fast-wiki/blob/master/README.md |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1149` | 2.ragapp | 独立项目 | `ragapp/ragapp` | https://github.com/ragapp/ragapp |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1180` | 2.rasa-对话系统 | 独立项目 | `RasaHQ/rasa` | https://github.com/RasaHQ/rasa |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1209` | 3.Chainlit | 独立项目 | `Chainlit/chainlit` | https://github.com/Chainlit/chainlit |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1239` | 3.OpenChat | 独立项目 | `openchatai/OpenChat` | https://github.com/openchatai/OpenChat/ |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1270` | 3.Verba | 独立项目 | `weaviate/Verba` | https://github.com/weaviate/Verba |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1305` | 3.Zep：AI 助手的长期记忆 | 独立项目 | `getzep/zep` | https://github.com/getzep/zep |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1337` | 3.danswer | 独立项目 | `danswer-ai/danswer` | https://github.com/danswer-ai/danswer |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1363` | 3.private-gpt | 独立项目 | `zylon-ai/private-gpt` | https://github.com/zylon-ai/private-gpt |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1387` | 4.TurboRAG | 独立项目 | `MooreThreads/TurboRAG` | https://github.com/MooreThreads/TurboRAG |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1411` | 4.dialoqbase | 独立项目 | `n4ze3m/dialoqbase` | https://github.com/n4ze3m/dialoqbase |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1438` | 4.knowledge_gpt | 独立项目 | `mmz-001/knowledge_gpt` | https://github.com/mmz-001/knowledge_gpt |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1460` | 4.rag-gpt | 独立项目 | `gpt-open/rag-gpt` | https://github.com/gpt-open/rag-gpt |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1490` | 4.ten_framework | 独立项目 | `TEN-framework/ten_framework` | https://github.com/TEN-framework/ten_framework |
| 3.1 | `3.1 RAG+workflow/3.RAG+workflow.md:1520` | NativeMindExtension -AI本地助手 | 分组容器 | `NativeMindBrowser/NativeMindExtension` | https://github.com/NativeMindBrowser/NativeMindExtension |
| 3.2.1 | `3.2 Agent/3.2.1 编程Agent.md:137` | 1.OpenHands | 独立项目 | `All-Hands-AI/OpenHands` | https://github.com/All-Hands-AI/OpenHands |
| 3.2.1 | `3.2 Agent/3.2.1 编程Agent.md:162` | 1.Refact-AI-Agent | 独立项目 | `smallcloudai/refact` | https://github.com/smallcloudai/refact |
| 3.2.1 | `3.2 Agent/3.2.1 编程Agent.md:192` | 1.SWE-agent | 独立项目 | `SWE-agent/SWE-agent` | https://github.com/SWE-agent/SWE-agent |
| 3.2.1 | `3.2 Agent/3.2.1 编程Agent.md:222` | 2.Agentless | 独立项目 | `OpenAutoCoder/Agentless` | https://github.com/OpenAutoCoder/Agentless |
| 3.2.1 | `3.2 Agent/3.2.1 编程Agent.md:242` | 2.pr-agent | 独立项目 | `qodo-ai/pr-agent` | https://github.com/qodo-ai/pr-agent |
| 3.2.1 | `3.2 Agent/3.2.1 编程Agent.md:269` | 3.gpt-engineer | 独立项目 | `gpt-engineer-org/gpt-engineer` | https://github.com/gpt-engineer-org/gpt-engineer |
| 3.2.1 | `3.2 Agent/3.2.1 编程Agent.md:295` | DeepSWE-Agent框架 | 分组容器 | `agentica-project/rllm` | https://github.com/agentica-project/rllm |
| 3.2.2 | `3.2 Agent/3.2.2 GUI与浏览器操作Agent.md:102` | 2.Agent TARS-字节 | 独立项目 | `bytedance/UI-TARS-desktop` | https://github.com/bytedance/UI-TARS-desktop |
| 3.2.2 | `3.2 Agent/3.2.2 GUI与浏览器操作Agent.md:126` | 3.PC-Agent-E上交大+SII推出 | 独立项目 | `GAIR-NLP/PC-Agent-E` | https://github.com/GAIR-NLP/PC-Agent-E |
| 3.2.2 | `3.2 Agent/3.2.2 GUI与浏览器操作Agent.md:154` | 4.MobileAgent具身机器人 | 独立项目 | - | https://github.com/X-PLUG/MobileAgent/blob/main/Mobile-Agent-v2/README_zh.md |
| 3.2.2 | `3.2 Agent/3.2.2 GUI与浏览器操作Agent.md:175` | 4.UFO-微软面向Windows的Agent框架 | 分组容器 | `microsoft/UFO` | https://github.com/microsoft/UFO |
| 3.2.3 | `3.2 Agent/3.2.3 多智能体协作.md:95` | 1.Camel-Owl | 分组容器 | `camel-ai/owl` | https://github.com/camel-ai/owl |
| 3.2.3 | `3.2 Agent/3.2.3 多智能体协作.md:201` | 1.cooragent | 独立项目 | `LeapLabTHU/cooragent` | https://github.com/LeapLabTHU/cooragent |
| 3.2.3 | `3.2 Agent/3.2.3 多智能体协作.md:223` | 2.Agent-Squad亚马逊 | 独立项目 | `awslabs/agent-squad` | https://github.com/awslabs/agent-squad |
| 3.2.3 | `3.2 Agent/3.2.3 多智能体协作.md:251` | 2.ChatDev | 独立项目 | `OpenBMB/ChatDev` | https://github.com/OpenBMB/ChatDev |
| 3.2.3 | `3.2 Agent/3.2.3 多智能体协作.md:272` | 2.MetaGPT | 独立项目 | `geekan/MetaGPT` | https://github.com/geekan/MetaGPT |
| 3.2.3 | `3.2 Agent/3.2.3 多智能体协作.md:294` | 2.OpenAI Swarm | 独立项目 | `openai/swarm` | https://github.com/openai/swarm |
| 3.2.3 | `3.2 Agent/3.2.3 多智能体协作.md:318` | 2.crewAI | 独立项目 | `crewAIInc/crewAI` | https://github.com/crewAIInc/crewAI |
| 3.2.3 | `3.2 Agent/3.2.3 多智能体协作.md:348` | 2.微软Autogen+Magentic-One+RD-Agent | 独立项目 | `microsoft/autogen` | https://github.com/microsoft/autogen |
| 3.2.3 | `3.2 Agent/3.2.3 多智能体协作.md:375` | 3.muAgent-蚂蚁 | 独立项目 | `codefuse-ai/CodeFuse-muAgent` | https://github.com/codefuse-ai/CodeFuse-muAgent |
| 3.2.3 | `3.2 Agent/3.2.3 多智能体协作.md:402` | 3.Salesforce MAS Agent框架 | 独立项目 | `SalesforceAIResearch/MAS-Zero` | https://github.com/SalesforceAIResearch/MAS-Zero |
| 3.2.3 | `3.2 Agent/3.2.3 多智能体协作.md:427` | 3.斯坦福小镇generative_agents | 分组容器 | `joonspk-research/generative_agents` | https://github.com/joonspk-research/generative_agents |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:127` | Agent项目合集+论文 | 独立项目 | `e2b-dev/awesome-ai-agents` | https://github.com/e2b-dev/awesome-ai-agents |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:134` | 1.agentscope | 独立项目 | - | https://github.com/modelscope/agentscope/tree/main |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:163` | 1.modelscope-agent | 分组容器 | `modelscope/modelscope-agent` | https://github.com/modelscope/modelscope-agent |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:230` | 1.Agently | 分组容器 | `AgentEra/Agently` | https://github.com/AgentEra/Agently |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:316` | 1.PocketFlow 轻量LLM框架 | 分组容器 | `The-Pocket/PocketFlow` | https://github.com/The-Pocket/PocketFlow |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:437` | 2.Botpress | 独立项目 | `botpress/botpress` | https://github.com/botpress/botpress |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:463` | 2.EvoAgentX | 独立项目 | `EvoAgentX/EvoAgentX` | https://github.com/EvoAgentX/EvoAgentX |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:484` | 2.Qwen-Agent | 独立项目 | - | https://github.com/QwenLM/Qwen-Agent/blob/main/README_CN.md |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:508` | 2.SmolAgent-huggingface | 独立项目 | `huggingface/smolagents` | https://github.com/huggingface/smolagents |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:539` | 2.agentUniverse蚂蚁 | 独立项目 | `alipay/agentUniverse` | https://github.com/alipay/agentUniverse |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:563` | 2.agno | 独立项目 | `agno-agi/agno` | https://github.com/agno-agi/agno |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:594` | 2.mastra | 独立项目 | `mastra-ai/mastra` | https://github.com/mastra-ai/mastra |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:620` | 2.pydantic-ai | 分组容器 | `pydantic/pydantic-ai` | https://github.com/pydantic/pydantic-ai |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:673` | 3.SuperAGI | 独立项目 | `TransformerOptimus/SuperAGI` | https://github.com/TransformerOptimus/SuperAGI |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:703` | 3.atomic-agents | 独立项目 | `BrainBlend-AI/atomic-agents` | https://github.com/BrainBlend-AI/atomic-agents |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:729` | 3.superagent[停更] | 独立项目 | `superagent-ai/superagent` | https://github.com/superagent-ai/superagent |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:756` | 3.AGiXT | 独立项目 | `Josh-XT/AGiXT` | https://github.com/Josh-XT/AGiXT |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:789` | 3.minion-agent | 独立项目 | `femto/minion-agent` | https://github.com/femto/minion-agent |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:813` | 3.ERNIE Bot | 独立项目 | `PaddlePaddle/ERNIE-SDK` | https://github.com/PaddlePaddle/ERNIE-SDK |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:840` | 3.NVIDIA AgentIQ | 独立项目 | `NVIDIA/AgentIQ` | https://github.com/NVIDIA/AgentIQ |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:865` | 3.core | 独立项目 | `cheshire-cat-ai/core` | https://github.com/cheshire-cat-ai/core |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:888` | 3.lagent | 独立项目 | - | https://github.com/InternLM/lagent/tree/main |
| 3.2.4 | `3.2 Agent/3.2.4 Agent开发框架与平台.md:915` | 3.toolkam-Agent | 分组容器 | `aperoc/toolkami` | https://github.com/aperoc/toolkami |
| 3.2.5 | `3.2 Agent/3.2.5 记忆工具与基础设施.md:116` | 2.letta | 独立项目 | `letta-ai/letta` | https://github.com/letta-ai/letta |
| 3.2.5 | `3.2 Agent/3.2.5 记忆工具与基础设施.md:140` | 3.Agenta | 独立项目 | `Agenta-AI/agenta` | https://github.com/Agenta-AI/agenta |
| 3.2.5 | `3.2 Agent/3.2.5 记忆工具与基础设施.md:161` | 3.AgentBench智谱 | 分组容器 | `THUDM/AgentBench` | https://github.com/THUDM/AgentBench |
| 3.2.6 | `3.2 Agent/3.2.6 研究与数据分析Agent.md:125` | 3.TaskWeaver微软 | 独立项目 | `microsoft/TaskWeaver` | https://github.com/microsoft/TaskWeaver?tab=readme-ov-file |
| 3.2.6 | `3.2 Agent/3.2.6 研究与数据分析Agent.md:153` | 3.gpt-researcher | 分组容器 | `assafelovic/gpt-researcher` | https://github.com/assafelovic/gpt-researcher |
| 3.2.8 | `3.2 Agent/3.2.8 通用自主与个人助理Agent.md:101` | 1.OpenManus | 分组容器 | `mannaandpoem/OpenManus` | https://github.com/mannaandpoem/OpenManus |
| 3.2.8 | `3.2 Agent/3.2.8 通用自主与个人助理Agent.md:151` | 1.agent-zero | 独立项目 | `frdel/agent-zero` | https://github.com/frdel/agent-zero |
| 3.2.8 | `3.2 Agent/3.2.8 通用自主与个人助理Agent.md:180` | 2.AgentGPT | 独立项目 | `reworkd/AgentGPT` | https://github.com/reworkd/AgentGPT |
| 3.2.8 | `3.2 Agent/3.2.8 通用自主与个人助理Agent.md:199` | 2.AutoGPT | 独立项目 | `Significant-Gravitas/AutoGPT` | https://github.com/Significant-Gravitas/AutoGPT |
| 3.2.8 | `3.2 Agent/3.2.8 通用自主与个人助理Agent.md:217` | 2.HuggingGPT | 独立项目 | `microsoft/JARVIS` | https://github.com/microsoft/JARVIS |
| 3.2.8 | `3.2 Agent/3.2.8 通用自主与个人助理Agent.md:242` | 2.XAgent | 独立项目 | `OpenBMB/XAgent` | https://github.com/OpenBMB/XAgent |
| 3.2.8 | `3.2 Agent/3.2.8 通用自主与个人助理Agent.md:266` | 3.babyagi | 独立项目 | `yoheinakajima/babyagi` | https://github.com/yoheinakajima/babyagi |
| 3.2.8 | `3.2 Agent/3.2.8 通用自主与个人助理Agent.md:294` | 3.ii-agent | 独立项目 | `Intelligent-Internet/ii-agent` | https://github.com/Intelligent-Internet/ii-agent |
| 3.2.8 | `3.2 Agent/3.2.8 通用自主与个人助理Agent.md:322` | deepagent | 分组容器 | - | https://deepagent.abacus.ai/ |
| 3.3 | `3.3 DeepSearch/3.DeepSearch.md:91` | 1.ZeroSearch-阿里 | 独立项目 | `Alibaba-nlp/ZeroSearch` | https://github.com/Alibaba-nlp/ZeroSearch |
| 3.3 | `3.3 DeepSearch/3.DeepSearch.md:115` | 1.deerflow-字节 | 独立项目 | - | https://github.com/bytedance/deer-flow/blob/main/README_zh.md |
| 3.3 | `3.3 DeepSearch/3.DeepSearch.md:146` | 2.jinaAI-node-DeepResearch | 独立项目 | `jina-ai/node-DeepResearch` | https://github.com/jina-ai/node-DeepResearch |
| 3.3 | `3.3 DeepSearch/3.DeepSearch.md:180` | 3.MindSearch书生浦源 | 独立项目 | `InternLM/MindSearch` | https://github.com/InternLM/MindSearch |
| 3.3 | `3.3 DeepSearch/3.DeepSearch.md:206` | 3.SurfSence 开源检索 | 独立项目 | `MODSetter/SurfSense` | https://github.com/MODSetter/SurfSense |
| 3.3 | `3.3 DeepSearch/3.DeepSearch.md:233` | 3.firesearch | 独立项目 | `mendableai/firesearch` | https://github.com/mendableai/firesearch |
| 3.3 | `3.3 DeepSearch/3.DeepSearch.md:260` | 3.morphik-core多模态搜索 | 分组容器 | `morphik-org/morphik-core` | https://github.com/morphik-org/morphik-core |
| 3.4 | `3.4 GraphRAG/3.GraphRAG.md:67` | 3.GraphRAG | 独立项目 | `AuvaLab/itext2kg` | https://github.com/AuvaLab/itext2kg |
| 3.4 | `3.4 GraphRAG/3.GraphRAG.md:73` | 0.Fast-graphrag | 独立项目 | `circlemind-ai/fast-graphrag` | https://github.com/circlemind-ai/fast-graphrag |
| 3.4 | `3.4 GraphRAG/3.GraphRAG.md:100` | 0.GraphRAG-微软 | 独立项目 | `microsoft/graphrag` | https://github.com/microsoft/graphrag |
| 3.4 | `3.4 GraphRAG/3.GraphRAG.md:130` | 0.KAG蚂蚁 | 独立项目 | - | https://mp.weixin.qq.com/s/oOzFBHS_B7FST6YKynD1GA |
| 3.4 | `3.4 GraphRAG/3.GraphRAG.md:170` | 0.LightRAG | 独立项目 | `HKUDS/LightRAG` | https://github.com/HKUDS/LightRAG |
| 3.4 | `3.4 GraphRAG/3.GraphRAG.md:208` | 0.nano-graphrag | 独立项目 | `gusye1234/nano-graphrag` | https://github.com/gusye1234/nano-graphrag |
| 3.4 | `3.4 GraphRAG/3.GraphRAG.md:239` | 1.GraphRAG-Local-UI | 独立项目 | `severian42/GraphRAG-Local-UI` | https://github.com/severian42/GraphRAG-Local-UI |
| 3.4 | `3.4 GraphRAG/3.GraphRAG.md:272` | 1.OmniSearch 阿里多模态rag | 独立项目 | `Alibaba-NLP/OmniSearch` | https://github.com/Alibaba-NLP/OmniSearch |
| 3.4 | `3.4 GraphRAG/3.GraphRAG.md:299` | 1.StructRAG 阿里 | 独立项目 | `Li-Z-Q/StructRAG` | https://github.com/Li-Z-Q/StructRAG |
| 3.4 | `3.4 GraphRAG/3.GraphRAG.md:323` | 2.tiny-graphrag | 分组容器 | `limafang/tiny-graphrag` | https://github.com/limafang/tiny-graphrag |
| 3.5 | `3.5 NLP2SQL/3.NL2SQL.md:74` | 3.NL2SQL | 独立项目 | - | https://github.com/eosphoros-ai/Awesome-Text2SQL/blob/main/README.zh.md |
| 3.5 | `3.5 NLP2SQL/3.NL2SQL.md:80` | 1.Chat2DB | 独立项目 | - | https://github.com/chat2db/Chat2DB/blob/main/README_CN.md |
| 3.5 | `3.5 NLP2SQL/3.NL2SQL.md:107` | 1.DB-GPT | 独立项目 | `eosphoros-ai/DB-GPT-Hub` | https://github.com/eosphoros-ai/DB-GPT-Hub |
| 3.5 | `3.5 NLP2SQL/3.NL2SQL.md:157` | 1.MindDB | 独立项目 | `mindsdb/mindsdb` | https://github.com/mindsdb/mindsdb |
| 3.5 | `3.5 NLP2SQL/3.NL2SQL.md:190` | 1.Vanna | 独立项目 | `vanna-ai/vanna` | https://github.com/vanna-ai/vanna |
| 3.5 | `3.5 NLP2SQL/3.NL2SQL.md:222` | 1.sqlchat | 独立项目 | `sqlchat/sqlchat` | https://github.com/sqlchat/sqlchat |
| 3.5 | `3.5 NLP2SQL/3.NL2SQL.md:247` | 2.Dataherald | 独立项目 | `Dataherald/dataherald` | https://github.com/Dataherald/dataherald |
| 3.5 | `3.5 NLP2SQL/3.NL2SQL.md:274` | 2.SuperSonic | 独立项目 | `tencentmusic/supersonic` | https://github.com/tencentmusic/supersonic |
| 3.5 | `3.5 NLP2SQL/3.NL2SQL.md:305` | 2.WrenAI | 独立项目 | `Canner/WrenAI` | https://github.com/Canner/WrenAI |
| 3.5 | `3.5 NLP2SQL/3.NL2SQL.md:329` | 2.sqlcoder | 独立项目 | `defog-ai/sqlcoder` | https://github.com/defog-ai/sqlcoder |
| 3.5 | `3.5 NLP2SQL/3.NL2SQL.md:350` | 5.其他github项目 | 分组容器 | `hiyouga/LLaMA-Factory` | https://github.com/hiyouga/LLaMA-Factory |
| 3.5 | `3.5 NLP2SQL/3.NL2SQL.md:413` | 行业案例 | 分组容器 | - | https://www.agiquery.com/ |
| 3.6 | `3.6 AI Popular Framework/3.AI Popular Framework.md:59` | 3.1 langchain教学 | 分组容器 | `langchain-ai/langchain` | https://github.com/langchain-ai/langchain |
| 3.6 | `3.6 AI Popular Framework/3.AI Popular Framework.md:139` | 3.2 LangGraph | 独立项目 | `langchain-ai/langgraph` | https://github.com/langchain-ai/langgraph |
| 3.6 | `3.6 AI Popular Framework/3.AI Popular Framework.md:169` | 3.3 LlamaIndex | 独立项目 | `run-llama/llama_index` | https://github.com/run-llama/llama_index/ |
| 3.6 | `3.6 AI Popular Framework/3.AI Popular Framework.md:202` | 3.4.字节Eino大模型框架 | 分组容器 | `cloudwego/eino` | https://github.com/cloudwego/eino |
| 4.apps | `4.AI 应用/4.AI应用.md:258` | 4.AI应用 | 独立项目 | - | https://github.com/ikaijua/Awesome-AITools/blob/main/README-CN.md |
| 4.apps | `4.AI 应用/4.AI应用.md:264` | 1.AI 编程 | 分组容器 | `google-gemini/gemini-cli` | https://github.com/google-gemini/gemini-cli |
| 4.apps | `4.AI 应用/4.AI应用.md:724` | gen-cli | 分组容器 | `gen-cli/gen-cli` | https://github.com/gen-cli/gen-cli |
| 4.apps | `4.AI 应用/4.AI应用.md:787` | 1.AI写作 | 分组容器 | - | https://mindbricks.cn/ |
| 4.apps | `4.AI 应用/4.AI应用.md:1037` | 1.AI音频TTS转换 | 分组容器 | `MoonshotAI/Kimi-Audio` | https://github.com/MoonshotAI/Kimi-Audio |
| 4.apps | `4.AI 应用/4.AI应用.md:1807` | 1.图像创作 | 分组容器 | - | https://lib.kalos.art/ |
| 4.apps | `4.AI 应用/4.AI应用.md:1920` | 1.视频创作 | 分组容器 | `Huanshere/VideoLingo` | https://tianyin.music.163.com/#/ |
| 4.apps | `4.AI 应用/4.AI应用.md:2083` | 1.语音识别-生成字幕 | 分组容器 | `openai/whisper` | https://github.com/openai/whisper |
| 4.apps | `4.AI 应用/4.AI应用.md:2156` | 2.AI-ETL | 分组容器 | - | https://www.textin.com/market/list |
| 4.apps | `4.AI 应用/4.AI应用.md:2588` | 2.AI-PPT | 分组容器 | - | https://motion.yoo-ai.com/ |
| 4.apps | `4.AI 应用/4.AI应用.md:2704` | flashdocs-AI 文稿 | 分组容器 | - | https://www.flashdocs.com/ |
| 4.apps | `4.AI 应用/4.AI应用.md:2762` | 2.AI爬虫 | 分组容器 | - | - |
| 4.apps | `4.AI 应用/4.AI应用.md:2935` | 2.chatexcel | 分组容器 | - | https://chatexcel.com/#/ |
| 4.apps | `4.AI 应用/4.AI应用.md:2988` | 2.chatpdf-doc | 分组容器 | - | https://flowus.cn/template |
| 5.products | `5.AI产品/5.AI产品.md:311` | 1.AI-MAAS | 分组容器 | - | https://www.moonbitlang.cn/ |
| 5.products | `5.AI产品/5.AI产品.md:1105` | 1.AI搜索 | 分组容器 | - | https://www.apusai.com/ |
| 5.products | `5.AI产品/5.AI产品.md:1262` | 1.AI设计图-UI | 分组容器 | - | https://pageai.pro/ |
| 5.products | `5.AI产品/5.AI产品.md:1420` | 1.Agent产品 | 分组容器 | - | https://www.macaly.com/ |
| 5.products | `5.AI产品/5.AI产品.md:1938` | 1.数字人项目 | 分组容器 | - | https://16ai.chat/ |
| 5.products | `5.AI产品/5.AI产品.md:2371` | 3.AI知识库 | 独立项目 | - | https://get.mem.ai/ |
| 5.products | `5.AI产品/5.AI产品.md:2402` | 3.AI营销 | 分组容器 | - | https://www.scrumball.cn/ |
| 5.products | `5.AI产品/5.AI产品.md:2458` | 3.创意画布 | 独立项目 | - | https://hatchcanvas.com/ |
| 5.products | `5.AI产品/5.AI产品.md:2483` | 3.音乐生成 | 分组容器 | - | https://www.aimakesong.com/ |
| 5.products | `5.AI产品/5.AI产品.md:2600` | 后续补充 | 分组容器 | - | - |
| 5.products | `5.AI产品/5.AI产品.md:2701` | 趣味应用 | 分组容器 | - | - |
| 7.projects | `7.AI项目推荐/7.AI项目推荐.md:176` | 1.AI情感调节项目-FunGPT | 分组容器 | - | https://ai-bot.cn/fungpt/ |
| 7.projects | `7.AI项目推荐/7.AI项目推荐.md:245` | 2.Weclone | 独立项目 | `xming521/WeClone` | https://github.com/xming521/WeClone |
| 7.projects | `7.AI项目推荐/7.AI项目推荐.md:266` | 2.minimind-小型大模型 | 独立项目 | `jingyaogong/minimind` | https://github.com/jingyaogong/minimind |
| 7.projects | `7.AI项目推荐/7.AI项目推荐.md:296` | 2.wechatferry | 独立项目 | `wechatferry/wechatferry` | https://github.com/wechatferry/wechatferry |
| 7.projects | `7.AI项目推荐/7.AI项目推荐.md:311` | 8.趣味实用项目 | 分组容器 | `WangRongsheng/XrayGLM` | https://github.com/WangRongsheng/XrayGLM |
| 7.projects | `7.AI项目推荐/7.AI项目推荐.md:371` | a.生成github系统框架 | 分组容器 | `ahmedkhaleel2004/gitdiagram` | https://github.com/ahmedkhaleel2004/gitdiagram |
| 8.1 | `8.1 AI数据库/8.AI数据库.md:66` | 1.AbutionGraph-时序向量图谱数据库 | 独立项目 | `ThutmoseAI/AbutionGraph` | https://github.com/ThutmoseAI/AbutionGraph |
| 8.1 | `8.1 AI数据库/8.AI数据库.md:92` | 1.DingoDB多模态向量库 | 独立项目 | `dingodb/dingo` | https://github.com/dingodb/dingo |
| 8.1 | `8.1 AI数据库/8.AI数据库.md:108` | 1.PolarDB | 独立项目 | - | https://github.com/ApsaraDB/PolarDB-for-PostgreSQL/blob/POLARDB_11_STABLE/README-CN.md |
| 8.1 | `8.1 AI数据库/8.AI数据库.md:124` | 1.TiDB | 独立项目 | `pingcap/tidb` | https://github.com/pingcap/tidb |
| 8.1 | `8.1 AI数据库/8.AI数据库.md:147` | 1.infinity | 独立项目 | `infiniflow/infinity` | https://github.com/infiniflow/infinity |
| 8.1 | `8.1 AI数据库/8.AI数据库.md:164` | 2.singlestore | 独立项目 | - | https://www.singlestore.com/ |
| 8.1 | `8.1 AI数据库/8.AI数据库.md:185` | 1.QuestDB | 独立项目 | - | https://github.com/questdb/questdb/blob/master/i18n/README.zh-cn.md |
| 8.1 | `8.1 AI数据库/8.AI数据库.md:208` | 2.时序数据库 | 分组容器 | `getzep/graphiti` | https://github.com/getzep/graphiti |
| 8.2 | `8.2 AI可视化/8.AI可视.md:124` | 微软NNI可视化调参工具 | 分组容器 | - | https://github.com/microsoft/nni/tree/master |
| 8.3 | `8.3 ML/ML.md:87` | 数据集 | 独立项目 | - | https://github.com/liucongg/NLPDataSet |
| 8.3 | `8.3 ML/ML.md:96` | 0.机器学习算法 | 分组容器 | - | https://aistudio.baidu.com/aistudio/projectdetail/2220613?channelType=0&channel=0 |
| 8.3 | `8.3 ML/ML.md:203` | 0.NLP算法工具 | 分组容器 | `shibing624/nlp-tutorial` | https://github.com/shibing624/nlp-tutorial |
| 8.3 | `8.3 ML/ML.md:600` | 1.数据集成 | 独立项目 | - | http://www.dataexa.com/product/data-integration |
| 8.3 | `8.3 ML/ML.md:620` | 1.文本挖掘和预处理工具 | 分组容器 | `ownthink/Jiagu` | https://github.com/ownthink/Jiagu |
| 8.3 | `8.3 ML/ML.md:1004` | 4.深度学习 | 分组容器 | `NVIDIA/DeepLearningExamples` | https://zhuanlan.zhihu.com/p/111800002 |
| 8.3 | `8.3 ML/ML.md:1073` | 4.数学建模 | 分组容器 | - | https://cpipc.acge.org.cn/cw/hp/1 |
| 8.4 | `8.4 CV/8.CV.md:104` | ultralytics | 分组容器 | `ultralytics/ultralytics` | https://github.com/ultralytics/ultralytics |
| 8.5 | `8.5 RecommenderSystem/推荐系统.md:78` | 推荐系统专栏 | 独立项目 | - | https://blog.csdn.net/sinat_39620217/category_12205194.html |
| 8.5 | `8.5 RecommenderSystem/推荐系统.md:82` | 1.推荐系统-极客时间-code | 独立项目 | `wzhe06/Reco-papers` | https://github.com/wzhe06/Reco-papers |
| 8.5 | `8.5 RecommenderSystem/推荐系统.md:103` | 1.推荐系统全流程 | 分组容器 | - | https://www.zhihu.com/column/c_1443320385803091968 |
| 8.5 | `8.5 RecommenderSystem/推荐系统.md:688` | 索引相关知识 | 分组容器 | - | https://www.zhihu.com/question/20488413/answer/2361266199 |
| 8.5 | `8.5 RecommenderSystem/推荐系统.md:871` | 重排 | 分组容器 | - | https://zhuanlan.zhihu.com/p/403773390 |
| 8.6 | `8.6 RL/RL.md:70` | 强化学习库推荐 | 分组容器 | `wwxFromTju/awesome-reinforcement-learning-lib` | https://github.com/wwxFromTju/awesome-reinforcement-learning-lib |
| 8.6 | `8.6 RL/RL.md:583` | 0.强化学习gym案例合集--简单调用即可 | 分组容器 | `Farama-Foundation/Gymnasium` | https://github.com/Farama-Foundation/Gymnasium |
| 8.6 | `8.6 RL/RL.md:746` | 5. RL项目案例 | 分组容器 | `datamllab/rlcard` | https://github.com/datamllab/rlcard/ |
| 8.7 | `8.7 KnowledgeGraph/图谱.md:75` | 0.图神经网络榜单OGB | 独立项目 | `graphdeeplearning/benchmarking-gnns` | https://github.com/graphdeeplearning/benchmarking-gnns |
| 8.7 | `8.7 KnowledgeGraph/图谱.md:105` | 0.图谱类工具 | 分组容器 | - | https://blog.csdn.net/getinglxf/article/details/103955259?ops_request_misc=&request_id=&biz_id=102&utm_term=dedupe&utm_medium=distribute.pc_search_result.none-task-blog-2~all~sobaiduweb~default-4-103955259.142^v73^insert_down4,201^v4^add_ask,239^v2^insert_chatgpt&spm=1018.2226.3001.4187 |
| 8.7 | `8.7 KnowledgeGraph/图谱.md:655` | github-KG项目合集 | 分组容器 | - | https://blog.csdn.net/stay_foolish12/article/details/127220994 |
| 8.7 | `8.7 KnowledgeGraph/图谱.md:751` | 3.比赛实例 | 分组容器 | - | http://cail.cipsc.org.cn/ |
| 8.7 | `8.7 KnowledgeGraph/图谱.md:840` | 2.开源图谱数据 | 分组容器 | `ownthink/KnowledgeGraphData` | https://github.com/ownthink/KnowledgeGraphData |
| 8.7.2 | `8.7 KnowledgeGraph/图谱2.md:728` | 1.图神经网络算法GNN库&图计算框架 | 分组容器 | `AndyJZhao/GLEM` | https://github.com/AndyJZhao/GLEM |
| 8.7.2 | `8.7 KnowledgeGraph/图谱2.md:1158` | 1.图数据库&框架 | 分组容器 | - | https://db-engines.com/en/ranking/graph+dbms |
| 8.7.3 | `8.7 KnowledgeGraph/图谱3.md:210` | 2.国内知识图谱平台 | 分组容器 | - | https://view.inews.qq.com/a/20220921A06H6600 |
| 8.7.3 | `8.7 KnowledgeGraph/图谱3.md:484` | 2.实例 | 分组容器 | - | https://newsminer.net/ |
| 9.academic | `9.学术工具/学术工具.md:130` | 专利 | 分组容器 | - | https://patents.qizhidao.com/ |
| 9.academic | `9.学术工具/学术工具.md:197` | 学术工具 | 分组容器 | `voidborne-d/humanize-chinese` | https://aigcleaner.com/ |
| 10.datawhale | `10.Datawhale/Datawhale.md:68` | 0.LLM系列 | 独立项目 | `datawhalechina/self-llm` | https://github.com/datawhalechina/self-llm |
| 10.datawhale | `10.Datawhale/Datawhale.md:116` | 0.Multi-Agent | 独立项目 | `datawhalechina/handy-multi-agent` | https://github.com/datawhalechina/handy-multi-agent?tab=readme-ov-file |
| 10.datawhale | `10.Datawhale/Datawhale.md:148` | 0.NLP | 独立项目 | `datawhalechina/hands-dirty-nlp` | https://github.com/datawhalechina/hands-dirty-nlp |
| 10.datawhale | `10.Datawhale/Datawhale.md:183` | 1.强化学习+蘑菇书 | 独立项目 | `datawhalechina/easy-rl` | https://github.com/datawhalechina/easy-rl |
| 10.datawhale | `10.Datawhale/Datawhale.md:215` | 1.数据挖掘机器学习 | 独立项目 | `datawhalechina/team-learning-data-mining` | https://github.com/datawhalechina/team-learning-data-mining |
| 10.datawhale | `10.Datawhale/Datawhale.md:244` | 1.图深度学习 | 独立项目 | `datawhalechina/grape-book` | https://github.com/datawhalechina/grape-book |
| 10.datawhale | `10.Datawhale/Datawhale.md:276` | 1.推荐系统 | 独立项目 | `datawhalechina/fun-rec` | https://github.com/datawhalechina/fun-rec |
| 10.datawhale | `10.Datawhale/Datawhale.md:306` | 1.yolo | 独立项目 | `datawhalechina/yolo-master` | https://github.com/datawhalechina/yolo-master |
| 10.datawhale | `10.Datawhale/Datawhale.md:338` | 2.CV | 独立项目 | `datawhalechina/team-learning-cv` | https://github.com/datawhalechina/team-learning-cv |
| 10.datawhale | `10.Datawhale/Datawhale.md:361` | 3.面经 | 独立项目 | `datawhalechina/daily-interview` | https://github.com/datawhalechina/daily-interview |
| 10.datawhale | `10.Datawhale/Datawhale.md:388` | 3.自动化办公 | 分组容器 | `datawhalechina/office-automation` | https://github.com/datawhalechina/office-automation |
| 10.huawei | `10.华为开源/华为.md:272` | 模型算法社区\|应用案例\|开发手册 | 分组容器 | - | https://marketplace.huaweicloud.com/markets/aihub/modelhub/list/?list_type=model |
| 10.alibaba | `10.阿里开源/阿里.md:73` | 0.阿里落地产品 | 独立项目 | - | https://ai.aliyun.com/?spm=5176.12061031.J_3207526240.105.60d66822oAD0e2&scm=20140722.M_9002420._.V_1 |
| 10.alibaba | `10.阿里开源/阿里.md:128` | 0.阿里图计算 | 分组容器 | `TuGraph-family/TuGraph-AntGraphLearning` | https://github.com/TuGraph-family/TuGraph-AntGraphLearning |
| 10.alibaba | `10.阿里开源/阿里.md:340` | 1.EasyNLP | 独立项目 | `alibaba/EasyNLP` | https://github.com/alibaba/EasyNLP |
| 10.alibaba | `10.阿里开源/阿里.md:374` | 1.EasyRec | 独立项目 | `alibaba/EasyRec` | https://github.com/alibaba/EasyRec |
| 10.alibaba | `10.阿里开源/阿里.md:402` | 2.easydispatch：实时调度算法：启发式、优化、强化学习 | 独立项目 | `alibaba/easydispatch` | https://github.com/alibaba/easydispatch |
| 10.alibaba | `10.阿里开源/阿里.md:432` | 2.EasyRL：ReinforcementLearning | 独立项目 | `alibaba/EasyReinforcementLearning` | https://github.com/alibaba/EasyReinforcementLearning |
| 10.alibaba | `10.阿里开源/阿里.md:452` | 3.EasyCv | 独立项目 | `alibaba/easyrobust` | https://github.com/alibaba/easyrobust |
| 10.alibaba | `10.阿里开源/阿里.md:485` | 4.训练部署 | 独立项目 | `alibaba/BladeDISC` | https://github.com/alibaba/BladeDISC?spm=a2c6h.28000038.J_4502519820.13.48c96489XnrvhM |
| 10.alibaba | `10.阿里开源/阿里.md:528` | 4.云原生 | 独立项目 | `alibaba/nacos` | https://github.com/alibaba/nacos |
| 10.alibaba | `10.阿里开源/阿里.md:550` | 4.Easy Parallel Library (EPL) 是一个高效易用的分布式模型训练框架 | 独立项目 | - | https://github.com/alibaba/EasyParallelLibrary/blob/main/README_cn.md |
| 10.alibaba | `10.阿里开源/阿里.md:579` | 4.FederatedScope联邦学习 | 独立项目 | `alibaba/FederatedScope` | https://github.com/alibaba/FederatedScope |
| 10.alibaba | `10.阿里开源/阿里.md:599` | 5.Flink的通用算法平台 | 独立项目 | `alibaba/Alink` | https://github.com/alibaba/Alink?spm=a2c6h.28000038.J_4502519820.11.48c96489XnrvhM |
| 10.alibaba | `10.阿里开源/阿里.md:633` | 阿里AI学习 | 分组容器 | `datawhalechina/time-series-learning` | https://github.com/datawhalechina/time-series-learning |
| 10.paddle | `10.paddle/paddle1.md:73` | 0.百度客户案例(落地应用) | 分组容器 | - | https://github.com/PaddlePaddle/awesome-DeepLearning/blob/master/Paddle_Industry_Practice_Sample_Library/README.md |
| 10.paddle | `10.paddle/paddle1.md:149` | 0.paddle各领域面试宝典 | 独立项目 | `scutan90/DeepLearning-500-questions` | https://github.com/scutan90/DeepLearning-500-questions |
| 10.paddle | `10.paddle/paddle1.md:163` | 1.1 paddleNLP模型库 | 分组容器 | `PaddlePaddle/PaddleNLP` | https://github.com/PaddlePaddle/PaddleNLP |
| 10.paddle | `10.paddle/paddle1.md:243` | 1.2 paddle API(蒸馏，数据增强等) | 独立项目 | - | https://github.com/PaddlePaddle/PaddleNLP/blob/develop/docs/compression.md#%E6%A8%A1%E5%9E%8B%E5%8E%8B%E7%BC%A9API%E5%8A%9F%E8%83%BD%E4%BB%8B%E7%BB%8D |
| 10.paddle | `10.paddle/paddle1.md:279` | 2. ERNIE | 分组容器 | `PaddlePaddle/ERNIE` | https://github.com/PaddlePaddle/ERNIE |
| 10.paddle | `10.paddle/paddle1.md:396` | 2.0 ERNIEKIT-文心模型 | 独立项目 | - | https://github.com/PaddlePaddle/ERNIE/blob/ernie-kit-open-v1.0/Research/README.md |
| 10.paddle | `10.paddle/paddle1.md:436` | 2.3 Ernie工具提效(网格搜索、数据增强) | 独立项目 | - | https://github.com/PaddlePaddle/ERNIE/tree/ernie-kit-open-v1.0/applications/tools/data/data_cleaning |
| 10.paddle | `10.paddle/paddle1.md:471` | 3. UIE | 独立项目 | - | https://github.com/PaddlePaddle/PaddleNLP/blob/develop/docs/model_zoo/taskflow.md |
| 10.paddle | `10.paddle/paddle1.md:509` | 3.1 text to knowledge解语 | 分组容器 | - | https://github.com/PaddlePaddle/PaddleNLP/tree/develop/examples/text_to_knowledge |
| 10.paddle | `10.paddle/paddle1.md:594` | 4.Paddlehub | 独立项目 | - | https://github.com/PaddlePaddle/PaddleHub/tree/release/v2.0.0-beta/demo/sequence_labeling |
| 10.paddle | `10.paddle/paddle1.md:641` | 5.数据集（千言、百度） | 分组容器 | `CLUEbenchmark/CLUE` | https://github.com/CLUEbenchmark/CLUE |
| 10.paddle | `10.paddle/paddle1.md:728` | 6.智能标注 | 分组容器 | `synyi/poplar` | https://github.com/synyi/poplar |
| 10.paddle | `10.paddle/paddle1.md:959` | 7.百度智能云-AI开发平台 BML | 分组容器 | - | - |
| 10.paddle | `10.paddle/paddle1.md:1029` | 8.VisualDL | 分组容器 | - | https://github.com/PaddlePaddle/VisualDL/blob/develop/docs/components/README_CN.md#graph--%E7%BD%91%E7%BB%9C%E7%BB%93%E6%9E%84%E7%BB%84%E4%BB%B6 |
| 10.paddle.2 | `10.paddle/paddle2.md:124` | 0.FleetX 飞桨分布式 | 独立项目 | `PaddlePaddle/FleetX` | https://github.com/PaddlePaddle/FleetX |
| 10.paddle.2 | `10.paddle/paddle2.md:167` | 0.PaddleX图形化客户端2.0 | 独立项目 | - | https://aistudio.baidu.com/aistudio/modelsoverview |
| 10.paddle.2 | `10.paddle/paddle2.md:200` | 0.paddleflow：基于云原生Kubernetes或K3sAI资源管理与调度工具 | 独立项目 | `PaddlePaddle/PaddleFlow` | https://github.com/PaddlePaddle/PaddleFlow |
| 10.paddle.2 | `10.paddle/paddle2.md:231` | 0.paddle部署推理 | 分组容器 | - | https://www.paddlepaddle.org.cn/wholechain |
| 10.paddle.2 | `10.paddle/paddle2.md:448` | 0.PaddleSlim模型压缩蒸馏 | 分组容器 | `PaddlePaddle/PaddleSlim` | https://github.com/PaddlePaddle/PaddleSlim |
| 10.paddle.2 | `10.paddle/paddle2.md:617` | 0.可解释性模型 | 独立项目 | `PaddlePaddle/TrustAI` | https://github.com/PaddlePaddle/InterpretDL/blob/master/README_CN.md |
| 10.paddle.2 | `10.paddle/paddle2.md:659` | 0.模型性能分析 | 独立项目 | - | https://www.paddlepaddle.org.cn/documentation/docs/zh/guides/performance_improving/profiling_model.html#profiler |
| 10.paddle.2 | `10.paddle/paddle2.md:696` | 1.LLM-Paddle | 分组容器 | - | https://github.com/PaddlePaddle/PaddleNLP/tree/develop/llm |
| 10.paddle.2 | `10.paddle/paddle2.md:1306` | 1.PaddleMIX跨模态大模型 | 独立项目 | `PaddlePaddle/PaddleMIX` | https://github.com/PaddlePaddle/PaddleMIX |
| 10.paddle.2 | `10.paddle/paddle2.md:1340` | 1.PaddleRec推荐系统:点击预测DeepCTR等 | 分组容器 | `PaddlePaddle/PaddleRec` | https://github.com/PaddlePaddle/PaddleRec |
| 10.paddle.2 | `10.paddle/paddle2.md:1565` | 1.信息抽取（关系、实体、序列标注、关键词抽取） | 分组容器 | `Beacontownfc/paddle_luke_stable` | https://github.com/PaddlePaddle/models/tree/release/2.3/research#%E8%87%AA%E7%84%B6%E8%AF%AD%E8%A8%80%E5%A4%84%E7%90%86 |
| 10.paddle.2 | `10.paddle/paddle2.md:1696` | 1.图学习PGL-ERNIESage | 分组容器 | `PaddlePaddle/PGL` | https://github.com/PaddlePaddle/PGL |
| 10.paddle.2 | `10.paddle/paddle2.md:1840` | 1.文本分割 | 独立项目 | `lxchtan/PoNet` | https://github.com/lxchtan/PoNet |
| 10.paddle.2 | `10.paddle/paddle2.md:1854` | 1.文本分类任务 | 分组容器 | `PaddlePaddle/PLSC` | https://github.com/PaddlePaddle/PLSC |
| 10.paddle.2 | `10.paddle/paddle2.md:1959` | 1.文本匹配纠错 | 分组容器 | - | https://github.com/PaddlePaddle/PaddleNLP/blob/develop/examples/text_matching/diffcse/README.md |
| 10.paddle.2 | `10.paddle/paddle2.md:1998` | 1.文档智能（DI, Document Intelligence） | 分组容器 | - | https://aistudio.baidu.com/aistudio/course/introduce/28653 |
| 10.paddle.2 | `10.paddle/paddle2.md:2140` | 1.问答系统（含rocketQA训练） | 分组容器 | `PaddlePaddle/RocketQA` | https://github.com/PaddlePaddle/RocketQA |
| 10.paddle.2 | `10.paddle/paddle2.md:2218` | 2.Parl 飞桨强化学习模型库 | 分组容器 | `PaddlePaddle/PARL` | https://github.com/PaddlePaddle/PARL |
| 10.paddle.2 | `10.paddle/paddle2.md:2257` | 2.paddleTS时序模型 | 独立项目 | `PaddlePaddle/PaddleTS` | https://github.com/PaddlePaddle/PaddleTS/ |
| 10.paddle.2 | `10.paddle/paddle2.md:2282` | 3.机器翻译 | 独立项目 | - | https://github.com/PaddlePaddle/PaddleNLP/blob/develop/examples/machine_translation/transformer/README.md |
| 10.paddle.2 | `10.paddle/paddle2.md:2296` | 4.paddleCV图像视频类（多模态、OCR、分割、视频） | 分组容器 | `PaddlePaddle/models` | https://github.com/PaddlePaddle/models#PaddleSpeech |
| 10.paddle.2 | `10.paddle/paddle2.md:2455` | 4.图像分类paddleClas | 独立项目 | - | https://github.com/PaddlePaddle/PLSC/blob/master/README.md |
| 10.paddle.2 | `10.paddle/paddle2.md:2469` | 5.PaddleFL联邦学习隐私计算 | 独立项目 | `PaddlePaddle/PaddleSleeve` | https://github.com/PaddlePaddle/PaddleSleeve |
| 10.paddle.2 | `10.paddle/paddle2.md:2486` | 5.PaddleGAN生成对抗网络 | 独立项目 | - | https://github.com/PaddlePaddle/PaddleGAN/blob/develop/README_cn.md |
| 10.paddle.2 | `10.paddle/paddle2.md:2498` | 5.PaddleSpatial：时空大数据计算工具和平台 | 独立项目 | - | https://github.com/PaddlePaddle/PaddleSpatial/tree/main/tutorials |
| 10.paddle.2 | `10.paddle/paddle2.md:2509` | 5.paddlespeech | 独立项目 | `PaddlePaddle/Parakeet` | https://github.com/PaddlePaddle/Parakeet |
| 10.paddle.2 | `10.paddle/paddle2.md:2519` | 6..paddle量桨：量子机器学习：解决优化问题等 | 独立项目 | - | https://github.com/PaddlePaddle/Quantum/blob/master/README_CN.md |
| 10.paddle.2 | `10.paddle/paddle2.md:2530` | 6.PaddlePALM多任务学习框架 | 独立项目 | - | https://github.com/PaddlePaddle/PALM/blob/master/README_zh.md |
| 10.paddle.2 | `10.paddle/paddle2.md:2537` | 6.PaddleScience飞桨科学工具包 | 独立项目 | `PaddlePaddle/PaddleScience` | https://github.com/PaddlePaddle/PaddleScience |
| 10.paddle.2 | `10.paddle/paddle2.md:2547` | 6.paddle迁移学习 | 分组容器 | `PaddlePaddle/PaddleTransfer` | https://github.com/PaddlePaddle/PaddleTransfer |
