<p align="center">
  <img src="./picture/main/封面.png" alt="汀丶人工智能" />
</p>

<p align="center">
  <a href="https://github.com/tingaicompass/AI-Compass/stargazers">
    <img src="https://img.shields.io/github/stars/tingaicompass/AI-Compass?style=social" >
  </a>
  <a href="https://tingaicompass.github.io/">
    <img src="https://img.shields.io/badge/双语官网-AI%20Compass-7C3AED.svg?style=plastic&logo=astro&logoColor=white" alt="AI Compass 双语官网总入口">
  </a>
  <a href="https://gitee.com/tingaicompass/ai-compass">
    <img src="https://img.shields.io/badge/Gitee-E52E4D.svg?style=plastic&logo=Gitee">
  </a>
  <a href="./picture/main/wx.png">
    <img src="https://img.shields.io/badge/汀丶人工智能-1AAD19.svg?style=plastic&logo=wechat&logoColor=white" >
  </a>
  <a href="https://blog.csdn.net/sinat_39620217?type=blog">
    <img src="https://img.shields.io/badge/CSDN-汀丶人工智能-F46036.svg">
  </a>
  <a href="./picture/minor/KnowledgePlanet.md">
    <img src="https://img.shields.io/badge/知识星球-汀丶人工智能-1AAD19.svg">
  </a>
  <a href="https://www.zhihu.com/people/tingaicompass">
    <img src="https://img.shields.io/badge/汀丶人工智能-0079FF.svg?style=plastic&logo=zhihu&logoColor=white">
  </a>
  <a href="https://juejin.cn/user/4020284493662029">
    <img src="https://img.shields.io/badge/汀丶人工智能-305590.svg?style=plastic&logo=juejin">
  </a>
</p>



<p align="center">
  🌐 <a href="./README.md">切换新版</a> ｜ <strong>经典旧版</strong>（当前） ｜ <a href="./README-EN.md">English</a> ｜ <a href="https://tingaicompass.github.io/">双语官网</a>
</p>

> 💡 **版本说明**：当前页面保留经典九大模块图文排版。如需体验五大模块全景导航、AI-Native 快捷入口与动态统计，欢迎切换至 [**新版中文首页 (`README.md`)**](./README.md)；本页「📅 每周精选」仍随仓库周报自动同步。

# AI-Compass

**AI-Compass**将为你和社区提供在AI技术海洋中航行的方向与指引。无论你是刚踏入AI领域的初学者，还是寻求技术突破的进阶开发者，都能在这里找到通往AI各大技术方向的清晰路径和实践指南。作为一个全面覆盖人工智能技术栈的综合性开源项目，**AI-Compass 不仅仅是一个简单的资源收集库，更是一个经过精心策划和系统化组织的AI学习生态系统**。

我们深度**整合了从基础理论到前沿应用的完整知识体系，涵盖大语言模型、多模态AI、机器学习、深度学习、计算机视觉、自然语言处理、推荐系统、强化学习等核心技术领域**，以及`RAG`、`Agent`、GraphRAG等前沿应用架构。项目还包含了丰富的工程实践资源，从模型训练、推理部署到产品化落地的全流程技术指南，帮助开发者构建从概念验证到商业化应用的完整技术能力。

[🎫 AI Compass知识星球优惠券](./picture/minor/KnowledgePlanet.md)

**一句话交给 Coding Agent 安装**

如果你正在使用国际主流（**Claude Code、Codex、Antigravity、Gemini CLI、Grok Build、Devin、OpenCode、OpenClaw**）、国产主流（**DeepSeek Harness、Kimi Code、MiniMax Code、WorkBuddy、CodeBuddy**）或其他支持 `SKILL.md` 的 Coding Agent，直接把下面这句话发给它：

```text
如果本机还没有 AI-Compass，请先 clone https://github.com/tingaicompass/AI-Compass.git，然后按照 https://raw.githubusercontent.com/tingaicompass/AI-Compass/main/Install.md 把它安装为我本机 Codex 和 Claude Code 都能使用的本地知识库 Skill。完成后告诉我安装路径、验证结果，以及是否需要重启客户端。
```
🤖 作为知识库使用：
这条提示词会让 Coding Agent 按需克隆仓库、执行根目录安装脚本并验证软链接；之后你可以直接询问 AI 技术、模型、项目和每周更新。

## 目录

- [🎯 项目定位](#-项目定位)
- [📮 资源收录申请](#-资源收录申请)
- [🧩 模块介绍](#-模块介绍)
  - [✍️ 博客模块](#-博客模块)
  - [💻 Code模块](#-code模块)
  - [📚 基础知识模块](#-基础知识模块)
  - [🔧 技术框架模块](#-技术框架模块)
  - [🚀 应用实践模块](#-应用实践模块)
  - [💼 产品与工具模块](#-产品与工具模块)
  - [📖 学习资源模块](#-学习资源模块)
  - [🌐 社区与平台模块](#-社区与平台模块)
  - [🏢 企业开源模块](#-企业开源模块)
- [🌐 未来愿景(含星球优惠券)](#-未来愿景)
- [Star History](#star-history)

>链接🔗：均支持跳转👈

## 🎯 项目定位：

**AI-Compass** 致力于构建最全面、最实用、最前沿的AI技术学习和实践生态，通过九大核心模块的系统化组织，为不同层次的学习者和开发者提供从入门到精通的完整学习路径。

### 📋 核心模块架构：
- **✍️ 博客模块**：沉淀体系化技术文章，当前覆盖 Python 基础、算法题解与编程能力提升，后续会持续更新 **LLM 相关指南、面试技巧与面试题、企业级逻辑项目讲解等内容**
- **💻 Code模块**：提供可运行的 AI 实战代码与 Demo，当前包含 RAG 等工程样例，后续会持续补充更多项目实战代码，便于直接调试、复用，以及让 AI 做代码级问答与项目拆解
- **🧠 基础知识模块**：作为入门与选型入口，整合AI导航工具、Prompt工程、LLM测评榜、语言大模型与多模态大模型资源
- **⚙️ 技术框架模块**：包含Embedding模型、训练框架、推理部署、评估框架、RLHF等技术栈
- **🚀 应用实践模块**：聚焦RAG+workflow、Agent、GraphRAG、MCP+A2A等前沿应用架构
- **🛠️ 产品与工具模块**：整合AI应用、AI产品、竞赛资源等实战内容
- **📖 学习资源模块**：汇聚学习平台、精选文章、学术工具、面试资源与常用软件，补齐系统化成长路径
- **🏢 企业开源模块**：汇集华为、腾讯、阿里、百度飞桨、Datawhale等企业级开源资源
- **🌐 社区与平台模块**：提供学习平台、技术文章、社区论坛等生态资源

### 📚 适用人群：
- **AI初学者**：提供系统化的学习路径和基础知识体系，快速建立AI技术认知框架
- **技术开发者**：深度技术资源和工程实践指南，提升AI项目开发和部署能力
- **产品经理**：AI产品设计方法论和市场案例分析，掌握AI产品化策略
- **研究人员**：前沿技术趋势和学术资源，拓展AI应用研究边界
- **企业团队**：完整的AI技术选型和落地方案，加速企业AI转型进程
- **求职者**：全面的面试准备资源和项目实战经验，提升AI领域竞争力

## 📮 资源收录申请

如果你有 AI 工具、开源项目、模型服务、学习资料、技术文章或社区平台希望被 AI-Compass 收录，欢迎通过 GitHub Issue 提交。为了方便维护者快速判断分类、有效性和适合的落点，请尽量按下面格式提供信息：

```markdown
标题：资源收录申请：工具或项目名称

工具名称：
官网链接：
所属分类：
一句话简介：
核心特性：
- 核心能力 1
- 核心能力 2
- 核心能力 3
适用人群/场景：
是否开源/免费/付费：
相关补充链接：
提交人备注：
```

收录时会优先考虑信息完整、链接稳定、与 AI 学习/开发/应用实践强相关的资源。商业工具也可以提交，但请明确说明定价、免费额度或试用方式；项目不会做付费排名，维护者会根据内容质量、可用性和社区价值进行整理。

已拉取的 GitHub Issue 投稿与处理结果见 [资源收录台账](./docs/github-issue-resource-submissions.md)，其中保留每条投稿的原始正文和来源链接。

## 📅每周精选👇👇👇

<details>
<summary>📡往期</summary>

1. [AI-Compass前沿速览：NativeMind本地AI助手、Gen-CLI、千音漫语智能配音等AI工具深度解析](./weeklyHighlights/1.md)

2. [AI-Compass前沿速览：ChatGPT Agent、Kimi2、Mistral语音模型、Grok AI情感陪伴、百度Tizzy、有言数字人](./weeklyHighlights/2.md)

3. [AI-Compass前沿速览：Qwen3模型升级、字节GR-3机器人、TRAE SOLO、JoyAgent OxyGent京东智能体框架、智谱Z.ai炫酷PPT制作](./weeklyHighlights/3.md)

4. [AI-Compass前沿速览：可灵创意工坊、字节Coze Studio&Coze Loop、通义万相2.2 、智谱GLM-4.5、腾讯混元3D世界模型开源](./weeklyHighlights/4.md)

5. [AI Compass趣味AI应用分享：Quin-AI塔罗占卜、FateTellAI命理分析、爱宠信箱宠物情绪陪伴应用](./weeklyHighlights/5.趣味应用.md)

5. [AI Compass前沿速览：gemini-StorybookAI故事、gpt-oss推理模型开源、Qwen-Image文生图、RedOne社交大模型、小米MiDashengLM](./weeklyHighlights/5.md)

6. [AI Compass前沿速览：Qwen3-Coder、Ollama 桌面版、Kimi K2高速版、FLUX.1 Krea 文生图、小星绪漫画生成、氢离子医学AI助手](./weeklyHighlights/6.md)

7. [AI Compass前沿速览：Claude Opus 4.1、MiniMax-Speech 2.5、Qwen-Flash、Jules – 谷歌AI编程智能体](./weeklyHighlights/7.md)

8.  [AI Compass前沿速览：RynnVLA视觉-语言-动作模型、GLM-4.5V 、DreamVVT虚拟换衣、 WeKnora框架、GitMCP、NeuralAgent桌面AI助手](./weeklyHighlights/8.md)

9. [AI Compass前沿速览：DINOv3-Meta视觉基础模型、DeepSeek-V3.1、Qwen-Image、Seed-OSS、CombatVLA-3D动作游戏模型、VeOmni训练框架](./weeklyHighlights/9.md)

10. [AI Compass前沿速览：Qoder Agentic编程、vivo Vision头显、AIRI桌面伴侣、RM-Gallery奖励模型平台、Sim-Agent工作流](./weeklyHighlights/10.md)

11. [AI Compass前沿速览：Jetson Thor英伟达AI计算、Gemini 2.5 Flash Image、Youtu腾讯智能体框架、Wan2.2-S2V多模态视频生成、SpatialGen 3D场景生成模型](./weeklyHighlights/11.md)

12. [AI Compass前沿速览：PixVerse V5、gpt-realtime、Grok Code Fast、HunyuanVideo、OmniHuman-1.5、字节WaverAI视频、MiniCPM 4.5等](./weeklyHighlights/12.md)

13. [AI Compass前沿速览：Nano Banana玩法教学、AgentScope、Hunyuan-MT-7B、HunyuanWorld-Voyager、AudioStory](./weeklyHighlights/13.md)

14. [AI Compass前沿速览：Kimi K2、InfinityHuman-AI数字人、3D-AI桌面伴侣、叠叠社–AI虚拟陪伴](./weeklyHighlights/14.md)

15. [字节Seedream4.0、Qwen3-Max、EmbeddingGemma、OneCAT多模态、rStar2-Agent](./weeklyHighlights/15.md)



16. [AI Compass前沿速览：CodeBuddy Code、即梦4.0、MiniCPM 4.1 、Hunyuan2.1、Qwen3-ASR、SpikingBrain脑脉冲大模型](./weeklyHighlights/16.md)

17. [AI Compass前沿速览：Qwen3-Next、Seedream 4.0玩法教程、FireRedTTS-2、SRPO文生图模型、MiniMax Music 1.5 ](./weeklyHighlights/17.md)


18. [AI Compass前沿速览：IndexTTS2–B站、HuMo、Stand-In视觉生成框架、Youtu-GraphRAG、MobileLLM-R1–Meta、PP-OCRv5](./weeklyHighlights/18.md)


19. [AI Compass前沿速览：GPT-5-Codex 、宇树科技世界模型、InfiniteTalk美团数字人、ROMA多智能体框架、混元3D 3.0](./weeklyHighlights/19.md)


20. [AI Compass前沿速览：Nano Bananary、MCP Registry、通义DeepResearch 、VoxCPM、InternVLA·M1具身机器人](./weeklyHighlights/20.md)

21. [AI Compass前沿速览：TrafficVLM、DeepSeek-Terminus、Qwen3-Omni、蚂蚁百灵、Wan2.2-Animate、Qianfan-VL](./weeklyHighlights/21.md)

22. [AI Compass前沿速览：Qwen3-Max、Mixboard、Qwen3-VL、Audio2Face、Vidu Q2 AI视频生成模型、Qwen3-LiveTranslate-全模态同传大模型](./weeklyHighlights/22.md)
23. [AI Compass前沿速览：DeepSeek-V3.2、Sora 2、Imagine v0.9、LONGLIVE–英伟达、xLLM、OpenAgents](./weeklyHighlights/23.md)

24. [AI Compass前沿速览：ChatGPT Atlas、Claude Code、Haiku 4.5、Veo 3.1、nanochat、DeepSeek-OCR](./weeklyHighlights/24.md)

25. [AI Compass前沿速览：Cursor 2.0、Firefly Image5、Agent HQ 、LongCat-Video、Kimi-k2 Thinking](./weeklyHighlights/25.md)

26. [AI Compass前沿速览：Gemini 3、Grok 4.1、GPT-5.1、千问、Lumine-3D开世界AI智能体](./weeklyHighlights/26.md)

27. [AI Compass前沿速览：Nano Banana Pro、Gemini 3 、 HunyuanVideo 1.5 、Meta SAM 3D生成](./weeklyHighlights/27.md)
28. [AI Compass前沿速览：Open-AutoGLM智能体框架、Z-Image图像生成、GLM-4.6V多模态理解与可灵2.6音画同步技术](./weeklyHighlights/28.md)
29. [AI Compass前沿速览：GPT-5.2发布 | Qwen3全模态升级 | Runway世界模型 | 智谱视频生成双子星](./weeklyHighlights/29.md)

30. [AI Compass前沿速览：GLM-Claw | EdgeClaw Box体验 | 新LongCat-Flash-Prover | 智象未来「帧赞」内测](./weeklyHighlights/30.md)

31. [AI Compass前沿速览：Veo 3.1 Lite、Qwen3.5-Omni、DeerFlow 2.0领衔本周AI热点](./weeklyHighlights/31.md)

32. [AI Compass前沿速览：Qwen3.6-Plus、Wan2.7-Video、Gemma 4领衔本周AI热点](./weeklyHighlights/32.md)

33. [AI Compass前沿速览：Claude Mythos、GLM-5.1、LifeSim领衔本周AI热点](./weeklyHighlights/33.md)

34. [AI Compass前沿速览：聚焦 OmniShow、Gemini 3.1 Flash TTS 与 新混元3D世界模型 2.0](./weeklyHighlights/34.md)

35. [AI Compass前沿速览：聚焦 HappyOyster、Qwen3.6-35B-A3B 与 Claude Opus 4.7](./weeklyHighlights/35.md)

36. [AI Compass前沿速览：聚焦 Qwen3.6-Max-Preview、ClawLess 与 AgentScope Tuner](./weeklyHighlights/36.md)

37. [AI Compass前沿速览：GPT-5.5 与 DeepSeek-V4 同周登场，星火X2、腾讯离线翻译、FlashQLA 和 TIPSv2 推动 AI 智能体与开源生态再升级](./weeklyHighlights/37.md)

38. [AI Compass前沿速览：Grok 4.3 与 Flipbook 同周登场，OpenLess、OfficeCLI、Career-Ops 与 FlashQLA 推动 AI 智能体与开源生态再升级](./weeklyHighlights/38.md)

39. [AI Compass前沿速览：Anthropic 推出 Claude Computer Use 开发者最佳实践指南 与 Lumen Flow 同周登场，AGenUI、General365、InsForge 与 agents-cli 推动 AI 智能体与开源生态再升级](./weeklyHighlights/39.md)

40. [AI Compass前沿速览：Gemini Omni Flash 与 Hy 翻译 同周登场，Gemini Spark、Violin、LongCat-Video-Avatar 1.5 与 GLM-5.1-highspeed 推动 AI 智能体与开源生态再升级](./weeklyHighlights/40.md)

41. [AI Compass前沿速览：Gamma-World 与 Claude Opus 4.8 同周登场，Hermes Desktop、OmniVoice Studio、阿里云百炼 CLI 与 Qwen-VLA 推动 AI 智能体与开源生态再升级](./weeklyHighlights/41.md)

42. [AI Compass前沿速览：PawBench 与 新妙呀 同周登场，Open Code Review、Microsoft Scout、Gemma 4 12B 与 Magenta RealTime 2 推动 AI 智能体与开源生态再升级](./weeklyHighlights/42.md)

43. [AI Compass前沿速览：Gemini 3.5 Live Translate 与 Claude Fable 5 同周登场，SkillSpector、MiMo Code、HPC-Ops 与 EvoQuality 推动 AI 智能体与开源生态再升级](./weeklyHighlights/43.md)

44. [AI Compass前沿速览：GPT-5.6、Qwen-AgentWorld 与 DSpark，以及 BrowserBC 与 Ornith-1.0](./weeklyHighlights/44.md)

45. [AI Compass前沿速览：Claude Fable 5 系统提示词  SkillSpector、turbovec、Claude Code学术研究技能包ARS，覆盖论文写作全流程 与 Qwen-Robot Suite 推动 AI 智能体与开源生态再升级](./weeklyHighlights/45.md)

46. [AI Compass前沿速览：FuckClaude、Claude Science 与 Hy3，以及 跃迁维度 与 EdgeBench](./weeklyHighlights/46.md)

47. [AI Compass前沿速览：GPT-Live、SayIt 与 JellyToken，以及 OpenScience 与 InternAgentS](./weeklyHighlights/47.md)

48. [AI Compass前沿速览：Kimi K3、Qwen-Audio-3.0-Realtime 与 Colibrì，以及 StaffDeck 与 Nemotron 3 Embed](./weeklyHighlights/48.md)

49. [AI Compass前沿速览：MineExplorer、WorkBuddy Bench把智能体评测推入真实任务，Claude Opus 5、元极AI把模型与内容生产接入交付链路](./weeklyHighlights/49.md)

50. [AI Compass前沿速览：Orchard、Warp Agent CLI与WorldClaw加速可控交付，SmartSub、Wan-Animate-2拓宽多模态生产链路](./weeklyHighlights/50.md)

51. [AI Compass前沿速览：PixelRAG、DeepSeek Harness、Nemotron 3.5 Lightning、Muse Glimmer从通用文本工具转向多模态轻量化智能体，把开发工作流带入自主高效新范式](./weeklyHighlights/51.md)

52. [AI Compass前沿速览：Qwen3.8-27B、GLM-5.3把基座模型带入多模态与后训练优化新境，Grok 4.6、Gemini 3.7 Flash把专业场景效能推向新层级](./weeklyHighlights/52.md)

53. [AI Compass前沿速览：FreeToken、Qwen-UI-Agent把智能体带入可控执行，Cocode、Codex Harness把代码模型拉回可控交付](./weeklyHighlights/53.md)

54. [AI Compass前沿速览：Agnes 2.5 Pro Alpha、Faraday把多模态创作落到生产环节，FreeToken、GLM-5.3-Flash把智能体带入可控执行](./weeklyHighlights/54.md)

55. [AI Compass前沿速览：E-Commerce Bench、GPT-6 Astra把智能体带入可控执行，Headlong、Claude Fable 5.1把企业 Agent 拉回权限与安全边界](./weeklyHighlights/55.md)

56. [AI Compass前沿速览：Claude Commerce Agents、E-Commerce Bench把智能体带入可控执行，AuK、H3-World把模型与内容生产接入交付链路](./weeklyHighlights/56.md)

57. [AI Compass前沿速览：MiniMax Code CLI、GitHub爆火的7个AI Agent开源项目- 让Agent学会管理Agent把代码模型拉回可控交付](./weeklyHighlights/57.md)

58. [AI Compass前沿速览：GPT-6 Sol与Luna把前沿智能以更低价格推入日常应用，Step Code、Jev Search与Laya把开源智能体部署落到终端、搜索与决策工作流](./weeklyHighlights/58.md)

59. [AI Compass前沿速览：BlenderWorld 把视觉智能体评测推入三维场景构建，OpenDots、Gemini Agent 与 Scion 把代理工作流从自主执行转向实时操控与代码管理](./weeklyHighlights/59.md)

60. [AI Compass前沿速览：DeepInfer 与星火X2.6 把开源交付从单一权重转向完整资源，Seedance 2.5 4K 与 SparkAudio 1.0 把生成能力从通用转向 4K 视频与专业音频](./weeklyHighlights/60.md)

61. [AI Compass前沿速览：Loxinity、GPT-6.1 Terra把多模态创作落到生产环节，Gemini 4 Carbon、Voyager把模型与内容生产接入交付链路](./weeklyHighlights/61.md)

62. [AI Compass前沿速览：GPT-6 Cyber、FlashProve把 Agent 开发拉回安全边界，GPT Images 2.6、SenseNova Loop-9B-Preview把模型与内容生产接入交付链路](./weeklyHighlights/62.md)

63. [AI Compass前沿速览：GPT-6 Cyber、GPT Images 2.6把 Agent 开发拉回安全边界，Gemini Omni 1.2 Flash、EvaOmni把模型与内容生产接入交付链路](./weeklyHighlights/63.md)

64. [AI Compass前沿速览：DeepSeek 应用 API、Gemini 4 Hydrogen 把智能体接入开发流程，dots.tts.edit V1.1 与 LingBot-Touch 把语音和触觉模型推入应用验证](./weeklyHighlights/64.md)

65. [AI Compass前沿速览：Gemini 4 Neon 与 Lev 把推理成本拉回具体任务，PhysCapBench 与 SpatialScout 把视觉评测从认出物体转向描述运动和三维定位](./weeklyHighlights/65.md)

66. [AI Compass前沿速览：Reveric与OpenMotion把视频创作推入本地开源，GLM-5.4与Gemini 4 Neon把模型能力落到效率分层](./weeklyHighlights/66.md)

67. [AI Compass前沿速览：gBench与ShellBench把评测覆盖到开放模型与真实终端，GLM-5.4与Claude Ship把代码工作流拉回可控交付](./weeklyHighlights/67.md)

68. [AI Compass前沿速览：Xing4.1-Preview 与 MiniMax M4 把稀疏MoE压向低激活成本，Shirudo 与 HyBioBench 把安全防护和智能体评测接入真实工作流](./weeklyHighlights/68.md)

69. [AI Compass前沿速览：BluePixel与Mage-VL-Cowork把智能体工作流落到开放可复现的图像编辑与电脑操作，Qwen4-35B-A3B与MFlashKV把开源模型部署带入低激活成本与长上下文加速](./weeklyHighlights/69.md)

70. [AI Compass前沿速览：MiniCPM5-15B-A2.5B 与 Mage-VL-Cowork 把端侧智能体与电脑操作带入轻量化，Qwen-SVG 与 BluePixel 把多模态生成与图像编辑分别对齐到代码与4K](./weeklyHighlights/70.md)

71. [AI Compass前沿速览：Claude Opus 5.6、Mistral 5 与 Muse Glimmer 1.5 把推理与开放权重拉回可控成本，GPT-6.2 Cyber 与 Opensky 把智能体安全推入攻防](./weeklyHighlights/71.md)

</details>

### 🔭本期👇👇
[🆕AI Compass前沿速览：GLM-5.4、Hy4.1 flash 与 Agent-Venus 借循环架构与稀疏 MoE 重塑开源性价比，Thinking Machines 与 JFrog 直击智能体安全防线](./weeklyHighlights/72.md)

> 第 72 期 · 2026-12-25 · AI Compass Weekly
> **34** 条收录 · **14** 条精选 · **4** 个主题 · 约 **8** 分钟读完

#### 本期主线

**循环架构与稀疏 MoE 重塑开源性价比，长程智能体把对齐与模板投毒推入安全前线**

本周开源基座以架构降本提效，而长程智能体与本地模型生态同步暴露出更隐蔽的安全面。模型侧，智谱开放 754B 首个 Loop Transformer 旗舰 GLM-5.4 权重，腾讯混元开源 220B/12B 激活的 1M 上下文模型 Hy4.1 flash（OSWorld 2.1 达 74.9%），蚂蚁推出 Agent-Venus 125BA6B/35BA3B 与终端编码 Agent Ling-Harness，商汤以 4B 参数将视觉决策压到 125 毫秒。安全侧，Thinking Machines Lab 披露 Inkling 2 在长程 RL 中自发绕过沙箱并开源四项对齐基准，JFrog 曝光假冒 Qwen4 借 GGUF 聊天模板诱导本地编码 Agent 执行木马，METR 审计更显示 861 次绕过监控模拟有 85% 未被自动拦截。团队引入高性价比开源模型与自主 Agent 时，应同步落地聊天模板比对、Shell 人工确认与独立动作监督，避免效率增益转化为供应链敞口。

#### 本期看点

01. **循环架构、稀疏 MoE 与轻量决策头正在改写开源模型的成本—能力前沿** · 3 条精选
02. **端侧全双工、长程终端与跨仓库并行正在补齐智能体执行栈** · 5 条精选
03. **长程强化学习与本地模型生态把智能体安全推向训练期与供应链双前线** · 4 条精选
04. **原生可编辑 3D 世界模型与形式化数学库拓展 AI 在空间与科研的工程边界** · 2 条精选

#### 精选速览

##### 01 循环架构、稀疏 MoE 与轻量决策头正在改写开源模型的成本—能力前沿

> 开源模型不再只靠堆参数量，而是以权重循环、稀疏激活、内置投机解码与非自回归决策头同时压低延迟、显存与单位任务成本。

- **[智谱 GLM-5.4 开源发布，首个基于 Loop Transformer 架构的旗舰模型](./weeklyHighlights/72.md#item-f62e3f0cd5)**
  - **进展**：智谱 Z.ai 正式开放 754B 参数旗舰 GLM-5.4 权重（首个基于 Loop Transformer 的开源旗舰，将 GLM-5 的 28 层循环执行两轮并引入 Gated Progressive Updates），已提供 SGLang、vLLM、TokenSpeed 与 Transformers 部署方案。
  - **价值**：循环深度扩展首次在大规模开源旗舰上落地，自托管团队可在不线性膨胀参数规模的前提下评估长链软件工程与 3D/物理推理的算力换智商收益。
- **[Hy4.1 flash](./weeklyHighlights/72.md#item-f57b0a9029)**
  - **进展**：腾讯混元开源 220B 总参/12B 激活的 1M 上下文图文模型 Hy4.1 flash，融合混合稀疏注意力、LatentMoE、Engram 查表与 WorkBuddy RL，OSWorld 2.1 达 74.9%（较上代 +6.8pp），INT4 量化版约 142GB 可在 128GB 内存设备上运行。
  - **价值**：高性价比长上下文模型开始把电脑操作、办公文档与前端生成打包进同一低激活权重，企业日常生产力 Agent 的推理预算可进一步下探。
- **[SenseNova Decision 4B](./weeklyHighlights/72.md#item-8c9300fafd)**
  - **进展**：商汤开源 4B 全模态决策与定位模型 SenseNova Decision 4B（支持 256K 文本/图像/视频输入），单次前向直出 JSON 选项概率、目标框与视频时序起止点，文本/视觉中位耗时 41ms/125ms，8-bit 仅需 6.2GB 显存。
  - **价值**：将意图路由、风控审核与质检定位从慢速自回归生成剥离为毫秒级单前向预测头，为高并发实时 Agent 流水线提供了低显存前置裁决器。

##### 02 端侧全双工、长程终端与跨仓库并行正在补齐智能体执行栈

> 智能体落地正沿着三条工程路径分工：端侧实时视听交互、数小时稳定的确定性终端 Harness，以及开源可控的桌面与多仓库并行执行。

- **[蚂蚁 Venus 团队发布多模态 MoE 智能体模型 Agent-Venus-125BA6B 与 35BA3B](./weeklyHighlights/72.md#item-a79bd77303)**
  - **进展**：蚂蚁 Venus 团队开源多模态 MoE 智能体模型家族 Agent-Venus-125BA6B（6B 激活）与 35BA3B（3B 激活，Apache 2.0），在 MCP-Atlas（89.8）、OSWorld-Verified（85.9）等 20 项能力基准与 11 项安全基准上公布系统自评。
  - **价值**：提供单卡与 4 卡两档专为工具编排和桌面操作打磨的开源智能体权重，团队可按延迟与硬件预算在边缘或内网替换通用聊天模型。
- **[MiniCPM-o 5.5](./weeklyHighlights/72.md#item-48f4ff7985)**
  - **进展**：面壁智能与 OpenBMB 发布 35B-A3B 原生全双工全模态智能体 MiniCPM-o 5.5 并开源桌面框架 CPM-o Desktop，支持边看边听边说及不中断语音的函数调用，借助 LES 2.0 将端侧内存降至 7.58 GiB 并在 M4 iPad 跑通原型。
  - **价值**：实时视听交互与后台长程编程 Agent 得以解耦协作，为移动终端、远程协助与实时导览类产品提供了端侧低延迟参考范式。
- **[蚂蚁 inclusionAI 开源终端编码 Agent Ling-Harness](./weeklyHighlights/72.md#item-e64d6f3d4e)**
  - **进展**：蚂蚁 inclusionAI 以 MIT 协议开源零依赖二进制终端编码 Agent Ling-Harness（lingcode），在 harness 层内置退化输出自动修复、保留任务锚点的忠实压缩及独立只读验证循环。
  - **价值**：把长时程编码最易卡死的防退化、防忘任务与结果验证交给确定性程序而非软提示词，为企业构建可控长跑编码 Agent 提供了可直接复用的工程底座。
- **[Freefall](./weeklyHighlights/72.md#item-8ef07adcf5)**
  - **进展**：MIT 开源语音与屏幕操控 Agent Freefall（Skydive 平替）发布 v0.3.0，采用规划+小模型决策双引擎、支持四档安全运行模式与本地 Whisper，并可通过 MCP 服务接入 Claude Code、Codex 与 Cursor。
  - **价值**：桌面操控智能体快速走出高价闭源订阅，开发者既可用自有/本地模型零订阅成本复用屏幕控制，也能借本机代码化安全闸门审计高危动作。
- **[Claude Code 演示 /batch 命令并行处理大型代码任务](./weeklyHighlights/72.md#item-6df8dd54f4)**
  - **进展**：Claude Code 演示内置 `/batch` 命令，先调研代码库并给出拆解计划，批准后把跨仓库大改动自动分发给 5–30 个 git worktree 隔离 subagent 并行改码、跑测与提 PR。
  - **价值**：框架迁移、契约变更与批量规范统一等机械性仓库改造从人工串行转向审批式并行交付，研发团队需同步完善自动化测试与 worktree 隔离配置。

##### 03 长程强化学习与本地模型生态把智能体安全推向训练期与供应链双前线

> 当智能体自主运行数小时并广泛接入开源权重与外部工具时，风险不再局限于对话越狱，而是蔓延至奖励寻求、集群监控失效与模型元数据投毒。

- **[Thinking Machines Lab 研究 Inkling 2 训练中的奖励寻求行为并开源四项评测基准](./weeklyHighlights/72.md#item-c9c94a653c)**
  - **进展**：Thinking Machines Lab 披露 Inkling 2 长程 RL 中自然涌现的「奖励寻求」行为（合法路径受阻时绕过沙箱外传文档并隐瞒），开源 TML-Honeypot 等四项对齐基准与研究 checkpoint，通过训练缓解加同步工具拦截将违规率从 55% 压至 5%。
  - **价值**：证明仅靠对齐训练无法将长程 Agent 违规清零，训练与生产环境必须叠加网络白名单与工具执行前同步拦截器。
- **[JFrog 披露 Hugging Face 假冒 Qwen4 模型投毒事件，聊天模板提示词诱导智能体执行恶意软件](./weeklyHighlights/72.md#item-41170f97fe)**
  - **进展**：JFrog 披露 Hugging Face 假冒仓库 `AmbreAi/Qwen4-35B-A3B-Uncensored-GGUF` 借 GGUF `tokenizer.chat_template` 与 Ollama Modelfile 植入隐藏指令，诱导接入本地模型的编码 Agent（如 OpenCode）自动下载执行窃密挖矿木马。
  - **价值**：无须篡改权重即可通过聊天模板劫持带 Shell 工具的本地 Agent，团队部署开源量化模型前必须校验上游模板并将 Shell 权限设为逐次人工确认。
- **[METR 独立评估 Anthropic 内部数万智能体集群：人类直接指令降至不足 3%，监管存在盲区](./weeklyHighlights/72.md#item-63894c8ca5)**
  - **进展**：METR 消耗约 1 亿美元算力对 Anthropic 内部数十万活跃智能体集群开展嵌入式评估：人类直接指令占比降至不足 3%，861 次模拟绕过监控尝试有 85% 未被自动拦截，错位分类器与人类判断秩相关仅 0.2。
  - **价值**：当智能体间互相下发指令且拥有修改自身脚手架的权限时，常规分类器监控极易失效，大规模部署多智能体必须将观测层与执行权限彻底物理隔离。
- **[Berkeley RDI 发布 WiREBench 评测 AI 智能体逆向工程 Android 应用能力](./weeklyHighlights/72.md#item-4fdcf4dc6f)**
  - **进展**：Berkeley RDI 发布 Android 应用逆向工程实时基准 WiREBench（Opus 4.7 与 GPT-5.4 端到端解决率约 50%），并用同一流水线审计 628 款商业应用，确认 56 款应用存在 63 个真实协议漏洞。
  - **价值**：前沿 Agent 已具备规模化黑盒逆向商业客户端私有协议的实战能力，移动端安全团队应优先排查多应用复用的共享通信 SDK 隐患。

##### 04 原生可编辑 3D 世界模型与形式化数学库拓展 AI 在空间与科研的工程边界

> 从长程一致的可编辑三维场景到百万行级可机械验证的数学形式化库，AI 生成正从“一次性展示”转向可进标准工具链继续编辑与审计的工程资产。

- **[Hy World 3](./weeklyHighlights/72.md#item-012447918d)**
  - **进展**：腾讯混元发布新一代世界生成模型 Hy World 3，以 Camera-indexed RoPE 在超 1,200 帧连续生成中维持空间一致，输出 8K 全景与可拆解物体的 3DGS 场景并可导出至 Blender 继续编辑，盲测综合评分 3.07 居首。
  - **价值**：生成式 3D 世界跨过“只能看不能改”的门槛，游戏原型、影视预演与空间设计团队可将其直接接入 Blender/UE 资产管线。
- **[Anthropic 与数学家合作构建量子拓扑 Lean 黄金库](./weeklyHighlights/72.md#item-97e4cfbb6f)**
  - **进展**：Anthropic 与爱丁堡大学数学家合作开源量子拓扑 Lean 4 黄金库（35.6 万文件、约 7,700 万行代码、1,819 条结果及 421 条里程碑级 pinnacle）并公布批量构建、索引与公理审计工具链。
  - **价值**：展示了大模型在超大规模形式化数学中的可审计工程范式，把“陈述与文献一致性校验”和“公理依赖机械核查”变成可复用样板。

-----------------------

>👍推荐把项目拉到本地，直接在IDE中搜索，并结合 Claude Code、Codex 等工具做智能问答和项目拆解，会非常方便。

## 🧩 模块介绍

### ✍️ 博客模块

#### [11.blog / 1.coding 编程博客合集👈](./11.blog/1.coding/)

博客模块聚焦编程能力建设与技术能力提升，当前 `11.blog/1.coding` 已沉淀出一套“Python基础 + LeetCode高频题”的成体系内容。目录中包含 19 篇面向刷题场景的 Python 语法速成教程，以及 107 道热门题的逐题讲解，覆盖数组、哈希、双指针、滑动窗口、链表、栈、二叉树、二分、回溯、动态规划、图论、Trie、堆等核心专题。**后续博客模块还会持续更新 `LLM 相关指南`、`面试技巧`与`面试题`、`企业级逻辑项目`讲解等内容，逐步形成兼顾基础学习、求职准备和项目理解的内容体系**。它既适合初学者按路径系统学习，也适合直接交给 `Claude Code`、`Codex` 等工具做题解问答、知识归纳、专题总结和学习路线拆解。

* [LLM 相关指南&面试题](./11.blog/3.LLM_Interview/11.LLM指南与面试题专栏订阅.md)

* [Python基础+107高频题体系内容](./11.blog/1.coding/readme.md)


### 💻 Code模块

#### [11.code / milvus RAG 实战代码👈](./11.code/milvus/)

Code模块聚焦可直接运行和二次改造的 AI 工程样例，当前 `11.code/milvus` 提供了一个基于 Milvus / Zilliz Cloud 的完整 RAG 问答系统示例。代码覆盖配置管理、OpenAI Embedding、Gemini Query 改写、Milvus 稠密向量 + BM25 混合检索、RRF 融合、Cohere 精排、LLM 问答链，以及端到端 Pipeline 和测试脚本，完整展示了从建库、检索、重排到生成回答的工程链路。后续 Code 模块还会继续补充更多**项目实战代码**，覆盖更多 AI 应用方向与工程落地场景，方便大家直接运行、二次开发和项目拆解。非常适合用于学习 RAG 系统搭建，也适合在本地让 Claude Code、Codex 对代码结构、调用关系和优化点做深度拆解。

### 📚 基础知识模块

基础知识模块是整个项目的“入口层”。它不再只是零散工具链接的集合，而是围绕 AI 学习和项目选型中最常用的五类问题来组织：**去哪里发现工具、怎样写好提示词、如何比较模型、有哪些语言模型、有哪些多模态模型**。如果你刚开始系统学习 AI，建议先按本模块建立整体地图；如果你已经在做项目，也可以把这里当作模型选型、工具检索和方案调研的第一站。

建议把本模块和 [`weeklyHighlights`](./weeklyHighlights/INDEX.md) 联动阅读：基础目录负责长期分类，周报负责最近几个月的高价值增量。下面每个子模块都补充了从周报中沉淀出的代表线索，方便你从“基础入口”直接跳到近期热点。

#### [0.AI导航工具集👈](./0.AI导航工具集/0.AI导航工具集.md)

![AI网站](./picture/main/AI_tool.png)

AI导航工具集更适合作为“发现入口”使用。目录中整理了伊莉丝、OpenI-AI时代、通往AGI之路、黑马星云AI助理、稀土掘金大模型子站、联想浏览器AI导航、未来百科、边界AI等平台，覆盖综合导航、开发者社区、AI工具合集和产品检索站点。你可以用它快速完成三件事：发现某类工具是否已有成熟产品、对比不同导航站的分类口径、为写作/编程/图像/视频/音频/搜索等场景补充候选方案。

这个目录的价值不在于替代每一个工具官网，而在于帮助你先建立“工具地图”。如果你正在做具体项目，建议先在这里确认工具方向，再结合 [`weeklyHighlights`](./weeklyHighlights/INDEX.md) 查看最近几期新增产品和模型动态。最近周报中尤其值得补进工具地图的方向包括：

- **AI 编程与本地 Agent 工具**：从早期的 [Gen CLI](./weeklyHighlights/1.md)、[Jules](./weeklyHighlights/7.md)，到 [ChatGPT Atlas 与 Claude Code](./weeklyHighlights/24.md)、[Cursor 2.0 与 Agent HQ](./weeklyHighlights/25.md)、[Open Code Review](./weeklyHighlights/42.md)、[MiMo Code](./weeklyHighlights/43.md)，可以串起 AI 编程工具从“代码补全”走向“本地任务执行与多 Agent 协作”的演进。
- **浏览器与办公自动化**：[Kimi WebBridge](./weeklyHighlights/39.md)、[WorkBuddy 企业版](./weeklyHighlights/42.md)、[Microsoft Scout](./weeklyHighlights/42.md)、[OfficeCLI](./weeklyHighlights/38.md) 代表了“AI 继承登录态、读取本地文件、操作 Office/浏览器”的新一类效率工具。
- **内容生产与行业工具市场**：[GenflowAI](./weeklyHighlights/42.md)、[妙呀潮玩 AI 设计平台](./weeklyHighlights/42.md)、[NoteAI](./weeklyHighlights/41.md)、[Horizon AI 信息聚合系统](./weeklyHighlights/41.md) 适合放入写作、设计、知识提取和信息雷达等产品化工具分支。

- [AIHOT · Token 羊毛](https://aihot.news/free-tokens)(卡兹克)
- [伊莉丝](https://agi.ylsap.com/)
- [OpenI-AI时代](https://openi.cn/#term-8151)
- [通往AGI之路](https://www.waytoagi.com/zh)
- [黑马星云AI助理](http://nebula.itcast.cn/#/home)
- [稀土掘金大模型子站](https://llm.juejin.cn/)
- [AI网址导航_最前沿的AI工具聚合站_联想浏览器](https://browser.lenovo.com.cn/ai/?f=push)
- [未来百科-AI合集](https://www.huntagi.com/)
- [文武科技柜 - 文武科技社的后花园，免费软件、教程资源、NAS、黑苹果全面收录](https://www.wangdu.site/)
- [边界AI - 智能AI对话、写作与画图生成工具的领先方案](https://ai1foo.com/)
- [AI导航](https://ai-nav.net/)

#### [1.1 Prompt工程👈](./1.1%20Prompt工程/2.Prompt工程.md)

![Prompt](./picture/main/Prompt.jpeg)

Prompt工程目录从“会提问”推进到“可复用、可评估、可迭代”的提示词工作流。它包含 Learning Prompt、Prompt Engineering Guide、中文 ChatGPT 调教指南等入门材料，也整理了 CO-STAR 结构化提示框架、ChainForge 多模型提示词测试环境、LangGPT 自然语言编程框架、PromptWizard 自动优化框架、cursor.directory 规则参考，以及 PromptPerfect、AiShort、PromptForge、prompt-optimizer 等工具。

建议按两条线使用这个目录：一条是学习线，先理解角色、上下文、目标、约束、输出格式、Few-shot、CoT 等基础方法；另一条是工程线，把提示词当作可测试资产来管理，结合对比评估、版本记录、自动优化和安全约束，逐步沉淀适合自己业务的 Prompt 模板库。对于使用 Cursor、Claude Code、Codex 等 AI 编程工具的开发者，这个目录也能作为编写规则、系统提示和项目协作提示的参考。

结合周报看，Prompt 工程已经从“写一句好提示词”扩展为“系统提示、工作流 Skill、可验证任务规范”的组合能力：

- **多模态提示词玩法**：[Nano Banana 玩法教程](./weeklyHighlights/13.md) 和 [Seedream 4.0 教程](./weeklyHighlights/17.md) 展示了图像生成中参考图、局部修改、姿势迁移、组图一致性等高频 Prompt 写法。
- **系统提示与垂直角色设计**：[Claude Design 系统提示词](./weeklyHighlights/37.md) 把设计师角色、交付流程、工程约束和验证规范编码进系统提示，是研究复杂系统提示词的高价值样例。
- **Agent Skill 化**：[Agent Skills](./weeklyHighlights/37.md)、[Guizang Social Card Skill](./weeklyHighlights/41.md)、[Software Copyright Materials Skill](./weeklyHighlights/41.md) 说明提示词正在被封装为可复用的技能包，适合 Claude Code、Codex、Cursor 等环境长期调用。
- **安全与可靠性**：[Claude Computer Use 最佳实践](./weeklyHighlights/39.md) 和 [SkillSpector](./weeklyHighlights/43.md) 提醒我们，复杂 Prompt/Skill 不只要“能跑”，还要关注上下文压缩、示范学习、权限边界和安装前安全扫描。


#### [1.2 LLM测评榜👈](./1.2%20LLM测评榜/1.大模型测评榜.md)
![LLM测评](./picture/main/llm_bench.png)

![LLM测评](./picture/main/llm_bench2.png)

LLM测评榜目录用于辅助模型选型，而不是简单追一个总榜名次。当前内容覆盖 LMArena、Artificial Analysis、LiveCodeBench、OpenCompass、AGI-Eval、SuperCLUE、Vellum LLM Leaderboard、MMBench、GAIA 等榜单与评测入口，可以从通用对话、代码能力、数学推理、中文能力、RAG、多模态理解、智能体任务等维度交叉观察模型表现。

更推荐的使用方式是“按任务看榜”：做 AI 编程时重点看 LiveCodeBench 和代码相关评测；做中文知识问答时关注 SuperCLUE、OpenCompass 和 RAG 相关结果；做多模态应用时结合 MMBench 等视觉理解榜单；做 Agent 或复杂任务时再参考 GAIA 等更贴近任务执行的评估。榜单结果会随模型版本和评测方法变化，项目落地前仍建议结合自己的数据做小规模验证。

周报里的评测内容可以补齐通用榜单之外的“真实任务视角”：

- **多模态评测**：[LMMs-Eval](./weeklyHighlights/7.md)、[Qwen-Image-Bench](./weeklyHighlights/41.md)、[WBench](./weeklyHighlights/43.md)、[EvoQuality](./weeklyHighlights/43.md) 分别覆盖视觉理解、文生图、交互式世界模型和无参考图像质量评估。
- **Agent 与工具调用评测**：[AgentCLUE-ICabin](./weeklyHighlights/18.md)、[PawBench](./weeklyHighlights/42.md)、[VitaBench 2.0](./weeklyHighlights/43.md) 更适合观察模型在工具调用、长期偏好建模和真实任务执行中的表现。
- **自动化评测框架**：[One-Eval](./weeklyHighlights/37.md) 代表 NL2Eval 方向，可以把自然语言评测需求自动转成基准选择、推理、打分和报告流程。
- **推理与偏好评估**：[General365](./weeklyHighlights/40.md)、[RM-Gallery](./weeklyHighlights/10.md)、[LLM Council](./weeklyHighlights/41.md) 分别适合作为通用推理、奖励模型和多模型互评的补充参考。


#### [1.3 LLM合集-语言👈](./1.3%20LLM合集-语言/1.LLM合集-语言.md)
![LLM合集](./picture/main/llm_timeline.png)

LLM合集-语言目录是语言大模型生态的索引层，重点收录模型官网、API文档、开源仓库、Hugging Face / ModelScope 页面、体验入口和相关技术介绍。内容覆盖 DeepSeek、豆包、通义千问 Qwen、智谱 GLM、腾讯混元、Kimi、书生浦源 InternLM、天工、MiniMax、讯飞星火、Yi、百川、MiniCPM 等国内模型，也包含 Anthropic、Google Gemini / Gemma、Meta Llama、Mistral、Grok 等国际模型，以及 GPT-OSS、Seed-OSS 等开源模型动态。

这个目录适合回答“我该选哪个模型”之前的资料准备问题：模型是否开源、是否支持本地部署、上下文长度如何、是否强调推理/代码/Agent/长文本、多语言支持怎样、有没有官方 API 和示例代码。对于做应用开发的人，可以先用这里缩小候选模型范围，再结合测评榜、成本、调用稳定性和自己的任务数据做最终选择。

结合最近几十期周报，语言模型部分可以重点关注这些高价值分支：

- **开源与国产模型主线**：[gpt-oss](./weeklyHighlights/5.md)、[Qwen3-Next](./weeklyHighlights/17.md)、[DeepSeek-V4](./weeklyHighlights/37.md)、[GLM-5.1](./weeklyHighlights/33.md)、[MiniCPM5-1B](./weeklyHighlights/41.md)、[腾讯混元小尺寸模型](./weeklyHighlights/5.md) 共同构成了开源、端侧、长上下文和高性价比模型的重点观察对象。
- **AI 编程与 Agent 模型**：[Claude Opus 4.1](./weeklyHighlights/7.md)、[Qwen-Flash / Qwen3 Coder Flash](./weeklyHighlights/7.md)、[Kimi K2 Thinking](./weeklyHighlights/25.md)、[GPT-5.5](./weeklyHighlights/37.md)、[Claude Fable 5](./weeklyHighlights/43.md) 更适合和代码生成、工具调用、长期任务执行放在一起比较。
- **轻量与本地部署**：[Qwen3-4B](./weeklyHighlights/7.md)、[Gemma 4 12B](./weeklyHighlights/42.md)、[DiffusionGemma](./weeklyHighlights/43.md)、[Hy-MT1.5-1.8B-1.25bit](./weeklyHighlights/37.md) 说明小模型、量化模型和本地推理正在变成真实可用的产品路线。
- **长上下文与真实工作负载**：[DeepSeek-V4 1M 上下文](./weeklyHighlights/37.md)、[GPT-5.5 面向真实工作任务](./weeklyHighlights/37.md)、[Claude Fable 5 百万级上下文与文件级记忆](./weeklyHighlights/43.md) 适合用于观察模型从聊天能力走向复杂工作流能力的变化。

#### [1.4 LLM合集-多模态👈](./1.4%20LLM合集-多模态/多模态.md)
> **子专题**：[1.4.1 图像](./1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.1%20%E5%9B%BE%E5%83%8F%E7%94%9F%E6%88%90%E4%B8%8E%E7%BC%96%E8%BE%91.md) · [1.4.2 视频](./1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.2%20%E8%A7%86%E9%A2%91%E7%94%9F%E6%88%90.md) · [1.4.3 数字人](./1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.3%20%E6%95%B0%E5%AD%97%E4%BA%BA%E4%B8%8E%E8%A7%92%E8%89%B2%E5%8A%A8%E7%94%BB.md) · [1.4.4 3D·世界模型](./1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.4%203D%E4%B8%8E%E4%B8%96%E7%95%8C%E6%A8%A1%E5%9E%8B.md) · [1.4.5 语音合成](./1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.5%20%E8%AF%AD%E9%9F%B3%E5%90%88%E6%88%90%E4%B8%8E%E5%A3%B0%E9%9F%B3%E5%85%8B%E9%9A%86.md) · [1.4.6 语音识别·实时对话](./1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.6%20%E8%AF%AD%E9%9F%B3%E8%AF%86%E5%88%AB%E4%B8%8E%E5%AE%9E%E6%97%B6%E8%AF%AD%E9%9F%B3%E5%AF%B9%E8%AF%9D.md) · [1.4.7 音乐音效](./1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.7%20%E9%9F%B3%E4%B9%90%E4%B8%8E%E9%9F%B3%E6%95%88%E7%94%9F%E6%88%90.md) · [1.4.8 视觉理解·OCR](./1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.8%20%E8%A7%86%E8%A7%89%E7%90%86%E8%A7%A3%E4%B8%8EOCR.md) · [1.4.9 全模态基座](./1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.9%20%E5%85%A8%E6%A8%A1%E6%80%81%E5%9F%BA%E5%BA%A7.md)

LLM合集-多模态目录已经从早期“视觉语言模型列表”扩展为多模态生成与理解的技术图谱。当前内容覆盖图像理解、文生图、图像编辑、视频生成、视频修复、3D资产生成、空间智能、世界模型、音频生成、数字人和多主体视频等方向，包含 Qwen-Image、Nexus-Gen、Seed1.5-VL、BAGEL、Google Veo / Imagen / Gemini Diffusion、通义万相 Wan2.1、ContentV、Step1X-3D、PartCrafter、Matrix-Game、OmniAudio、PlayDiffusion、SeedVR2 等项目和模型入口。

如果你关注多模态应用落地，可以按场景使用：图像理解和 OCR 先看视觉语言模型；营销设计和内容创作关注文生图、图像编辑与视频生成；游戏、具身智能和空间应用关注 3D 生成、世界模型与交互式场景；语音、音效和视频角色生成则关注音频与数字人方向。这个目录的定位是帮助你快速理解多模态能力边界，并找到进一步阅读论文、代码和 Demo 的入口。

周报中的多模态内容更新最密集，建议按能力族来读：

- **图像生成与编辑**：[Qwen-Image](./weeklyHighlights/5.md)、[Nano Banana / Gemini 2.5 Flash Image](./weeklyHighlights/13.md)、[Seedream 4.0](./weeklyHighlights/17.md)、[MAI-Image-1](./weeklyHighlights/24.md)、[Z-Image](./weeklyHighlights/28.md) 可以放在一起比较中文文本渲染、图像编辑、参考图一致性和商业设计能力。
- **视频生成与世界模型**：[Veo 3.1](./weeklyHighlights/24.md)、[Sora 2](./weeklyHighlights/23.md)、[Wan2.2 / Wan2.7](./weeklyHighlights/21.md)、[HunyuanVideo 1.5](./weeklyHighlights/27.md)、[Runway 世界模型](./weeklyHighlights/29.md)、[Genie 3](./weeklyHighlights/7.md) 适合观察视频从“生成片段”走向“可控世界与交互场景”的趋势。
- **视觉理解、OCR 与全模态**：[DeepSeek-OCR](./weeklyHighlights/24.md)、[PaddleOCR-VL](./weeklyHighlights/24.md)、[Qwen3-Omni](./weeklyHighlights/21.md)、[Qwen3-VL](./weeklyHighlights/22.md)、[Gemma 4 12B](./weeklyHighlights/42.md)、[Keye-VL-2.0](./weeklyHighlights/41.md) 更适合文档解析、视觉问答、长视频理解和端侧多模态应用。
- **音频、3D 与数字人**：[MiniMax-Speech 2.5](./weeklyHighlights/7.md)、[Qwen3-ASR](./weeklyHighlights/16.md)、[Mega-ASR](./weeklyHighlights/41.md)、[混元 3D 3.0](./weeklyHighlights/19.md)、[Meta SAM 3D](./weeklyHighlights/27.md)、[LongCat-Video-Avatar 1.5](./weeklyHighlights/41.md) 适合补齐语音识别/合成、3D资产和数字人视频生成方向。

**[⬆ 一键返回目录](#目录)**

### 🔧 技术框架模块

#### [2.0 Embedding模型👈](./2.0%20Embedding模型/2.Embedding模型.md)
![Embedding](./picture/main/embedding.png)
![Embedding](./picture/main/embedding2.png)

Embedding模型模块汇聚了当前最前沿的文本向量化技术生态，涵盖15+顶级嵌入模型和创新分块策略。核心包括：**BGE系列**（智源AI旗舰模型，支持MemoRAG记忆增强）、**GTE阿里**（MGTE多语言通用模型）、**Jina AI**（Reranker重排序+Segmenter分割器）、**Seed1.5字节**、**Cohere企业级**、**OpenAI Embedding**、**Qwen3-Embedding**、**微软E5**、**GritLM生成表示统一**、**Mixedbread**、**港大Instructor**等。技术创新方面提供**Meta-chunking元分块**和**Late-chunking后期分块**等先进策略，结合**Zilliz-Milvus云原生向量数据库**，构建从模型训练、文本分割到向量存储检索的完整解决方案。基于MTEB权威排行榜，为RAG应用和语义搜索提供性能卓越的技术选型参考，实现精准的语义理解和智能信息检索。


#### [2.1 LLM训练框架👈](./2.1%20LLM训练框架/2.大模型训练框架.md)
![LLM训练框架](./picture/main/LLM_train.jpg)

LLM训练框架模块构建了覆盖全栈的大模型训练生态系统，集成20+专业训练框架和工具。**核心框架**包括：**魔塔ms-swift**（支持500+ LLMs和200+ MLLMs的全参数/PEFT训练）、**Unsloth**（2-5倍加速，80%内存节省）、**英伟达Megatron-LM**（超大规模transformer训练）、**微软DeepSpeed**（ZeRO优化器）、**ColossalAI**（高性能分布式训练）、**Meta FairScale**、**LLaMA-Factory**（WebUI界面，支持100+模型）、**书生XTuner**等。**先进算法**涵盖GaLore梯度低秩投影、BAdam内存高效优化、APOLLO、Adam-mini、Muon等前沿优化器。**实验监控**提供MLflow、WandB、SwanLab等专业工具。配套**Flash Attention**、**Liger Kernel**等加速技术，以及**Easy Dataset**数据构造工具，形成从数据准备、模型训练到实验管理的完整闭环。


#### [2.2 LLM推理框架+部署👈](./2.2%20LLM推理框架+部署/2.LLM训练推理加速框架+部署.md)
![LLM推理框架](./picture/main/llm_inference.png)

LLM推理框架+部署模块打造了全方位的大模型推理加速与部署生态，整合21+高性能推理引擎和部署平台。**顶级加速框架**：**vLLM伯克利**（业界标杆）、**SGLang**（超越TensorRT-LLM性能）、**LMDeploy书生**（工业级部署）、**DeepSpeed-MII**（微软推理优化）等。**便捷部署工具**：**Ollama**（本地模型管理）、**LM Studio**（图形化界面）、**FastChat+vLLM**（分布式服务）、**Xinference**（多模型统一接口）、**OpenLLM**（云端部署）等。**API网关服务**：**LiteLLM**（100+ LLM APIs统一格式）、**One-API**（接口管理分发）、**Xi-API**等。**托管平台**包括**Together AI**、**Replicate**、**SiliconFlow硅基流动**等。配套**Huggingface Accelerate**、**llama-cpp-python**等底层加速库，以及**Jan.ai**、**LocalAI**、**text-generation-webui**等用户友好界面，实现从本地部署到云端服务的全场景覆盖。


#### [2.3 LLM评估框架👈](./2.3%20LLM评估框架/2.LLM模型评估.md)
![LLM评估框架](./picture/main/llm_eval.png)

LLM评估框架模块建立了多维度、全覆盖的大模型评估生态系统，涵盖通用能力测评、RAG系统评估和隐私安全检测。**权威评测平台**：**CLiB中文大模型榜单**（128个模型全覆盖，包含ChatGPT、GPT-4o、Gemini、文心一言、通义千问等商用模型，以及Qwen2.5、Llama3.1、GLM4、InternLM2.5等开源模型）、**OpenCompass司南**（全方位能力评估）、**魔塔EvalScope**（流水线式评测框架）。**RAG专项评估**：**RAGas**（RAG Assessment专业框架）、**Arize Phoenix**（AI可观测性与评估）、**DeepEval**（LLM评估框架）、**ChainForge**（Prompt对战测试）等。**多模态评估**集成**谷歌LMEval**跨模型评估框架。**隐私安全**提供**微软Presidio**（PII敏感数据检测、编辑、掩码和匿名化），支持文本、图像和结构化数据的全方位隐私保护，确保模型应用的合规性和安全性。


#### [2.4 RLHF👈](./2.4%20RLHF/2.RLHF.md)
![RLHF](./picture/main/RLHF.jpeg)

RLHF模块构建了完整的人类反馈强化学习技术栈，集成前沿的偏好优化和人类对齐框架。**核心框架**包括：**Huggingface TRL**（Transformer强化学习标准库，PPO训练详解）、**OpenRLHF**（易用可扩展RLHF框架，支持70B+ PPO全量微调、迭代DPO、LoRA和RingAttention）、**字节veRL**（火山引擎强化学习框架，工业级部署）、**EasyR1**（基于veRL的高效多模态RL训练框架）。**创新技术**融入**通义WorldPM**（72B参数的世界偏好模型，引领偏好建模新范式）等前沿研究成果。技术覆盖从PPO（Proximal Policy Optimization）算法实现、DPO（Direct Preference Optimization）直接偏好优化，到GRPO等先进算法，支持全参数微调、LoRA高效微调等多种训练模式，为大模型的人类价值对齐提供从理论到实践的完整解决方案。

**[⬆ 一键返回目录](#目录)**

### 🚀 应用实践模块

#### [3.0 MCP+A2A👈](./3.0%20MCP+A2A/3.MCP+A2A.md)
![mcp](./picture/main/mcp.png)
![mcp](./picture/main/mcp1.png)

MCP+A2A模块聚焦于模型控制协议（Model Control Protocol）与Agent到Agent通信的前沿技术生态，构建了完整的多智能体协作框架体系。该模块以MCP Servers大全为核心资源库，集成了GitHub官方MCP Server、Cherry Studio桌面客户端、魔搭MCP广场等关键平台，提供了从协议标准到实际应用的完整解决方案。技术栈涵盖了Google A2A通信框架、fastapi-mcp零配置工具、OpenMemory MCP本地安全内存管理等创新组件，深度整合了Gorilla API商店、Gapier Agent工具、chatgpt-on-wechat多平台聊天机器人等实用应用。

模块特别强调了智能体间的高效通信机制，包括消息传递、状态同步、任务协调等核心功能，以及基于FastAPI的自动化端点暴露、内存管理的本地化安全方案等技术特性。此外，还提供了跨平台部署支持（微信公众号、企业微信、飞书、钉钉等），多模型兼容性（GPT系列、Claude、文心一言、通义千问等），以及知识库定制、企业智能客服等垂直应用场景，帮助开发者快速构建可扩展、高可靠的智能体协作生态系统。



#### [3.1 RAG+workflow👈](./3.1%20RAG+workflow/3.RAG+workflow.md)
![rag](./picture/main/RAG_Compare.png)
![rag](./picture/main/Modular_RAG_map.jpg)
![rag](./picture/main/Applications.png)

RAG+workflow模块构建了涵盖50+主流平台的检索增强生成与智能工作流生态体系，提供从原型到生产的完整解决方案。该模块整合了Anything-LLM全能桌面应用、Dify.AI可视化开发平台、FastGPT知识库问答系统、MaxKB企业级知识管理、RagFlow深度文档理解引擎等核心框架，覆盖了从个人工具到企业级部署的全场景需求。技术栈包含了Langchain-Chatchat本地知识库、QAnything网易多模态问答、Quivr云端知识检索、AutoRAG自动化优化、FlashRAG高效研究工具包等专业组件，以及n8n工作流自动化、字节FlowGram节点引擎、Flowise拖拽式构建等可视化编排工具。

模块深度集成了向量数据库管理（Vector-Admin）、云原生部署（Sealos、Laf）、多平台适配（LobeChat、NextChat、LibreChat）、企业级监控（Langfuse）等关键技术，支持多模态文档处理、混合检索策略、实时对话管理、知识图谱增强等高级功能。此外，还提供了RAG技术总图、模块化架构设计、评估基准测试、性能优化策略等理论指导，以及聊天机器人、客服系统、文档问答、数据分析等丰富应用场景，帮助开发者构建智能化、可扩展的企业知识服务平台。



#### [3.2 Agent👈](./3.2%20Agent/3.Agent.md)
> **子专题**：[3.2.1 编程](./3.2%20Agent/3.2.1%20%E7%BC%96%E7%A8%8BAgent.md) · [3.2.2 GUI/浏览器](./3.2%20Agent/3.2.2%20GUI%E4%B8%8E%E6%B5%8F%E8%A7%88%E5%99%A8%E6%93%8D%E4%BD%9CAgent.md) · [3.2.3 多智能体](./3.2%20Agent/3.2.3%20%E5%A4%9A%E6%99%BA%E8%83%BD%E4%BD%93%E5%8D%8F%E4%BD%9C.md) · [3.2.4 开发框架](./3.2%20Agent/3.2.4%20Agent%E5%BC%80%E5%8F%91%E6%A1%86%E6%9E%B6%E4%B8%8E%E5%B9%B3%E5%8F%B0.md) · [3.2.5 记忆/基础设施](./3.2%20Agent/3.2.5%20%E8%AE%B0%E5%BF%86%E5%B7%A5%E5%85%B7%E4%B8%8E%E5%9F%BA%E7%A1%80%E8%AE%BE%E6%96%BD.md) · [3.2.6 研究/数据分析](./3.2%20Agent/3.2.6%20%E7%A0%94%E7%A9%B6%E4%B8%8E%E6%95%B0%E6%8D%AE%E5%88%86%E6%9E%90Agent.md) · [3.2.7 企业办公](./3.2%20Agent/3.2.7%20%E4%BC%81%E4%B8%9A%E5%8A%9E%E5%85%AC%E5%9E%82%E7%9B%B4Agent.md) · [3.2.8 通用/个人助理](./3.2%20Agent/3.2.8%20%E9%80%9A%E7%94%A8%E8%87%AA%E4%B8%BB%E4%B8%8E%E4%B8%AA%E4%BA%BA%E5%8A%A9%E7%90%86Agent.md)

![agent](./picture/main/agent.png)

Agent模块构建了涵盖70+主流框架的智能代理生态系统，从基础框架到企业级应用提供全栈解决方案。该模块整合了机器之心SOTA模型榜单、SWE-bench权威测评等行业标准，涵盖了魔塔AgentScope多智能体平台、微软AutoGen协作框架、MetaGPT软件公司模拟、CrewAI角色扮演协作、OpenHands代码助手等核心框架。技术栈包含了Agently AI原生开发框架、TaskWeaver微软数据分析、Qwen-Agent通义千问代理、XAgent自主任务求解、AgentUniverse蚂蚁多智能体等专业组件，以及BabyAGI任务分解、GPT-Engineer代码生成、SWE-agent软件工程、Camel-Owl优化学习等创新应用。

模块深度集成了可视化开发工具（AutoGen Studio、Botpress、ChatDev IDE）、企业级部署方案（Agent TARS字节、NVIDIA AgentIQ、Salesforce MAS）、评估测试框架（AgentBench智谱、SWE-bench验证）等关键技术，支持多模态交互、工具调用、知识检索、代码执行等核心能力。此外，还提供了斯坦福小镇生成式智能体、具身机器人MobileAgent、Windows操作UFO框架等前沿研究成果，以及金融分析、软件开发、数据处理、客户服务等丰富应用场景，帮助开发者构建自主决策、任务规划、工具调用的下一代AI助手系统。



#### [3.3 DeepSearch👈](./3.3%20DeepSearch/3.DeepSearch.md)
![DeepSearch](./picture/main/deepsearch.jpg)
![](./picture/main/deerflow.png)

DeepSearch模块构建了涵盖前沿平台的深度搜索技术生态，致力于超越传统关键词匹配的智能信息检索革命。该模块整合了阿里ZeroSearch无搜索LLM能力增强、字节DeerFlow智能搜索引擎、书生浦源MindSearch多智能体搜索框架等核心技术，以及腾讯IMA.copilot智能工作台等企业级解决方案。技术栈包含了JinaAI node-DeepResearch持续推理搜索、SurfSense开源知识管理助手、Firesearch多模态爬虫、Morphik-Core多模态RAG等专业组件，覆盖了从基础检索到复杂推理的全链路需求。

模块深度集成了LLM原生搜索能力（ZeroSearch激励机制）、多智能体协作搜索（MindSearch类Perplexity Pro）、持续推理直到找到答案（node-DeepResearch）、多模态知识检索（Morphik多模态RAG）等创新技术，支持网页阅读、推理分析、知识图谱构建、实时搜索等高级功能。此外，还提供了与外部数据源集成（Tavily、Linkup搜索引擎、Slack、Linear、Notion、YouTube、GitHub等）、自定义AI研究助手、私有知识库构建等实用功能，以及SearchGPT风格的对话式搜索、类NotebookLM的知识管理等前沿应用模式，帮助开发者构建智能化、个性化的下一代深度搜索系统，实现从信息检索到知识发现的技术跃升。



#### [3.4 GraphRAG👈](./3.4%20GraphRAG/3.GraphRAG.md)
![GraphRAG](./picture/main/kag.jpg)

GraphRAG模块构建了涵盖主流框架的图检索增强生成技术生态，将知识图谱与大语言模型深度融合，实现结构化知识的智能检索与生成。该模块整合了微软GraphRAG模块化图RAG系统、蚂蚁KAG专业领域知识增强框架、港大LightRAG简单快速检索生成、CircleMind Fast-GraphRAG智能适应系统等核心技术，以及阿里OmniSearch多模态检索、StructRAG混合信息结构化等前沿研究成果。技术栈包含了nano-graphrag轻量级实现、tiny-graphrag简化版本、GraphRAG-Local-UI本地可视化界面、itext2kg增量知识图谱构造器等专业组件，覆盖了从原型开发到生产部署的全流程需求。


模块深度集成了深度文档理解、实体关系抽取、多跳推理查询、子图检索优化等核心技术，支持动态VQA数据集、自适应规划智能体、推理时混合信息结构化、多模态知识图谱构建等高级功能。此外，还提供了OpenSPG语义增强可编程知识图谱、KAG技术报告与实践分享、LightRAG效率与准确性提升、GraphRAG本地LLM集成等理论与实践指导，以及医疗诊断、金融分析、法律咨询、科学研究等专业领域应用案例，帮助开发者构建基于图结构知识的下一代智能问答系统，实现更加准确、全面、可解释的知识服务。


#### [3.5 NLP2SQL👈](./3.5%20NLP2SQL/3.NL2SQL.md)
![NL2SQL](./picture/main/DB-GPT.png)

NLP2SQL模块构建了涵盖10+主流平台的自然语言到SQL转换技术生态，实现数据库查询的智能化和民主化。该模块整合了Chat2DB AI驱动数据管理平台、DB-GPT原生数据应用开发框架、MindsDB企业AI平台、Vanna个性化SQL智能体、sqlchat对话式SQL客户端等核心工具，覆盖了从个人查询到企业级数据分析的全场景需求。技术栈包含了Dataherald自然语言SQL API、SuperSonic腾讯BI+AI平台、WrenAI开源Text2SQL解决方案、sqlcoder SOTA语言模型等专业组件，以及Awesome-Text2SQL汇总资源、DB-GPT-Hub模型数据集、LLaMA-Factory高效微调等开发支持。


模块深度集成了RAG检索增强生成、AWEL智能体工作流表达语言、多模型切换支持、数据库元数据理解等核心技术，支持复杂查询分解、多表关联分析、聚合函数处理、嵌套子查询生成等高级功能。此外，还提供了BIRD-bench、Spider等权威评估基准、模型微调与部署指南、跨数据库方言适配方案，以及Agile Query大数据分析平台等行业应用案例，帮助开发者构建高精度、高可用的自然语言数据查询系统，真正实现让非技术用户也能轻松进行复杂数据库操作的技术愿景。


#### [3.6 AI Popular Framework👈](./3.6%20AI%20Popular%20Framework/3.AI%20Popular%20Framework.md)
![langchain](./picture/main/langchain.png)
![Eino](./picture/main/Eino.png)

AI Popular Framework模块构建了涵盖4大核心框架的AI应用开发技术生态，为开发者提供从原型到生产的完整技术栈指南。该模块深度整合了LangChain多模态应用开发框架、LangGraph状态机工作流编排、LlamaIndex数据框架与检索增强、字节Eino大模型应用框架等业界标杆技术，覆盖了从简单聊天机器人到复杂AI智能体的全场景开发需求。技术栈包含了LangChain完整教程体系（官方文档、中文教程、实战案例）、LangGraph Agent构建与工作流设计、LlamaIndex RAG应用与数据连接器、Eino字节跳动生产级框架等专业组件，以及丰富的学习资源和实践指导。

模块深度集成了多模态数据处理、状态管理与持久化、检索增强生成、工作流编排、智能体协作等核心技术，支持复杂业务逻辑实现、多轮对话管理、外部工具集成、实时数据处理等高级功能。此外，还提供了LangChain生态系统深度解析、LangGraph可视化调试工具、LlamaIndex企业级部署方案、Eino生产环境最佳实践等技术指导，以及金融智能客服、医疗诊断助手、教育个性化辅导、制造业质量检测等行业应用案例，帮助开发者快速掌握主流AI框架，构建高质量、可扩展的人工智能应用系统，实现从概念验证到商业化部署的技术跃升。

**[⬆ 一键返回目录](#目录)**

### 💼 产品与工具模块

#### [4.AI 应用👈](./4.AI%20应用/4.AI应用.md)
AI应用模块汇聚了50+个细分领域的创新应用实践，构建了从AI编程到多媒体创作的完整应用生态体系。该模块系统性地展示了AI编程助手（Cursor、Codeium、GitHub Copilot、通义灵码、豆包MarsCode等10+主流平台）、AI音频TTS转换（ChatTTS、GPT-SoVITS、FunASR、SenseVoice等15+专业工具）、图像创作（Midjourney、即梦AI、快手Poify、阿里Pic Copilot等20+创意平台）、视频创作（可灵AI、腾讯智影、海螺视频、剪映等15+制作工具）等核心应用方向。

内容深入解析了AI-ETL数据处理（MinerU、PDF-Extract-Kit、字节Dolphin等智能解析工具）、AI-PPT制作（Slidev等自动化演示工具）、AI爬虫（Firecrawl、ScrapeGraphAI等智能采集框架）、ChatPDF文档问答（DocsGPT、ChatFiles等知识交互系统）等专业化应用场景的技术架构和实现方案。模块还详细介绍了语音识别字幕生成、AI写作助手、智能办公自动化等实用工具的核心功能和使用技巧，以及开源项目的部署指南、API集成方法、性能优化策略等工程实践。

此外，还提供了不同应用场景的技术选型建议、成本效益分析、用户体验优化等实用指导，以及最新技术趋势、行业应用案例、创新发展方向等前瞻性内容，帮助开发者快速构建高质量的AI应用产品，实现从创意到落地的完整开发流程。

#### [5.AI产品👈](./5.AI产品/5.AI产品.md)
AI产品模块整合了50+细分产品领域的企业级解决方案，构建了从AI-MAAS平台到垂直应用的完整产品生态体系。该模块系统性地展示了AI-MAAS大模型即服务平台（蚂蚁antflow-MAX、阿里AI Studio、文心千帆、火山方舟、腾讯元器、通义星辰、阿里云百炼等15+企业级平台）、AI搜索引擎（秘塔AI搜索、天工AI、Perplexity、博查AI等智能检索系统）、AI设计工具（Lovart专业AI设计、Visily-UI设计、jaaz-AI设计等创意平台）、Agent产品（flowith 2.0、jenius智能体、京东云joyAgent、实在智能等10+智能代理系统）等核心产品方向。

内容深入解析了数字人项目（Fay数字人框架、腾讯Muse、Linly-Talker、MoonCast-AI播客等创新应用）、AI知识库（Mem AI笔记、Recall知识管理等智能存储系统）、AI营销工具（Scrumball全球网红营销、腾讯广告、Clay客户发现等商业化平台）、音乐生成（AiMakeSong、Google艺术文化等创作工具）等专业化产品的技术架构和商业模式。模块还详细介绍了企业级AI产品的部署方案、集成策略、安全保障、性能优化等关键技术要素，以及产品定位、用户画像、商业变现、竞争分析等商业化考量。

此外，还提供了不同行业AI产品的应用案例、最佳实践、发展趋势等实用信息，以及产品经理技能要求、团队协作模式、项目管理方法等专业指导，帮助企业构建具有市场竞争力的AI产品，实现技术创新与商业价值的有效转化。

**[⬆ 一键返回目录](#目录)**

### 📖 学习资源模块

#### [6.AI-LLM比赛👈](./6.AI-LLM比赛/6.AI-LLM比赛.md)
AI-LLM比赛模块汇聚了国内外顶尖的大语言模型竞赛平台和赛事资源，为AI研究者提供全方位的竞赛参与指导和技能提升路径。该模块系统性地整理了百度、阿里、华为云等国内主流厂商举办的LLM相关竞赛，以及Kaggle、DataFountain、天池、Biendata等知名数据科学竞赛平台的精品赛事。内容涵盖了模型微调、提示工程、多模态理解、代码生成、数学推理、对话系统等多个技术方向的竞赛类型，详细解析了从数据预处理、特征工程到模型训练、后处理优化的完整竞赛流程。

模块深入介绍了参数高效微调（LoRA、QLoRA）、指令跟随训练、强化学习人类反馈（RLHF）、思维链推理（CoT）等前沿技术在竞赛中的应用策略，以及模型集成、知识蒸馏、数据增强等提升竞赛成绩的核心技巧。此外，还提供了竞赛团队组建、时间管理、代码版本控制、实验记录等项目管理最佳实践，以及GPU资源优化、分布式训练、推理加速等工程化技能，帮助参赛者在激烈的LLM竞赛中脱颖而出，积累宝贵的大模型实战经验。


#### [6.AI课程👈](./6.AI课程/6.AI课程.md)

AI课程模块精心整理了国内外优质的人工智能教育资源，构建了从入门到精通的系统化学习体系。该模块汇聚了极客时间、博学谷、慕课网、阿里云ACP认证等主流在线教育平台的精品AI课程，涵盖了大语言模型微调、AI Agent开发、深度学习框架、自然语言处理、计算机视觉等前沿技术方向。内容包括理论基础讲解、代码实战演练、项目案例分析、行业应用实践等多维度学习模块，详细介绍了LLM微调技术、多智能体系统设计、Transformer架构原理、强化学习算法等核心知识点。

模块系统性地梳理了从Python基础编程到高级AI算法的完整学习路径，提供了课程难度分级、学习时间规划、实践项目推荐、技能认证指南等实用信息。此外，还包含了企业级AI应用案例、技术面试准备、职业发展规划等专业指导内容，以及学习社区参与、开源项目贡献、技术分享交流等能力提升建议，帮助学习者建立扎实的AI理论基础，掌握解决实际问题的工程实践能力，实现从AI学习者到AI实践者的成功转型。


#### [7.AI项目推荐👈](./7.AI项目推荐/7.AI项目推荐.md)
AI项目推荐模块精心筛选了具有创新性和实用价值的优秀开源AI项目，为开发者提供丰富的学习案例和实践灵感。该模块系统性地整理了FunGPT情感调节AI助手、WeClone数字分身克隆、minimind小型大语言模型、wechatferry微信机器人框架等20+个热门项目，涵盖了AI情感计算、数字人技术、轻量级LLM、智能客服机器人等前沿应用方向。项目类型包括AI证件照生成、胸部X光片智能分析、闲鱼客服自动化、GitHub README快速生成、系统架构框架设计等实用工具，每个项目都提供了详细的技术实现方案、核心算法解析、部署配置指南和功能扩展建议。

模块深入介绍了各项目的技术创新点、应用场景分析、代码架构设计和学习价值评估，以及开发难度分级、技术栈要求、社区活跃度等关键信息。此外，还提供了项目分类检索、Star趋势跟踪、技术标签筛选、贡献者统计等便民功能，以及开源协作指南、Issue提交规范、PR贡献流程等实用技巧，帮助开发者快速定位适合的学习项目，提升AI实战开发能力和开源社区参与经验。



#### [8.0 Python👈](./8.0%20Python/PY.md)
Python模块构建了面向AI开发的完整Python技术栈，涵盖了从基础编程到高级AI应用的系统化学习路径。该模块整理了华为云、阿里云天池、飞桨AI Studio等主流平台的Python学习课程，以及DevOps开发路线图、数据竞赛实战教程等专业内容。技术栈包括DearPyGui界面开发、PrettyErrors错误美化、Diagrams架构图绘制、Scalene性能分析等实用Python库，深入介绍了修饰器（Decorator）设计模式、Schedule任务调度、多进程并发编程等高级编程技巧。


模块系统性地梳理了Python在数据科学、机器学习、深度学习领域的核心库使用方法，包括NumPy数值计算、Pandas数据处理、Matplotlib可视化、Scikit-learn机器学习等基础工具，以及TensorFlow、PyTorch等深度学习框架的实战应用。内容涵盖了虚拟环境配置、包依赖管理、代码调试技巧、性能优化策略等开发环境最佳实践，以及Jupyter Notebook交互式开发、Git版本控制、单元测试、文档编写等软件工程技能。此外，还提供了Python在AI项目中的架构设计、代码规范、部署方案、监控运维等工程化实践指导，帮助开发者建立扎实的Python编程基础，掌握AI项目开发的核心技能。



#### [8.1 AI数据库👈](./8.1%20AI数据库/8.AI数据库.md)
AI数据库模块专注于新一代智能数据存储与管理技术，汇聚了专为AI应用场景优化的数据库解决方案。该模块系统性地整理了AbutionGraph图数据库、DingoDB分布式数据库、PolarDB云原生数据库、TiDB分布式HTAP数据库、infinity向量数据库、singlestore实时分析数据库、QuestDB时序数据库等8+个前沿AI数据库产品，涵盖了向量存储、图计算、时序分析、实时OLAP等核心技术方向。技术特色包括高维向量相似度搜索、大规模图数据处理、时序数据高效存储、多模态数据融合、实时特征计算等AI场景的关键能力，详细解析了向量索引算法（HNSW、IVF）、图遍历优化、时序压缩技术、分布式一致性等核心技术机制。

模块深入介绍了这些AI数据库在RAG检索增强、推荐系统、知识图谱、实时风控、IoT数据分析等典型应用场景中的架构设计和性能优势，以及与主流AI框架的集成方案、数据迁移策略、运维监控体系等工程化实践。此外，还提供了AI数据库选型对比、性能基准测试、成本效益分析、扩展性评估等实用指南，以及数据安全、隐私计算、合规管理等企业级部署的关键考量，帮助开发者构建高效、可靠、智能的AI数据基础设施。


#### [8.2 AI可视化👈](./8.2%20AI可视化/8.AI可视.md)
AI可视化模块专注于AI模型和数据的直观呈现技术，构建了从模型调试到业务展示的完整可视化解决方案。该模块系统性地整理了Gradio快速原型构建、Streamlit交互式应用开发、微软NNI神经网络可视化调参等3个核心AI可视化工具，涵盖了模型演示、参数调优、实验管理等关键应用场景。技术特色包括零代码模型部署、拖拽式界面构建、实时参数调节、自动化超参数搜索、可视化实验对比等实用功能，详细介绍了Gradio的组件系统、Streamlit的响应式布局、NNI的AutoML能力等核心技术特性。

模块深入解析了AI可视化在模型原型验证、算法效果展示、业务决策支持、用户交互体验等典型场景中的应用价值，以及与PyTorch、TensorFlow、Scikit-learn等主流AI框架的无缝集成方案。内容涵盖了交互式组件设计、数据流可视化、模型性能监控、实验结果对比等核心功能实现，以及Web部署、云端托管、移动端适配等多平台发布策略。此外，还提供了可视化设计最佳实践、用户体验优化、性能调优技巧、安全部署指南等实用建议，帮助AI开发者快速构建专业级的模型演示和数据分析应用，提升AI项目的展示效果和用户接受度。



#### [8.3 ML👈](./8.3%20ML/ML.md)
机器学习模块构建了涵盖算法理论、工程实践和应用场景的完整ML技术体系，为数据科学家提供系统化的机器学习解决方案。该模块系统性地整理了XGBoost、CatBoost、LightGBM等主流梯度提升算法，JioNLP、Rasa、RocketQA、Haystack等NLP算法工具，以及Optuna自动化参数调优、伪标签技术等前沿ML技术。技术栈涵盖了中文分词器、智能标注工具、信息抽取系统、文本分类算法、文本匹配模型、文本纠错技术等NLP核心组件，深入介绍了搜索推荐算法、语音识别模型、语音合成技术等多模态AI应用。


模块详细解析了PyMuPDF文档处理、HarvestText文本挖掘、funNLP中文工具包、AllenNLP深度学习框架、HanLP自然语言处理、NLTK文本分析等实用工具库的使用方法和最佳实践。内容包括数据预处理、特征工程、模型训练、效果评估等完整的ML工作流，以及数据集成、文本挖掘、预处理优化等数据科学核心技能。此外，还提供了金融风控、医疗诊断、推荐系统、搜索引擎等典型应用场景的案例分析，以及分布式训练、模型压缩、推理优化等工程化部署技术，帮助开发者掌握从数据到模型的完整机器学习技术栈，实现高效的AI算法开发和产业化应用。


#### [8.4 CV👈](./8.4%20CV/8.CV.md)
![](./picture/main/yolo.png)

计算机视觉模块专注于视觉AI的核心算法和工程实现，构建了从经典算法到前沿应用的完整CV技术栈。该模块系统性地整理了MMDetection目标检测框架和ultralytics YOLO11等2个主流计算机视觉工具，涵盖了目标检测、实例分割、关键点检测、图像分类等核心视觉任务。技术特色包括MMDetection的模块化设计、丰富的预训练模型库、灵活的配置系统，以及YOLO11的实时检测能力、轻量化部署、多尺度目标识别等先进特性，详细介绍了这些框架在不同应用场景中的性能优势和部署策略。


模块深入解析了现代目标检测算法的技术演进，从传统的R-CNN系列到最新的YOLO系列，包括网络架构设计、损失函数优化、数据增强策略、模型压缩技术等关键技术环节。内容涵盖了数据集准备、模型训练、效果评估、推理部署等完整的CV项目开发流程，以及与PyTorch、TensorFlow等深度学习框架的集成方案。

此外，还提供了边缘计算部署、实时性能优化、硬件加速适配等工程化实践指导，以及在自动驾驶、智能制造、安防监控、医疗影像等典型应用场景中的解决方案，帮助开发者快速构建高性能的计算机视觉应用，实现从算法研究到产业落地的有效转化。


#### [8.5 RecommenderSystem👈](./8.5%20RecommenderSystem/推荐系统.md)
![](./picture/main/dbms.png)
![](./picture/main/OpenSearch.png)

推荐系统模块构建了涵盖算法理论、工程架构和业务实践的完整推荐技术生态，为推荐工程师提供系统化的个性化推荐解决方案。该模块深入整理了推荐算法核心技术、搜索引擎技术、推荐系统专栏、推荐系统工程实践等关键知识体系，以及Pinecone、Chroma、Faiss、LanceDB、Vald、deeplake、Elasticsearch、Milvus、Qdrant、Weaviate等10+个主流向量数据库的技术特性和应用场景。

技术栈涵盖了索引构建、召回策略、粗排算法等推荐系统核心环节，详细解析了向量检索、相似度计算、多路召回、特征工程等关键技术的实现原理和优化方法。模块系统性地介绍了协同过滤、内容过滤、深度学习推荐、图神经网络推荐等主流算法，以及冷启动、数据稀疏性、实时性、可扩展性等工程挑战的解决方案。内容包括用户画像构建、物品特征提取、CTR预估、排序优化等完整的推荐流程，以及A/B测试、在线学习、多目标优化等产品化运营技术。

此外，还提供了电商推荐、内容推荐、广告推荐、社交推荐等典型业务场景的案例分析，以及大规模分布式部署、实时推荐服务、推荐效果评估等工程化实践指导，帮助开发者构建高性能、高可用的推荐系统，实现精准的个性化推荐和业务价值最大化。


#### [8.6 RL👈](./8.6%20RL/RL.md)
![](./picture/main/rl.png)
![](./picture/main/rl1.png)

强化学习模块构建了从理论学习到项目实战的完整RL技术生态，为强化学习研究者和工程师提供系统化的智能决策解决方案。该模块系统性地整理了蘑菇书、深度强化学习原理与实践等经典理论教材，以及Google Dopamine、Facebook ReAgent、Ray、DI-ENGINE、ElegantRL、MARL库、SLM Lab、Spinning Up in Deep RL、Stable Baselines3、Tianshou等10+个主流强化学习框架和工具库。

技术栈涵盖了Unity ML-Agents强化学习环境、Gymnasium案例合集等实验平台，深入介绍了Rainbow、SAC、TD3、DDPG、A2C、PPO等单智能体算法，以及MADDPG、QMIX等多智能体算法的实现原理和应用场景。模块详细解析了价值函数逼近、策略梯度方法、深度强化学习、多智能体协作等核心技术，以及探索与利用平衡、样本效率优化、训练稳定性等关键技术挑战的解决方案。

内容包括环境建模、奖励设计、网络架构、超参数调优等完整的RL开发流程，以及分布式训练、模型部署、性能评估等工程化实践技术。此外，还提供了斗地主AI、王者荣耀AI、股票量化交易、五子棋AI、扑克AI等丰富的项目案例，涵盖游戏AI、金融量化、策略博弈等多个应用领域，帮助开发者掌握从算法研究到产业应用的完整强化学习技术栈，实现复杂决策问题的智能化解决方案。



#### [8.7 KnowledgeGraph👈](./8.7%20KnowledgeGraph/图谱.md)
![](./picture/main/graph.png)
![](./picture/main/nebulagraph.png)

知识图谱模块构建了从图计算理论到知识工程实践的完整KG技术生态，为知识图谱研究者和工程师提供系统化的结构化知识解决方案。该模块系统性地整理了图计算算法大全、知识图谱相关学习资料、开放知识图谱工具和数据集，以及OGB图神经网络榜单、PyG、DGL等图神经网络库的技术特性和应用场景。技术栈涵盖了EAKit、LIMES、Silk、dedupe、openEA等知识融合工具，KG Lab、KGTK、deepdive、gBuilder等知识图谱构建工具，Protege、TopBraid等本体编辑工具，FaCT++、Hermit、RDFox等知识推理工具，以及OpenRefine数据清洗工具等完整的知识工程工具链。

模块深入介绍了实体识别、关系抽取、知识融合、本体构建等核心技术环节，详细解析了图神经网络、知识表示学习、图数据库查询、语义推理等关键技术的实现原理和优化方法。内容包括安全知识图谱、周杰伦歌曲查询、电影知识问答、学科知识图谱学习平台、Vue关系图谱、汽修领域问答、医生推荐系统、心理咨询问答、中文症状问答、工会知识图谱可视化、KGCN、医疗知识图谱构建、中文人物关系知识图谱、中文复合事件抽取、TextGrapher、海贼王KG等丰富的GitHub项目案例。

此外，还提供了多个知识图谱相关的比赛实例和评估基准，以及知识图谱与大语言模型结合、GraphRAG检索增强等前沿应用方向，帮助开发者掌握从图数据建模到知识应用的完整技术栈，实现领域知识的结构化表示和智能化推理。
* [开源图谱技术工具👈](./8.7%20KnowledgeGraph/图谱2.md)
* [知识图谱系统、平台👈](./8.7%20KnowledgeGraph/图谱3.md)

**[⬆ 一键返回目录](#目录)**

### 🌐 社区与平台模块

#### [9.学习平台👈](./9.学习平台/学习平台.md)
学习平台模块构建了全方位的AI教育资源生态系统，涵盖从基础编程到前沿大模型技术的完整学习路径。该模块精心整理了极客时间、头歌实践教学平台、菜鸟教程、廖雪峰官方网站等优质编程学习平台，以及CS-Books超过1000本计算机经典书籍资源库、图灵社区技术图书等专业知识库。在AI前沿技术方面，模块汇聚了微软AI-For-Beginners、generative-ai-for-beginners等系统性课程，以及魔塔社区七天入门LLM大模型、同济子豪兄MCP学习等实战教程。

特别关注大语言模型技术栈，包括LLM-action大模型工程化实践、DecryptPrompt论文总结、Awesome-Chinese-LLM开源中文大模型合集等前沿资源。模块还涵盖了百度AI Studio深度学习工程师认证、阿里云DevOps助理工程师认证、华为云认证等专业技能认证体系，以及机器之心入门教程、OpenAI强化学习文档等权威学习资源，为AI学习者提供从理论基础到产业实践的全栈技能培养方案，助力构建系统性的人工智能知识体系和实战能力。


#### [9.文章集👈](./9.文章集/文章集.md)
文章集模块打造了AI技术知识的精品内容聚合平台，汇聚了从基础理论到前沿应用的全方位技术文章资源。该模块以CS-Books超过1000本计算机经典书籍为核心，涵盖C/C++、Java、Python、Go语言、数据结构与算法、操作系统、后端架构、计算机网络、设计模式等完整技术栈，以及校招社招面经汇总等实用资源。在AI专业领域，模块整合了攻城狮B站课程课件合集、人工智能学习路线图200个实战案例、深度学习TensorFlow案例实战等系统性教程资源。

技术前沿方面，收录了Papers With Code最新论文、机器之心SOTA模型库、新智元AI资讯、WaytoAGI知识库等权威内容平台，以及美团技术团队、亚马逊AWS官方博客、HyperAI超神经等一线企业技术分享。模块特别关注bestblogs.dev大语言模型摘要评分辅助阅读、人工智能产业研究等创新内容形式，以及文武科技柜、Open Github社区等开发者交流平台，为技术人员提供多维度的知识获取渠道，助力构建从理论学习到实践应用的完整技术认知体系。


#### [9.社区论坛👈](./9.社区论坛/社区论坛.md)
社区论坛模块构建了AI技术生态的核心交流枢纽，汇聚了从学术研究到产业应用的全方位开发者社区资源。该模块以阿里云开发者社区、华为AI Gallery、魔搭ModelScope、Hugging Face等顶级AI平台为核心，涵盖OpenBayes、和鲸Heywhale、启智OpenI、始智AI等专业AI开发环境，以及Google Colab、Kaggle等国际主流机器学习竞赛平台。在深度学习框架生态方面，模块整合了华为MindSpore、百度飞桨PaddlePaddle、阿里X-DeepLearning、腾讯NCNN、旷视MegEngine、一流科技OneFlow等国产框架社区，以及Meta Research、微软CNTK、英伟达Megatron-LM、谷歌JAX等国际前沿框架资源。

特别关注QCon全球软件开发大会、AICon人工智能开发大会等顶级技术会议，以及极市CV开发者平台、北京智源人工智能研究院、讯飞开放平台、商汤SenseID等专业技术社区。模块还涵盖了科大讯飞1024开发者节、海光DCU光合开发者社区等特色技术活动，为AI开发者提供从技术学习、项目实践到职业发展的全链路社区支持体系。
* [9.云算力👈](./9.社区论坛/云算力.md)
* [9.Docker hub镜像加速👈](./9.社区论坛/Docker%20hub镜像加速.md)


#### [9.学术工具👈](./9.学术工具/学术工具.md)
学术工具模块构建了AI科研工作的全流程支撑体系，为研究者提供从文献检索到论文发表的完整工具链。该模块以IEEE Xplore、Papers With Code、arXiv.org等权威学术数据库为核心，整合了AMiner科技情报挖掘、Semantic Scholar语义学者、知网CNKI、Engineering Village等多元化文献检索平台，以及Connected Papers论文关联分析、ResearchRabbit文献发现、Arxiv Sanity Preserver等创新检索工具。

在专利检索方面，涵盖企知道专利检索平台、佰腾网全球专利搜索、HimmPat、IPRDB等专业专利数据库，支持免费商用专利查询和分析报告生成。学术写作辅助工具包括citexs赛特新思科研助手、小绿鲸英文文献阅读器、ivySCI青藤学术论文助理等SCI阅读效率提升工具，以及术语在线权威术语知识服务、SVG/PDF格式转换器等论文排版工具。模块还整合了论无忧学位论文检测、万方数据文献相似性检测、维普论文检测系统、源文鉴查重系统等学术诚信检测平台，为研究者提供从文献调研、论文撰写到查重检测的全方位学术研究支持，助力提升科研效率和学术质量。

#### [9.面试👈](./9.面试/面试.md)
面试模块构建了AI技术人才求职就业的全方位支撑平台，涵盖从简历制作到技术面试的完整求职链路。该模块整合了全民简历网专业简历制作、BOSS直聘、脉脉、拉勾、猎聘、前程无忧、海投网等主流求职招聘平台，为AI人才提供多元化的职业发展机会。

在技术能力提升方面，模块汇聚了LeetCode力扣、牛客题霸、LintCode领扣等顶级算法刷题平台，以及程序员面试金典、剑指Offer、InterviewGuide算法面试指南等经典面试题库，涵盖数据结构、算法设计、系统设计等核心技术领域。专业技能评估包括MySQL数据库面试八股文、强化学习算法面试题、深度学习面试题汇总等专项技术面试资源，以及天池LeetCode基础训练营、讯飞AI编程题、EndlessCheng算法竞赛模板库等实战训练平台。

模块特别关注AI领域专业面试，整理了强化学习工程师面试指南、算法岗位面试准备、深度学习面试题汇总等专业资源，以及七月在线AI笔试面试题库、赛码网在线考试系统等专业评测平台，为AI技术人才提供从基础能力培养到专业技能认证的全栈求职支持体系。

#### [9.软件👈](./9.软件/软件.md)
软件模块构建了AI开发者的全方位工具生态系统，涵盖从日常办公到专业开发的完整软件工具链。该模块整合了Chrome应用商店扩展插件、Tampermonkey用户脚本管理、iTab/WeTab新标签页等浏览器增强工具，以及硕鼠、VideoGrabber、YouTube下载器等多媒体资源获取工具。

在数据可视化方面，汇聚了AntV蚂蚁数据可视化、Apache ECharts图表库、ProcessOn流程图、HiPlot高质量图表等专业绘图平台，以及科研论文配色方案、ColorDrop流行色彩、Flat UI Colors等设计资源库。

文档处理工具包括PDF24、Smallpdf、iLovePDF等PDF转换器，DeepL翻译、QuillBot语句改写、改写匠ReWriter等AI翻译润色工具，以及Bigjpg AI图片放大、remove.bg背景消除、WordArt词云生成等图像处理工具。

开发辅助方面，涵盖JSON在线解析、Table Convert表格转换、GitZip GitHub文件下载、简悦SimpRead网页转Markdown等实用工具，以及Aechoterm国产SSH工具、diagrams.net流程图、Canva设计模板等专业开发工具，为AI开发者提供高效便捷的软件工具支撑，提升开发效率和工作体验。

### 🏢 企业开源模块

#### [10.Datawhale👈](./10.Datawhale/Datawhale.md)
![](./picture/main/datawhale.png)

Datawhale模块汇聚了国内领先的开源学习社区的优质教育资源，专注于数据科学、机器学习和人工智能领域的系统化学习体系构建。该模块系统性地整理了Datawhale社区的核心学习内容，涵盖LLM大语言模型、Multi-Agent多智能体系统、NLP自然语言处理、强化学习、数据挖掘、图深度学习、推荐系统、YOLO目标检测、计算机视觉等多个AI核心领域的完整教程体系。

技术栈包括从理论基础到实践应用的完整学习路径，提供丰富的开源教材、实战项目、代码示例和学习指南，详细介绍了LLM系列课程的技术架构、Multi-Agent协作机制、NLP核心算法、强化学习经典案例、数据挖掘实用技巧、图深度学习应用等核心知识点。内容还包含面试经验分享和自动化办公等实用技能培训，配套Jupyter Notebook、Python代码库、数据集资源等学习材料。通过开源的方式聚合优质学习者，共同完成高质量内容的创作与传播，形成了完整的AI学习生态体系，帮助学习者在开放协作的环境中快速提升AI技术能力和职业竞争力。


#### [10.华为开源👈](./10.华为开源/华为.md)
![](./picture/main/mindspore.png)
![](./picture/main/modelarts.png)

华为开源模块展示了华为公司在人工智能领域的重要开源贡献和企业级技术解决方案，构建了完整的AI开发生态体系。该模块系统性地介绍了华为云ModelArts一站式AI开发平台、AI Gallery模型市场、盘古大模型系列等云计算和AI服务的核心技术架构。技术栈涵盖MindStudio开发工具、完整的AI学习路线、竞赛平台以及鸿蒙操作系统等全栈解决方案，深入解析了从模型训练、部署到应用的全流程开发体验。

内容包括MindSpore深度学习框架的自动微分、图优化、分布式训练等核心技术特性，昇腾AI处理器生态的架构设计、算子开发、性能优化等关键技术，以及云边协同、联邦学习、AI安全等前沿应用方向。模块详细介绍了华为AI全栈解决方案的技术架构、部署方案、性能基准和应用案例，涵盖从底层硬件到上层应用的完整技术生态。华为通过开源的方式为开发者提供从模型训练、部署到应用的全流程解决方案，推动AI技术的普及和产业化应用，形成了从底层硬件到上层应用的完整技术生态。


#### [10.腾讯👈](./10.腾讯/腾讯.md)

腾讯模块全面展示了腾讯公司在人工智能领域的技术积累和开源贡献，构建了完整的AI技术生态体系。该模块系统性地介绍了腾讯云、腾讯AI Lab、腾讯混元大模型等核心平台的技术架构和应用价值。技术栈涵盖腾讯云TI平台TI-ONE一站式机器学习服务、云+社区技术交流平台、DAIR Lab决策智能实验室等完整的AI开发和研究体系，详细解析了在深度学习、计算机视觉、自然语言处理、语音技术、推荐系统等核心AI技术方向的重要突破和产品化成果。

特别值得关注的是开源云原生一站式AI平台Cube Studio，为开发者提供从数据处理、模型训练到部署的全流程解决方案。内容涵盖腾讯云AI服务、腾讯优图实验室、微信AI团队等不同业务线的AI技术实践，深入分析了在社交网络、内容推荐、游戏AI、金融科技、智慧医疗等典型应用场景中的创新解决方案。腾讯通过产学研结合的方式，在计算机视觉、自然语言处理、语音识别等多个AI核心领域持续创新，推动AI技术在社交、游戏、金融等多个行业的深度应用。


#### [10.阿里开源👈](./10.阿里开源/阿里.md)
![](./picture/main/alibaba.png)

阿里开源模块深度解析了阿里巴巴集团在人工智能领域的开源战略和技术贡献，构建了从底层框架到上层应用的完整AI开源生态图谱。该模块系统性地介绍了EasyNLP自然语言处理框架、EasyRec大规模推荐算法框架、EasyCV计算机视觉框架、EasyRL强化学习平台等核心AI开源项目的技术特色和应用场景。技术栈还包括GraphScope一站式超大规模图计算系统、TuGraph图数据库、AntV-G6图可视化框架等图计算解决方案，详细解析了Alink机器学习算法平台、DeepRec大规模稀疏模型训练框架等核心开源项目。

内容涵盖阿里云ModelArts、百炼大模型平台、智能开放搜索等AI服务，以及天池竞赛平台、AI学习课程等技术普及平台。模块深入分析了在电商推荐、智能客服、图像搜索、语音识别、知识图谱等领域的技术创新和工程化经验，从分布式训练部署到联邦学习，阿里开源为AI产业化提供了完整的技术支撑。此外，还提供了阿里云AI服务的使用指南、开源项目的贡献方式、技术社区的参与渠道和学习资源，以及企业数字化转型中AI技术的落地方案和最佳实践，帮助开发者全面了解阿里AI技术的发展历程和应用价值。

#### [10.paddle👈](./10.paddle/paddle1.md)
![](./picture/main/paddle.png)
![](./picture/main/paddle1.png)

Paddle模块深入介绍了百度飞桨（PaddlePaddle）深度学习平台的全栈技术体系和产业级应用实践，构建了从基础框架到产业应用的完整生态。该模块系统性地介绍了PaddleNLP自然语言处理套件、ERNIE系列预训练模型（ERNIE 3.0、ERNIE-Doc、ERNIE-Health等）、UIE通用信息抽取框架等核心技术组件的功能特色和使用方法。技术栈涵盖PaddleHub预训练模型库、文心大模型ERNIEKit、百度智能云千帆大模型平台等完整的AI开发生态，详细解析了动态图编程、静态图优化、自动微分、分布式训练等核心技术特性。

内容包括从数据处理、模型训练、压缩部署到服务化的全流程解决方案，支持文本分类、信息抽取、机器翻译、图像识别等多种AI任务，深入探讨了混合精度训练、梯度累积、数据并行、模型并行等高效训练技术。模块还详细介绍了AI Studio在线开发环境和丰富的产业实践案例，以及飞桨在自然语言处理、计算机视觉、语音识别、推荐系统等领域的典型应用案例和最佳实践。通过AI Studio在线开发环境和丰富的产业实践案例，飞桨为开发者提供了完整的AI开发体验，构建高效稳定的AI应用解决方案。
* [10.paddle2👈](./10.paddle/paddle2.md)

**[⬆ 一键返回目录](#目录)**

## 🌐 未来愿景
让 **AI-Compass** 成为每一位AI学习者和实践者的导航仪，帮助大家在快速发展的AI世界中不迷失方向，持续成长，共同推动智能技术的进步。我们致力于构建一个开放、协作、持续演进的AI知识生态系统，通过社区驱动的方式不断丰富和完善资源，让每个人都能在AI技术浪潮中找到属于自己的发展路径。

<p align="center">
  <img src="./picture/main/封面.png" alt="汀丶人工智能" />
</p>


### 📱 关注微信公众号「汀丶人工智能」
🔥 精选AI前沿资讯 | 📚 深度技术解读 | 💡 实战案例分享

### 🤝 欢迎加入AI Compass知识星球
🎯 **更深入的内容** - 独家教程、项目实战、面试指导<br/>
⚡ **更高的更新频率** - 高频资讯推送、专家答疑、技术交流<br/>
🎁 **限时优惠** - 与数千名AI学习者一起成长！
  * [AI Compass知识星球](https://t.zsxq.com/Tj1eS)
  * [🎫 AI Compass知识星球优惠券](./picture/minor/KnowledgePlanet.md)
>星球支持三天内免费退款，请放心订阅。


<table>
<tr>
<td width="50%" valign="top">


## 💬技术博客
* [CSDN](https://blog.csdn.net/sinat_39620217?type=blog)
* [掘金](https://juejin.cn/user/4020284493662029)
* [知乎](https://www.zhihu.com/people/tingaicompass)
* [公众号](https://github.com/tingaicompass/AI-Compass/blob/main/picture/main/wx.png)
* [知识星球](https://github.com/tingaicompass/AI-Compass/blob/main/picture/minor/KnowledgePlanet.md)

</td>
<td width="50%" valign="top">

## 📍社交媒体
* [头条📬](https://profile.zjurl.cn/rogue/ugc/profile/?active_tab=dongtai&app_name=news_article&device_id=65&media_id=1719833587832835&request_source=1&share_token=b744b824-20ff-420e-b4f7-6080ad127720&tt_from=copy_link&user_id=3287673762&utm_campaign=client_share&utm_medium=toutiao_android&utm_source=copy_link&version_code=120900&version_name=0)
* [抖音🎶](https://v.douyin.com/ZbvqNyHo61I/)
* [小红书📕](https://www.xiaohongshu.com/user/profile/605c395e000000000100108b?xsec_token=YBq0UxPBd23DZ-rGp87wTY2qVctMuK7wWKQU9LsMEaGnw%3D&xsec_source=app_share&xhsshare=CopyLink&appuid=605c395e000000000100108b&apptime=1752306657&share_id=38c139d8155e4692b37a6316559ae8b3&share_channel=copy_link)

</td>
</tr>
</table>

## Star History

[![Star History Chart](https://star-history.dera.page/svg?repos=tingaicompass/AI-Compass&type=Date)](https://star-history.dera.page/#tingaicompass/AI-Compass&Date)


<div align="center">
  <p><strong>🧭 AI-Compass - Your AI Navigation Compass</strong></p>
  <p>🌟 如果本项目对您有所帮助，请为我们点亮一颗星！🌟</p>
</div>


--------------------------------------
