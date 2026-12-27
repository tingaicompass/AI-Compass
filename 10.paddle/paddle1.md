
# paddle


百度文心大模型、百度智能云千帆AppBuilder、对话式AI平台（AI PaaS）以及飞桨（PaddlePaddle）共同构成了百度AI生态的核心。文心大模型是百度自主研发的产业级知识增强大模型，支持多模态能力；千帆AppBuilder是一站式AI原生应用开发工作台，旨在降低AI应用开发门槛；AI PaaS是基于文心大模型和ERNIE Bot的对话式AI开发平台；飞桨是百度自主研发的产业级深度学习平台。这些平台旨在赋能企业和开发者，加速AI技术创新与应用落地。


Paddle模块深入介绍了百度飞桨（PaddlePaddle）深度学习平台的全栈技术体系和产业级应用实践，构建了从基础框架到产业应用的完整生态。该模块系统性地介绍了PaddleNLP自然语言处理套件、ERNIE系列预训练模型（ERNIE 3.0、ERNIE-Doc、ERNIE-Health等）、UIE通用信息抽取框架等核心技术组件的功能特色和使用方法。技术栈涵盖PaddleHub预训练模型库、文心大模型ERNIEKit、百度智能云千帆大模型平台等完整的AI开发生态，详细解析了动态图编程、静态图优化、自动微分、分布式训练等核心技术特性。内容包括从数据处理、模型训练、压缩部署到服务化的全流程解决方案，支持文本分类、信息抽取、机器翻译、图像识别等多种AI任务，深入探讨了混合精度训练、梯度累积、数据并行、模型并行等高效训练技术。

模块还详细介绍了AI Studio在线开发环境和丰富的产业实践案例，以及飞桨在自然语言处理、计算机视觉、语音识别、推荐系统等领域的典型应用案例和最佳实践。通过AI Studio在线开发环境和丰富的产业实践案例，飞桨为开发者提供了完整的AI开发体验，构建高效稳定的AI应用解决方案。

- [百度智能云千帆大模型](https://cloud.baidu.com/product/wenxinworkshop?track=ai)
- [百度智能云千帆AppBuilder](https://appbuilder.cloud.baidu.com/)
- [百度智能云控制台-千帆](https://console.bce.baidu.com/ai_apaas/dialogHome)
- [百度AI开放平台-全球领先的人工智能服务平台](https://ai.baidu.com/)
- [飞桨PaddlePaddle-官网](https://www.paddlepaddle.org.cn/)
- [飞桨模型套件产品全景](https://www.paddlepaddle.org.cn/overview)
- [教程原理：产业级实践深度学习](https://www.paddlepaddle.org.cn/tutorials/projectdetail/3949104)


## 目录

1. 0.百度客户案例(落地应用)
2. NLP课程：范例库
3. 0.paddle各领域面试宝典
4. 1.1 paddleNLP模型库
5. ERNIE模型
6. 1.2 paddle API(蒸馏，数据增强等)
7. 2. ERNIE
8. 2.1 ERNIE-Tiny
9. 2.2 ERNIE-Doc
10. 2.0 ERNIEKIT-文心模型
11. 2.3 Ernie工具提效(网格搜索、数据增强)
12. 3. UIE
13. 3.1 text to knowledge解语
14. 分词
15. 4.Paddlehub
16. 5.数据集（千言、百度）
17. 5.1 基准数据集【clue、glue】
18. 6.智能标注
19. Label Studio
20. 飞桨标注文档（分类、信息抽取）
21. PaddleLabel飞桨智能标注(图像)
22. doccona标注
23. 7.百度智能云-AI开发平台 BML
24. BML-IDE
25. 云上飞桨（PaddleCloud）
26. 8.VisualDL
27. [PaddleOCR – 面向大模型时代的全局文档解析与多语种通用 OCR 开源引擎](#curated-2026-paddle1-paddleocr)
28. [Unlimited-OCR – 以稀疏参考滑窗注意力突破百页级超长文档解析的多模态大模型](#curated-2026-paddle1-unlimited-ocr)
29. [PaddlePaddle（飞桨核心框架） – 动静统一、训推一体与多芯适配的产业级开源深度学习核心框架](#curated-2026-paddle1-paddlepaddle)
30. [PaddleFormers – 兼容 Hugging Face 接口体验的高性能大模型与视觉语言模型训练库](#curated-2026-paddle1-paddleformers)
31. [PaddleSpeech – 覆盖流式语音识别、语音合成与音频理解的飞桨一站式开源语音套件](#curated-2026-paddle1-paddlespeech)
32. [PaddleX – 整合 200+ 飞桨模型与 33 条产线的多硬件低代码全流程开发工具](#curated-2026-paddle1-paddlex)
33. [Unlimited-SVG – 仅 0.5B 激活参数即可将任意图像精准重绘为可编辑 SVG 的多模态模型](#curated-2026-paddle1-unlimited-svg)
34. [ERNIE-Image – 擅长长文本渲染与结构化版式生成的 8B 单流 DiT 文生图开源大模型](#curated-2026-paddle1-ernie-image)
35. [PaddleDetection – 覆盖目标检测、实例分割、多目标跟踪与关键点识别的飞桨端到端视觉检测套件](#curated-2026-paddle1-paddledetection)
36. [PaddleSeg – 内置 45+ 算法覆盖语义分割、全景分割、交互分割与抠图的飞桨图像分割套件](#curated-2026-paddle1-paddleseg)
37. [PaddleClas – 涵盖产业骨干网络、PP-ShiTuV2 图像识别与实用分类模型的飞桨视觉识别套件](#curated-2026-paddle1-paddleclas)
38. [PARL（飞桨强化学习框架） – 支持千核 CPU 与多卡 GPU 高并发采样的飞桨分布式强化学习框架与算法库](#curated-2026-paddle1-parl)
39. [PaddleHelix（螺旋桨生物计算） – 覆盖全原子生物分子结构预测（HelixFold3）与药物研发的飞桨生物计算工具集](#curated-2026-paddle1-paddlehelix)
40. [PaddleMIX – 融合多模态理解大模型、PPDiffusers 扩散生成与 Fast-Diffusers 加速的飞桨多模态套件](#curated-2026-paddle1-paddlemix)
41. [PaddleYOLO – 一站式汇聚 PP-YOLOE+、RT-DETR 与全系列 YOLO 检测模型的飞桨专用模型库](#curated-2026-paddle1-paddleyolo)
42. [PaddleTS – 覆盖预测、异常检测、分类与自动调优的飞桨深度时间序列建模 Python 工具库](#curated-2026-paddle1-paddlets)

# 0.百度客户案例(落地应用)

#### 简介
飞桨（PaddlePaddle）是百度开发的开源深度学习平台，旨在帮助开发者轻松构建、训练和部署深度学习模型。它源于产业实践，提供易用、高效、灵活、可扩展的深度学习框架。飞桨AI Studio星河社区则是面向AI学习者的人工智能学习与实训社区，集成了丰富的AI课程、大模型社区、模型应用、深度学习样例项目、数据集以及云端算力资源，并提供各类竞赛活动。百度AI开放平台则在此基础上提供全球领先的各项人工智能技术和解决方案，构建AI生态系统。

#### 核心功能
*   **深度学习模型开发与部署：** 提供完整的深度学习模型从构建、训练到部署的流程支持，包括API调用和快速上手教程。
*   **AI学习与实训：** AI Studio星河社区提供免费AI课程、大模型社区、深度学习项目、数据集、GPU算力及竞赛平台。
*   **AI技术开放能力：** 百度AI开放平台提供语音、图像、自然语言处理（NLP）等多项AI能力，并开放对话式人工智能系统和智能驾驶系统生态。
*   **产业实践案例库：** 飞桨提供丰富的行业实践案例，涵盖交通、能源、金融、通信、互联网、零售、教育等多个领域，展示AI在实际场景中的应用。
*   **企业级AI解决方案：** 针对企业需求，提供定制化的AI解决方案和客户服务，例如人脸实名认证、智能创作平台、数字人平台等。

#### 技术原理
飞桨作为一个深度学习框架，其技术原理基于并行分布式深度学习（PArallel Distributed Deep LEarning）。它支持大规模模型训练，通过优化算法、并行计算和分布式架构，提升模型训练效率和性能。平台集成了多种深度学习算法和预训练模型，并提供灵活的API接口供开发者进行模型定制和优化。AI Studio提供云端GPU算力支持，使得复杂的深度学习计算得以高效执行。百度AI开放平台的技术基础则涵盖了先进的语音识别、图像识别、自然语言处理等AI核心技术，这些技术通过大数据训练和深度神经网络模型实现，并可通过API接口或SaaS服务形式提供给外部用户。

#### 应用场景
*   **AI学习与科研：** AI Studio为AI学习者和研究人员提供学习资源、实训环境和算力，进行理论学习、模型开发和算法验证。
*   **企业级AI解决方案开发：** 开发者可利用飞桨框架和AI开放平台的能力，构建各行业AI应用，如智能客服、图像识别、自然语言处理、人脸识别、智能推荐等。
*   **智能产业升级：** 飞桨的行业实践案例覆盖智能制造、智慧城市、智慧能源、金融风控、交通管理、零售分析等领域，助力传统产业智能化转型。
*   **教育与人才培养：** 作为开源平台和实训社区，飞桨及AI Studio为AI教育和人才培养提供平台和资源支持。
*   **AI能力集成与服务：** 企业和个人可以通过百度AI开放平台集成各项AI能力，快速部署AI服务，提升产品竞争力。


- [飞桨产业实践范例库---各领域项目合集](https://www.paddlepaddle.org.cn/tutorials/projectdetail/4035127)
- [飞桨实践落地项目合集](https://aistudio.baidu.com/aistudio/topic/1000)
- [客户案例、行业应用](https://ai.baidu.com/customer)
- [飞桨产业实践范例库](https://github.com/PaddlePaddle/awesome-DeepLearning/blob/master/Paddle_Industry_Practice_Sample_Library/README.md)

-----------------------------------------------------------

## NLP课程：范例库


#### 简介
百度AI Studio是一个基于百度深度学习平台飞桨（PaddlePaddle）的人工智能学习与实训社区。它提供一站式AI在线教育解决方案，旨在帮助AI学习者、高校师生及开发者进行人工智能知识学习、技能提升和项目实践。平台集成了丰富的AI课程、深度学习样例工程、数据集、云端算力资源及竞赛社区，致力于解决AI教育中老师教学和学生实践的痛点。

#### 核心功能
*   **一站式教学管理系统：** 提供课程教学与在线课程打通、教学效果数据化管理、学生学习进度追踪、考试自动化评审打分等功能，减轻教师工作负担。
*   **云端AI实训环境：** 提供一键即用的云端集成环境，免安装，支持交互式在线编程和代码效果可视化，配备专业Markdown编辑器。
*   **免费算力支持：** 提供免费的CPU/GPU算力资源，支持千人同时并发深度学习模型训练。
*   **丰富教学资源：** 包含深度学习教材、入门及进阶实验（涵盖Python、机器学习、深度学习、CV、NLP等）、教参视频、完整教学PPT等。
*   **课程学习与实践：** 提供视频、源码、文档一体化课程，支持在线学习、项目探索、交流分享，并有新手练习赛和精英算法大赛。
*   **产业实践范例库：** 整合多领域AI典型产业应用案例，如智慧城市、智能制造、智慧金融、泛交通、泛互联网、智慧农业等。

#### 技术原理
*   **深度学习框架：** 平台核心基于百度自主研发的飞桨（PaddlePaddle）深度学习平台。
*   **云计算架构：** 运行于云端，提供强大的计算（CPU/GPU）和存储资源，实现资源的弹性伸缩和便捷访问。
*   **容器化/虚拟化技术：** 支持云端集成免安装的开发环境，用户可直接在浏览器中进行代码编写、训练和调试，实现开箱即用。
*   **交互式编程环境：** 采用Jupyter Notebook或其他类似技术，支持在线交互式代码编写、运行和结果可视化。
*   **自然语言处理 (NLP)：** 课程内容涵盖机器翻译等NLP核心技术和应用。
*   **强化学习：** 包含基于经典强化学习公开课内容的教程，涉及深度强化学习算法。
*   **模型部署与应用：** 支持开发者快速创建和部署AI模型，并应用于实际场景。

#### 应用场景
*   **高校人工智能教育：** 为高校提供AI在线教育解决方案，帮助学校、机构建立线上教学班级，解决教师上课难、学生实践难、教学跟踪难的问题。
*   **AI技能学习与提升：** 个人AI学习者可通过课程、项目和实训提升人工智能相关技能，从零基础入门到掌握主流技术与应用。
*   **科研与项目开发：** 开发者可利用平台提供的算力、数据集和算法进行AI模型研究、开发和部署。
*   **行业AI解决方案实践：** 结合飞桨产业实践范例库，应用于智慧城市、智能制造、智慧金融、泛交通、泛互联网、智慧农业等领域的AI问题解决。
*   **AI竞赛与交流：** 为学生和开发者提供参与AI竞赛、交流学习和分享经验的平台，例如中国大学生计算机设计大赛中的人工智能赛项。
*   **企业内训与人才培养：** 可作为企业进行AI人才培养和技术赋能的平台。


- [PaddleNLP系列落地案例](https://aistudio.baidu.com/aistudio/education/group/info/24902)
- [飞桨产业实践范例库 - 飞桨AI Studio](https://aistudio.baidu.com/aistudio/course/introduce/24994)
- [基于深度学习的自然语言处理 - 飞桨AI Studio](https://aistudio.baidu.com/aistudio/course/introduce/24177)
- [飞桨智慧金融行业系列课程 - 飞桨AI Studio](https://aistudio.baidu.com/aistudio/course/introduce/26849)

------------------------------------------------------------


# 0.paddle各领域面试宝典

- [paddle各领域面试宝典](https://paddlepedia.readthedocs.io/en/latest/tutorials/interview_questions/interview_questions.html#id6)
- [深度学习百科及面试资源 — PaddleEdu documentation](https://paddlepedia.readthedocs.io/en/latest/index.html)
- [深度学习500问，以问答形式对常用的概率知识、线性代数、机器学习、深度学习、计算机视觉等热点问题进行阐述，以帮助自己及有需要的读者。 全书分为18个章节，50余万字。由于水平有限，书中不妥之处恳请广大读者批评指正。 未完待续............ 如有意合作，联系scutjy2015@163.com 版权所有，违权必究 Tan 2018.06](https://github.com/scutan90/DeepLearning-500-questions)
- [PaddlePaddle深度学习入门课、资深课、特色课、学术案例、产业实践案例、深度学习知识百科及面试题库The course, case and knowledge of Deep Learning and AI](https://github.com/PaddlePaddle/awesome-DeepLearning)
- [d2l-ai/d2l-zh: 《动手学深度学习》：面向中文读者、能运行、可讨论。中英文版被60多个国家的400多所大学用于教学。](https://github.com/d2l-ai/d2l-zh)
- [《动手学深度学习》 — 动手学深度学习 2.0.0 documentation](https://zh.d2l.ai/index.html)
- [安装 — 动手学深度学习 2.0.0 documentation](https://zh.d2l.ai/chapter_installation/index.html)
- [飞桨版本《动手学深度学习》](https://github.com/PaddlePaddle/awesome-DeepLearning/blob/master/Dive-into-DL-paddlepaddle/README.md)
- [book:『飞桨』深度学习框架入门教程）](https://github.com/PaddlePaddle/book/tree/develop)
- [《动手学深度学习》：面向中文读者、能运行、可讨论。中英文版被60多个国家的400多所大学用于教学。](https://github.com/d2l-ai/d2l-zh/tree/master)


# 1.1 paddleNLP模型库


#### 简介
飞桨（PaddlePaddle）是一个源于产业实践的开源深度学习平台，其模型库（PaddlePaddle Models）提供了涵盖计算机视觉、自然语言处理、语音、推荐、时序等多个领域的丰富高质量模型。PaddleNLP作为飞桨生态中的核心自然语言处理开发套件，专注于大语言模型（LLM）和自然语言处理（NLP）领域，旨在提供高效、易用、性能极致的解决方案，助力开发者实现大模型产业级应用。

#### 核心功能
*   **丰富的模型库与预训练模型：** 飞桨模型库包含官方、社区及前沿研究模型，如PP-Models等。PaddleNLP则内置了包含ERNIE系列、Qwen3系列、DeepSeek系列等在内的强大预训练模型，以及超过100种Transformer模型和60多种预训练词向量。
*   **端到端开发套件：** 提供涵盖模型训练、无损压缩、高性能推理的全流程支持，简化大模型开发。
*   **易用性API：** 通过Taskflow API、Dataset API、Data API、Embedding API和Transformer API，提供友好的文本领域接口，支持中文数据集加载、高效数据预处理、模型加载与使用。
*   **多场景应用示例：** 提供从学术研究到工业应用的NLP实践案例，覆盖基础NLP技术、系统应用及拓展应用。
*   **高性能分布式训练：** 支持在多种硬件上进行高效的大模型分布式训练，并针对超大规模深度神经网络训练进行优化，支持万亿参数规模。
*   **模型部署与优化：** 具备模型压缩（如量化推理FP8、INT8、4-bit）和高性能推理能力，支持发布推理部署镜像，提升部署效率。

#### 技术原理
飞桨框架底层基于深度学习技术，提供一套完整的开发、训练、部署工具链。PaddleNLP在此基础上，主要采用Transformer架构及其变体，如BERT、ERNIE、BART、ALBERT等，实现对自然语言的深度理解和生成。
*   **预训练与微调：** 利用大规模语料进行无监督预训练，学习通用的语言表示，再针对特定任务进行有监督微调。
*   **知识增强：** ERNIE系列模型通过知识集成（Knowledge Integration）提升模型对语义的理解能力。
*   **高效训练策略：** 采用分布式训练、混合精度训练、数据并行、模型并行等技术，支持超大模型的高效训练。
*   **模型压缩技术：** 应用剪枝、量化（如FP8、INT8、4-bit量化）等技术减小模型体积，加速推理速度。
*   **推理优化：** 结合MTP投机解码等技术，显著提升大模型的推理性能和效率。
*   **统一接口设计：** Transformer API提供统一的模型定义和调用接口，方便不同Transformer模型的切换和使用。

#### 应用场景
*   **自然语言理解（NLU）：** 包括文本分类、情感分析、命名实体识别、问答系统、语义匹配、信息抽取（如PP-UIE通用信息抽取模型）等。
*   **自然语言生成（NLG）：** 文本摘要、机器翻译、对话生成、诗歌生成等。
*   **大语言模型（LLM）开发：** 支持构建、训练和部署各类大语言模型，应用于智能客服、内容创作、代码生成等。
*   **多模态AI：** 拓展至AIGC等跨模态应用。
*   **知识图谱构建与补全：** 例如ACL2021-PAIR研究中通过非结构化文本预测关系事实，助力知识图谱补全。
*   **工业级应用：** 广泛应用于金融、电商、政务、医疗等行业的智能助手、智能推荐、舆情分析等。


- [模型库（图像、自然语言处理、推荐等）](https://www.paddlepaddle.org.cn/modelbase)
- [PaddleNLP:](https://github.com/PaddlePaddle/PaddleNLP)
- [PaddleNLP Examples应用领域项目](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/examples)
- [model_zoo](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/model_zoo)
- [paddlenlp/transformers](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/paddlenlp/transformers)
- [PaddleNLP Transformer预训练模型](https://paddlenlp.readthedocs.io/zh/latest/model_zoo/index.html)
- [!产业级端到端系统范例](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/applications/README.md)
- [0.飞桨产业级开源模型库](https://github.com/paddlepaddle/models)
- [1.官方模型库](https://github.com/PaddlePaddle/models/tree/release/2.3/official)
- [2.飞桨PP系列模型](https://github.com/PaddlePaddle/models/blob/release/2.3/official/PP-Models.md)
- [4.社区模型库：论文复习CV、NLP、推荐等多个领域](https://github.com/PaddlePaddle/models/tree/release/2.3/community)
- [5.Research前沿研究工作模型库](https://github.com/PaddlePaddle/models/tree/release/2.3/research)
- [5..学术模型：Research项目开源](https://github.com/PaddlePaddle/Research/tree/master/NLP/ACL2021-PAIR)
- [5..Research具体码源](https://github.com/PaddlePaddle/Research/blob/master/README.md)
- [ERNIE模型在transformers下名称](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/docs/model_zoo/transformers/ERNIE/contents.rst)

------------------------------------------------------------

## ERNIE模型

- [ERNIE/Research新模型合集](https://github.com/PaddlePaddle/ERNIE/tree/ernie-kit-open-v1.0/Research)
- [多粒度语言知识模型ERNIE-Gram](https://github.com/PaddlePaddle/ERNIE/tree/develop/ernie-gram)
- [语音-语言跨模态模型ERNIE-SAT](https://github.com/PaddlePaddle/ERNIE/tree/repro/ernie-sat)
- [语言与视觉一体的预训练模型 ERNIE-UNIMO](https://github.com/PaddlePaddle/ERNIE/tree/repro/ernie-unimo)
- [ERNIE-UNIMO2语言与视觉一体的预训练模型](https://github.com/PaddlePaddle/Research/tree/master/NLP/UNIMO-2)
- [ERNIE-ViL 2.0 跨模态理解大模型](https://github.com/PaddlePaddle/ERNIE/tree/ernie-kit-open-v1.0/Research/ERNIE-ViL2)
- [多模态ERNIE-ViL 是面向视觉-语言任务的知识增强预训练框架](https://github.com/PaddlePaddle/ERNIE/blob/repro/ernie-vil/README.md)
- [ERNIE-LayoutX文档信息抽取、多模态等](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/model_zoo/ernie-layoutx/README.md)
- [ERNIE-Health 中文医疗预训练模型](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/model_zoo/ernie-health/README.md)
- [ERNIE-GEN （生成摘要，生成问题，多轮对话等）](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/model_zoo/ernie-gen/README.md)
- [ERNIE-M 是百度提出的一种多语言语言模型](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/model_zoo/ernie-m/README.md)
- [TinyBERT蒸馏](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/model_zoo/tinybert/README.md)

------------------------------------------------------------

# 1.2 paddle API(蒸馏，数据增强等)


#### 简介
本总结涵盖了PaddleNLP、JioNLP和OpenWebText2三个开源项目。PaddleNLP是基于飞桨深度学习框架的大语言模型开发套件，旨在高效支持大模型训练、压缩与推理。JioNLP是专注于中文NLP领域的预处理与解析工具包，致力于简化文本操作。OpenWebText2则是一个大型文本语料库，旨在复现OpenAI的WebText数据集，用于训练大型语言模型。

#### 核心功能
*   **PaddleNLP**: 提供大语言模型训练、无损压缩、高性能推理能力；包含丰富的模型库（Model Zoo）和面向NLP任务的API；支持分布式训练、数据增强、模型评估指标和数据准备等功能。
*   **JioNLP**: 专注于中文NLP预处理，包括数据增强（如同音词替换）、文本清洗、时间实体识别、关键词抽取、语义相似度计算；提供多种中文词典加载功能。
*   **OpenWebText2**: 提供一个大规模、高质量的文本语料库，用于语言模型训练和相关NLP任务的数据集支持。

#### 技术原理
*   **PaddleNLP**: 基于PaddlePaddle深度学习框架，利用其高效的分布式训练能力和优化技术，实现LLM的训练、压缩和推理。通过数据增强技术扩展训练数据，运用模型压缩API优化模型大小和推理速度。
*   **JioNLP**: 采用针对中文特点设计的预处理和解析算法，如基于规则或统计的同音词替换、实体识别等，简化中文文本数据的复杂处理过程。
*   **OpenWebText2**: 通过网络爬取（尤其针对Reddit上高赞帖子）构建大规模文本数据集，模仿WebText的构建方式，为训练如GPT-2等大型生成式模型提供高质量、多样化的语料支持。

#### 应用场景
*   **PaddleNLP**: 适用于大语言模型的研究与开发、各种NLP任务（如文本分类、神经搜索、问答系统、生成式AI）的工业级应用部署，以及大模型性能优化。
*   **JioNLP**: 主要应用于中文NLP项目的数据预处理阶段，为后续的模型训练提供清洗、规范化的文本数据；也可用于快速实现中文文本的实体抽取、文本分析等功能。
*   **OpenWebText2**: 主要用于训练大型语言模型（如GPT-2及其衍生模型），进行语言建模、文本生成、机器翻译等研究与开发，为需要大规模高质量文本数据支撑的AI项目提供基础。


- [Data Augmentation API-数据增强](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/docs/dataaug.md)
- [数据增强 说明文档 · dongrixinyu/JioNLP Wiki](https://github.com/dongrixinyu/JioNLP/wiki/%E6%95%B0%E6%8D%AE%E5%A2%9E%E5%BC%BA-%E8%AF%B4%E6%98%8E%E6%96%87%E6%A1%A3#%E5%90%8C%E9%9F%B3%E8%AF%8D%E6%9B%BF%E6%8D%A2)
- [jionlp数据增强 说明文档 · dongrixinyu/JioNLP Wiki](https://github.com/dongrixinyu/JioNLP/wiki/%E6%95%B0%E6%8D%AE%E5%A2%9E%E5%BC%BA-%E8%AF%B4%E6%98%8E%E6%96%87%E6%A1%A3#user-content-%E6%95%B0%E6%8D%AE%E5%A2%9E%E5%BC%BA%E6%96%B9%E6%B3%95%E5%AF%B9%E6%AF%94)
- [PaddleNLP Trainer API](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/docs/trainer.md)
- [PaddleNLP Metrics API（评价指标）](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/docs/metrics.md)
- [PaddleNLP 模型压缩 API](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/docs/compression.md#%E6%A8%A1%E5%9E%8B%E5%8E%8B%E7%BC%A9API%E5%8A%9F%E8%83%BD%E4%BB%8B%E7%BB%8D)
- [PaddleNLP Embedding API](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/docs/model_zoo/embeddings.md)
- [PaddleNLP Data API-Pipeline](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/docs/data.md)
- [PaddleNLP Datasets API-1](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/docs/data_prepare/dataset_list.md)
- [PaddleNLP Datasets API-2](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/docs/datasets.md)
- [ERNIE 中文词表制作](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/model_zoo/ernie-1.0/vocab#2-%E5%85%A8%E5%AD%97%E7%AC%A6%E4%B8%AD%E6%96%87%E8%AF%8D%E8%A1%A8%E5%88%B6%E4%BD%9C)
- [OpenWebText2](https://openwebtext2.readthedocs.io/en/latest/replication/)



# 2. ERNIE


#### 简介
ERNIE（Enhanced Representation through Knowledge Integration）是由百度开发的、基于飞桨（PaddlePaddle）深度学习框架的知识增强语义理解预训练模型家族。它通过持续学习海量数据和知识，不断提升语义理解能力，是面向语言理解与生成、多模态理解与生成等任务的工业级开发套件和模型实现。ERNIE家族包含ERNIE 3.0、ERNIE 4.5等多个版本，并拥有高效的训练和部署能力。

#### 核心功能
*   **多任务预训练与持续学习：** 通过多任务学习和持续学习机制，从大规模数据中不断抽取知识，增强模型的语义表示能力。
*   **语言理解与生成：** 支持广泛的自然语言处理任务，如文本分类、问答、信息抽取、情感分析、神经搜索等。
*   **多模态理解与生成：** 扩展到视觉-语言领域，实现跨模态的理解与交互，例如ERNIE-ViL。
*   **模型轻量化与部署：** 提供模型蒸馏、量化、剪枝等压缩策略，配合PaddleSlim实现模型瘦身，并支持Python推理部署、Triton Serve等高效服务部署方案。
*   **Agent框架支持：** ERNIE Bot Agent作为LLM Agent框架，提供基于ERNIE Bot的Agent能力。
*   **工业级应用支持：** ERNIEKit提供工业级开发工具链，方便模型在实际工业场景中的应用。

#### 技术原理
ERNIE系列模型基于Transformer架构，并引入了知识增强的预训练范式。其主要技术原理包括：
*   **知识集成：** 在预训练阶段融入词汇、语法、实体等不同粒度的知识，通过掩码策略（如结构化掩码）学习知识依赖，提升模型对语义的理解。
*   **持续学习：** 模型采用增量式预训练的方式，持续从新数据和新任务中学习知识，保持模型能力的动态更新和提升。
*   **多任务学习：** 通过在预训练阶段引入多样化的任务目标，使模型能够学习到更通用和鲁棒的语义表示。
*   **模型压缩：** 结合知识蒸馏（Knowledge Distillation）、量化（Quantization）、剪枝（Pruning）和神经网络架构搜索（Neural Architecture Search, NAS）等技术，有效降低模型体积和计算复杂度，同时保持性能。
*   **高效训练与推理：** 依托PaddlePaddle深度学习框架，支持多机多卡分布式训练，以及高性能的推理部署方案，包括支持浮点8（FP8）等数据类型存储和推理。
*   **视觉-语言跨模态学习：** 对于多模态ERNIE模型，通过引入结构化知识，实现图像与文本之间更深层次的语义对齐和理解。

#### 应用场景
*   **智能客服与问答系统：** 用于理解用户意图，提供精准的问答服务。
*   **内容审核与情感分析：** 对文本内容进行分类、情感倾向判断，应用于舆情监控、内容风控等。
*   **智能推荐系统：** 通过理解用户兴趣和内容语义，提供个性化推荐。
*   **搜索引擎：** 提升搜索结果的相关性，实现更精准的神经搜索。
*   **信息抽取与知识图谱构建：** 从非结构化文本中自动抽取实体和关系，用于构建知识图谱或辅助信息管理。
*   **机器翻译与文本摘要：** 用于生成高质量的翻译文本或对长文本进行精炼摘要。
*   **智能写作与内容生成：** 辅助生成文章、广告文案等。
*   **跨模态检索与理解：** 在多模态应用中，如图像描述生成、图文检索等。
*   **企业级AI解决方案：** 作为基础模型，为各类行业应用提供强大的AI能力支撑。


- [ERNIE官网](https://github.com/PaddlePaddle/ERNIE)
- [ERNIE 3.0 轻量级模型](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/model_zoo/ernie-3.0#%E6%A8%A1%E5%9E%8B%E6%95%88%E6%9E%9C)
- [FastDeploy ERNIE 3.0 模型 Python 部署示例](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/model_zoo/ernie-3.0/deploy/python/README.md)
- [ERNIE Slim 数据蒸馏-分类问题](https://github.com/PaddlePaddle/ERNIE/blob/develop/demo/distill/README.md)
- [ERNIE里程碑--2.0](https://github.com/PaddlePaddle/ERNIE/blob/develop/README.zh.md)
- [ERNIE2.0](https://github.com/PaddlePaddle/ERNIE/blob/repro/README.zh.md)
- [TinyERNIE模型压缩教程](https://github.com/PaddlePaddle/PaddleSlim/blob/develop/docs/zh_cn/nlp/ernie_slim_ofa_tutorial.md)
- [数据蒸馏](https://github.com/PaddlePaddle/ERNIE/blob/ernie-kit-open-v1.0/applications/tasks/data_distillation/README.md)

------------------------------------------------------------

## 2.1 ERNIE-Tiny


#### 简介
PaddleNLP是一款基于飞桨深度学习框架的自然语言处理（NLP）与大语言模型（LLM）开发套件，致力于提供高效的大模型训练、无损压缩以及高性能推理能力，旨在助力开发者实现高效的产业级NLP应用。ERNIE Tiny是PaddleNLP模型库中的一个系列，专为提高中文模型的部署效率而设计。SimpleServing则是PaddleNLP中的一个部署工具，用于将预训练模型和Taskflow任务快速服务化。

#### 核心功能
*   **高效训练与推理:** 支持大模型的高效训练、无损压缩以及高性能推理。
*   **多样化NLP任务支持:** 涵盖文本分类、问答系统、信息抽取、文档智能、情感分析等广泛的NLP任务。
*   **轻量化模型系列:** 提供ERNIE Tiny等轻量级中文预训练模型，优化模型体积与推理速度，提升部署效率。
*   **模型服务化部署:** SimpleServing模块支持Taskflow和预训练模型的快速、简易服务化部署。
*   **多卡负载均衡:** SimpleServing具备多卡负载均衡预测能力，提高服务吞吐量和稳定性。

#### 技术原理
*   **飞桨深度学习框架:** 基于百度飞桨PaddlePaddle深度学习框架，利用其优化的计算图、分布式训练和推理部署能力。
*   **预训练-微调范式:** ERNIE Tiny系列模型采用大规模语料进行预训练，学习通用语言表示，并通过针对特定下游任务的微调实现高性能。其“Tiny”特性通常通过模型蒸馏（Knowledge Distillation）、量化（Quantization）、剪枝（Pruning）等模型压缩技术实现。
*   **模型服务化架构:** SimpleServing可能采用HTTP/RPC服务接口，允许通过网络请求调用部署的模型，实现模型与业务逻辑的解耦。支持预训练模型（如Paddle Inference格式）的加载和执行。
*   **并发与负载均衡:** 通过支持多卡部署和负载均衡机制，实现高并发、高吞吐量的推理服务，可能利用线程池或进程池管理请求。
*   **信息抽取算法:** 结合预训练模型和序列标注、关系抽取等算法，从非结构化文本中识别并提取结构化信息。

#### 应用场景
*   **智能客服与问答系统:** 利用ERNIE Tiny系列模型进行语义理解和问答匹配，结合SimpleServing快速部署服务。
*   **文档智能处理:** 自动化地从合同、财报、票据等各类文档中抽取关键信息，如实体识别、关系抽取等。
*   **企业级NLP服务构建:** 为企业内部系统提供文本分类、情感分析、信息检索等API服务。
*   **移动端或边缘设备部署:** ERNIE Tiny的轻量化特性使其适用于资源受限的设备，进行本地推理。
*   **舆情分析与内容审核:** 对海量文本进行情感倾向分析、关键词提取和违规内容识别。
*   **科研与开发:** 为NLP研究者和开发者提供易用、高性能的模型库和部署工具，加速项目落地。


- [ERNIE 3.0 Tiny](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/model_zoo/ernie-tiny)
- [基于PaddleNLP SimpleServing 的服务化部署](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/applications/information_extraction/document/deploy/simple_serving)

------------------------------------------------------------

## 2.2 ERNIE-Doc

- [ERNIEdoc长文本](https://github.com/PaddlePaddle/ERNIE/blob/repro/ernie-doc/README_zh.md#%E4%BF%A1%E6%81%AF%E6%8A%BD%E5%8F%96)
- [ERNIE-Doc长文本处理](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/model_zoo/ernie-doc/README.md)
- [ERNIE-Gen（中文）预训练模型，支持多类主流生成任务](https://github.com/PaddlePaddle/ERNIE/blob/repro/ernie-gen/README.zh.md)
- [ERNIE-Doc！](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/model_zoo/ernie-doc)
- [ERNIE-Doc: A Retrospective Long-Document Modeling Transformer](https://github.com/PaddlePaddle/PaddleNLP/blob/72d9d1ba1ffdea7a49438b42f7a7dddb813296e8/model_zoo/ernie-doc/README.md)

------------------------------------------------------------

# 2.0 ERNIEKIT-文心模型

#### 简介
文心ERNIE（Enhanced Representation through kNowledge IntEgration）是由百度开发的一种基于知识增强的预训练模型系列，旨在通过深度融合海量数据和先验知识来提升语言理解和生成能力。ERNIE系列模型，特别是ERNIE 3.0，提供了通用中文模型，并通过持续的技术优化，在多项中文自然语言处理任务上取得了显著效果。ERNIE Kit是其配套的开发套件，方便用户进行模型的部署和应用。

#### 核心功能
ERNIE系列模型提供强大的自然语言理解和生成能力，核心功能包括：
*   **通用语言理解：** 作为中文通用模型，能处理广泛的中文文本理解任务。
*   **知识增强：** 通过知识集成，提升模型对语义的深度理解和推理能力。
*   **下游任务性能提升：** 在文本分类、情感分析、问答、命名实体识别等多种中文主流下游任务上表现出色。
*   **模型训练与推理：** 提供模型训练、推理、蒸馏等功能，支持模型的高效应用。
*   **部署与集成：** ERNIE Kit提供便捷的部署安装指南，支持模型在不同硬件环境下的运行。

#### 技术原理
ERNIE系列模型采用先进的预训练和优化技术：
*   **字词混合自监督对比学习预训练：** 结合了字（character）和词（word）的语义信息，通过自监督对比学习的方式进行预训练，使得模型能更好地理解中文特有的语义结构。
*   **字词混合数据增强自对抗微调：** 在微调阶段，通过字词混合的数据增强技术和自对抗训练机制，进一步提升模型的鲁棒性和泛化能力。
*   **规模化高效训练基础设施：** 采用创新的异构混合并行（heterogeneous hybrid parallelism）和分层负载均衡（hierarchical load balancing）策略，确保ERNIE模型能够在大规模数据上进行高效且稳定的训练。
*   **模型蒸馏与压缩：** 支持模型蒸馏等技术，以生成更小、更快的模型版本，适用于资源受限的环境。

#### 应用场景
ERNIE系列模型及ERNIE Kit可广泛应用于以下场景：
*   **智能客服与问答系统：** 提升问答的准确性和流畅性。
*   **文本内容分析：** 包括文本分类、情感分析、主题识别、语义相似度匹配等。
*   **信息抽取：** 命名实体识别、关系抽取，用于构建知识图谱。
*   **机器翻译与跨语言理解：** 作为多语言模型的基础。
*   **内容推荐与个性化服务：** 基于用户行为和内容理解进行精准推荐。
*   **教育与研究：** 作为自然语言处理领域的研究工具和教学资源。
*   **智能写作与内容生成：** 用于辅助文章创作、摘要生成等。


- [ERNIE最新算法模型！](https://github.com/PaddlePaddle/ERNIE/blob/ernie-kit-open-v1.0/Research/README.md)
- [文心大模型ERNIEKit旗舰版[重要手册]](https://ai.baidu.com/ai-doc/ERNIE-Ultimate/Okmlrorxy)
- [ERNIE_ERNIE开源开发套件_飞桨](https://www.paddlepaddle.org.cn/paddle/ernie)
- [ERNIEKit开源版](https://wenxin.baidu.com/wenxin/erniekit)
- [文心大模型-产业级知识增强大模型](https://wenxin.baidu.com/)
- [文心大模型文档（文章续写微调精调）](https://wenxin.baidu.com/wenxin/docs#Ol6th102y)

------------------------------------------------------------

# 2.3 Ernie工具提效(网格搜索、数据增强)


#### 简介
ERNIEKit是基于百度飞桨深度学习框架的ERNIE系列预训练模型开发工具套件，旨在提供工业级、资源高效的训练与推理工作流，并兼容多硬件平台。它包含了针对ERNIE系列模型（如ERNIE 4.5）的官方实现，涵盖了语言理解与生成、多模态理解与生成等多个前沿领域。

#### 核心功能
*   **数据预处理工具集**: 提供数据清洗（data_cleaning）、中文分词（wordseg）、数据增强（data_aug）等多种数据处理工具，支持在ERNIE模型训练前对数据进行高效处理和准备。
*   **模型训练与推理**: 支持ERNIE系列预训练模型的训练、微调和推理，提供便捷的模型配置和运行脚本，实现高效的模型部署和应用。
*   **开发与应用支持**: 作为一个开发套件，ERNIEKit旨在帮助开发者快速构建和部署基于ERNIE的自然语言处理应用，例如文本相似度计算、智能问答等。
*   **多任务处理**: 能够处理多种NLP任务，通过提供不同任务的配置示例，简化开发流程。

#### 技术原理
ERNIEKit基于PaddlePaddle深度学习框架，其核心技术原理在于利用ERNIE（Enhanced Representation through kNowledge IntEgration）系列预训练模型进行知识增强的语义理解。这涉及到：
*   **知识图谱融合**: ERNIE模型通过引入知识图谱中的结构化知识，增强了模型对词语、短语语义的理解能力。
*   **持续学习与增量构建**: 部分ERNIE模型（如ERNIE 2.0）采用持续学习和多任务增量构建的方式进行预训练，使其能够学习到更丰富的语义表示。
*   **注意力机制与Transformer架构**: ERNIE系列模型通常基于Transformer架构，并广泛应用自注意力机制，以捕捉文本中长距离的依赖关系和语义信息。
*   **数据驱动与模型优化**: 通过大规模语料库的预训练和多种数据处理技术（如数据增强、数据清洗），提升模型的泛化能力和鲁棒性，并通过优化算法进行模型参数的迭代调整。

#### 应用场景
*   **文本匹配与信息检索**: 可用于实现文本相似度计算，例如智能客服中的问题匹配、新闻推荐系统中的相似新闻检索。
*   **自然语言理解与生成**: 支持各类语言理解任务，如文本分类、情感分析、命名实体识别，以及文本生成任务，如摘要生成、对话系统回复生成。
*   **数据科学与工程**: 为需要进行大规模文本数据处理、分析和模型部署的AI开发者和企业提供数据预处理、模型训练和推理的工具支持。
*   **跨模态理解**: ERNIE系列模型在多模态理解与生成方面也有应用，可扩展到结合视觉和语言信息的任务。


- [编码识别及转换工具](https://github.com/PaddlePaddle/ERNIE/tree/ernie-kit-open-v1.0/applications/tools/data/data_cleaning)
- [分词工具与词表生成工具](https://github.com/PaddlePaddle/ERNIE/tree/ernie-kit-open-v1.0/applications/tools/data/wordseg)
- [交叉验证](https://github.com/PaddlePaddle/ERNIE/tree/ernie-kit-open-v1.0/applications/tools/run_preprocess)
- [数据增强](https://github.com/PaddlePaddle/ERNIE/tree/ernie-kit-open-v1.0/applications/tools/data/data_aug)
- [PaddleNLP 预训练数据流程](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/model_zoo/ernie-1.0/data_tools)
- [据清洗、数据增强、分词](https://github.com/PaddlePaddle/ERNIE/blob/ernie-kit-open-v1.0/applications/tools/README.md)

------------------------------------------------------------

# 3. UIE

#### 简介
PaddleNLP是一款基于飞桨（PaddlePaddle）深度学习框架的自然语言处理（NLP）开发套件。它集成了丰富且强大的模型库，旨在提供易用、高性能的NLP及大语言模型（LLM）解决方案，涵盖从研究到工业应用的广泛NLP任务。

#### 核心功能
*   **丰富的模型库 (Model Zoo)**： 提供包括通用信息抽取（UIE）、Taskflow等在内的多种预训练模型，覆盖文本分类、神经搜索、问答系统、信息抽取、文档智能、情感分析等多种NLP任务。
*   **Taskflow统一API**： 提供统一且便捷的API接口，允许用户轻松调用各种NLP任务模型，实现端到端的推理。
*   **高效训练与推理**： 支持大模型的训练优化、无损压缩以及在多种硬件（如GPU、XPU）上的高性能推理。
*   **通用信息抽取 (UIE)**： 专注于从非结构化文本中抽取实体、关系、事件等结构化信息。

#### 技术原理
PaddleNLP底层基于百度飞桨深度学习框架构建，利用其强大的计算能力和优化机制。其技术核心包括：
*   **预训练大语言模型 (LLM/SLM)**： 基于预训练模型技术，通过海量数据学习通用语言表示，提升下游任务性能。
*   **信息抽取范式 (UIE)**： 采用统一信息抽取技术，将不同类型的抽取任务（如实体识别、关系抽取、事件抽取）统一建模，增强泛化能力。
*   **模型压缩与优化**： 结合量化、剪枝等技术实现模型无损压缩，并针对不同硬件进行推理优化，确保高效部署。
*   **分布式训练能力**： 支持大规模模型的高效分布式训练，以应对日益增长的模型规模和数据量。

#### 应用场景
*   **智能信息处理**： 从新闻、报告、合同等文本中自动抽取关键信息，如人物、组织、时间、地点、事件等。
*   **智能客服与问答系统**： 用于理解用户提问，从知识库中检索相关信息并生成回答。
*   **内容审核与情感分析**： 对UGC（用户生成内容）进行情感倾向判断和内容违规检测。
*   **金融、法律、医疗等垂直领域**： 辅助专业人士快速处理和分析大量文本数据，提高工作效率。
*   **多模态信息处理**： 结合文档智能，处理包含文本和图像的复杂文档，如发票、表格等。


- [Taskflow API](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/docs/model_zoo/taskflow.md)
- [通用信息抽取 UIE(Universal Information Extraction)](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/model_zoo/uie)
- [信息抽取应用最全【文档级、多模态】](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/applications/information_extraction)
- [[Question]: uie 多进程？ · Issue #3472 · PaddlePaddle/PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP/issues/3472)
- [[Question]: 请教下UIE 用 flask部署如何多进程？ · Issue #3464 · PaddlePaddle/PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP/issues/3464)
- [[Question]: 为啥感觉ernie-layout的attention实现方式和论文中写的不一样？ · Issue #3489 · PaddlePaddle/PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP/issues/3489)
- [[Question]: uie，taskflow相关问题 · Issue #3497 · PaddlePaddle/PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP/issues/3497)
- [PaddleNLP server支持多模型同时部署 · Issue #4029 · PaddlePaddle/PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP/issues/4029)

------------------------------------------------------------


# 3.1 text to knowledge解语

#### 简介
PaddleNLP是一个基于飞桨深度学习框架的易用且功能强大的自然语言处理（NLP）开发库，拥有丰富的预训练模型库（Model Zoo），支持从研究到工业应用的广泛NLP任务。它专注于提升开发者在文本领域的开发效率，提供了多场景应用示例和高性能分布式训练能力。

#### 核心功能
*   **文本知识化工具集**: 提供文本到知识的转换能力，包括ERNIE-CTM（中文文本挖掘）、NPTag（名词短语标注）、WordTag（词语标注/信息抽取）和TermTree（术语树构建）等。
*   **预训练语言模型**: 集成ERNIE系列预训练模型，尤其针对中文文本挖掘任务进行了优化。
*   **细粒度知识标注**: NPTag工具能够覆盖所有中文名词性词汇及短语，解决OOV（out-of-vocabulary）问题，并用于构建知识特征。
*   **句法分析**: DDParser用于分析句子中词语的依存关系，支持输出树结构和预测概率。
*   **通用API**: 提供用户友好的文本领域API，如Taskflow（预设任务能力）、Dataset API（数据集加载）、Data API（数据预处理）、Embedding API（词向量）和Transformer API（预训练模型）。

#### 技术原理
PaddleNLP主要基于**深度学习框架PaddlePaddle**。其核心技术原理包括：
*   **Transformer架构**: 多数模型，如ERNIE系列，采用Transformer作为其基础架构，通过自注意力机制捕捉文本中的长距离依赖关系。
*   **知识增强预训练**: ERNIE模型通过集成外部知识和信息（如知识图谱）进行预训练，提升了模型对文本语义和上下文的理解能力。
*   **细粒度标注模型**: 针对中文特点，通过特定模型和算法实现名词短语的细粒度标注，克服词汇表外（OOV）问题。
*   **依存句法分析算法**: DDParser利用深度神经网络（如多层感知机MLP）进行句法分析，通过学习词语间的依存关系来构建句法树。
*   **高性能分布式训练**: 利用PaddlePaddle的特性，支持高效的大模型训练、无损压缩和高性能推理。

#### 应用场景
*   **中文文本挖掘**: 利用ERNIE-CTM进行深度的中文文本分析和信息提取。
*   **知识图谱构建与丰富**: 通过NPTag、WordTag和TermTree等工具，从非结构化文本中抽取实体、关系和事件，构建或完善知识图谱。
*   **自然语言理解（NLU）**: 句法分析（DDParser）为机器理解句子结构和语义提供基础。
*   **智能问答系统**: 支撑对用户问题的语义理解和答案抽取。
*   **信息抽取**: 自动化地从文本中识别和提取关键信息，例如命名实体识别、关系抽取、事件抽取。
*   **文本分析与处理**: 广泛应用于情感分析、文本分类、语义匹配等各种NLP任务中。




- [！PaddleNLP解语（Text to Knowledge）](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/examples/text_to_knowledge)
- [ERNIE-CTM（ERNIE for Chinese Text Mining）](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/examples/text_to_knowledge/ernie-ctm/README.md)
- [解语：NPTag（名词短语标注工具）](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/examples/text_to_knowledge/nptag/README.md)
- [WordTag（中文词类知识标注工具）](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/examples/text_to_knowledge/wordtag/README.md)
- [TermTree（百科知识树）](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/examples/text_to_knowledge/termtree/README.md)
- [WordTag-IE（基于中文词类知识的信息抽取工具）](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/examples/text_to_knowledge/wordtag-ie/README.md)
- [DDParser依存句法分析任务](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/examples/dependency_parsing/ddparser/README.md)
- [解语：ERNIE-CTM（ERNIE for Chinese Text Mining）](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/examples/text_to_knowledge/ernie-ctm)
- [解语：NPTag（名词短语标注工具）](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/examples/text_to_knowledge/nptag)
- [PaddleNLP/examples/text_to_knowledge/nptag at develop · PaddlePaddle/PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP/tree/develop/examples/text_to_knowledge/nptag#%E8%A7%A3%E8%AF%ADnptag%E5%90%8D%E8%AF%8D%E7%9F%AD%E8%AF%AD%E6%A0%87%E6%B3%A8%E5%B7%A5%E5%85%B7)


## 分词

#### 简介
PaddleNLP是一个基于PaddlePaddle深度学习框架的自然语言处理（NLP）开发套件和大型语言模型（LLM）开发套件。它旨在提供用户友好的API、多场景应用示例以及高性能分布式训练能力。百度LAC（Lexical Analysis of Chinese）是百度自然语言处理部研发的一款词法分析工具，主要用于中文文本的词法分析。

#### 核心功能
*   **PaddleNLP**:
    *   支持LLM高效训练、无损压缩和高性能推理。
    *   提供广泛的NLP任务支持，包括文本分类、神经搜索、问答、信息抽取、文档智能和情感分析等。
    *   具备丰富的模型库，覆盖从研究到工业应用的多种场景。
*   **百度LAC**:
    *   实现中文分词（Word Segmentation）。
    *   提供词性标注（Part-of-Speech Tagging）。
    *   支持命名实体识别（Named Entity Recognition, NER）。
    *   计算词重要性（Word Importance）。

#### 技术原理
PaddleNLP基于PaddlePaddle深度学习框架，利用其高效的训练机制和优化技术，实现LLM的训练、压缩和跨硬件设备的高性能推理。它采用先进的自然语言处理算法和模型，以支持各类复杂的NLP任务。百度LAC则是一款联合的词法分析工具，通常意味着它采用深度学习或统计学习方法，将分词、词性标注和命名实体识别等任务作为一个整体进行建模和预测，从而提高分析的准确性和一致性。

#### 应用场景
*   **PaddleNLP**:
    *   开发和部署大型语言模型（LLM）的工业应用。
    *   进行文本数据的深度分析和理解，如智能客服、内容推荐、舆情分析等。
    *   构建各种自然语言处理解决方案，例如智能搜索系统、自动化问答系统、信息提取工具等。
*   **百度LAC**:
    *   作为中文文本预处理的基础工具，为后续的自然语言处理任务（如机器翻译、文本摘要、情感分析等）提供高质量的词法信息。
    *   应用于搜索引擎的索引构建、信息检索中的查询分析。
    *   在智能输入法、语音识别的文本处理模块中发挥作用。


- [词法分析](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/examples/lexical_analysis/README.md)
- [分词服务化部署](https://github.com/PaddlePaddle/PaddleNLP/issues/6950)
- [baidu/lac: 百度NLP：分词，词性标注，命名实体识别，词重要性](https://github.com/baidu/lac)

------------------------------------------------------------

# 4.Paddlehub


#### 简介
PaddleHub是百度飞桨（PaddlePaddle）生态下的一个预训练模型管理和迁移学习工具，旨在帮助开发者更便捷、高效地使用高质量的预训练模型进行深度学习任务。它集成了丰富且高质量的AI模型，涵盖图像、文本、音频、视频及交叉模态等多个领域，并支持模型快速迁移、部署和微调，大幅降低了AI应用的开发门槛和时间成本。

#### 核心功能
*   **丰富的预训练模型库：** 拥有超过400个预训练模型，覆盖计算机视觉（CV）、自然语言处理（NLP）、语音、视频和多模态等多种AI任务。
*   **高效的迁移学习：** 提供统一的Fine-tune API，支持开发者基于预训练模型进行快速模型调优，例如图像分类、文本分类、序列标注、词法分析、目标检测、图像语义分割、文本语义匹配和语音分类等任务。
*   **模型即软件设计理念：** 将预训练模型封装为可执行模块（Module），简化了模型加载、预测和管理流程，三行代码即可实现模型预测。
*   **数据集管理与加载：** 内置大量公开数据集，并提供`hub.datasets`接口方便下载和加载；同时兼容`paddle.io.Dataset`，支持自定义数据集的载入。
*   **自动化数据增强：** 集成AutoAugment等自动数据增强策略，通过自动搜索优化数据增强方案，提升模型性能和精度。
*   **便捷的模型训练与评估：** 提供`Trainer` API，简化了模型训练、评估、保存和恢复状态的流程。
*   **模型部署与服务化：** 支持将训练好的模型导出并部署，实现模型服务化，例如中文词法分析模型LAC的在线部署。

#### 技术原理
PaddleHub基于飞桨深度学习框架构建，其核心技术原理包括：
*   **预训练模型与知识蒸馏：** 核心在于利用大规模数据集预训练模型，并通过迁移学习（Fine-tuning）将这些通用知识迁移到特定任务上，提升效率和性能。
*   **统一的API设计：** 通过抽象出`hub.Module`和`Trainer`等统一API，将复杂的模型加载、预测、训练和评估过程标准化，实现模型“即插即用”和高效复用。
*   **深度学习模型结构：** 内部模型涵盖多种神经网络架构，如用于词法分析的LAC模型基于神经网络实现分词、词性标注和专名识别。
*   **自动数据增强（AutoAugment）：** 采用强化学习或其他搜索策略，在给定任务和数据集上自动搜索最优的数据增强策略，以提升模型的泛化能力。
*   **分布式训练支持：** 框架支持分布式训练，能够充分利用多GPU或多机资源，加速模型训练过程。
*   **动静统一的框架设计：** 飞桨框架本身的动静统一特性使得PaddleHub在开发灵活性和运行效率之间取得平衡，便于模型的开发、调试与部署。

#### 应用场景
*   **学术研究与开发：** 快速验证新的算法思想或进行模型调优，无需从头开始训练。
*   **企业级AI应用开发：** 广泛应用于图像识别、自然语言处理、智能语音等领域，如智能客服（文本分类、语义匹配）、智能安防（目标检测）、内容审核、机器翻译、舆情分析、广告推荐等。
*   **教育与教学：** 作为AI学习和实践的工具，提供丰富的预训练模型和教程，帮助初学者快速上手深度学习项目。
*   **垂直领域解决方案：** 针对特定行业需求，如金融风控、医疗影像分析、工业质检等，基于PaddleHub的模型进行定制化开发和部署。
*   **内容创作与处理：** 例如图像动漫化（AnimeGAN）、图像分类识别、文字识别（OCR）等。


- [！PaddleHub预训练模型](https://github.com/PaddlePaddle/PaddleHub/tree/release/v2.0.0-beta/demo/sequence_labeling)
- [paddlehub](https://github.com/PaddlePaddle/PaddleHub/blob/release/v2.2/README_ch.md)
- [！！如何创建自己的Module — PaddleHub](https://paddlehub.readthedocs.io/zh_CN/release-v2.1/tutorial/custom_module.html)
- [PaddleHub--API参数讲解](https://paddlehub.readthedocs.io/zh_CN/release-v2.1/api/trainer.html)
- [paddlehub--项目合集](https://aistudio.baidu.com/aistudio/personalcenter/thirdview/79927)
- [PaddleHub模型搜索--21年](https://www.paddlepaddle.org.cn/hubsearch?filter=en_category&value=%7B%22scenes%22%3A%5B%22GANs%22%5D%7D)
- [飞桨预训练模型应用工具PaddleHub](https://www.paddlepaddle.org.cn/tutorials/projectdetail/3949106)
- [PaddleHub 自动数据增强[图像分类任务]](https://github.com/PaddlePaddle/PaddleHub/blob/release%2Fv2.1/demo/autoaug/README.md)
- [序列标注](https://paddlehub.readthedocs.io/zh_CN/release-v2.1/transfer_learning_index.html)
- [PaddleHub--BiGRU+CRF--迁移学习](https://www.paddlepaddle.org.cn/hubdetail?name=lac&en_category=LexicalAnalysis)
- [自定义数据集](https://github.com/PaddlePaddle/PaddleHub/blob/release/v2.0.0-rc/docs/docs_ch/tutorial/how_to_load_data.md#%E5%9B%9B%E6%96%87%E6%9C%AC%E5%88%86%E7%B1%BB%E6%95%B0%E6%8D%AE%E9%9B%86)


------------------------------------------------------------

# 5.数据集（千言、百度）

#### 简介

主要围绕中文自然语言处理（NLP）领域的基准测试平台、数据集和语料库展开。CLUE（中文语言理解测评基准）和LUGE AI（琅琊榜）是专注于评估中文NLP模型，特别是中文大模型性能的平台，它们借鉴了GLUE等国际基准的理念。同时，多个大型中文语料库项目（如`brightmart/nlp_chinese_corpus`和`ChineseNlpCorpus`）为中文NLP模型训练和研究提供了丰富的语言资源。

#### 核心功能

*   **模型评估与排名：** CLUE和LUGE提供中文NLP模型（包括大模型）的综合性测评基准、数据集、基线模型以及性能排行榜，帮助研究者和开发者评估模型进展。
*   **数据集与语料库支持：** 提供多任务、多领域、大规模的中文数据集和语料资源，包括通用语料、专业领域语料、双语对照数据和标注数据，用于模型训练和测试。
*   **基线模型与预训练模型：** 提供或支持与基准相关的基线模型和预训练模型（如ALBERT_Chinese），方便用户进行对比研究。
*   **研究与开发工具：** 整合了多种任务和模型的一键运行、详细测评功能，并支持与深度学习框架（如PaddlePaddle）的集成。

#### 技术原理

这些平台和资源的技术原理主要包括：
*   **多任务基准测试：** 借鉴GLUE等方法，通过设计一系列具有代表性的、覆盖不同任务类型、数据量和难度的NLP任务，对模型进行综合性性能评估。
*   **大规模语料构建：** 采用数据收集、清洗、标注和去重等技术，构建TB甚至PB级别的大规模中文文本语料库，以支持深度学习模型对语言模式的充分学习。
*   **预训练语言模型：** 基于BERT、ALBERT等Transformer架构，通过在海量无标注语料上进行自监督学习（如掩码语言模型、下一句预测等），生成具有通用语言理解能力的预训练模型。
*   **指标体系化评估：** 建立科学的评估指标体系，对模型在特定任务上的性能进行量化，并通过排行榜形式直观展示模型间的优劣。

#### 应用场景

*   **中文NLP模型研发与优化：** 研究人员和企业利用基准测试平台评估、比较和优化其开发的中文自然语言处理模型，包括文本分类、情感分析、命名实体识别、自然语言推理等。
*   **大型语言模型（LLM）能力验证：** 特别是SuperCLUE和LUGE的“琅琊榜”，作为中文大模型的竞技场，用于评估和展示最新大型语言模型在中文语境下的理解、生成和推理能力。
*   **学术研究与论文发表：** 为学术界提供标准的实验平台和数据集，促进NLP领域的研究进展，并作为研究成果的验证依据。
*   **行业应用开发：** 企业和开发者利用高质量的中文语料库进行特定领域模型的训练，以满足智能客服、机器翻译、舆情分析、智能推荐等实际应用需求。
*   **教育与人才培养：** 为学生和初学者提供学习和实践中文NLP技术的资源，推动相关领域人才的培养。


- [CLUEbenchmark/CLUE: 中文语言理解测评基准 Chinese Language Understanding Evaluation Benchmark: datasets, baselines, pre-trained models, corpus and leaderboard](https://github.com/CLUEbenchmark/CLUE)
- [！千言中文开源数据集合](https://www.luge.ai/#/)
- [！千言（LUGE）数据集合](https://www.luge.ai/#/luge/ranking)
- [情感/观点/评论 倾向性分析、问答系统、实体命名](https://github.com/SophonPlus/ChineseNlpCorpus)
- [！NLP数据集合集](https://paddlenlp.readthedocs.io/zh/latest/data_prepare/dataset_list.html#id2)
- [飞桨nlp数据集](https://paddlenlp.readthedocs.io/zh/latest/data_prepare/dataset_list.html)
- [GLUE Benchmark](https://gluebenchmark.com/)
- [大规模中文自然语言处理语料 Large Scale Chinese Corpus for NLP](https://github.com/brightmart/nlp_chinese_corpus)


## 5.1 基准数据集【clue、glue】

GLUE (General Language Understanding Evaluation) 是一个旨在评估和分析语言模型在多种自然语言理解任务中泛化能力的基准测试。随着英语模型在该基准上的表现趋于饱和，SuperGLUE应运而生，提供了更具挑战性的任务。鉴于中文自然语言处理（NLP）领域的独特性和需求，CLUE (Chinese Language Understanding Evaluation) 被提出，成为中文领域首个大规模语言理解测评基准，包含了多种中文NLP任务，如情感分析、阅读理解等。而CBLUE (Chinese Biomedical Language Understanding Evaluation) 则专注于中文生物医学信息处理领域，旨在推动医疗AI的发展。PaddleNLP作为一个基于PaddlePaddle的NLP开发库，提供了对GLUE、CLUE和CBLUE等基准测试的支持，方便模型进行评估和优化。

#### 核心功能
*   **多任务统一评估**: GLUE、CLUE和CBLUE均提供多任务的评估体系，能够全面衡量语言模型在不同理解任务上的表现，而非单一任务的性能。
*   **数据集与基线模型提供**: 这些基准测试不仅提供大规模、多样化的数据集，还提供基线（预训练）模型、语料库和工具包，方便研究者和开发者进行实验和复现。
*   **排行榜机制**: 设立公开的排行榜，促进模型性能的竞争和提升，加速NLU领域的发展。
*   **中文特有任务支持**: CLUE和CBLUE特别针对中文语言特点和生物医学领域需求，设计了相应的任务和数据集，弥补了现有英文基准的不足。
*   **框架集成与实践**: PaddleNLP提供了一键运行的脚本和范例，支持基于GLUE、CLUE等基准的模型训练、评估与部署。

#### 技术原理
这些基准测试主要依赖于**深度学习**和**预训练语言模型（PLMs）**的技术原理。
1.  **迁移学习 (Transfer Learning)**: 预训练模型（如BERT、ERNIE等）在大规模语料上进行无监督预训练，学习通用的语言表示，然后通过微调 (fine-tuning) 适应下游的特定任务，从而避免从零开始训练。
2.  **多任务学习 (Multi-task Learning)**: 某些基准可能采用多任务学习范式，让模型同时学习多个相关任务，以提高模型的泛化能力和鲁棒性。
3.  **Transformer架构**: 多数最先进的预训练模型都基于Transformer架构，该架构通过自注意力机制有效捕捉文本中的长距离依赖关系。
4.  **数据增强与处理**: 对原始数据进行清洗、标注、格式统一等处理，以适应模型输入要求，并可能采用数据增强技术增加训练样本。
5.  **评估指标**: 采用精确率 (Precision)、召回率 (Recall)、F1分数、准确率 (Accuracy)、匹配系数 (Matthews Correlation Coefficient, MCC) 等多种指标来量化模型在不同任务上的性能。

#### 应用场景
*   **学术研究与模型开发**: 作为标准化的评估工具，用于比较不同NLU模型的性能，推动新的模型架构和训练方法的研究。
*   **中文NLP应用开发**: 为中文文本分类、情感分析、问答系统、机器阅读理解等应用提供高质量的数据集和评估标准，加速中文NLP技术在工业界的落地。
*   **医疗健康AI**: CBLUE专注于生物医学领域，可应用于医疗文本信息抽取、临床诊断标准化、医学命名实体识别、医患对话系统等，辅助医生诊疗和医学知识管理。
*   **教育与人才培养**: 为NLP领域的学习者和研究者提供实践平台，通过参与基准测试和排行榜，提升技术能力。
*   **产业界模型选型与优化**: 企业可以利用这些基准测试来评估和选择最适合自身业务需求的语言模型，并进行定制化优化。


- [GLUE Benchmark](https://gluebenchmark.com/tasks)
- [CLUE Benchmark](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/examples/benchmark/clue/README.md)
- [GLUE Benchmark](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/examples/benchmark/glue/README.md)
- [https://www.cluebenchmarks.com/introduce.html](https://www.cluebenchmarks.com/introduce.html)
- [CLUE中文语言理解基准测评](https://www.cluebenchmarks.com/index.html)
- [ChineseGLUE/ChineseGLUE: Language Understanding Evaluation benchmark for Chinese: datasets, baselines, pre-trained models,corpus and leaderboard](https://github.com/chineseGLUE/chineseGLUE)
- [中文医疗信息CBLUE2.0数据集-阿里云天池](https://tianchi.aliyun.com/dataset/dataDetail?dataId=95414#4)
- [CBLUE医疗领域](https://github.com/CBLUEbenchmark/CBLUE/blob/main/README_ZH.md)

------------------------------------------------------------


# 6.智能标注

#### 简介
主要围绕数据标注工具及其在机器学习、特别是人工智能领域中的应用。涉及了Label Studio、Datasaur、Poplar和annotate-questionnaire等工具，强调了它们在实现高效、准确的数据标注，支持主动学习、模型训练和预标注方面的能力。同时，也提及了Label Studio通过ML Backend与PaddlePaddle UIE等模型集成，以及微信公众平台作为内容发布和管理平台的相关信息。

#### 核心功能
*   **多类型数据标注：** 支持文本（如命名实体识别、情感分析、关系抽取）、图像（如医学图像分割的边界框、多边形、画刷）等多种数据类型的标注。
*   **智能预标注与自动化：** 结合机器学习模型实现数据的自动预标注（Auto-labeling）和预测，显著提高标注效率，并允许人工审阅和修正。
*   **训练与模型集成：** 提供ML Backend机制，允许用户将自定义的机器学习模型（如PaddlePaddle UIE、YOLOv8）集成到标注流程中，实现交互式模型训练和预测。
*   **主动学习支持：** 能够利用主动学习算法，通过模型选择最有价值的数据进行标注，优化标注成本和模型性能。
*   **协作与质量控制：** 提供协同标注平台、评审和质量保证工作流，确保标注数据的一致性和准确性。
*   **灵活的部署与扩展性：** 多数工具为Web-based，支持容器化部署（如Docker），易于集成和扩展。

#### 技术原理
*   **ML Backend架构：** Label Studio等平台采用ML Backend SDK，将机器学习模型包装成Web服务器。前端通过HTTP POST请求（如`/predict`、`/train`、`/current-state`）与后端进行通信，实现预测、训练启动和状态查询。
*   **基于UIE的实体识别：** 在某些示例中，结合了PaddlePaddle的UIE (Universal Information Extraction) 模型，该模型利用统一框架处理多种信息抽取任务，提高标注准确性。
*   **主动学习算法：** 平台内部或通过ML Backend实现多种主动学习策略，如不确定性采样、多样性采样等，以选择最具信息量的数据点进行人工标注，从而最小化标注量并最大化模型增益。
*   **Web技术栈：** 大多数标注工具是基于Web的，采用Python (如Flask/Django)、JavaScript/TypeScript (如React) 等技术构建前端交互和后端服务。
*   **容器化技术：** 利用Docker等容器技术，实现环境隔离和快速部署，简化机器学习模型的集成和运行。
*   **版本控制与协作：** 结合Git等工具进行代码和配置的版本管理，支持团队协作开发和数据标注。

#### 应用场景
*   **自然语言处理（NLP）数据准备：** 用于命名实体识别(NER)、情感分析、问卷短文本分类、意图识别、部分词性标注、关系抽取等任务的数据标注，为NLP模型训练提供高质量数据集。
*   **计算机视觉（CV）数据准备：** 特别是医学图像分割（如Poplar工具）、目标检测等任务的图像标注，生成用于训练深度学习模型的标注数据。
*   **模型开发与迭代：** 机器学习工程师和数据科学家利用这些工具快速迭代模型，通过预标注加速数据收集，通过主动学习优化训练效率。
*   **企业级数据管理：** 构建可扩展的数据标注管道，支持大规模数据集的标注管理、质量控制和团队协作。
*   **AI辅助人工标注：** 通过模型预测辅助人工标注，实现人机协同，降低人工标注成本和时间。
*   **学术研究与教育：** 提供易于使用的标注界面，帮助研究人员和学生快速构建特定领域的数据集进行实验。


- [教程：使用 Label Studio 的 machine learning backend 进行辅助标注和训练 | OpenBayes 贝式计算](https://openbayes.com/docs/tutorials/use-label-studio-ml-backend-with-uie)
- [Label Studio Enterprise Documentation 手册](https://docs.heartex.com/guide/active_learning.html)
- [告别手动标注 | 最新SOTA级半自动标注工具！](https://mp.weixin.qq.com/s/aCtlYAMRbEYWnL0EmuhXKQ)
- [教程：使用 Label Studio 的 machine learning backend 进行辅助标注和训练 | OpenBayes 贝式计算](https://openbayes.com/docs/tutorials/use-label-studio-ml-backend-with-uie/#fit-%E8%AE%AD%E7%BB%83%E6%96%B9%E6%B3%95)
- [Datasaur 🦕 - Datasaur](https://datasaurai.gitbook.io/datasaur/)
- [poplar: A web-based annotation tool for natural language processing (NLP)](https://github.com/synyi/poplar)
- [数据标注综述](https://github.com/alvations/annotate-questionnaire)

------------------------------------------------------------

## Label Studio

#### 简介
Label Studio是一个开源的通用数据标注平台，由HumanSignal开发，用于机器学习和数据科学项目中的数据准备、模型训练和验证。它提供了一个灵活且高度可配置的用户界面，支持对多种数据类型进行标注，旨在帮助用户高效地创建高质量的训练数据集，并能与机器学习模型直接集成以优化标注流程。LabelImg是一个历史悠久的图像标注工具，现已并入Label Studio社区，Label Studio继承并扩展了其图像标注能力。

#### 核心功能
*   **多类型数据标注：** 支持图像、文本、音频、视频、超文本以及时间序列等多种类型的数据进行标注。
*   **高度可配置的标注界面：** 提供灵活的UI配置，允许用户根据特定任务需求定制标注工具和模板。
*   **数据导入与导出：** 支持多种格式（如TXT, CSV, TSV, JSON）的数据导入，并可将标注结果导出为各种模型训练所需的格式。
*   **ML模型集成：** 允许用户将机器学习模型直接集成到标注流程中，实现预标注（Pre-labeling）和自动化标注，从而显著提高标注效率和数据质量。
*   **团队协作：** 支持团队成员共同参与数据标注项目，便于协同工作和项目管理。
*   **API支持：** 提供API接口，方便将数据标注工作流集成到现有系统或自动化任务中。

#### 技术原理
Label Studio基于Python开发，核心架构包括一个后端服务和一个前端界面。
*   **后端（Python/Django）：** 提供数据存储、项目管理、用户认证、ML模型集成等功能。它处理数据导入/导出，并管理标注任务的状态。
*   **前端（React/mobx-state-tree）：** 作为一个独立的JavaScript库，提供高度交互和可定制的标注界面。用户通过前端界面进行数据可视化和标注操作。
*   **数据模型：** 采用灵活的数据模型，支持多种数据类型和复杂的标注结构，如分类、对象检测（边界框、多边形）、分割、文本序列标注等。
*   **ML后端集成（Label Studio ML Backend）：** 通过标准的API接口，Label Studio可以与外部的机器学习模型进行通信。ML模型可以接收未标注数据进行预测，并将预测结果作为预标注返回给Label Studio，实现人机协同标注（Human-in-the-Loop）。例如，可以封装MMDetection等模型作为Label Studio的ML后端，实现自动检测和标记。
*   **数据存储：** 支持将数据存储在本地文件系统、云对象存储（如S3、GCP）等多种方式，确保数据的安全性和可扩展性。

#### 应用场景
*   **人工智能与机器学习项目：** 为监督学习、强化学习（RLHF）等任务准备高质量的训练数据集，包括图像识别、自然语言处理、语音识别等。
*   **计算机视觉：** 图像和视频中的对象检测、图像分割、关键点标注等，例如自动驾驶、安防监控、医疗影像分析等领域。
*   **自然语言处理（NLP）：** 文本分类、命名实体识别（NER）、情感分析、关系抽取、机器翻译数据准备等，如智能客服、舆情分析、知识图谱构建。
*   **音频处理：** 语音识别、声纹识别、事件检测中的音频片段标注。
*   **时间序列分析：** 对时间序列数据中的特定事件或模式进行标注，如金融数据分析、物联网传感器数据分析。
*   **模型迭代与优化：** 利用Label Studio进行模型的持续迭代和改进，通过人工复审和修正模型预测结果，提高模型性能。
*   **数据质量验证：** 作为AI模型输出结果的验证工具，确保数据标注的准确性和一致性。




- [Label Studio 文档 — Label Studio 入门](https://labelstud.io/guide/index.html#Quick-start)
- [Label Studio – Open Source Data Labeling](https://labelstud.io/)
- [heartexlabs/labelImg: 🖍️ LabelImg is a graphical image annotation tool and label object bounding boxes in images](https://github.com/heartexlabs/labelImg)
- [heartexlabs/label-studio: Label Studio is a multi-type data labeling and annotation tool with standardized output format](https://github.com/heartexlabs/label-studio)
- [label-studio安装与使用_Kyrol_W的博客-CSDN博客_label studio](https://blog.csdn.net/weixin_42103546/article/details/121129928?ops_request_misc=%257B%2522request%255Fid%2522%253A%2522166132221716781667821616%2522%252C%2522scm%2522%253A%252220140713.130102334..%2522%257D&request_id=166132221716781667821616&biz_id=0&utm_medium=distribute.pc_search_result.none-task-blog-2~all~sobaiduend~default-2-121129928-null-null.142^v42^pc_rank_34_1,185^v2^control&utm_term=Label%20Studio%E4%BD%BF%E7%94%A8&spm=1018.2226.3001.4187)
- [命名实体识别（NER）标注神器——Label Studio 简单使用_PeasantWorker的博客-CSDN博客_label studio](https://blog.csdn.net/qq_44193969/article/details/123298406?ops_request_misc=%257B%2522request%255Fid%2522%253A%2522166132221716781667821616%2522%252C%2522scm%2522%253A%252220140713.130102334..%2522%257D&request_id=166132221716781667821616&biz_id=0&utm_medium=distribute.pc_search_result.none-task-blog-2~all~sobaiduend~default-1-123298406-null-null.142^v42^pc_rank_34_1,185^v2^control&utm_term=Label%20Studio%E4%BD%BF%E7%94%A8&spm=1018.2226.3001.4187)
- [如何使用Label Studio实现多用户协作打标，对标记好的数据如何进行实体去重_shanxin_haut的博客-CSDN博客_label studio](https://blog.csdn.net/siasDX/article/details/124773198?ops_request_misc=&request_id=&biz_id=102&utm_term=Label%20Studio%E4%BD%BF%E7%94%A8&utm_medium=distribute.pc_search_result.none-task-blog-2~all~sobaiduweb~default-5-124773198.142^v42^pc_rank_34_1,185^v2^control&spm=1018.2226.3001.4187)
- [文本标注开源系统Doccano、Label Studio、BRAT比较_柴神的博客-CSDN博客_文本标注工具哪个最好用](https://myblog.blog.csdn.net/article/details/122254774?spm=1001.2101.3001.6650.2&utm_medium=distribute.pc_relevant.none-task-blog-2%7Edefault%7ECTRLIST%7ERate-2-122254774-blog-124773198.pc_relevant_multi_platform_featuressortv2dupreplace&depth_1-utm_source=distribute.pc_relevant.none-task-blog-2%7Edefault%7ECTRLIST%7ERate-2-122254774-blog-124773198.pc_relevant_multi_platform_featuressortv2dupreplace&utm_relevant_index=5)


## 飞桨标注文档（分类、信息抽取）


#### 简介
Label Studio ML Backend 是一种强大的集成功能，允许用户将自定义的机器学习模型连接到 Label Studio 标注平台，以实现辅助标注、模型训练和持续优化。它旨在提高数据标注效率，通过自动化预测和智能工具辅助人工标注，从而加速机器学习项目的数据准备和模型迭代。

#### 核心功能
*   **交互式预标注 (Pre-labeling):** 利用连接的ML模型自动生成初步标注，大幅减少手动标注工作量。
*   **模型训练与微调 (Model Training & Fine-tuning):** 支持在标注过程中直接利用新标注的数据对模型进行训练和微调，实现模型性能的持续提升。
*   **主动学习 (Active Learning):** 通过模型的不确定性或预测性能，智能地选择最有价值的数据点进行标注，优化训练效率。
*   **自动化标注 (Automated Labeling):** 启用模型预测自动填充标注任务，特别适用于处理大量重复性数据。
*   **定制化模型集成 (Custom Model Integration):** 允许用户连接任何商业或私有机器学习模型作为后端，提供高度的灵活性。

#### 技术原理
Label Studio ML Backend 的核心技术原理是基于一套标准的 API 接口实现与外部机器学习模型的双向通信。当 Label Studio 需要预测或发送数据时，它会调用 ML Backend 的 `predict(tasks)` 方法，将包含数据链接（如图像或文本）的任务发送给后端。ML Backend 处理这些数据，并返回预测结果，Label Studio 将这些预测显示为预标注。
为确保正常通信和数据访问，通常需要配置 `LABEL_STUDIO_URL` 和 `LABEL_STUDIO_API_KEY` 等环境变量，以便 ML Backend 能够访问 Label Studio 中的媒体数据和项目信息。后端模型可以是预训练的，也可以是在 OpenBayes 等平台启动的容器中运行的自定义模型（如基于 PaddlePaddle 的 UIE 模型），通过 HTTP/HTTPS 协议进行数据交换。

#### 应用场景
*   **命名实体识别 (NER) 标注:** 在文本标注项目中，使用 ML Backend 自动识别并预标注文本中的实体，如人名、地名、组织名等，显著提升标注速度。
*   **图像/视频对象检测与分割:** 结合 YOLOv8 等模型，实现图像中边界框或像素级分割的自动预标注，尤其适用于大量图像数据的处理。
*   **数据质量提升与一致性保障:** 通过模型预测辅助，减少人工标注的偏差，提高标注数据的一致性和准确性。
*   **快速模型迭代与部署:** 缩短从数据标注到模型训练再到部署的周期，加速机器学习产品的开发和优化。
*   **降低标注成本:** 自动化和智能化标注流程，减少对大量人工标注的依赖，从而降低项目成本。



- [重要：使用 Label Studio 的 machine learning backend 进行辅助标注和训练 | OpenBayes 贝式计算](https://openbayes.com/docs/tutorials/use-label-studio-ml-backend-with-uie/)


## PaddleLabel飞桨智能标注(图像)

#### 简介
PaddleLabel是一个基于飞桨（PaddlePaddle）的智能标注工具，旨在大幅提升计算机视觉领域的数据标注效率。它与PaddleLabel-ML（作为其机器学习辅助标注后端）和MedicalSeg（一个专注于3D医学图像分割的工具包）共同构成了飞桨在数据标注和医学影像分析方向的生态系统。

#### 核心功能
*   **PaddleLabel**: 提供对图像分类、目标检测和图像分割等多种计算机视觉任务的智能辅助标注能力，支持用户快速完成高质量数据标注。
*   **PaddleLabel-ML**: 作为PaddleLabel的机器学习后端，集成并提供自动推理模型和交互式模型，通过AI技术辅助标注过程，进一步提高标注效率和准确性。
*   **MedicalSeg**: 专注于3D医学图像分割，支持从数据预处理、模型训练到高精度分割和3D可视化的全流程，尤其在COVID-19 CT扫描和MRISpineSeg脊柱数据集上展现出高精度分割能力。

#### 技术原理
*   **PaddleLabel**: 基于PaddlePaddle深度学习框架构建，通过集成各类视觉模型实现对标注过程的智能化辅助，利用自动化和交互式算法减少人工干预。
*   **PaddleLabel-ML**: 实现了多种机器学习模型（如EISeg模型），这些模型作为服务运行，接收前端标注请求，并返回智能预测结果，支持PIP和源码部署。它通过深度学习推理能力赋能PaddleLabel的智能标注功能。
*   **MedicalSeg**: 深度融合PaddlePaddle框架，采用先进的3D卷积神经网络（如V-Net等）对三维医学影像数据进行像素级语义分割。其核心技术包括高效的数据预处理流水线、针对医学影像特点优化的模型结构和训练策略，并通过itkwidgets等工具实现交互式3D可视化。

#### 应用场景
*   **通用计算机视觉标注**:
    *   **自动驾驶**: 用于标注道路、车辆、行人等关键目标，支持自动驾驶模型的训练。
    *   **智能安防**: 图像和视频中的异常行为、人脸识别、物体检测等数据标注。
    *   **工业质检**: 缺陷检测、部件识别等工业场景的图像数据标注。
    *   **智慧农业**: 农作物病虫害识别、生长状况分析等图像数据的标注。
*   **医疗健康领域**:
    *   **疾病诊断辅助**: 对CT、MRI等3D医学影像中的肿瘤、病灶、器官等进行精确分割，辅助医生进行诊断和病情评估，例如对COVID-19患者的肺部病变分割。
    *   **手术规划与导航**: 为术前规划提供精确的3D解剖结构分割，辅助手术的精准实施。
    *   **医学研究**: 为医学影像组学、疾病机制研究提供高质量的分割数据。
    *   **临床教学**: 用于展示和学习人体解剖结构及病变特征。



- [PaddleCV-SIG/PaddleLabel: An effective and flexible tool for data annotation](https://github.com/PaddleCV-SIG/PaddleLabel)
- [PaddleLabel-ML](https://github.com/PaddleCV-SIG/PaddleLabel-ML)
- [MedicalSeg/](https://github.com/PaddleCV-SIG/MedicalSeg/blob/develop/README_CN.md)


## doccona标注

#### 简介
Doccano是一个开源的文本数据标注工具，专门为自然语言处理（NLP）任务设计。它提供了一个便捷的平台，帮助用户对文本语料库进行高效、准确的标注。Doccano支持多种NLP标注任务，并且可以与主流的深度学习框架（如PaddleNLP）结合使用，为信息抽取、模型微调等提供高质量的训练数据。

#### 核心功能
*   **多任务文本标注：** 支持命名实体识别（NER）、文本分类、序列标注（如机器翻译）和文本摘要、情感分析等多种NLP任务的标注。
*   **数据导出：** 能够将标注好的数据导出为多种常用格式（如.jsonl），方便后续的模型训练和使用。
*   **用户友好界面：** 提供直观的Web界面，简化了数据标注的复杂性，提高了标注效率。
*   **协同工作支持：** 支持多人在线协同进行数据标注，适用于团队项目。
*   **与主流框架集成：** 可与PaddleNLP等深度学习框架无缝对接，支持使用Doccano标注的数据集进行信息抽取模型的微调和训练。

#### 技术原理
Doccano通常基于Python开发，并采用Web技术栈构建，提供前后端分离的架构。其核心技术原理包括：
*   **Python后端：** 利用Python语言处理数据逻辑、用户管理和数据库交互。
*   **Web框架：** 通常使用Django或Flask等Python Web框架来构建其后端服务。
*   **数据库支持：** 支持多种数据库，如PostgreSQL，用于存储标注项目、文本数据和标注结果。
*   **前端交互：** 通过HTML、CSS和JavaScript构建交互式的前端界面，实现文本的展示和标注操作。
*   **RESTful API：** 前后端之间通过RESTful API进行数据通信。
*   **容器化部署：** 支持使用Docker进行快速部署，实现环境隔离和简化安装过程。
*   **异步任务处理：** 可结合Celery等工具处理耗时的任务，如数据导入导出，提高系统响应速度。
*   **数据格式转换：** 内部机制支持将标注数据转换为各种机器学习模型所需的输入格式，例如在PaddleNLP中，标注的JSONL数据可以转换为特定格式进行UIE模型训练。

#### 应用场景
*   **自然语言处理（NLP）项目：** 为各类NLP任务（如信息抽取、情感分析、智能问答、机器翻译等）提供高质量的标注数据集。
*   **机器学习模型训练：** 作为数据预处理的关键环节，为深度学习模型的监督学习提供训练语料。
*   **定制化信息抽取：** 企业和研究人员可以使用Doccano标注特定领域的关键信息（如姓名、电话、地址等），训练出适应业务需求的定制化信息抽取模型。
*   **学术研究：** 研究人员可以利用Doccano进行小样本数据标注，快速验证新的NLP模型或算法。
*   **数据质量控制：** 通过多人协同标注和审核机制，提高标注数据的准确性和一致性。
*   **教育与教学：** 用于NLP相关课程的实践教学，帮助学生理解和掌握数据标注流程。


- [doccano - doccano](http://127.0.0.1:8000/)
- [doccano标注工具安装](https://github.com/PaddlePaddle/PaddleNLP/blob/develop/model_zoo/uie/doccano.md)
- [doccano 标注工具 全网最全安装部署采坑_lihangxiaoji的博客-CSDN博客_doccano](https://blog.csdn.net/lihangxiaoji/article/details/106827757?ops_request_misc=%257B%2522request%255Fid%2522%253A%2522165415177216781667890780%2522%252C%2522scm%2522%253A%252220140713.130102334..%2522%257D&request_id=165415177216781667890780&biz_id=0&utm_medium=distribute.pc_search_result.none-task-blog-2~all~top_click~default-2-106827757-null-null.142^v11^pc_search_result_control_group,157^v12^control&utm_term=doccano&spm=1018.2226.3001.4187)
- [doccano安装与使用（Win10）_wincky3的博客-CSDN博客_doccano安装](https://blog.csdn.net/wincky3/article/details/123627508?ops_request_misc=%257B%2522request%255Fid%2522%253A%2522165415177216781667890780%2522%252C%2522scm%2522%253A%252220140713.130102334..%2522%257D&request_id=165415177216781667890780&biz_id=0&utm_medium=distribute.pc_search_result.none-task-blog-2~all~sobaiduend~default-3-123627508-null-null.142^v11^pc_search_result_control_group,157^v12^control&utm_term=doccano&spm=1018.2226.3001.4187)
- [NLP工具-免费的文本数据标注平台doccano-简介、安装、使用、踩坑记录 - 知乎](https://zhuanlan.zhihu.com/p/451389544)
- [如何使用文本标注工具——doccano？ - 知乎](https://zhuanlan.zhihu.com/p/371752234)


------------------------------------------------------------


# 7.百度智能云-AI开发平台 BML


## BML-IDE


#### 简介
百度AI开发平台BML（Baidu Machine Learning）是一个端到端的AI开发与部署平台，面向企业和个人开发者。它整合了AI Studio一站式开发实训平台和EasyData智能数据服务平台，旨在提供从数据处理、模型训练、评估、管理到服务部署的全生命周期管理服务，帮助用户高效构建和应用AI模型。

#### 核心功能
*   **一站式AI开发与部署：** 提供数据预处理、模型训练、模型评估、模型管理和模型推理的服务。
*   **模型训练与管理：** 支持多种模型训练方法，提供高性能集群训练环境，以及模型版本管理和生命周期管理。
*   **数据处理与标注：** 通过EasyData平台支持数据采集、清洗、加工和智能标注，提供丰富的标注模板和工具。
*   **AI学习与实训：** AI Studio提供AI课程、深度学习样例工程、经典数据集、云端计算及存储资源、比赛和社区，便于AI学习者提升技能。
*   **丰富算法框架与工具：** 内置海量算法框架和模型案例，支持PaddlePaddle等深度学习平台，提供预测服务工具。
*   **多模态支持：** 支持图像、文本、音频、视频等多种数据类型的智能标注和模型开发。

#### 技术原理
百度AI开发平台BML基于云端架构，利用分布式机器学习算法和高性能计算资源，为用户提供强大的AI开发能力。其核心技术原理包括：
*   **云计算与分布式计算：** 平台部署于百度智能云，利用云端超强算力和存储资源，支持大规模、高性能的分布式模型训练。
*   **机器学习与深度学习框架：** 深度融合百度自主研发的深度学习平台PaddlePaddle，支持经典机器学习和深度学习算法。
*   **端到端AI生命周期管理：** 实现数据、模型、应用之间的无缝衔接，覆盖AI项目从数据到部署的全流程。
*   **自动化与智能化：** 提供智能数据管理方式，简化数据标注和处理流程，通过易用的开发环境和工具降低AI开发门槛。
*   **模块化与开放性：** 各核心模块（如模型训练、数据管理、模型推理）独立且协同工作，同时提供丰富的API和SDK，方便集成和定制。

#### 应用场景
*   **AI模型开发与部署：** 企业和个人开发者可以快速构建、训练和部署各类AI模型，无需关注底层基础设施。
*   **数据准备与标注：** 适用于需要高质量训练数据的AI项目，如计算机视觉、自然语言处理等领域的数据标注和清洗。
*   **AI教育与研究：** AI Studio为AI学习者和研究人员提供实践平台，进行AI课程学习、项目实践、算法验证和竞赛。
*   **行业解决方案开发：** 支持为特定行业（如金融、医疗、教育、交通）定制开发智能化应用，例如文字识别、人脸识别、智能对话等。
*   **AI应用创新：** 促进AI技术的普及和应用，助力开发者将创新想法转化为实际的AI产品和服务。


- [BML产品文档](https://cloud.baidu.com/doc/BML/index.html)
- [全功能AI开发平台BML](https://ai.baidu.com/bml/app/annotate/interactive?branch=nlp)
- [AI Studio-帮助文档](https://ai.baidu.com/ai-doc/AISTUDIO/Ik3e3g4lt)
- [EasyData - 一站式数据处理和服务平台](https://ai.baidu.com/easydata/app/dataset/list)
- [BML 全功能AI开发平台](https://ai.baidu.com/bml/?referrer=bml)


## 云上飞桨（PaddleCloud）



- [飞桨PaddlePaddle-源于产业实践的开源深度学习平台](https://www.paddlepaddle.org.cn/paddle/paddlecloud)
- [PaddleCloud：Docker 化部署和 Kubernetes 集群部署](https://github.com/PaddlePaddle/PaddleCloud)


------------------------------------------------------------


# 8.VisualDL


#### 简介
VisualDL 是百度飞桨（PaddlePaddle）团队开发的一款深度学习可视化分析工具。它旨在通过丰富的图表和交互式界面，帮助用户更清晰直观地理解深度学习模型的训练过程、模型结构、数据特征及性能表现，从而实现高效的模型调试与优化。VisualDL 集成了多种可视化组件，并支持将可视化结果保存与分享。

#### 核心功能
*   **训练过程可视化**: 实时跟踪并呈现训练参数（如损失函数、准确率）的变化趋势。
*   **模型结构可视化**: 直观展示深度学习模型的网络结构，支持主流框架模型（如PaddlePaddle, ONNX, Keras, Core ML, Caffe）。
*   **数据样本可视化**: 支持图像、语音、文本等多媒体数据样本的展示。
*   **高维数据可视化**: 提供高维数据的降维投影功能，以便观察数据在低维空间中的分布。
*   **超参数可视化**: 可视化不同超参数组合对模型性能的影响。
*   **张量分布可视化**: 展示模型中各层张量的直方图或分布变化。
*   **性能分析**: 包含 Profiler 组件，用于分析模型训练或推理的性能瓶颈。
*   **PR/ROC曲线**: 展示分类模型的PR曲线和ROC曲线，评估模型性能。
*   **结果分享**: 提供VDL.service服务，可生成链接保存并分享可视化结果。

#### 技术原理
VisualDL 的核心技术原理是数据日志记录与前端可视化渲染。
*   **数据日志**: 在深度学习训练过程中，通过 `LogWriter` 等接口将训练参数、模型结构、数据信息等关键数据以特定格式（通常是日志文件）进行记录。
*   **前端渲染**: 利用 ECharts 等图表库和 Netron（用于网络结构可视化）作为前端渲染引擎，解析后端生成的日志数据，并以交互式、多维度的图表形式呈现给用户。
*   **服务架构**: 提供本地启动服务，通过 HTTP 协议将后端处理的数据传输到前端页面进行展示，支持指定端口、主机和语言等配置。
*   **跨框架支持**: 通过集成如 ONNX 等通用模型格式，实现对多种深度学习框架模型结构的解析和可视化。

#### 应用场景
*   **深度学习模型开发与调试**: 帮助开发者实时监控模型训练状态，快速发现并解决训练过程中的异常，如梯度消失/爆炸、过拟合/欠拟合等问题。
*   **模型性能优化**: 利用 Profiler 等组件分析计算图中的性能瓶颈，指导模型结构调整或代码优化，提升训练和推理效率。
*   **超参数调优**: 通过可视化超参数对模型性能的影响，辅助选择最优的超参数组合。
*   **教学与研究**: 直观展示深度学习原理和模型内部机制，有助于学习者理解复杂的概念和实验过程。
*   **模型部署前验证**: 在模型部署前，通过可视化工具检查模型结构和数据流，确保模型的正确性和鲁棒性。
*   **团队协作与结果分享**: 方便团队成员之间共享训练结果、模型结构和分析报告，促进合作与交流。



- [模型可视化-使用文档-PaddlePaddle深度学习平台](https://www.paddlepaddle.org.cn/documentation/docs/zh/guides/advanced/visualdl_usage_cn.html)
- [VisualDL/README_CN.md at develop · PaddlePaddle/VisualDL](https://github.com/PaddlePaddle/VisualDL/blob/develop/docs/components/README_CN.md)
- [VisualDL/README_CN.md at develop · PaddlePaddle/VisualDL](https://github.com/PaddlePaddle/VisualDL/blob/develop/docs/README_CN.md)
- [VisualDL](https://github.com/PaddlePaddle/VisualDL/blob/develop/README_CN.md)
- [动态图模型](https://github.com/PaddlePaddle/VisualDL/blob/develop/docs/components/README_CN.md#graph--%E7%BD%91%E7%BB%9C%E7%BB%93%E6%9E%84%E7%BB%84%E4%BB%B6)
- [性能分析展示](https://github.com/PaddlePaddle/VisualDL/blob/develop/docs/components/profiler/README_CN.md)

------------------------------------------------------------

<a id="curated-2026-paddle1-paddleocr"></a>
## PaddleOCR – 面向大模型时代的全局文档解析与多语种通用 OCR 开源引擎

#### 简介

PaddleOCR 是百度飞桨开源的旗舰级文字识别与智能文档解析套件，可将 PDF 与图像高精度转化为大模型友好的 Markdown 或 JSON 结构化数据。套件集成 0.9B 文档视觉语言模型 PaddleOCR-VL-1.8、细粒度版面产线 PP-StructureV3 与多语种 PP-OCRv6，深度接入主流 AI 应用生态并支持多芯一键部署。

#### 核心功能

- **超轻量高精度文档 VLM（PaddleOCR-VL-1.8）**：以 0.9B 紧凑参数结合 PP-DocLayoutV4 四边形版面分析与单次前向形变矫正，实现跨页复杂文档高精度结构化解析。
- **细粒度坐标级文档转换（PP-StructureV3）**：面向需要精确位置溯源的场景，输出包含单元格坐标与文本块坐标的结构化 Markdown 与 JSON 数据。
- **百余语种与少数民族文字覆盖**：支持 100 多种语言识别，其中 PP-OCRv6 单模型统一支持中英日及 46 种拉丁语系语言，VL-1.8 率先支持藏、维、哈、蒙、壮、白、彝、朝 8 种少数民族文字。
- **AI Agent 与 RAG 生态深度集成**：天然适配 Dify、RAGFlow、Pathway 与 Cherry Studio，可作为大模型微调与知识库构建的高质量文档数据飞轮。
- **全平台多硬件高效推理部署**：支持 Linux、Windows、macOS 系统，覆盖 NVIDIA GPU、Intel CPU、昆仑芯 XPU、昇腾 NPU 等多种算力后端。

#### 技术原理

形成“文档 VLM + 模块化产线”双轨架构：PaddleOCR-VL 将 PP-DocLayoutV4 四边形版面检测与形变矫正融入轻量 VLM 实现多页后处理；PP-OCRv6 与 PP-StructureV3 依托飞桨优化轻量检测识别与表格模块，兼顾高吞吐与精确坐标输出。

#### 应用场景

- **企业 RAG 与知识库文档入库**：批量将研报、合同、手册与扫描 PDF 解析为结构保真的 Markdown/JSON，显著提升下游大模型检索与问答准确率。
- **跨境多语种与民族古籍文献数字化**：利用统一多语种模型与 8 种少数民族文字能力，高效处理多语票据、国际单证与特色文献归档。
- **自然场景与工业边缘文字识别**：面向证件卡证、街景招牌、物流面单与工业铭牌，在 CPU 或边缘加速卡上实现高速实时文字提取。

#### 开源与使用说明

采用 Apache-2.0 开源协议。支持 Python 3.9–3.13 环境，可通过 `pip` 快速安装并一键调用命令行或 Python API；提供轻量 CPU 可运行模型及面向 GPU/XPU/NPU 的高性能部署方案，PaddleOCR-VL-1.8 权重同步托管于 Hugging Face 与飞桨生态平台。

* 项目官网：https://www.paddleocr.com/
* GitHub 仓库：https://github.com/PaddlePaddle/PaddleOCR

------------------------------------------------------------

<a id="curated-2026-paddle1-unlimited-ocr"></a>
## Unlimited-OCR – 以稀疏参考滑窗注意力突破百页级超长文档解析的多模态大模型

#### 简介

Unlimited-OCR（已演进至 Unlimited OCR 2）是百度开源的超长文档一次性解析多模态模型，旨在突破视觉语言模型处理数十页乃至百页长文档时的二次方计算与显存瓶颈。项目提出稀疏参考滑窗注意力机制（SR-SWA），在有限窗口内以近乎恒定延迟和显存完成跨页长程解析，在 MPDocBench 与 MarathonDocBench 等权威基准上表现领先。

#### 核心功能

- **稀疏参考滑窗注意力（SR-SWA）**：将超长序列的图文交互压缩为固定规模的工作参考集合（如 512 Token），有效约束计算复杂度并避免长文档解析显存爆炸。
- **真正跨页关联的多页联合推理**：支持单次请求按页序输入整份多页文档，模型能够利用跨页上下文连贯理解跨页表格、目录与长文结构。
- **单页动态切块与多页全局双模式**：单页推理默认采用动态分块（gundam 模式）保留高密细节，多页推理支持页窗口调度与 KV 尾部复用，灵活兼顾精度与长度。
- **完备的训推与开源生态集成**：推理同时支持原生 Transformers 与定制化高吞吐 SGLang 服务化部署，并已接入 vLLM 社区与 ms-swift 训练框架。

#### 技术原理

核心架构引入稀疏参考滑窗注意力（SR-SWA），将冗长的历史图文上下文动态提炼为固定大小的稀疏参考 Token 池，使每步自回归解码的计算延迟和 KV 显存占用与文档总页数近似无关；服务端结合 SGLang 的页窗口调度机制与前序窗口 KV 尾部复用，支撑百页级文档稳定高并发解析。

#### 应用场景

- **百页级金融年报与标书整本解析**：一次性连贯解析跨页财务报表、招股书与工程标书，避免逐页切分导致的跨页表头丢失与上下文割裂。
- **长篇学术专著与法律卷宗结构化**：在固定显存预算下高效处理超长扫描 PDF 与多页历史档案，为长上下文大模型与检索系统提供完整语料。
- **高并发企业文档解析中台**：通过 SGLang 定制服务与页窗口限流参数构建稳定可控的长文档在线解析服务。

#### 开源与使用说明

采用 MIT 开源协议。原生 Transformers 推理需 Python 3.10 与 PyTorch、Transformers 环境（官方测试环境为 NVIDIA A800-80GB）；生产高吞吐服务推荐使用仓库配套的 SGLang 定制 Wheel 及 PyMuPDF 进行 PDF 转图与页窗口调度，权重托管于 Hugging Face（`baidu/Unlimited-OCR-2`）与 ModelScope。

* GitHub 仓库：https://github.com/baidu/Unlimited-OCR

------------------------------------------------------------

<a id="curated-2026-paddle1-paddlepaddle"></a>
## PaddlePaddle（飞桨核心框架） – 动静统一、训推一体与多芯适配的产业级开源深度学习核心框架

#### 简介

PaddlePaddle（飞桨）是中国首个自主研发并自 2016 年起开源的产业级深度学习平台核心框架，现已迭代至 3.x 新一代架构（最新稳定版本 3.3）。框架源自大规模产业实践，围绕“动静统一自动并行、大模型训推一体、科学计算高阶微分、神经网络编译器与异构多芯统一适配”五大核心能力演进，向下抽象各类国内外计算芯片差异，向上支撑基础模型库、端到端开发套件与企业级 AI 工业化落地。

#### 核心功能

- **动静统一与自动并行**：仅需在单卡代码基础上补充极少量张量切分标注，框架即可自动搜索高效分布式并行策略，兼顾动态图灵活调试与静态图高性能执行。
- **大模型训练与推理一体化**：在同一框架内无缝贯通大模型分布式训练与在线推理，实现代码复用与平滑衔接，降低全链路开发与维护开销。
- **科学计算高阶自动微分**：原生支持高阶自动微分、复数运算、傅里叶变换与编译优化，显著加速微分方程求解及物理、气象、材料与生物等 AI4Science 研发。
- **一体化神经网络编译器**：结合中间表示与图算融合优化，在保证生成式与科学计算模型计算灵活性的同时大幅降低底层性能调优成本。
- **插件化异构多芯统一适配**：通过标准化硬件抽象接口屏蔽不同芯片软件栈差异，实现 NVIDIA GPU、昆仑芯、昇腾等多元异构硬件的解耦接入。

#### 技术原理

新一代 3.x 架构以统一中间表示（PIR）与动静统一编译器为基座，将动态图前端编程自动转换并下沉至静态图算子融合与自动并行代价搜索；通过插件化设备抽象层隔离底层算子与通信库差异，使同一套模型代码可在多卡集群与多种国产加速芯片间平滑迁移。

#### 应用场景

- **千亿级大语言与多模态模型全栈研发**：作为飞桨生态底座支撑 PaddleFormers、PaddleOCR、PaddleX 等套件的大规模预训练、微调与推理部署。
- **AI for Science 科学计算建模**：面向流体力学、气象预报、分子动力学与材料仿真等场景，高效求解高维偏微分方程与复杂物理系统。
- **信创与多芯异构企业 AI 中台建设**：借助标准化硬件插件机制，在同一框架下统一调度英伟达与多类国产 AI 加速卡。

#### 开源与使用说明

采用 Apache-2.0 开源协议。支持通过官网快速安装指南以 pip、conda 或 Docker 方式在 Linux、Windows、macOS（CPU/GPU 及多种异构加速卡）部署，配套完善的中英文教程、API 参考文档与社区博客支持。

* 项目官网：https://www.paddlepaddle.org.cn/
* GitHub 仓库：https://github.com/PaddlePaddle/Paddle

------------------------------------------------------------

<a id="curated-2026-paddle1-paddleformers"></a>
## PaddleFormers – 兼容 Hugging Face 接口体验的高性能大模型与视觉语言模型训练库

#### 简介

PaddleFormers 是百度飞桨推出的大模型与视觉语言模型训练库，提供与 Hugging Face Transformers 对等的模型接口并融合飞桨分布式优势。库内覆盖 DeepSeek-V4/V3、ERNIE-4.5、GLM-4.5、Qwen3 与 Llama-4 等百余款主流模型，支持预训练、SFT、LoRA 与 DPO 全流程，兼容 Safetensors 与多款国产芯片。

#### 核心功能

- **百余款前沿 LLM 与 VLM 全覆盖**：支持 DeepSeek-V4 128K+ 长文训练、GLM-4.5 单步/多步 MTP 训练、ERNIE-4.5 全系列、Qwen3/Qwen3-VL 及 PaddleOCR-VL 等主流模型。
- **极致 MoE 与长序列分布式性能优化**：内置张量并行、流水线并行、专家并行（DeepEP/HybridEP）与上下文并行，集成 FlashMLA 注意力算子、FP8 MoE 融合模块与 Auto-Subbatch 显存动态均衡。
- **全流程后训练与前沿能力支持**：涵盖 CPT、SFT、SFT-LoRA、DPO 与 DPO-LoRA 全链路，原生支持 Function Call、Thinking 思维链训练以及 Document Mask、Data Packing 与 Padding Free 数据流优化。
- **生态无缝互通的 Safetensors 权重**：训练产出直接采用与 Hugging Face 一致的 Safetensors 权重格式，可无缝交由 FastDeploy、vLLM、SGLang 等任意主流推理引擎部署。
- **国产算力深度适配优化**：针对昆仑芯 P800、天数天垓 150、沐曦 C550 等国产加速芯片深度调优，支持低门槛国产集群完成大规模模型后训练。

#### 技术原理

构建在飞桨高性能分布式底座之上，面向前沿 MoE 与混合注意力架构（如 CSA+HCA、mHC 残差、Muon 优化器）进行算子与通信全栈定制；结合 FP8 低精度训练、TileLang 融合算子、计算通信重叠与无填充数据打包，实现高吞吐低显存的预训练与后训练表现。

#### 应用场景

- **企业级开源大模型定制预训练与 SFT**：针对 DeepSeek、ERNIE-4.5、Qwen 等主流开源基座，高效开展垂直领域继续预训练、指令微调与偏好对齐。
- **国产算力芯片集群大模型后训练**：在昆仑芯等国产计算平台上以更少算力资源完成千亿级 MoE 模型的 SFT 与多模态视觉模型微调。
- **推理与工具调用能力专项强化**：借助内置的 Thinking、Function Call 与多步 MTP 训练能力，快速打造面向智能体与复杂推理场景的定制模型。

#### 开源与使用说明

采用 Apache-2.0 开源协议。需 Python 3.10+ 与对应版本 PaddlePaddle 框架，支持 Linux 与 Windows 环境安装；提供针对 DeepSeek-V4、ERNIE-4.5 等重点模型的开箱最佳实践配置，轻量 LoRA 微调可在单卡/单机运行，全参超大规模 MoE 训练需多机多卡 GPU 或国产加速卡集群。

* GitHub 仓库：https://github.com/PaddlePaddle/PaddleFormers

------------------------------------------------------------

<a id="curated-2026-paddle1-paddlespeech"></a>
## PaddleSpeech – 覆盖流式语音识别、语音合成与音频理解的飞桨一站式开源语音套件

#### 简介

PaddleSpeech 是基于飞桨构建的开源语音与音频工具套件，曾获 NAACL 2022 Best Demo Award。套件统一覆盖语音识别（ASR）、语音合成（TTS）、语音翻译（ST）、标点恢复、声纹确认与关键词唤醒等核心任务，内置精细化中文文本前端规则，同时提供 CLI、HTTP 服务与生产级流式服务形态，广泛服务学术研究与工业语音落地。

#### 核心功能

- **全栈语音与音频核心任务覆盖**：一站式涵盖自监督语音表征、高精度语音识别、中英文及粤语语音合成、英中端到端语音翻译、标点恢复、声纹识别与关键词唤醒。
- **生产级流式 ASR 与流式 TTS 系统**：内置低时延流式语音识别与流式语音合成服务架构，满足实时交互、字幕上屏与在线对话机器人需求。
- **精细化中文规则文本前端**：自研面向中文语境的文本正则化（TN）与字素到音素转换（G2P）模块，准确处理数字日期、多音字、连读变调及中英混读场景。
- **开箱即用的 CLI 与多形态服务接口**：提供极简命令行工具一键体验各项语音能力，并内置标准 HTTP Server 与流式 WebSocket 服务快速接入业务系统。

#### 技术原理

依托飞桨深度学习框架封装端到端声学模型、神经声码器与语言模型管线：TTS 链路将规则驱动的中文文本前端与 FastSpeech2 等声学模型及高速声码器解耦串联；ASR 与 ST 链路结合自监督预训练与流式分块注意力机制，在保障识别自然度与准确率的同时兼顾实时吞吐。

#### 应用场景

- **智能语音客服与实时会议转写**：组合流式 ASR 与自动标点恢复服务，将电话客服录音或实时会议音频低时延转写为带标点的可读文本。
- **有声内容播报与中英混读配音**：利用带中文多音字与变调前端的流式 TTS，为新闻播报、教育课件与智能终端生成自然流畅的合成语音。
- **智能硬件唤醒与声纹身份核验**：结合轻量级关键词唤醒与声纹确认模型，落地车载交互、智能家居控制与安全语音认证场景。

#### 开源与使用说明

采用 Apache-2.0 开源协议。支持 Python 3.8+ 及 Linux、Windows、macOS 系统，可通过 `pip` 安装 `paddlespeech` 与对应版本飞桨框架，一行 CLI 命令即可自动下载预训练模型体验推理，亦可按官方服务化文档快速部署本地流式语音接口。

* 项目官网：https://paddlespeech.readthedocs.io/
* GitHub 仓库：https://github.com/PaddlePaddle/PaddleSpeech

------------------------------------------------------------

<a id="curated-2026-paddle1-paddlex"></a>
## PaddleX – 整合 200+ 飞桨模型与 33 条产线的多硬件低代码全流程开发工具

#### 简介

PaddleX（3.x）是基于飞桨 3.0 构建的产业级低代码 AI 全流程开发工具，将文档解析、OCR、目标检测、分割、语音与时序等领域的 200 余个模型整合为 33 条产线与 39 种模块。通过统一 Python API、命令行与云端零代码界面，开发者可一站式完成模型体验、微调、多模型串联编排到高性能及多硬件服务化部署。

#### 核心功能

- **33 条模型产线与 200+ 模型一键调用**：将通用 OCR、PP-StructureV3 文档解析、表格识别、文档翻译、目标检测、实例分割与时序分析封装为统一极简 Python 接口。
- **多模型自由组合与特色大小模型联动**：支持将 39 种单功能模块灵活串联或并联（如 15 模型协同的复杂文档解析与结合文心大模型的 PP-ChatOCRv4 信息抽取），实现 1+1>2 效果。
- **训推一体全流程与细粒度性能剖析**：全面适配飞桨 3.0 编译器训练与 PIR 中间表示，内置全产线逐层逐模块耗时 Benchmark 工具与标准化 Docker 服务化部署方案。
- **广泛国内外芯片无缝切换**：统一支持英伟达 GPU（含 50 系）、英特尔 CPU、苹果 M 系列以及昇腾、昆仑芯、寒武纪、海光、燧原等多款国产芯片训练与推理。
- **命令行与云端图形化低门槛体验**：同时提供本地 CLI/API 开发者工作流与 AI Studio 星河社区零代码图形产线，大幅缩短产业 AI 原型验证周期。

#### 技术原理

基于飞桨 3.0 的 PIR 中间表示与动静转换编译器重构底层训推链路，向上将不同视觉、文档与时序任务抽象为统一的产线配置与标准化预测接口（支持 Paddle Inference、ONNX Runtime 多推理后端及 Paddle2ONNX 导出），实现多卡多实例高稳定性 HTTP 服务化与端侧灵活交付。

#### 应用场景

- **企业级文档解析、翻译与关键信息抽取**：直接调用内置通用文档解析、PP-DocTranslation 与 PP-ChatOCRv4 产线，快速落地金融票据审核与复杂 PDF 翻译系统。
- **制造业视觉检测与多任务流水线定制**：在标准目标检测、分割与分类产线上导入自有行业数据做低代码二次微调，并部署至产线 GPU 或国产加速卡。
- **跨部门 AI 工程团队标准化交付**：统一不同算法方向的接口、配置与服务化容器规范，降低多模型组合项目的联调与运维复杂度。

#### 开源与使用说明

采用 Apache-2.0 开源协议。支持 Python 3.9–3.13 及 Linux、Windows、macOS 平台，需搭配飞桨框架 3.x 安装；支持从 AI Studio、ModelScope 等多平台自动拉取预训练模型，提供本地快速推理、高性能推理、开源 Docker 服务化部署及端侧部署完整文档。

* 项目官网：https://paddlepaddle.github.io/PaddleX
* GitHub 仓库：https://github.com/PaddlePaddle/PaddleX

------------------------------------------------------------

<a id="curated-2026-paddle1-unlimited-svg"></a>
## Unlimited-SVG – 仅 0.5B 激活参数即可将任意图像精准重绘为可编辑 SVG 的多模态模型

#### 简介

Unlimited-SVG 是百度开源的图像转可编辑 SVG 矢量图端到端多模态模型。针对复杂 SVG 常超万级 Token 导致推理缓慢的瓶颈，模型将高压缩视觉编码器与仅 0.5B 激活参数的稀疏 MoE 解码器相结合，使 2048×2048 复杂图像的高保真矢量化重绘得以在单卡 GPU 上实时落地，并配套开源 Unlimited SVG Bench 评测基准。

#### 核心功能

- **2048×2048 高清全局视觉极速压缩**：基于 DeepEncoder 将整张 2048×2048 图像无切块压缩为仅 1024 个视觉 Token，在显著缩短前缀的同时完整保留细小文字、纤细笔画与精确空间坐标。
- **0.5B 稀疏激活 MoE 超长序列实时解码**：通过极轻量的单 Token 激活算力突破万级 SVG Token 解码瓶颈，在消费级本地显卡上即可流畅生成复杂矢量图形。
- **分场景采样温度灵活可控**：默认贪心解码保障 CAD 图纸、流程图与统计图表的几何及文字精确一致，亦支持调高采样温度提升自然照片与插画的笔触多样性。
- **标准化多维度评测体系开源**：同步开放 Unlimited SVG Bench（涵盖 15 个类别 500 张图像与 22,796 项细粒度视觉检查项），从布局、属性、动作、场景与关系五维评估矢量化保真度。

#### 技术原理

基于 DeepSeek-OCR 视觉编码与稀疏 MoE 架构演化：输入端将图像等比填充至 2048×2048 全局画布，经 DeepEncoder 压缩为 1024 视觉 Token；输出端由仅 0.5B 激活参数的 MoE 解码器自回归生成结构化 SVG 代码，支持 Transformers 与 vLLM 推理。

#### 应用场景

- **UI 图标、信息图与技术架构图矢量化**：将位图截图、海报元素或流程草图一键转换为可无限无损缩放、逐图层二次编辑的标准 SVG 文件。
- **CAD 工程图纸与统计图表数字化重建**：以低温度确定性解码精确还原线条几何关系与细小标注文字，辅助设计与文档排版复用。
- **AI 设计工具链本地离线插件集成**：凭借紧凑参数量与 vLLM 推理支持，低成本嵌入设计软件或前端开发工作流中提供私有化矢量化服务。

#### 开源与使用说明

采用 MIT 开源协议。需运行在配备支持 BF16 的 NVIDIA GPU 的 x86-64 Linux 环境中，官方推荐使用 `uv` 创建 Python 3.12 环境并安装指定版本 PyTorch、Transformers 或 vLLM 依赖，权重托管于 Hugging Face（`baidu/Unlimited-SVG`）与 ModelScope，亦可在线体验 Hugging Face Spaces 演示。

* 项目官网：https://unlimited-svg.github.io/
* GitHub 仓库：https://github.com/baidu/Unlimited-SVG

------------------------------------------------------------

<a id="curated-2026-paddle1-ernie-image"></a>
## ERNIE-Image – 擅长长文本渲染与结构化版式生成的 8B 单流 DiT 文生图开源大模型

#### 简介

ERNIE-Image 是百度文心团队开源的高性能文生图大模型，采用紧凑的 8B 单流扩散变换器（DiT）并内置轻量提示词增强器。项目同步发布 50 步通用版与经 DMD 蒸馏及 RL 优化的 8 步 Turbo 版，在密集长文本渲染、复杂指令遵循与海报漫画等结构化版式生成上表现突出，且 24GB 显存即可本地运行。

#### 核心功能

- **8B 紧凑单流 DiT 实现高性价比生图**：以 8B 参数体量在 GenEval、OneIG-EN/ZH 等公开评测集上展现领先的开源文生图综合实力。
- **卓越的中英文密集长文本渲染能力**：在 LongTextBench 中英文评测中表现亮眼，能够精准排版长段落文字，特别适合海报、信息图与 UI 界面设计。
- **复杂结构化构图与多对象指令遵循**：准确理解多主体空间关系与知识密集型提示，稳定生成漫画分镜、故事板、多面板组合及写实摄影与风格化作品。
- **双版本权衡质量与速度（含 8 步 Turbo）**：同时开源 50 步高保真 SFT 版本与 8 步高速高美学 Turbo 版本，并支持原生 Hugging Face Diffusers 与 SGLang 服务化部署。

#### 技术原理

采用单流 Diffusion Transformer（8B DiT）统一建模文本条件与潜空间图像块，前端可选串联内置轻量 Prompt Enhancer 丰富空间布局与细节语义；Turbo 版本进一步引入分布匹配蒸馏（DMD）结合强化学习后训练，将推理采样步数由 50 步压缩至 8 步并保持高美学与文字渲染准确度。

#### 应用场景

- **营销海报与中英文信息图自动生成**：直接生成包含清晰中英文标题、卖点文案与规整排版的宣传海报与知识卡片，减少后期人工加字环节。
- **漫画分镜、故事板与内容配图创作**：依托强结构化构图与指令遵循能力，快速产出连贯多格漫画、影视分镜与自媒体配图。
- **消费级 24GB 显存本地化生图服务**：借助单卡 24GB 显存门槛及 SGLang OpenAI 兼容接口，低成本搭建团队私有文生图 API 服务。

#### 开源与使用说明

采用 Apache-2.0 开源协议。可在 24GB 显存的消费级 GPU 上运行，支持通过最新版 Hugging Face Diffusers（`ErnieImagePipeline`）快速调用，亦支持使用 SGLang 一键启动 `/v1/images/generations` 服务接口；权重托管于 Hugging Face（`baidu/ERNIE-Image` 与 `baidu/ERNIE-Image-Turbo`）。

* GitHub 仓库：https://github.com/baidu/ERNIE-Image

------------------------------------------------------------

<a id="curated-2026-paddle1-paddledetection"></a>
## PaddleDetection – 覆盖目标检测、实例分割、多目标跟踪与关键点识别的飞桨端到端视觉检测套件

#### 简介

PaddleDetection 是基于百度飞桨（PaddlePaddle）构建的产业级目标检测端到端开源开发套件，系统覆盖通用目标检测、小目标检测、旋转框检测、实例分割、多目标跟踪、人脸检测与 2D 人体骨骼关键点识别等核心任务。除丰富的学术前沿与产业自研模型库外，套件重点打造了 PP-YOLOE、PP-PicoDet、PP-Tracking、PP-TinyPose、PP-Human 与 PP-Vehicle 等特色工具与落地范例，并与低代码工具 PaddleX 深度打通。

#### 核心功能

- **覆盖广泛的产业级特色模型矩阵**：内置高精度通用检测 PP-YOLOE、旋转框检测 PP-YOLOE-R、小目标检测 PP-YOLOE-SOD、超轻量移动端 PP-PicoDet 以及实时关键点模型 PP-TinyPose。
- **开箱即用的行业分析系统**：提供面向多目标跟踪的 PP-Tracking、实时行人分析工具 PP-Human（支持闯入、行为、属性与人流统计）和实时车辆分析工具 PP-Vehicle（支持车牌、车流、违章与属性分析）。
- **模块化设计与全流程打通**：以配置化方式解耦骨干网络、特征金字塔、检测头与数据增强组件，完整打通数据准备、模型选型、训练压缩到服务端与端侧部署全链路。
- **深度融合 PaddleX 低代码产线与多芯适配**：将目标检测、小目标检测与实例分割数十款模型整合为统一产线，支持极简 Python API 一键调用及英伟达 GPU、昆仑芯、昇腾、寒武纪与海光等多硬件无缝切换。

#### 技术原理

依托飞桨动静统一框架与 YAML 配置驱动的模块化注册机制，将多任务视觉检测算法抽象为可自由拼装的 Backbone、Neck、Head 与 PostProcess 组件；配合量化蒸馏压缩工具与 Paddle Inference / Paddle Lite 等多端推理引擎，实现从云端高吞吐服务到移动端毫秒级实时检测的一致性精度与性能表现。

#### 应用场景

- **智慧交通与安防视频分析**：直接复用 PP-Vehicle 与 PP-Human 产线快速落地车牌识别、违章抓拍、客流统计、区域闯入告警与多目标跨镜追踪。
- **工业质检、遥感与航拍小目标检测**：结合 PP-YOLOE-R 旋转框检测与 PP-YOLOE-SOD 小目标检测方案精准识别电路板缺陷、航拍舰船与密集微小目标。
- **移动端与边缘端实时视觉应用**：借助 PP-PicoDet 与 PP-TinyPose 在手机、嵌入式芯片或健身镜等低算力设备上实现高帧率目标检测与人体姿态估计。

#### 开源与使用说明

采用 Apache-2.0 开源协议。需预先安装适配硬件的 PaddlePaddle 框架，再克隆仓库或安装依赖即可按配置文件启动训练、评估与导出部署；也可通过飞桨低代码工具 PaddleX 的统一 Python API 或命令行一键调用其整合后的检测与实例分割产线。

* GitHub 仓库：https://github.com/PaddlePaddle/PaddleDetection

------------------------------------------------------------

<a id="curated-2026-paddle1-paddleseg"></a>
## PaddleSeg – 内置 45+ 算法覆盖语义分割、全景分割、交互分割与抠图的飞桨图像分割套件

#### 简介

PaddleSeg 是基于飞桨（PaddlePaddle）打造的端到端高性能图像分割开源开发套件，内置 45 种以上主流分割算法与 140 余个高质量预训练模型，全面覆盖语义分割、交互式分割、图像抠图（Image Matting）、全景分割、多标签分割以及 3D 医学分割与图像异常检测等任务。套件提供配置化驱动与 API 两种开发模式，打通数据标注、训练、量化蒸馏压缩到多端部署全流程，并已接入 PaddleX 低代码产线。

#### 核心功能

- **四大核心分割能力与丰富模型库**：涵盖 PP-LiteSeg、PP-MobileSeg、DeepLabV3+、OCRNet、SegFormer、MobileSAM 等 45+ 语义/全景/交互分割与抠图网络，以及 SFTPM 等图像异常检测算法。
- **高性能多卡训练与量化压缩**：内置多进程异步 I/O、多卡并行训练与飞桨显存优化策略，并支持对 PP-LiteSeg、PP-MobileSeg、OCRNet、SegFormer-B0 等模型执行量化蒸馏压缩以加速部署。
- **高度模块化与配置驱动扩展**：解耦数据预处理、骨干网络、分割头与损失函数组件，支持通过简单修改配置自由组合定制满足不同精度与时延预算的模型。
- **接入 PaddleX 低代码与国产多硬件**：通过 PaddleX 将通用语义分割与异常检测模型整合为低代码产线，支持英伟达 GPU 及昆仑芯、昇腾、寒武纪、海光等主流国产算力无缝切换。

#### 技术原理

基于飞桨动态图开发与静态图导出机制构建模块化分割框架，结合多尺度特征融合解码器、轻量实时骨干设计（如 PP-LiteSeg/PP-MobileSeg 的高效上下文聚合模块）以及量化感知蒸馏压缩（ACT），在像素级密集预测任务中平衡高 mIoU 精度与边缘端实时推理速度。

#### 应用场景

- **工业表面缺陷检测与遥感地物解译**：应用高分辨率语义分割与异常检测算法自动定位制造瑕疵、道路裂缝、农田边界或遥感建筑分布。
- **医疗影像病灶与器官分割**：依托多标签分割、3D 分割及 U-Net 家族网络辅助 CT、MRI 与病理切片中的精细区域勾画。
- **视频会议人像抠图与交互式智能标注**：利用 Image Matting 与 MobileSAM 实现实时虚拟背景替换、电商商品抠图以及半自动像素级数据标注。

#### 开源与使用说明

采用 Apache-2.0 开源协议。安装 PaddlePaddle 后克隆仓库或通过 `pip install paddleseg` 即可按 YAML 配置文件与官方教程执行训练、压缩与端到端部署；如需低代码体验，也可直接通过 PaddleX Python API 一键调用语义分割与异常检测产线。

* 项目官网：https://arxiv.org/abs/2101.06175
* GitHub 仓库：https://github.com/PaddlePaddle/PaddleSeg

------------------------------------------------------------

<a id="curated-2026-paddle1-paddleclas"></a>
## PaddleClas – 涵盖产业骨干网络、PP-ShiTuV2 图像识别与实用分类模型的飞桨视觉识别套件

#### 简介

PaddleClas 是飞桨面向工业界与学术界长期沉淀的开源图像分类、图像检索与视觉识别工具套件（最新正式大版本为 v2.6 系列并持续与 PaddleX 协同维护）。项目不仅汇集了大量前沿分类骨干网络与自研的 PP-HGNet、PP-LCNet 系列及 SSLD 半监督知识蒸馏方案，还推出了超轻量通用图像识别系统 PP-ShiTuV2、实用图像分类方案 PULC 以及人脸识别与多标签分类能力，助力视觉识别任务高效落地。

#### 核心功能

- **产业特色骨干与 SSLD 蒸馏体系**：自研并开源高精度骨干 PP-HGNet、移动端超轻量骨干 PP-LCNet/PP-LCNetv2 以及 SSLD 半监督知识蒸馏方案，在保持速度的同时显著提升分类精度。
- **PP-ShiTuV2 超轻量图像识别系统**：集主体检测、特征提取（支持 CLIP 与轻量骨干）与向量检索库管理工具于一体，覆盖商品识别、垃圾分类、航拍识别等 20+ 业务场景并提供 Android 端侧 Demo。
- **多标签分类、人脸识别与 PULC 实用方案**：覆盖通用单标签分类、多标签属性识别（如 PP-HGNetV2_ML）、人脸识别（MobileFaceNet/ResNet50_face）以及兼顾精度与速度的 PULC 产业分类范例。
- **融合 PaddleX 低代码产线与多芯部署**：依托 PaddleX 将通用图像分类、多标签分类、通用图像识别与人脸识别近百个模型整合为 6 条产线，支持英伟达 GPU 与多款国产 AI 芯片无缝切换。

#### 技术原理

结合高效视觉骨干网络架构设计（针对 CPU/GPU 硬件特性优化卷积与算子排布）、半监督知识蒸馏与度量学习（Metric Learning）特征表征技术；在未知类别扩展的图像识别场景下，PP-ShiTuV2 采用“主体检测 + 特征嵌入 + 向量近邻检索”范式，使新增品类仅需更新特征库而无需重新训练模型。

#### 应用场景

- **智慧零售商品识别与拍照搜同款**：利用 PP-ShiTuV2 图像识别与库管理工具快速构建支持动态增删 SKU 的无人零售货柜与以图搜图系统。
- **内容审核、工业分拣与多属性标注**：应用 PULC 与多标签分类模型自动识别车辆/行人属性、农作物病虫害、垃圾类别及图文违规内容。
- **人脸核验与移动端视觉分类底座**：采用轻量级 PP-LCNet 或 MobileFaceNet 在手机、闸机与边缘摄像头上实现低延迟视觉分类与特征比对。

#### 开源与使用说明

采用 Apache-2.0 开源协议。需配合飞桨 PaddlePaddle 框架安装使用，既可克隆仓库按中文文档执行自定义分类/识别模型训练与部署，也可通过飞桨 PaddleX 的统一命令与 Python API 快速调用整合后的分类与识别产线。

* GitHub 仓库：https://github.com/PaddlePaddle/PaddleClas

------------------------------------------------------------

<a id="curated-2026-paddle1-parl"></a>
## PARL（飞桨强化学习框架） – 支持千核 CPU 与多卡 GPU 高并发采样的飞桨分布式强化学习框架与算法库

#### 简介

PARL（PaddlePaddle Reinforcement Learning）是百度飞桨开源的灵活、高效且面向大规模分布式训练的强化学习框架。项目以简洁的 `Model`、`Algorithm`、`Agent` 三层递归抽象清晰解耦网络定义、参数更新逻辑与环境交互流程，并创新提供单行装饰器 `@parl.remote_class` 实现的透明分布式并行架构，可轻松调度数千 CPU 采样节点与多 GPU 训练节点，同时稳定复现大量经典与前沿强化学习算法（含基于 GPU 的自动驾驶仿真强化学习方案 Waymax-RL）。

#### 核心功能

- **高可复现的经典与前沿 RL 算法库**：内置稳定复现众多具有影响力的离散/连续控制、多智能体与离线强化学习算法，并纳入面向 GPU 自动驾驶仿真的 Waymax-RL 实践。
- **单行装饰器级大规模分布式并行**：通过 `@parl.remote_class` 与 `parl.connect()` 两个步骤即可将本地 Python 类无痛迁移至远端 CPU 集群并行执行，实现 Actor-Learner 异步解耦与千核级并发采样。
- **三层清晰抽象与高组件复用性**：通过 `Model`（策略/价值前向网络）、`Algorithm`（梯度更新机制）与 `Agent`（环境数据桥接）抽象，只需替换前向网络即可直接复用既有算法至新任务。
- **面向工程安全的集群通信说明**：官方文档与仓库同步提供 `xparl` 分布式集群部署、安全配置与多框架适配指南，便于大规模实验稳定运维。

#### 技术原理

核心采用解耦式三层抽象与分布式对象代理（xparl）：底层通过轻量 RPC 将标注 `@parl.remote_class` 的环境交互 Actor 实例调度至远端大规模 CPU 集群并行采集轨迹数据，本地或多卡 GPU 上的 Learner 节点则专注于高吞吐策略梯度更新，显著缩短仿真环境采样瓶颈导致的整体训练耗时。

#### 应用场景

- **自动驾驶仿真与机器人运动控制**：依托高并发仿真采样与 GPU-RL 加速能力（如 Waymax-RL），训练复杂决策规划与连续控制策略。
- **游戏 AI、调度优化与推荐策略学习**：将已有 DQN、PPO、SAC、IMPALA 等成熟分布式算法快速迁移至物流调度、资源分配或复杂博弈环境。
- **强化学习算法教学与大规模并行实验**：利用简洁清晰的 `Model/Algorithm/Agent` 模块边界快速实现新算法变体并在多机集群上开展消融验证。

#### 开源与使用说明

采用 Apache-2.0 开源协议。可通过 `pip install parl` 安装核心库与 `xparl` 分布式集群工具，结合官方中英文文档与仓库 `examples/` 下的完整算法范例快速开展单机或大规模多机分布式强化学习训练。

* 项目官网：https://parl.readthedocs.io/
* GitHub 仓库：https://github.com/PaddlePaddle/PARL

------------------------------------------------------------

<a id="curated-2026-paddle1-paddlehelix"></a>
## PaddleHelix（螺旋桨生物计算） – 覆盖全原子生物分子结构预测（HelixFold3）与药物研发的飞桨生物计算工具集

#### 简介

PaddleHelix（百度飞桨“螺旋桨”生物计算平台）是基于 PaddlePaddle 构建的开源生物计算与 AI 制药算法工具集，聚焦大规模表征学习与多任务深度学习在生命科学领域的前沿突破。仓库系统开源了复现并迭代 AlphaFold3 全原子生物分子结构预测能力的 HelixFold3 / HelixFold3.2、蛋白-配体对接预训练模型 HelixDock、蛋白复合物预测模型 HelixFold-Multimer、无 MSA 蛋白折叠 HelixFold-Single 以及 RNA 语言模型与分子优化算法，助力药物发现与蛋白质工程研究。

#### 核心功能

- **HelixFold3 / 3.2 全原子生物分子结构预测**：开源支持蛋白质、核酸与常规小分子配体复合结构高精度预测的代码与参数，并在 HelixFold3.2 中进一步提升蛋白相关任务与结构质量。
- **覆盖蛋白对接与复合物预测全链条**：包含面向蛋白-配体结合构象预测的预训练模型 HelixDock，以及专注抗原-抗体与多肽-蛋白复合物结构预测的 HelixFold-Multimer。
- **无 MSA 蛋白折叠与多用途 RNA 表征**：涵盖发表于 Nature Machine Intelligence 的无多序列比对蛋白结构预测方法 HelixFold-Single 及面向 RNA 序列的多任务预训练语言模型研究。
- **药物分子优化与在线预测平台协同**：集成样本高效的分子属性优化方法 HelixMO，同时配套 PaddleHelix 在线结构预测平台与高通量 API 服务供科研与产业选用。

#### 技术原理

依托飞桨深度学习框架针对生物大分子几何结构与多模态生化序列特点构建专用神经网络：融合多尺度表征预训练、扩散式全原子三维坐标生成（HelixFold3 系列）、蛋白语言模型嵌入（消除传统 MSA 检索耗时）以及大规模构象对接预训练技术，在原子级空间精度与计算效率间实现突破。

#### 应用场景

- **结构生物学与蛋白质/核酸复合物解析**：预测未知蛋白质、RNA/DNA 及蛋白-小分子复合物的三维空间结构，加速生命科学机理研究。
- **创新药早期发现与抗原-抗体设计**：利用 HelixDock 与 HelixFold-Multimer 评估候选小分子结合构象、筛选高亲和力抗体并开展分子性质定向优化。
- **AI4Science 生物基础模型学术研究**：基于开源代码、技术报告与顶刊发表成果复现前沿生物分子建模方法并拓展下游任务。

#### 开源与使用说明

代码仓库遵循 CC BY-NC-SA 4.0（Attribution-NonCommercial-ShareAlike 4.0 International）非商业学术共享许可，HelixFold3 开源权重亦面向非商业学术研究开放（商业或高通量应用官方另提供云端在线平台与付费 SDK/API）。研究者可克隆仓库并参照 `apps/protein_folding/helixfold3` 等子目录说明部署运行。

* GitHub 仓库：https://github.com/PaddlePaddle/PaddleHelix
* 螺旋桨在线预测平台：https://paddlehelix.baidu.com/app/all/helixfold3/forecast

------------------------------------------------------------

<a id="curated-2026-paddle1-paddlemix"></a>
## PaddleMIX – 融合多模态理解大模型、PPDiffusers 扩散生成与 Fast-Diffusers 加速的飞桨多模态套件

#### 简介

PaddleMIX（Paddle Multimodal Integration and eXploration）是百度飞桨开源的一站式多模态大模型与扩散生成开发套件，系统整合了大规模视觉语言理解预训练模型、图像与视频扩散生成工具箱 PPDiffusers 以及多模态数据处理工具 DataCopilot。套件同步自研并开源了文档理解多模态大模型 PP-DocBee、通用可控视频生成模型 PP-VCtrl 与 Fast-Diffusers 推理加速工具包，全面支持端到端分布式训推落地。

#### 核心功能

- **前沿多模态理解模型库与高性能推理**：全面兼容 Qwen2/2.5-VL、DeepSeek-VL2、InternVL2 等主流多模态大模型，并开源自研端到端文档理解模型 PP-DocBee 与针对多模态模型的优化推理部署方案。
- **PPDiffusers 生成生态与可控视频生成**：内置 PPDiffusers 扩散引擎，支持 FLUX、Stable Diffusion 3/3.5 与 ControlNet，并发布自研通用视频生成控制模型 PP-VCtrl 覆盖人物动画与视频编辑。
- **Fast-Diffusers 扩散模型推理加速工具包**：集成 T-gate、PAB、TeaCache、TaylorSeer 及自研 SortBlock、CG-Taylor 等免训练（Training-Free）加速算法，以及 PCM、DMD2 时间步蒸馏方案（提供 FLUX-dev 4 步蒸馏模型），实现 2 倍以上端到端加速。
- **DataCopilot 多模态数据治理**：配套多模态数据处理工具箱与自研数据质量标签模型 PP-InsCapTagger，可在保持模型精度前提下大幅精简冗余训练数据、提升预训练效率。

#### 技术原理

基于飞桨分布式训练框架与深度学习编译器构建，统一承载视觉语言对齐（ViT + LLM）与扩散生成（UNet/DiT + Flow Matching）两大多模态范式；在推理侧通过缓存复用、特征泰勒预测（TaylorSeer/CG-Taylor）与少步一致性蒸馏显著压缩扩散去噪步数和时延。

#### 应用场景

- **复杂图文文档理解与多模态问答**：基于 PP-DocBee 或 Qwen2.5-VL 方案构建面向财务报表、扫描合同、科研图表的高精度视觉文档解析系统。
- **高效 AIGC 文生图与可控视频创作**：借助 PPDiffusers 与 Fast-Diffusers 加速工具低延迟部署 FLUX/SD3.5 图像生成，或结合 PP-VCtrl 开展人物动画与可控视频编辑。
- **企业级多模态训练数据清洗与模型微调**：使用 DataCopilot 与 PP-InsCapTagger 自动化筛选高价值图文语料并执行高效分布式微调。

#### 开源与使用说明

采用 Apache-2.0 开源协议。克隆仓库后创建虚拟环境并按官方指南一键安装适配版本 PaddlePaddle 与依赖包，即可运行多模态理解微调、PPDiffusers 图像/视频生成以及 Fast-Diffusers 推理加速示例。

* GitHub 仓库：https://github.com/PaddlePaddle/PaddleMIX

------------------------------------------------------------

<a id="curated-2026-paddle1-paddleyolo"></a>
## PaddleYOLO – 一站式汇聚 PP-YOLOE+、RT-DETR 与全系列 YOLO 检测模型的飞桨专用模型库

#### 简介

PaddleYOLO 是百度飞桨基于 PaddleDetection 独立维护的 YOLO 系列目标检测专用开源模型库，专门收录并统一适配全谱系 YOLO 架构与实时检测器。由于开源协议隔离考量，仓库集中提供了 YOLOv3、PP-YOLO、PP-YOLOv2、PP-YOLOE、PP-YOLOE+、RT-DETR、YOLOX、RTMDet 以及 YOLOv5、YOLOv6、YOLOv7、YOLOv8、YOLOv10、YOLO11 等多代经典与主流 YOLO 模型的飞桨完整训练、评估、推理与导出实现。

#### 核心功能

- **全谱系 YOLO 与实时检测器一站式集合**：在单一代码库中统一实现 PP-YOLOE+、RT-DETR、YOLOv5/v6/v7/v8/v10/11、YOLOX、YOLOv5u/v7u、YOLOv6Lite 与 RTMDet 等十余个热门系列。
- **统一配置驱动的训推评测流水线**：所有模型共享一致的 YAML 配置格式与 `tools/train.py`、`eval.py`、`infer.py` 命令脚本，支持单卡/多卡分布式训练、混合精度（`--amp`）与边训边评（`--eval`）。
- **完善的 COCO 模型库与导出测速工具**：提供丰富的 COCO 预训练权重、逐类别 mAP 评估以及标准推理模型导出与端到端测速脚本。
- **与 PaddleDetection 生态职责清晰互补**：将采用 GPL-3.0 许可的 YOLO 变体独立维护在 PaddleYOLO，而 Apache-2.0 许可的 PP-YOLO 系列最新特性亦在 PaddleDetection 同步优先演进。

#### 技术原理

沿用 PaddleDetection 的模块化配置引擎与飞桨动态图/静态图转换能力，统一封装不同版本 YOLO 家族的骨干网络、多尺度特征融合颈部、无锚框/有锚框检测头与标签分配策略（如 Task-Aligned Assigner、无 NMS 端到端检测等），方便在相同数据增强与评测基准下横向比较各代检测器的精度与帧率权衡。

#### 应用场景

- **飞桨生态内多代 YOLO 模型横向选型对比**：在自定义数据集上仅修改配置文件路径即可快速对比 PP-YOLOE+、RT-DETR 与 YOLOv8/v10/11 的精度与推理速度。
- **实时目标检测快速迁移与工业部署**：复用丰富的 COCO 预训练权重执行混合精度微调，并一键导出静态图模型对接飞桨推理引擎部署。
- **学术与工程 YOLO 改进实验基线**：依托统一规范的数据加载与评价脚本，快速验证自定义注意力模块、损失函数或轻量骨干的真实 mAP 提升。

#### 开源与使用说明

采用 GPL-3.0 开源协议（注意其强传染性许可与 Apache-2.0 协议的 PaddleDetection 有别，商用闭源项目请结合许可合规评估或优先选用 PaddleDetection 中的 Apache-2.0 模型）。需 Python 3.7+ 与 PaddlePaddle 2.4.2+ 环境，克隆仓库并 `pip install -r requirements.txt` 后即可按统一脚本启动训练与部署。

* GitHub 仓库：https://github.com/PaddlePaddle/PaddleYOLO

------------------------------------------------------------

<a id="curated-2026-paddle1-paddlets"></a>
## PaddleTS – 覆盖预测、异常检测、分类与自动调优的飞桨深度时间序列建模 Python 工具库

#### 简介

PaddleTS 是基于百度飞桨（PaddlePaddle）开发的易用且可扩展的深度时间序列建模开源 Python 库，面向领域专家与行业开发者提供涵盖统一时序数据结构（`TSDataset`）、探索性分析、数据转换、前沿深度模型、自动超参调优（AutoTS）与模型集成（Ensemble）的完整能力栈，覆盖时序预测、表征学习、异常检测与时序分类四大任务，并已与 PaddleX 低代码产线无缝融合。

#### 核心功能

- **紧跟前沿的深度时序模型矩阵**：内置 PatchTST、TimesNet、DLinear/NLinear/RLinear、Nonstationary、TiDE、TFT、SCINet、NBEATS、NHiTS、Informer 等预测模型，TS2Vec/CoST 表征模型，以及 AnomalyTransformer、USAD、MTAD_GAT 等异常检测与 CNN/InceptionTime 分类模型。
- **统一时序数据结构与预处理分析算子**：通过 `TSDataset` 统一表达单目标/多目标及多类协变量，内置缺失值填充、异常值处理、归一化、时间协变量提取与统计摘要分析算子。
- **AutoTS 自动调优与第三方生态集成**：内置支持多类超参数优化（HPO）算法的 AutoTS 模块和时序模型集成学习能力，并支持无缝集成 `scikit-learn` 与 `pyod` 等第三方机器学习库。
- **接入 PaddleX 低代码与多芯硬件部署**：通过 PaddleX 将时序预测、异常检测与分类 13 款核心算法整合为 3 条产线，支持统一命令/API 一键调用及英伟达 GPU 与多款国产算力无缝切换。

#### 技术原理

构建在飞桨深度学习引擎之上，将时序滑窗切片、协变量对齐、训练回调、损失函数与 GPU 加速封装为统一抽象基类，使研发人员编写新时序网络时仅需聚焦网络前向结构本身；同时结合可插拔变换管道（Transform）与 HPO 自动调优器，形成从原始脏时序数据到高精度集成模型的自动化建模闭环。

#### 应用场景

- **能源电力、销量与云资源多变量预测**：应用 PatchTST、TimesNet、DLinear 或 TFT 融合已知未来协变量与历史观测，构建高精度多步预测服务。
- **工业设备与运维监控无监督异常检测**：利用 AnomalyTransformer、USAD 或 MTAD_GAT 自动捕捉多传感器指标中的隐蔽异常波动与早期故障征兆。
- **低代码时序分析与自动建模实验**：借助 AutoTS 自动超参寻优与 PaddleX 产线，让业务分析师或算法工程师快速交付可部署的时序预测与分类方案。

#### 开源与使用说明

采用 Apache-2.0 开源协议。需配合飞桨 PaddlePaddle 环境安装使用，既可作为 Python 库按官方教程灵活定制 `TSDataset`、深度模型与 AutoTS 调优流程，也可直接通过飞桨 PaddleX 的低代码产线一键体验时序预测、异常检测与分类任务。

* GitHub 仓库：https://github.com/PaddlePaddle/PaddleTS

------------------------------------------------------------

**[⬆ 返回README目录](../README.md#目录)**
**[⬆ Back to Contents](../README-EN.md#contents)**

### 📱 关注微信公众号「汀丶人工智能」
🔥 精选AI前沿资讯 | 📚 深度技术解读 | 💡 实战案例分享

### 🤝 欢迎加入AI Compass知识星球
🎯 **更深入的内容** - 独家教程、项目实战、面试指导  
⚡ **更高的更新频率** - 高频资讯推送、专家答疑、技术交流  
🎁 **限时优惠** - 与数千名AI学习者一起成长！
  * [AI Compass知识星球](https://t.zsxq.com/Tj1eS)
  * [🎫 AI Compass知识星球优惠券](https://github.com/tingaicompass/AI-Compass/blob/main/picture/minor/KnowledgePlanet.md)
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
* [头条📬](https://www.toutiao.com/c/user/token/CibMhQp-m54oOK09Qr2b5hQaP30wkHS5nRQOGBe-PwCC_p4ghUbm5hpJCjwAAAAAAAAAAAAAUUwQm6LbwA-37JcemsBc23fijN_PItOikm6q7g3_xBr860PDUFC3GT2sdcuu5AvqCbEQwpqlDhjDxYPqBCIBAxiuxzM=/)
* [抖音🎶](https://www.douyin.com/user/MS4wLjABAAAAueWcVIwx8wFDrY8bOM5i5Ex_habndHvNSksmgDotgKE)
* [小红书📕](https://www.xiaohongshu.com/user/profile/605c395e000000000100108b)

</td>
</tr>
</table>
