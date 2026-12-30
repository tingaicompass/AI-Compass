# 0.蘑菇书&猫书-强化学习书籍

强化学习模块构建了从理论学习到项目实战的完整RL技术生态，为强化学习研究者和工程师提供系统化的智能决策解决方案。该模块系统性地整理了蘑菇书、深度强化学习原理与实践等经典理论教材，以及Google Dopamine、Facebook ReAgent、Ray、DI-ENGINE、ElegantRL、MARL库、SLM Lab、Spinning Up in Deep RL、Stable Baselines3、Tianshou等10+个主流强化学习框架和工具库。技术栈涵盖了Unity ML-Agents强化学习环境、Gymnasium案例合集等实验平台，深入介绍了Rainbow、SAC、TD3、DDPG、A2C、PPO等单智能体算法，以及MADDPG、QMIX等多智能体算法的实现原理和应用场景。

模块详细解析了价值函数逼近、策略梯度方法、深度强化学习、多智能体协作等核心技术，以及探索与利用平衡、样本效率优化、训练稳定性等关键技术挑战的解决方案。内容包括环境建模、奖励设计、网络架构、超参数调优等完整的RL开发流程，以及分布式训练、模型部署、性能评估等工程化实践技术。此外，还提供了斗地主AI、王者荣耀AI、股票量化交易、五子棋AI、扑克AI等丰富的项目案例，涵盖游戏AI、金融量化、策略博弈等多个应用领域，帮助开发者掌握从算法研究到产业应用的完整强化学习技术栈，实现复杂决策问题的智能化解决方案。

- [强化学习蘑菇书](https://datawhalechina.github.io/easy-rl/#/chapter1/chapter1)
- [深度强化学习：原理与实践](https://github.com/chenzomi12/Deep-Reinforcement-Learning)

<!-- ai-compass:topic-stats start -->
> 📊 **专题健康度**：收录 **34** 项 · 🟢 活跃 **27** 项（79%） · 🔓 开源 **33** 项 · 🖼️ 活跃图文覆盖 **100%** · 🕒 巡检 **2026-12-30** · [🔍 交互式筛选全部项目](https://tingaicompass.github.io/AI-Compass/zh/explore/)
<!-- ai-compass:topic-stats end -->

<!-- ai-compass:top-picks start -->
### ⚡ 核心选型速查矩阵

> 基于 `content-meta/projects_index.json` 已核验活跃（`active`）项目精选，点击项目名直达本页详解：

| 项目 | 形态 | 核心定位 | 最近更新 |
| --- | --- | --- | --- |
| [RAY](#ray) | 开源 ⭐44.7k | 开源的统一框架，旨在简化大规模人工智能（AI）和 Python 应用的开发与部署 | 2026-12-30 |
| [量化交易](#item-1d031314) | 开源 ⭐21.9k | AI4Finance Foundation… | 2026-12-30 |
| [强化学习环境](#item-37ec63d3) | 开源 ⭐20.0k | 本总结综合了Unity ML-Agents工具包与强化学习Discord社区维基 | 2026-12-14 |
| [MuJoCo](#curated-2026-mujoco) | 开源 ⭐19.5k | 由 Google DeepMind 维护的开源通用物理仿真引擎 | 2026-12-30 |
| [Stable Baselines3](#stable-baselines3) | 开源 ⭐14.2k | 基于 PyTorch 的强化学习 算法的可靠实现集合 | 2026-12-11 |
| [天授tianshou](#tianshou) | 开源 ⭐11.1k | Tianshou（天授）是一个基于纯 PyTorch… | 2026-12-23 |
| [CleanRL](#curated-2026-cleanrl) | 开源 ⭐10.8k | 发表于 JMLR 的开源深度强化学习算法库，以“单文件独立实现”理念著称 | 2026-04-20 |
<!-- ai-compass:top-picks end -->

## 目录

1. [强化学习库推荐](#强化学习库推荐)
2. [0.Pearl](#pearl)
3. [0.RAY](#ray)
4. [DI-ENGINE](#di-engine)
5. [ElegantRL “小雅”](#elegantrl)
6. [MARL库推荐](#marl)
7. [SLM Lab](#slm-lab)
8. [Spinning Up in Deep RL](#spinning-up-in-deep-rl) [已归档]
9. [Stable Baselines3](#stable-baselines3)
10. [天授tianshou](#tianshou)
11. [强化学习库](#item-bf3d0365)
12. [强化学习环境](#item-37ec63d3)
13. [0.强化学习gym案例合集--简单调用即可](#0强化学习gym案例合集--简单调用即可)
14. [智能体算法](#item-b35010e9) [已归档]
15. [单智能体算法](#item-37a5d059) [停更]
16. [多智能体算法](#item-39125b05)
17. [5. RL项目案例](#5-rl项目案例)
18. [AI玩王者荣耀](#ai-037c4095)
19. [基于DDPG算法的股票量化交易](#ddpg) [已归档]
20. [强化学习下五子棋](#item-40f25058) [已归档]
21. [强化学习打扑克](#item-53555af5) [已归档]
22. [量化交易](#item-1d031314)
23. [MuJoCo – Google DeepMind 开源的高精度多关节接触动力学通用物理仿真引擎](#curated-2026-mujoco)
24. [CleanRL – 单文件高可读、基准完备的科研级深度强化学习算法参考实现库](#curated-2026-cleanrl)
25. [TorchRL – PyTorch 官方开源的 TensorDict 原生模块化强化学习与决策框架](#curated-2026-torchrl)
26. [PettingZoo – Farama 基金会维护的多智能体强化学习（MARL）标准环境接口库](#curated-2026-pettingzoo)
27. [MuJoCo Playground – MuJoCo 官方打造的 GPU 加速并行强化学习与 Sim-to-Real 机器人套件](#curated-2026-mujoco-playground)
28. [d3rlpy – 兼顾科研与工程落地的 Python 离线深度强化学习代表性算法库](#curated-2026-d3rlpy) [停更]
29. [EnvPool – 基于 C++ 线程池的高吞吐通用强化学习并行环境执行引擎](#curated-2026-envpool)
30. [RL-Games – 面向 GPU 向量化仿真与 Sim-to-Real 的高性能 PyTorch 强化学习库](#curated-2026-rl-games)
31. [PufferLib – 面向极速采样与大规模并行训练的开源高性能强化学习库](#curated-2026-pufferlib)
32. [RSL-RL – ETH Zurich 开源面向机器人的轻量级 GPU 加速强化学习库](#curated-2026-rsl-rl)
33. [Gymnasium Robotics – Farama 基金会维护的 MuJoCo 标准机器人强化学习仿真环境集](#curated-2026-gymnasium-robotics)
34. [skrl – 支持 PyTorch、JAX 与 NVIDIA Warp 的模块化多框架强化学习库](#curated-2026-skrl)
35. [JaxMARL – 基于 JAX 的 GPU 端到端向量化多智能体强化学习环境与算法库](#curated-2026-jaxmarl)
36. [Unitree RL MJLab – 宇树科技官方基于 MuJoCo 与 mjlab 的全系机器人强化学习训练与真机部署库](#curated-2026-unitree-rl-mjlab)
37. [BenchMARL – Meta FAIR 开源基于 TorchRL 的标准化可复现多智能体强化学习基准库](#curated-2026-benchmarl)

# 强化学习库推荐

![Snipaste_2025-07-19_15-14-55.png](https://free.picui.cn/free/2025/07/19/687b460b76d0e.png)

- [强化学习库合集](https://github.com/wwxFromTju/awesome-reinforcement-learning-lib)
- [google/dopamine: Dopamine is a research framework for fast prototyping of reinforcement learning algorithms.](https://github.com/google/dopamine/)
- [facebookresearch/ReAgent: A platform for Reasoning systems (Reinforcement Learning, Contextual Bandits, etc.)](https://github.com/facebookresearch/ReAgent/)
- [alex-petrenko/sample-factory: High throughput synchronous and asynchronous reinforcement learning](https://github.com/alex-petrenko/sample-factory)
- [astooke/rlpyt: Reinforcement Learning in PyTorch](https://github.com/astooke/rlpyt)
- [tensorlayer/TensorLayer: Deep Learning and Reinforcement Learning Library for Scientists and Engineers](https://github.com/tensorlayer/TensorLayer/)
- [pfnet/pfrl: PFRL: a PyTorch-based deep reinforcement learning library](https://github.com/pfnet/pfrl/)
- [rail-berkeley/rlkit: Collection of reinforcement learning algorithms](https://github.com/rail-berkeley/rlkit/)

-----------------------------------------------------------

<a id="pearl"></a>
## 0.Pearl
<!-- ai-compass:meta status=active pushed=2026-12-08 stars=3042 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 3.0k · 🕒 2026-12-08 · 🔗 [GitHub](https://github.com/facebookresearch/pearl)
<!-- ai-compass:badge end -->

### 简介
Pearl是Meta（原Facebook Research）开源的一个生产就绪的强化学习（RL）AI代理库，旨在帮助研究人员和开发者构建强化学习AI代理。它专注于长期累积反馈而非短期反馈，并能适应数据有限的环境，强调其在实际生产环境中的可用性和高效性。

![Snipaste_2025-07-19_15-15-12.png](https://free.picui.cn/free/2025/07/19/687b460b4437f.png)

### 核心功能
*   **强化学习AI代理开发与部署：** 提供构建和在生产环境中部署强化学习AI代理的能力。
*   **生产环境适用性：** 设计用于应对实际生产挑战，具备高稳定性、模块化和可扩展性。
*   **长期反馈优化：** 代理能够优先考虑长期累积奖励，以实现更全局和最优的决策。
*   **有限数据环境适应：** 能够在数据稀疏或不充分的环境中有效学习和适应。

### 技术原理
Pearl的核心技术原理在于构建能通过与环境持续交互来自主学习最优行为策略的智能体。这涉及：
*   **马尔可夫决策过程（MDP）建模：** 将现实问题抽象为MDP，定义状态、动作、奖励和转移概率。
*   **深度强化学习算法：** 可能包含Q-learning、SARSA、Actor-Critic、PPO、DQN等多种先进的深度强化学习算法实现，通过神经网络逼近值函数或策略函数。
*   **离策略与在策略学习：** 支持智能体从旧数据或探索行为中学习，以及从当前策略的交互中学习。
*   **模块化与可插拔架构：** 采用高度模块化的设计，允许研究人员和工程师轻松插入自定义组件，如不同的神经网络架构、优化器、经验回放机制等。
*   **高效的数据管道与并行计算：** 为满足生产环境的高吞吐量和低延迟需求，可能包含优化的数据处理流程、分布式训练和推理能力。
*   **基准测试与性能优化：** 提供基准测试工具和优化实践，以确保代理在真实世界场景中的性能和鲁棒性。

### 应用场景
*   **广告投放与个性化推荐：** 优化广告展示策略和商品推荐，以最大化用户长期价值和平台收益。
*   **金融科技：** 开发智能交易系统、风险管理策略和个性化金融产品推荐。
*   **资源管理与调度：** 在云计算、通信网络或物流系统中优化资源分配和任务调度。
*   **工业自动化与控制：** 实现智能制造、机器人控制和工业过程优化。
*   **自动驾驶与机器人：** 在复杂动态环境中进行决策规划和行为控制。
*   **内容创作与个性化内容分发：** 优化内容推荐算法，提升用户参与度和满意度。


- [facebookresearch/Pearl: A Production-ready Reinforcement Learning AI Agent Library brought by the Applied Reinforcement Learning team at Meta.](https://github.com/facebookresearch/pearl)

------------------------------------------------------------

<a id="ray"></a>
## 0.RAY
<!-- ai-compass:meta status=active pushed=2026-12-30 stars=44659 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 44.7k · 🕒 2026-12-30 · 🔗 [GitHub](https://github.com/ray-project/ray/)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://github.com/ray-project/ray/raw/master/doc/source/images/ray_header_logo.png" alt="0.RAY 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介
Ray 是一个开源的统一框架，旨在简化大规模人工智能（AI）和 Python 应用的开发与部署。它提供了一个计算层，用于处理并行计算，使开发者无需成为分布式系统专家，即可将应用从单机扩展到集群。Ray 通过抽象复杂的分布式计算细节，帮助用户高效地构建和运行分布式机器学习工作流。

### 核心功能
*   **分布式扩展：** 提供简单、通用的API，支持将Python和AI应用从笔记本电脑扩展到大型集群。
*   **简化并行编程：** 引入任务（Tasks）和Actor等可扩展的计算原语，实现无痛的并行编程。
*   **AI库生态：** 包含一系列专门为加速机器学习工作负载设计的AI库，例如用于强化学习的RLlib。
*   **统一框架：** 将分布式运行时与AI库集成，提供端到端的机器学习工作流支持。

### 技术原理
Ray 的核心是一个分布式运行时（Distributed Runtime），它管理着集群中的计算资源和任务调度。其主要技术原理包括：
*   **任务（Tasks）：** 允许用户将Python函数转换为异步执行的远程任务，由Ray自动分配到集群中的工作节点并行执行。
*   **Actor：** 提供了一种创建有状态的分布式对象的方式，Actor实例可以在集群中的不同节点上运行，并通过方法调用进行通信。这使得复杂的分布式状态管理和并发编程变得更加容易。
*   **对象存储：** 内部使用了一个分布式对象存储系统，高效地在任务和Actor之间传输大型数据对象，避免不必要的数据序列化和反序列化开销。
*   **调度器：** 智能调度器负责将任务和Actor放置到最佳的计算资源上，并处理容错机制。
*   **统一API：** 通过提供一套统一且易于使用的Python API，抽象了底层分布式系统的复杂性，降低了开发门槛。

### 应用场景
*   **大规模机器学习：** 用于训练大型深度学习模型、进行超参数调优、运行强化学习实验等。
*   **数据处理和ETL：** 处理大规模数据集的并行计算和数据转换。
*   **分布式Python应用：** 任何需要将Python代码并行化并在多核或多节点上运行的场景。
*   **模型服务和部署：** 构建可扩展的机器学习模型推理服务。
*   **模拟和优化：** 运行大规模的并行模拟或优化算法。


- [RAY入门指南 — Ray 2.1.0](https://docs.ray.io/en/latest/ray-overview/index.html)
- [Ray is a unified framework for scaling AI and Python applications. Ray consists of a core distributed runtime and a toolkit of libraries (Ray AIR) for accelerating ML workloads.](https://github.com/ray-project/ray/)

------------------------------------------------------------

<a id="di-engine"></a>
## DI-ENGINE
<!-- ai-compass:meta status=active pushed=2026-11-25 stars=3649 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 3.6k · 🕒 2026-11-25 · 🔗 [GitHub](https://github.com/opendilab/DI-engine/)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://raw.githubusercontent.com/opendilab/DI-engine-docs/main/source/images/head_image.png" alt="DI-ENGINE 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介
DI-engine（Decision Intelligence Engine）是一个通用的决策智能引擎，专为PyTorch和JAX设计。它由OpenDILab开发，旨在通过结合数据科学、社会科学、决策理论和管理科学的理论，促进决策智能（Decision Intelligence）领域的发展。DI-engine提供了Python优先和异步原生的任务与中间件抽象，并模块化地集成了环境（Env）、策略（Policy）和模型（Model）等核心决策概念。

### 核心功能
DI-engine的核心功能包括：
*   **通用决策智能引擎：** 提供一个统一的框架，支持在多种决策智能任务中进行开发和研究。
*   **PyTorch和JAX兼容：** 支持两种主流的深度学习框架，为用户提供灵活性。
*   **异步原生任务与中间件抽象：** 实现高效的异步操作和灵活的中间件集成。
*   **模块化组件集成：** 有机地整合环境（Env）、策略（Policy）和模型（Model）等关键决策概念。
*   **强化学习支持：** 作为OpenDILab的重要组成部分，支持深度强化学习（Deep Reinforcement Learning）相关的研究和应用。
*   **文档与教程：** 提供详细的中文和英文文档、教程以及用户指南，便于学习和使用。

### 技术原理
DI-engine的技术原理主要基于以下几个方面：
*   **深度学习框架集成：** 建立在PyTorch和JAX之上，利用这些框架的张量计算能力和自动微分机制，实现高效的模型训练和推理。
*   **模块化设计：** 采用高度模块化的架构，将决策过程分解为环境（Environment）、策略（Policy）和模型（Model）等独立且可插拔的组件，便于组合和扩展。
*   **异步编程范式：** 采用异步原生的设计，可能利用`asyncio`或其他异步库，以提高系统吞吐量和资源利用率，特别是在处理复杂的环境交互时。
*   **决策智能（Decision Intelligence）理念：** 将决策智能作为核心指导思想，通过算法、数据和人类知识的结合，优化决策过程。这可能涉及强化学习、决策树、行为建模等多种AI技术。
*   **TreeTensor库支持：** 可能利用其内部或关联的TreeTensor库，以高效处理树状结构的数据或模型，特别是在某些分层或基于树的决策算法中。

### 应用场景
DI-engine可广泛应用于多种决策智能和强化学习相关的场景，包括但不限于：
*   **游戏AI开发：** 用于训练玩各种游戏的AI代理，如在复杂策略游戏（如星际争霸II）中进行决策。
*   **自动驾驶系统：** 在自动驾驶平台中进行决策优化，如路径规划、环境感知和行为控制。
*   **智能交通管理：** 如交通路口信号控制的决策智能平台，优化交通流量。
*   **机器人控制：** 训练机器人进行复杂的动作和决策，以完成特定任务。
*   **工业自动化：** 在工业流程中实现自动化决策和优化生产效率。
*   **金融领域决策：** 用于量化交易、风险管理等方面的智能决策支持。
*   **多智能体系统：** 协同多个AI代理在复杂环境中进行合作或竞争。
*   **科研与教育：** 作为研究和学习决策智能与强化学习的通用平台。


- [欢迎来到 DI-engine 中文文档 — DI-engine 0.1.0 文档](https://di-engine-docs.readthedocs.io/zh_CN/latest/)
- [DI-engine-docs/index.rst at main · opendilab/DI-engine-docs](https://github.com/opendilab/DI-engine-docs/blob/main/source/index.rst)
- [opendilab/DI-engine: OpenDILab Decision AI Engine](https://github.com/opendilab/DI-engine/)

------------------------------------------------------------

<a id="elegantrl"></a>
## ElegantRL “小雅”
<!-- ai-compass:meta status=active pushed=2026-02-20 stars=4393 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 4.4k · 🕒 2026-02-20 · 🔗 [GitHub](https://github.com/AI4Finance-Foundation/ElegantRL/)
<!-- ai-compass:badge end -->

### 简介
ElegantRL是一个基于PyTorch实现的开源深度强化学习（DRL）库，旨在提供一个轻量级、高效且稳定的下一代DRL框架。它通过整合大规模并行模拟、集成方法和基于种群的训练等前沿技术，致力于推动DRL领域的研究与应用，并具备强大的可扩展性。
![Snipaste_2025-07-19_15-13-19.png](https://free.picui.cn/free/2025/07/19/687b460b7adb4.png)

![Snipaste_2025-07-19_15-13-05.png](https://free.picui.cn/free/2025/07/19/687b460b3fae7.png)

### 核心功能
*   **大规模并行训练**：支持对DRL算法进行高效、大规模的并行模拟与训练。
*   **多种DRL算法实现**：集成了多种经典的深度强化学习算法。
*   **模块化框架**：提供清晰的“网络-智能体-环境-运行”文件结构（Net-Agent-Env-Run），方便用户理解和构建DRL实验。
*   **前沿技术融合**：利用集成方法（Ensemble Methods）和基于种群的训练（Population-Based Training, PBT）等技术来优化训练过程和性能。
*   **易于上手**：通过“Hello World”等教程，帮助用户快速理解并实践DRL。

### 技术原理
ElegantRL的核心技术原理建立在现代深度强化学习范式之上，并着重于效率和可扩展性：
*   **深度强化学习（DRL）**：结合深度神经网络的强大表示能力与强化学习的决策优化框架。
*   **PyTorch实现**：利用PyTorch的动态计算图和GPU加速能力，实现灵活的模型构建和高效的训练。
*   **大规模并行化**：通过多进程或多线程机制实现环境模拟与智能体训练的并行化，显著加速数据收集和学习过程。
*   **Actor-Critic架构**：常用的DRL算法，通过独立的策略网络（Actor）和价值网络（Critic）协同学习最优行为策略。
*   **基于种群的训练（PBT）**：一种超参数优化和模型训练技术，通过同时训练多个智能体，并根据性能动态调整超参数或共享模型权重，以发现更好的解决方案。
*   **环境-智能体交互机制**：遵循标准的强化学习循环，智能体在环境中执行动作、接收观测和奖励，并通过这些反馈来更新策略。

### 应用场景
*   **学术研究与实验**：为深度强化学习算法的开发、测试和性能评估提供高效的平台。
*   **金融科技**：AI4Finance Foundation背景，表明其在金融领域的潜在应用，如量化交易策略、资产配置、风险管理等。
*   **大规模仿真与决策优化**：适用于需要大量交互和并行计算才能解决的复杂决策问题，例如供应链优化、资源调度。
*   **教育与初学者入门**：提供易于理解的模块化代码和教程，帮助初学者快速掌握深度强化学习。
*   **机器人控制与自动化**：在模拟环境中训练智能体，以学习复杂的机器人操作或自动化任务。


- [ElegantRL “小雅”文档说明](https://elegantrl.readthedocs.io/en/latest/helloworld/intro.html)
- [ElegantRL “小雅”](https://github.com/AI4Finance-Foundation/ElegantRL/)

------------------------------------------------------------

<a id="marl"></a>
## MARL库推荐
<!-- ai-compass:meta status=active pushed=2026-11-14 stars=972 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 972 · 🕒 2026-11-14 · 🔗 [GitHub](https://github.com/PKU-MARL/HARL)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://raw.githubusercontent.com/PKU-MARL/HARL/main/assets/harl_logo.jpg" alt="MARL库推荐 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

 #### 简介
主要介绍了多智能体强化学习（Multi-Agent Reinforcement Learning, MARL）领域的多个前沿算法和开源实现，包括针对异构智能体的强化学习算法HARL、基于Transformer架构的多智能体学习模型MAT，以及流行的多智能体PPO变体MAPPO。这些项目旨在解决复杂多智能体环境中的协作与学习问题。

### 核心功能
*   **HARL系列算法：** 实现了一系列针对异构智能体的强化学习算法（如HAPPO, HATRPO等），能够在不依赖参数共享的前提下，有效实现多智能体协作，并显著提升性能。
*   **Multi-Agent Transformer (MAT)：** 将合作型MARL问题转化为序列建模问题，通过Transformer模型实现多智能体学习，提供优秀的性能和泛化能力。
*   **MAPPO：** 作为PPO算法的多智能体变体，在合作型多智能体游戏中表现出卓越的有效性，并提供在多种环境下的实现。

### 技术原理
*   **HARL：** 采用异构智能体强化学习（Heterogeneous-Agent Reinforcement Learning）范式，通过理论支持实现针对不同智能体的独立策略学习，避免了传统参数共享的限制。基于PyTorch实现，并引入了序列更新机制。
*   **Multi-Agent Transformer (MAT)：** 核心是基于Encoder-Decoder架构的Transformer网络。它将多智能体学习过程视为序列建模，并利用多智能体优势分解定理（Multi-Agent Advantage Decomposition Theorem）来确保线性时间复杂度和性能的单调提升。
*   **MAPPO：** 是一种基于策略梯度方法的On-Policy算法，作为近端策略优化（Proximal Policy Optimization, PPO）在多智能体环境中的扩展，通过共享经验或集中式训练分布式执行的方式进行优化。

### 应用场景
*   **复杂多智能体协作环境：** 适用于需要多个智能体协同完成任务的场景。
*   **异构智能体系统：** 特别适用于智能体具有不同能力、目标或状态表示的复杂系统。
*   **合作型博弈：** 在星际争霸II（StarCraftII）、多智能体MuJoCo、灵巧手操作（Dexterous Hands Manipulation）以及谷歌研究足球（Google Research Football）等基准测试环境中表现优异。
*   **大规模多智能体问题：** MAT的序列建模和高效复杂度特性使其适用于大型合作MARL问题。


- [PKU-MARL/HARL: Official implementation of HARL algorithms based on PyTorch.](https://github.com/PKU-MARL/HARL)
- [PKU-MARL/Model-Based-MARL](https://github.com/PKU-MARL/Model-Based-MARL)
- [PKU-MARL/Multi-Agent-Transformer](https://github.com/PKU-MARL/Multi-Agent-Transformer)
- [zoeyuchao/mappo: This is the official implementation of Multi-Agent PPO.](https://github.com/zoeyuchao/mappo)
- [多智能体强化学习应该如何学习？包括框架选择，代码修改等？ - 知乎](https://www.zhihu.com/question/599162746/answer/3139896142)

------------------------------------------------------------

<a id="slm-lab"></a>
## SLM Lab
<!-- ai-compass:meta status=active pushed=2026-11-30 stars=1368 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 1.4k · 🕒 2026-11-30 · 🔗 [GitHub](https://github.com/kengz/SLM-Lab/)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://user-images.githubusercontent.com/8209263/63994680-59b81c80-caaa-11e9-9253-ed98370351cd.gif" alt="SLM Lab 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介
SLM Lab是一个基于PyTorch的模块化深度强化学习（RL）框架。它旨在为可复现的RL研究提供一个软件平台，通过模块化组件和基于文件的配置，简化RL算法的开发、实验、超参数搜索、结果分析和基准测试。它也是《深度强化学习基础》一书的配套库。

### 核心功能
*   **模块化算法开发：** 实现了大多数主流的RL算法，并允许研究人员通过模块化方式方便地构建和修改算法。
*   **可复现性研究：** 强调代码的可复现性，确保不同算法间的性能比较更具说服力，避免因实现差异导致的结果混淆。
*   **灵活的实验配置：** 支持通过配置文件进行灵活的实验设置和超参数管理。
*   **结果分析与基准测试：** 提供工具和结构，便于对实验结果进行分析并进行算法性能的基准测试。

### 技术原理
SLM Lab的核心技术原理在于其**模块化设计**和对**PyTorch深度学习框架**的依赖。
1.  **模块化架构：** 将强化学习算法的不同组成部分（如代理、环境、内存、网络、优化器等）分解为独立的、可互换的模块。这种设计使得研究人员可以轻松地组合、修改或替换特定组件，而无需重写整个算法，从而极大地提高了开发效率和实验的灵活性。
2.  **PyTorch后端：** 利用PyTorch的动态计算图特性，为深度学习模型（如策略网络和价值网络）的实现提供了强大的支持，便于快速原型开发和调试。
3.  **统一接口：** 通过定义清晰的接口，确保不同模块之间能够无缝协作，即使算法存在细微差异，也能在统一的框架下进行比较，从而提升了研究的严谨性。
4.  **文件配置系统：** 采用基于文件的配置来管理实验参数和模型结构，实现了实验设置的便捷化和可追溯性。

### 应用场景
*   **深度强化学习研究：** 作为研究人员开发、测试和比较不同RL算法的平台。
*   **算法原型验证：** 快速实现和验证新的RL算法或算法变体。
*   **教育与学习：** 作为《深度强化学习基础》等教材的配套工具，辅助学生理解和实践RL概念。
*   **性能基准测试：** 对不同RL算法在特定任务上的性能进行标准化评估和对比。
*   **复现现有成果：** 帮助研究人员复现和验证已发表的RL研究成果。


- [SLM Lab - SLM Lab](https://slm-lab.gitbook.io/slm-lab/)
- [kengz/SLM-Lab: Modular Deep Reinforcement Learning framework in PyTorch. Companion library of the book "Foundations of Deep Reinforcement Learning".](https://github.com/kengz/SLM-Lab/)

------------------------------------------------------------

<a id="spinning-up-in-deep-rl"></a>
## Spinning Up in Deep RL
<!-- ai-compass:meta status=archived pushed=2024-08-05 stars=12072 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 📦 **已归档** · 🔓 开源 · ⭐ 12.1k · 🕒 2024-08-05 · 🔗 [GitHub](https://github.com/openai/spinningup/blob/master/readme.md)
<!-- ai-compass:badge end -->
<!-- ai-compass:status-note start -->
> 📦 **维护状态**：项目已归档或超过 2 年未更新（最近提交：2024-08），仅供历史参考。
<!-- ai-compass:status-note end -->

### 简介
OpenAI Spinning Up in Deep RL 是由 OpenAI 发布的一套深度强化学习（Deep Reinforcement Learning, RL）教育资源。它旨在帮助广大学习者和研究人员掌握深度强化学习的核心概念、算法和实践技能，从而培养出合格的深度强化学习从业者和研究员。

### 核心功能
*   **强化学习理论与术语介绍：** 提供对强化学习基本概念、术语和理论的清晰阐释。
*   **关键算法代码实现：** 包含一系列设计精良、易于理解和独立的核心深度强化学习算法的Python实现。
*   **研究路线图与方法论：** 提供成为深度强化学习研究员的指导，包括学习路径、研究方法和实践建议。
*   **精选论文集：** 整理和分类了重要的深度强化学习学术论文，便于学习者深入研究。
*   **实践练习与基准测试：** 提供练习题目帮助巩固知识，并对算法实现进行了基准测试（例如在MuJoCo Gym环境如HalfCheetah, Hopper等中）。

### 技术原理
Spinning Up的核心技术原理围绕深度强化学习展开。它涵盖了多种RL范式和算法实现，包括但不限于：
*   **无模型强化学习（Model-Free RL）：** 例如策略梯度方法 (Policy Gradients)、Q-学习 (Q-learning)、Actor-Critic算法等。
*   **基于模型强化学习（Model-Based RL）：** 涉及构建环境模型来辅助决策或规划。
*   **探索（Exploration）：** 处理在未知环境中有效探索的策略和机制。
*   **多任务与迁移学习（Transfer and Multitask RL）：** 探讨如何将在一个任务中学到的知识迁移到另一个任务或同时学习多个任务。
*   **元强化学习（Meta-RL）：** 使智能体能够快速适应新任务的学习方法。
*   **分层强化学习（Hierarchy）与记忆（Memory）：** 涉及复杂行为的分解和对过去经验的利用。
*   **模仿学习（Imitation Learning）：** 从专家示范中学习行为。
所有这些算法实现都利用深度神经网络作为函数逼近器，以处理高维状态和动作空间。

### 应用场景
*   **深度强化学习教学与培训：** 作为入门和进阶深度强化学习的优质教材和实践平台。
*   **AI研究与开发：** 为研究人员提供标准化的算法实现和基准测试环境，加速新算法的验证与迭代。
*   **机器人控制：** 智能体在MuJoCo等物理仿真环境中进行训练和测试，可应用于机器人动作控制和任务规划。
*   **决策系统构建：** 适用于需要智能体通过与环境交互学习最优决策的各类场景，如游戏AI、自动驾驶策略制定、资源调度等。
*   **学术研究与论文复现：** 为学术界提供可信赖的开源代码，便于复现和比较不同算法的性能。


- [Welcome to Spinning Up in Deep RL! — Spinning Up documentation](https://spinningup.openai.com/en/latest/)
- [spinningup/readme.md at master · openai/spinningup](https://github.com/openai/spinningup/blob/master/readme.md)

------------------------------------------------------------

<a id="stable-baselines3"></a>
## Stable Baselines3
<!-- ai-compass:meta status=active pushed=2026-12-11 stars=14175 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 14.2k · 🕒 2026-12-11 · 🔗 [GitHub](https://github.com/DLR-RM/stable-baselines3/)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://opengraph.githubassets.com/1/DLR-RM/stable-baselines3" alt="Stable Baselines3 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介
Stable Baselines3 (SB3) 是一个基于 PyTorch 的强化学习 (Reinforcement Learning, RL) 算法的可靠实现集合。它是 Stable Baselines 的下一代主要版本，旨在为强化学习研究和应用提供一个稳定、易用且高性能的框架。SB3 不仅包含多种主流的RL算法，还提供了训练、评估和调优RL智能体的工具。

### 核心功能
*   **多算法实现：** 提供了A2C、DDPG、DQN、HER、PPO、SAC、TD3等多种常用且可靠的强化学习算法实现。
*   **PyTorch支持：** 所有算法均基于PyTorch框架实现，方便进行深度学习模型的集成和开发。
*   **训练与评估工具：** 提供用于训练、评估强化学习智能体，以及超参数调优的脚本和工具。
*   **结果可视化：** 支持绘制训练结果图表和录制智能体行为视频。
*   **预训练模型与超参数：** RL Baselines3 Zoo提供了针对常见环境的预调优超参数和预训练智能体。
*   **环境兼容性：** 支持与Gymnasium (原Gym) 环境无缝集成，便于RL任务的定义和执行。
*   **模块化设计：** 结构清晰，便于用户理解、修改和扩展。

### 技术原理
Stable Baselines3 的核心技术原理在于其对强化学习算法的深度学习实现。它利用 **PyTorch** 这一流行的深度学习框架来构建和训练RL智能体所需的神经网络模型。
*   **基于模型的算法 (Model-based vs. Model-free):** SB3 主要聚焦于免模型 (model-free) 强化学习算法，这些算法直接从与环境的交互中学习最优策略，而无需建立环境的动力学模型。
*   **策略优化：** 包含了策略梯度方法 (如A2C, PPO) 和基于值函数的方法 (如DQN) 的实现。
*   **Actor-Critic 架构：** 许多算法（如A2C, SAC, TD3）采用Actor-Critic架构，其中一个网络（Actor）负责学习策略，另一个网络（Critic）负责评估策略。
*   **经验回放 (Experience Replay):** 部分离策略 (off-policy) 算法（如DQN, SAC, TD3）利用经验回放机制存储交互数据，并从中采样进行训练，以打破数据之间的相关性，提高训练效率和稳定性。
*   **向量化环境 (Vectorized Environments):** 通过 `make_vec_env` 等工具支持同时运行多个环境副本，并行收集经验，从而显著加速数据收集和训练过程。

### 应用场景
*   **学术研究与实验：** 为强化学习算法的研究、验证和新算法的开发提供一个稳定的基准和实验平台。
*   **机器人控制：** 用于训练机器人完成各种任务，如导航、抓取、操作等。
*   **游戏AI开发：** 构建能够自主学习并在复杂游戏环境中表现出智能行为的游戏AI。
*   **自动化决策系统：** 应用于需要通过试错学习进行序贯决策的场景，例如资源调度、智能交通管理、金融交易策略优化等。
*   **教育与学习：** 作为学习和实践强化学习概念和算法的工具，其清晰的代码结构和详尽的文档有助于初学者理解。
*   **仿真环境测试：** 在各种仿真环境中快速部署和测试RL智能体，评估其性能和鲁棒性。


- [Stable Baselines3](https://github.com/DLR-RM/stable-baselines3/)
- [Stable-Baselines3 Docs - Reliable Reinforcement Learning Implementations — Stable Baselines3 1.7.0a5 documentation](https://stable-baselines3.readthedocs.io/en/master/)

------------------------------------------------------------

<a id="tianshou"></a>
## 天授tianshou
<!-- ai-compass:meta status=active pushed=2026-12-23 stars=11128 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 11.1k · 🕒 2026-12-23 · 🔗 [GitHub](https://github.com/thu-ml/tianshou/)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://github.com/thu-ml/tianshou/raw/master/docs/_static/images/tianshou-logo.png" alt="天授tianshou 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介
Tianshou（天授）是一个基于纯 PyTorch 和 Gymnasium 构建的强化学习（RL）库。它旨在提供一个高性能、模块化、用户友好的框架，以便用最少的代码行构建深度强化学习智能体。Tianshou 克服了现有RL库可能存在的复杂代码库、不友好API或低速等问题，通过与环境的持续交互，实现智能体的自主学习。

### 核心功能
*   **纯PyTorch与Gymnasium集成**: 完全基于PyTorch开发，并支持Gymnasium环境接口。
*   **模块化框架**: 提供高度模块化的组件，如Batch、Replay Buffer、Vectorized Environment、Policy、Collector和Trainer，便于用户灵活组合和定制。
*   **高效率与快速**: 针对深度强化学习任务优化，提供快速的执行速度。
*   **Pythonic API**: 提供简洁直观的API，降低学习曲线。
*   **内置算法支持**: 支持多种经典和前沿的深度强化学习算法。
*   **实验评估工具**: 引入`evaluation`包，用于实验的运行和评估，包括性能比较和可视化。
*   **分布式训练支持**: 具备多GPU训练能力。
*   **严格的代码质量**: 包含全面的单元测试、功能检查、文档检查、PEP8代码风格检查和类型检查。

### 技术原理
Tianshou的核心技术原理在于其**模块化设计**和对**PyTorch张量操作**的深度利用。
1.  **Batch 数据结构**: 内部广泛使用Batch数据结构，用于存储和操作分层的命名张量，是数据流转和处理的基础。
2.  **组件化构建**: 将RL训练流程解耦为L0: Overview, L1: Batch, L2: Replay Buffer, L3: Vectorized Environment, L4: Policy, L5: Collector, L6: Trainer等独立且可协作的模块，使得用户可以根据需求灵活地组合和替换这些组件。
3.  **向量化环境**: 支持向量化环境，允许同时与多个环境进行交互，从而提高数据收集效率和训练速度。
4.  **统一的API设计**: 针对不同RL组件（如策略、收集器）提供统一的接口，简化了集成和开发过程。
5.  **强化学习算法实现**: 基于PyTorch实现各种RL算法的策略（Policy），并通过Collector与环境进行交互收集数据，Replay Buffer存储经验，最终由Trainer进行模型更新。
6.  **性能优化**: 通过底层C++优化和高效的PyTorch操作，确保数据处理和模型训练的高效性。

### 应用场景
*   **深度强化学习研究与开发**: 为研究人员和开发者提供一个灵活、高效的平台，用于实现、测试和比较各种深度强化学习算法。
*   **机器人控制**: 用于训练机器人完成复杂的运动控制、导航和操作任务。
*   **游戏AI**: 开发能够自主学习并超越人类表现的游戏智能体。
*   **自动化决策系统**: 在需要序列决策的领域，如资源调度、交通信号控制、金融交易策略等，构建智能决策模型。
*   **学术教学**: 作为强化学习课程的实践工具，帮助学生理解并实现RL算法。
*   **工业控制与优化**: 应用于工业生产线的优化、设备故障诊断和预测性维护等领域。


- [thu-ml/tianshou: An elegant PyTorch deep reinforcement learning library.](https://github.com/thu-ml/tianshou/)
- [Get Started with Jupyter Notebook — Tianshou 0.4.10 documentation](https://tianshou.readthedocs.io/en/master/tutorials/get_started.html)

------------------------------------------------------------

<a id="item-bf3d0365"></a>
## 强化学习库
<!-- ai-compass:meta status=active pushed=2026-07-08 stars=5185 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 5.2k · 🕒 2026-07-08 · 🔗 [GitHub](https://github.com/udacity/deep-reinforcement-learning)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://user-images.githubusercontent.com/10624937/42135812-1829637e-7d16-11e8-9aa1-88056f23f51e.png" alt="强化学习库 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介
这四个GitHub仓库都专注于深度强化学习（Deep Reinforcement Learning, DRL），提供了用于研究、开发和应用RL算法的框架和库。它们旨在简化DRL的实现、测试和原型设计过程，使得研究人员和开发者能够更高效地进行实验和构建智能体。这些项目涵盖了从课程材料到Google和TensorForce等机构的开源框架，共同推动了深度强化学习领域的发展。

### 核心功能
*   **算法实现与教程：** 提供深度强化学习算法的实现代码和教程，例如Udacity的项目专注于教学和算法实现。
*   **快速原型设计：** 作为研究框架，支持快速原型设计和实验新颖的强化学习算法。
*   **模块化与灵活性：** 强调模块化的设计理念，以实现灵活的库结构和易用性。
*   **强化学习算法库：** 包含一系列预构建的强化学习算法，如DQN、PPO等，方便用户直接使用或在此基础上进行修改。
*   **环境集成与交互：** 支持与各种强化学习环境（如Unity ML-Agents，或Arcade Learning Environment）进行交互和训练，也支持自定义环境。
*   **性能评估与基准测试：** 提供工具和协议用于评估算法性能和进行基准测试。
*   **日志与检查点：** 支持实验过程中的数据记录、日志输出和模型检查点保存。

### 技术原理
这些框架主要基于以下技术原理和工具：
*   **深度学习框架：** 大部分项目底层依赖于流行的深度学习框架，如Google的TensorFlow（Dopamine, TensorForce, TF-Agents）和PyTorch（Udacity）。这些框架提供了构建和训练神经网络所需的计算图、自动微分等核心功能。
*   **强化学习核心概念：** 实现了强化学习中的关键概念，包括：
    *   **智能体（Agent）：** 负责感知环境、做出决策并学习优化行为的实体。
    *   **环境（Environment）：** 智能体与之交互的系统，提供状态、奖励并响应智能体的动作。
    *   **策略（Policy）：** 定义了智能体在给定状态下如何选择动作的规则。
    *   **奖励信号（Reward Signal）：** 环境对智能体行为的反馈，用于指导学习过程。
    *   **价值函数（Value Function）：** 估计在特定状态或状态-动作对下未来预期累积奖励。
*   **算法实现：** 封装了多种经典及前沿的深度强化学习算法，例如基于价值的方法（如Q-learning的深度变体DQN）和基于策略的方法（如策略梯度、A2C、PPO）等。
*   **经验回放（Replay Buffer）：** 常用的一种技术，用于存储智能体与环境交互的经验（状态、动作、奖励、下一状态），并从中随机采样批次数据进行训练，以打破数据相关性，提高训练稳定性。
*   **分布式与并行训练：** 部分框架（如Dopamine）可能支持分布式或并行计算，以加速大规模实验的训练过程。

### 应用场景
*   **学术研究与教学：** 作为深度强化学习课程（如Udacity的深度强化学习纳米学位）的教学材料和实验平台，以及学术界进行新算法研究和验证的工具。
*   **智能体开发与优化：** 用于开发和优化在复杂环境（如游戏、机器人控制、自动驾驶模拟）中执行任务的智能体。
*   **基准测试与比较：** 提供标准化的协议和环境，用于对不同强化学习算法的性能进行公平的基准测试和比较。
*   **实际问题解决方案：** 将深度强化学习应用于解决实际世界中的决策制定问题，例如资源调度、推荐系统、金融交易策略等。
*   **工业应用原型：** 为工业界在需要智能决策的场景下（如自动化、流程优化）进行概念验证和原型开发提供支持。


- [udacity/deep-reinforcement-learning: Repo for the Deep Reinforcement Learning Nanodegree program](https://github.com/udacity/deep-reinforcement-learning)
- [google/dopamine: Dopamine is a research framework for fast prototyping of reinforcement learning algorithms.](https://github.com/google/dopamine)
- [tensorforce/tensorforce: Tensorforce: a TensorFlow library for applied reinforcement learning](https://github.com/tensorforce/tensorforce)
- [TF-Agents: A reliable, scalable and easy to use TensorFlow library for Contextual Bandits and Reinforcement Learning.](https://github.com/tensorflow/agents)

------------------------------------------------------------

<a id="item-37ec63d3"></a>
## 强化学习环境
<!-- ai-compass:meta status=active pushed=2026-12-14 stars=19988 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 20.0k · 🕒 2026-12-14 · 🔗 [GitHub](https://github.com/Unity-Technologies/ml-agents)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://opengraph.githubassets.com/1/Unity-Technologies/ml-agents" alt="强化学习环境 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介
本总结综合了Unity ML-Agents工具包与强化学习Discord社区维基。Unity ML-Agents是一个开源项目，旨在利用Unity游戏和模拟环境，通过深度强化学习和模仿学习来训练智能体。强化学习Discord维基则是一个汇集强化学习学习资源和社区讨论的平台，为RL爱好者提供知识共享和交流的场所。

### 核心功能
*   **Unity ML-Agents:**
    *   将Unity场景转换为可用于机器学习训练的环境。
    *   支持使用深度强化学习和模仿学习算法训练智能体。
    *   能够将训练好的智能体行为嵌入回Unity场景中以控制角色。
    *   提供C# SDK以方便开发者集成。
*   **强化学习Discord维基:**
    *   作为强化学习的学习资源库，提供各类相关资料。
    *   促进RL社区成员之间的知识共享和交流。

### 技术原理
Unity ML-Agents的核心技术原理在于利用Unity引擎的强大模拟能力，构建出复杂的虚拟环境。通过**深度强化学习（Deep Reinforcement Learning, DRL）**，智能体在这些环境中与世界交互，接收奖励或惩罚信号，并通过神经网络学习最优策略。同时，也支持**模仿学习（Imitation Learning）**，即智能体通过观察人类或其他智能体的行为数据来学习。该工具包提供了连接Unity环境与Python训练算法的接口，实现数据的高效传输与模型训练。强化学习Discord维基则不涉及特定的技术原理，其本质是一个基于互联网的协作式知识管理系统。

### 应用场景
*   **游戏开发:** 训练游戏中的NPC（非玩家角色）行为，使其更智能、更具挑战性。
*   **机器人模拟与控制:** 在虚拟环境中模拟机器人行为，进行控制策略的训练和验证，降低真实世界的试验成本。
*   **科学研究:** 为AI研究人员提供一个灵活的平台，用于开发和测试新的强化学习算法。
*   **教育与学习:** 作为强化学习的实践平台和学习资源，帮助学生和爱好者理解并应用RL概念。
*   **社区交流:** 强化学习Discord维基为全球的强化学习学习者和研究者提供了一个便捷的交流、问答和资源分享平台。


- [Unity-Technologies/ml-agents: The Unity Machine Learning Agents Toolkit (ML-Agents) is an open-source project that enables games and simulations to serve as environments for training intelligent agents using deep reinforcement learning and imitation learning.](https://github.com/Unity-Technologies/ml-agents)
- [主页 · andyljones/reinforcement-learning-discord-wiki Wiki](https://github.com/andyljones/reinforcement-learning-discord-wiki/wiki)

------------------------------------------------------------


# 0.强化学习gym案例合集--简单调用即可


### 简介
Gymnasium是一个开源Python库，作为强化学习（RL）环境的标准API，旨在促进RL算法的开发与比较。它是OpenAI Gym库的维护性分支，提供了一系列符合API标准的环境。RLcycle则是一个基于PyTorch、Ray和Hydra的强化学习智能体框架，专注于提供即用型智能体和可复用组件，以简化RL实验和原型开发。这两个项目共同为RL研究人员和开发者提供了从环境交互到算法实现的完整工具链。

### 核心功能
*   **Gymnasium:**
    *   提供单一智能体强化学习环境的标准API接口。
    *   包含多样化的参考环境集，如经典控制、Box2D、MuJoCo等。
    *   兼容旧版OpenAI Gym环境，确保现有代码的平滑过渡。
    *   通过简单、Pythonic的`Env`类封装环境动态，支持环境重置（reset）和步进（step）操作。
*   **RLcycle:**
    *   提供大量即用型强化学习智能体（agents），方便快速启动项目。
    *   提供可复用的组件，支持用户快速构建和修改RL算法。
    *   利用Ray实现并行化处理，提升训练效率。
    *   集成Hydra用于灵活的实验配置和参数管理。

### 技术原理
*   **Gymnasium:**
    *   基于**Python**语言实现，通过定义`gymnasium.Env`抽象基类构建环境，强制规范了强化学习环境的状态观测（observation）、动作（action）、奖励（reward）、终止（terminated/truncated）和信息（info）的交互接口。
    *   核心机制是`step()`函数，用于模拟智能体在环境中执行一步动作后的状态转移，以及`reset()`函数用于环境的初始化。
    *   通过**API标准**化，解耦了RL算法与具体环境，使得算法可以在不同环境中通用。
*   **RLcycle:**
    *   底层深度学习框架采用**PyTorch**，用于构建和训练强化学习智能体的神经网络模型。
    *   利用**Ray**分布式计算框架实现算法的**并行化**训练，加速数据收集和模型更新过程，尤其适用于大规模实验。
    *   采用**Hydra**配置管理工具，支持动态配置文件的加载和覆盖，使得实验参数的调整和管理变得高效和模块化。

### 应用场景
*   **强化学习算法研究与开发：** 研究人员可以利用Gymnasium提供的标准环境测试和比较不同的RL算法性能；RLcycle则加速了新算法的原型开发和实验验证。
*   **RL算法教学与学习：** 作为学习和理解强化学习基本概念和算法实现的平台，方便学生和初学者上手实践。
*   **智能控制系统开发：** 在模拟环境中训练智能体解决各种控制问题，如机器人控制、游戏AI开发等。
*   **跨领域RL应用探索：** 结合特定领域的环境（例如自定义环境），利用这些工具开发和部署应用于金融、医疗、物流等领域的智能决策系统。
*   **大规模强化学习实验：** RLcycle的并行化能力使其适用于需要大量数据或计算资源的复杂RL任务。


- [Farama-Foundation/Gymnasium: A standard API for single-agent reinforcement learning environments, with popular reference environments and related utilities (formerly Gym)](https://github.com/Farama-Foundation/Gymnasium)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [RLcycle: A library for ready-made reinforcement learning agents and reusable components for neat prototyping](https://github.com/cyoon1729/RLcycle)


<a id="item-b35010e9"></a>
## 智能体算法
<!-- ai-compass:meta status=archived pushed=2024-04-09 stars=2781 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 📦 **已归档** · 🔓 开源 · ⭐ 2.8k · 🕒 2024-04-09 · 🔗 [GitHub](https://github.com/openai/multiagent-particle-envs)
<!-- ai-compass:badge end -->
<!-- ai-compass:status-note start -->
> 📦 **维护状态**：项目已归档或超过 2 年未更新（最近提交：2024-04），仅供历史参考。
<!-- ai-compass:status-note end -->

### 简介
这些GitHub存储库主要围绕多智能体强化学习（MARL）领域。`openai/multiagent-particle-envs` 和 `dingidng/multiagent-particle-envs` 提供了一个轻量级、可定制的2D多智能体粒子仿真环境（MPE），用于研究多智能体系统中的协作、竞争和混合任务。而 `marlbenchmark/on-policy` 则是一个多智能体强化学习算法的基准测试平台，包含了如多智能体近端策略优化（MAPPO）等流行算法的实现。

### 核心功能
*   **多智能体环境仿真：** 提供2D粒子世界，支持多智能体在连续观察空间和离散动作空间中进行交互。
*   **任务场景多样化：** 包含多种预设场景，如合作导航、物理欺骗和通信任务等，用于模拟不同类型的多智能体互动。
*   **MARL算法实现与基准测试：** 提供了包括MAPPO在内的多种On-Policy多智能体强化学习算法的官方实现，并可作为算法性能评估的基准。
*   **研究与开发平台：** 为研究人员提供了一个测试、开发和比较多智能体学习算法的灵活框架。

### 技术原理
*   **基于物理的2D仿真：** MPE环境构建在一个具有简单物理规则的二维世界中，智能体以粒子的形式存在，能够移动、通信并与地标交互。
*   **连续观察空间与离散动作空间：** 智能体感知连续的环境信息（如位置、速度），并执行离散的动作。
*   **强化学习范式：** 遵循马尔可夫决策过程（MDP）框架，智能体通过与环境交互学习最优策略以最大化累积奖励。
*   **On-Policy算法：** `marlbenchmark/on-policy` 专注于On-Policy强化学习算法，例如MAPPO，它基于PPO（Proximal Policy Optimization）并扩展到多智能体设置，通过限制策略更新幅度来提高训练稳定性。
*   **分布式RL与深度RL：** 相关实现可能涉及分布式强化学习和深度强化学习技术，利用神经网络来近似策略和价值函数。

### 应用场景
*   **多智能体强化学习算法研究：** 开发和验证新的MARL算法，探索协作、竞争和混合策略学习。
*   **群体智能与协调控制：** 模拟和研究多智能体系统在复杂任务中的协同行为和分布式决策。
*   **机器人与无人机协同：** 为多机器人或多无人机协同控制、路径规划等场景提供仿真测试环境。
*   **人工智能教育与实验：** 作为教学和实践多智能体强化学习概念与算法的平台。
*   **基准测试与性能评估：** 用于对比和评估不同MARL算法的性能和效率。


- [openai/multiagent-particle-envs: Code for a multi-agent particle environment used in the paper "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments"](https://github.com/openai/multiagent-particle-envs)
- [Multi-Agent PPO (MAPPO).](https://github.com/marlbenchmark/on-policy)
- [multiagent-particle-envs: Code for a multi-agent particle environment used in the paper "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments"](https://github.com/dingidng/multiagent-particle-envs)

------------------------------------------------------------

<a id="item-37a5d059"></a>
## 单智能体算法
<!-- ai-compass:meta status=stale pushed=unknown stars=na checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> ⏳ **停更** · 🔗 [官网/文档](https://zhuanlan.zhihu.com/p/114236301)
<!-- ai-compass:badge end -->
<!-- ai-compass:status-note start -->
> ⏳ **维护状态**：官网可访问但暂未识别到近 1 年公开更新日期，技术选型时建议结合最新动态复核。
<!-- ai-compass:status-note end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="../picture/projects/8-6-item-37a5d059.webp" alt="单智能体算法 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

- [Rainbow:整合DQN六种改进的深度强化学习方法！ - 简书](https://www.jianshu.com/p/1dfd84cd2e69?utm_campaign=maleskine&utm_content=note&utm_medium=seo_notes&utm_source=recommendation)
- [最前沿：深度解读Soft Actor-Critic 算法 - 知乎](https://zhuanlan.zhihu.com/p/70360272)
- [SAC论文解读以及简易代码复现 - 知乎](https://zhuanlan.zhihu.com/p/114236301)
- [浅谈TD3：从算法原理到代码实现 - 知乎](https://zhuanlan.zhihu.com/p/357719456)
- [【深度强化学习】TD3算法：DDPG的进化_chy的博客-CSDN博客](https://blog.csdn.net/weixin_45492196/article/details/107866309?ops_request_misc=%257B%2522request%255Fid%2522%253A%2522162856566416780262541376%2522%252C%2522scm%2522%253A%252220140713.130102334..%2522%257D&request_id=162856566416780262541376&biz_id=0&utm_medium=distribute.pc_search_result.none-task-blog-2~all~baidu_landing_v2~default-6-107866309.first_rank_v2_pc_rank_v29&utm_term=TD3%E7%AE%97%E6%B3%95&spm=1018.2226.3001.4187)
- [TD3：双延迟深度确定性策略梯度算法_布谷AI的专栏-CSDN博客_td3算法](https://blog.csdn.net/huibiannihao/article/details/106167522?ops_request_misc=%257B%2522request%255Fid%2522%253A%2522162856566416780262541376%2522%252C%2522scm%2522%253A%252220140713.130102334..%2522%257D&request_id=162856566416780262541376&biz_id=0&utm_medium=distribute.pc_search_result.none-task-blog-2~all~sobaiduend~default-3-106167522.first_rank_v2_pc_rank_v29&utm_term=TD3%E7%AE%97%E6%B3%95&spm=1018.2226.3001.4187)
- [Deep Reinforcement Learning - 1. DDPG原理和算法_kenneth_yu的博客-CSDN博客_ddpg](https://blog.csdn.net/kenneth_yu/article/details/78478356)
- [Policy Gradient之A2C算法 - 飞桨AI Studio - 人工智能学习实训社区](https://aistudio.baidu.com/aistudio/projectdetail/646481?channelType=0&channel=0)
- [深度强化学习 -- 进击的 Actor-Critic（A2C 和A3C） - 知乎](https://zhuanlan.zhihu.com/p/148492887?utm_source=wechat_session)
- [强化学习算法TD3论文的翻译与解读 - 知乎](https://zhuanlan.zhihu.com/p/86297106?from_voters_page=true)
- [论文笔记之SAC提升算法_Ton的博客-CSDN博客_sac算法](https://blog.csdn.net/MR_kdcon/article/details/118889768)
- [A2C、ppo，sac td3等](https://zhuanlan.zhihu.com/p/127792558)
- [A2C、ppo，sac td3等 算法选择篇 - 知乎](https://zhuanlan.zhihu.com/p/96010395)

------------------------------------------------------------

<a id="item-39125b05"></a>
## 多智能体算法
<!-- ai-compass:meta status=active pushed=2026-12-17 stars=5696 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 5.7k · 🕒 2026-12-17 · 🔗 [官网/文档](https://aistudio.baidu.com/aistudio/projectdetail/637951?channelType=0&channel=0)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://raw.githubusercontent.com/google-deepmind/open_spiel/master/docs/_static/OpenSpielC.png" alt="多智能体算法 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介
本内容综合介绍了多智能体强化学习（MARL）领域的两种主要算法：多智能体深度确定性策略梯度（MADDPG）和QMIX算法。MADDPG作为DDPG在多智能体环境中的扩展，旨在解决混合合作-竞争环境下的强化学习挑战。QMIX则是一种基于值函数的多智能体强化学习算法，采用中心化学习、分布式执行的模式。此外，内容也提及了百度飞桨AI Studio这一人工智能学习与实训平台，为深度学习项目提供开发环境和算力支持。

### 核心功能
*   **多智能体决策与协作：** MADDPG和QMIX算法的核心在于使多个智能体能在复杂的多智能体环境中进行有效决策，包括处理合作与竞争并存的任务。
*   **策略优化：** 两种算法都致力于优化智能体的行为策略，以最大化团队或个体在多智能体环境中的累积奖励。
*   **问题解决能力：** MADDPG通过增强Critic网络的输入信息，解决了多智能体环境中的非平稳性问题，并能处理部分可观测环境。QMIX通过值函数分解，解决了团队合作中的信用分配问题。
*   **开发与实训环境：** 百度飞桨AI Studio提供了一个集AI教程、代码环境、算法算力（包括免费GPU）和数据集于一体的在线开发与实训平台，支持深度学习项目开发、模型训练与测试。

### 技术原理
*   **MADDPG (Multi-Agent Deep Deterministic Policy Gradient):** 借鉴了DDPG（深度确定性策略梯度）的思想，但将其扩展到多智能体场景。其核心采用“集中式训练、分布式执行”（Centralized Training, Decentralized Execution, CTDE）框架。
    *   **Actor-Critic结构：** 每个智能体都有一个独立的Actor网络用于输出动作策略，以及一个独立的Critic网络用于评估动作价值。
    *   **集中式Critic：** 在训练阶段，每个智能体的Critic网络可以接收所有智能体的观测（或状态）和所有智能体的动作作为输入，从而能够更准确地评估联合动作的Q值，解决了非平稳性问题。
    *   **分布式Actor：** 在执行阶段，每个智能体的Actor网络只依赖于自己的局部观测来选择动作，实现分布式执行。
    *   **策略梯度：** Actor网络的更新基于策略梯度，利用Critic的评估来指导策略的优化方向。
*   **QMIX (Q-Mixer):** 是一种基于值函数分解的多智能体强化学习算法，同样遵循CTDE范式。
    *   **个体Q值网络：** 每个智能体学习一个局部Q值网络，输出该智能体在局部观测下的动作Q值。
    *   **混合网络 (Mixing Network)：** 引入一个单调性混合网络，将所有智能体的局部Q值组合成一个全局Q值，确保全局最优动作对应的局部动作组合也构成局部最优。这种单调性约束保证了全局最优化等价于每个智能体选择各自局部最优动作。
    *   **信用分配：** 通过混合网络，QMIX能有效地解决多智能体合作中的信用分配问题，即如何将团队的总体奖励合理地分配给每个智能体的贡献。
*   **AI Studio平台技术：** 基于百度深度学习开源平台飞桨（PaddlePaddle），提供云端GPU算力、Jupyter Notebook等开发工具，支持Python编程环境，预置常用工具包和数据集，方便用户进行深度学习模型的开发、训练和部署。

### 应用场景
*   **多智能体系统控制：** 机器人协作、无人机编队、自动驾驶车队管理等。
*   **游戏AI：** 复杂的多人在线游戏、策略游戏中的智能体行为决策。
*   **资源调度与管理：** 交通信号灯控制、电力系统优化、物流配送优化等。
*   **工业自动化：** 多机器人协同生产、智能仓储系统。
*   **仿真环境：** 模拟复杂系统中的智能体交互与决策过程，进行策略验证。
*   **人工智能教育与研究：** 作为深度学习、强化学习的实践与教学平台，支持科研项目开发和实验验证。


- [详细介绍了MADDPG环境信息以及提供码源](https://www.cnblogs.com/lucifer1997/p/14864955.html)
- [【QMIX】一种基于Value-Based多智能体算法 - 知乎](https://zhuanlan.zhihu.com/p/353524210)
- [多智能体强化学习入门（四）——MADDPG算法 - 知乎](https://zhuanlan.zhihu.com/p/53811876)
- [MADDPG分析及其更新策略见解_流年已逝的博客-CSDN博客](https://blog.csdn.net/weixin_43145941/article/details/112726116)
- [多智能体深度学习算法MADDPG的PARL实践 - 飞桨AI Studio - 人工智能学习实训社区](https://aistudio.baidu.com/aistudio/projectdetail/643657?channelType=0&channel=0)
- [从代码到论文理解并复现MADDPG算法(PARL) - 飞桨AI Studio - 人工智能学习实训社区](https://aistudio.baidu.com/aistudio/projectdetail/637951?channelType=0&channel=0)

------------------------------------------------------------


# 5. RL项目案例

### 简介
本总结基于斗地主AI框架DouZero、通用游戏研究平台OpenSpiel以及卡牌游戏强化学习工具包RLCard。这三个项目共同关注使用强化学习技术开发和研究游戏AI，特别是针对信息不完全的卡牌类游戏。它们旨在为AI在复杂游戏环境中的决策、学习和策略生成提供解决方案和研究平台。

### 核心功能
*   **DouZero:** 专注于斗地主游戏的AI训练与对弈，提供高效的强化学习框架以实现人类水平甚至超越人类表现的AI玩家。
*   **OpenSpiel:** 作为一个综合性游戏研究工具集，支持多种类型的游戏环境，包括但不限于棋盘游戏、卡牌游戏和博弈论游戏。它提供了用于实现和测试通用强化学习、搜索和规划算法的接口，并支持多智能体设置。
*   **RLCard:** 专门为卡牌游戏设计，提供了一系列易于使用的API和预设环境（如21点、德州扑克、斗地主、麻将、UNO等），方便研究者快速构建和评估卡牌游戏AI，尤其关注不完美信息博弈。

### 技术原理
这些项目主要利用深度强化学习（Deep Reinforcement Learning, DRL）和博弈论（Game Theory）的原理。
*   **深度强化学习:** 通过让AI智能体与游戏环境进行大量交互（自博弈），利用深度神经网络学习最优策略。例如，DouZero结合了传统蒙特卡洛方法、深度神经网络、动作编码和并行Actor来提升学习效率和效果。
*   **不完美信息博弈:** 针对卡牌游戏等信息不完全的场景，采用特定的算法和表示方法来处理隐藏信息，如OpenSpiel和RLCard均致力于弥合强化学习与不完美信息游戏之间的鸿沟。这可能涉及信息集、反事实遗憾最小化（CFR）及其变体、神经网络近似策略等技术。
*   **并行计算与分布式训练:** 为了加速学习过程，通常会采用并行化和分布式训练架构，使多个智能体或多个训练环境能够同时运行，从而高效地探索策略空间。

### 应用场景
*   **游戏AI开发:** 用于创建高性能的棋牌游戏AI，例如斗地主AI、德州扑克AI等，可应用于游戏产品或娱乐平台。
*   **强化学习研究:** 为研究人员提供标准化的环境和工具，以探索新的强化学习算法、多智能体学习方法以及不完美信息博弈中的AI策略。
*   **博弈论分析:** 作为博弈论算法的实验平台，用于分析和理解复杂多智能体交互中的策略和行为。
*   **教育与教学:** 可作为教学工具，帮助学生和研究者理解强化学习和博弈论在实际游戏中的应用。


- [DouZero: 从零开始通过自我博弈强化学习来学打斗地主](https://github.com/kwai/DouZero/blob/main/README.zh-CN.md)
- [deepmind/open_spiel: OpenSpiel is a collection of environments and algorithms for research in general reinforcement learning and search/planning in games.](https://github.com/deepmind/open_spiel/)
- [datamllab/rlcard：纸牌（扑克）游戏中的强化学习/AI 机器人 - Blackjack、Leduc、Texas、DouDizhu、Mahjong、UNO。](https://github.com/datamllab/rlcard/)
- [coupon精准营销](https://mp.weixin.qq.com/s/wgVR-JltgrzNa6xVZ-jNsA)
- [DataFunTalk强化学习在调度任务流量监控应用](https://www.zhihu.com/question/277325426/answer/2656572790)

------------------------------------------------------------

<a id="ai-037c4095"></a>
## AI玩王者荣耀
<!-- ai-compass:meta status=active pushed=2026-05-18 stars=941 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 941 · 🕒 2026-05-18 · 🔗 [GitHub](https://github.com/tencent-ailab/hok_env)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://raw.githubusercontent.com/tencent-ailab/hok_env/master/docs/sgame_folder.png" alt="AI玩王者荣耀 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介
本内容综合介绍了三个与腾讯热门MOBA游戏《王者荣耀》AI相关的开源项目。Hok_env是腾讯AI Lab推出的《王者荣耀》AI开放环境，旨在提供一个标准化的强化学习训练平台。另两个项目ResnetGPT和WZCQ则是由个人开发者基于PyTorch框架，利用深度学习和强化学习技术，尝试构建能玩《王者荣耀》的AI模型。这些项目共同展示了利用人工智能技术训练游戏AI的可能性，并提供了相应的开发与训练环境或实现方案。

### 核心功能
*   **Hok_env:**
    *   提供《王者荣耀》AI开放环境，支持AI模型与游戏核心进行交互。
    *   包含Hok_env SDK，用于程序化控制游戏。
    *   提供强化学习训练框架，支持PPO等算法的实现。
*   **ResnetGPT:**
    *   基于PyTorch，利用ResNet101和GPT模型构建《王者荣耀》游戏AI。
    *   实现游戏数据的截取与AI决策的输出。
    *   支持在Windows环境下结合手机调试工具进行训练和运行。
*   **WZCQ:**
    *   运用基于策略梯度的强化学习方法训练AI玩《王者荣耀》。
    *   在原有AI项目基础上进行改进，增加判断回报状态的神经网络。
    *   专注于通过强化学习提升AI的游戏表现。

### 技术原理
*   **Hok_env:** 采用Client-Server架构，通过Hok_env SDK与封装的Gamecore Server进行网络通信实现游戏交互。核心训练算法基于**PPO (Proximal Policy Optimization)** 强化学习算法。
*   **ResnetGPT:** 视觉感知部分采用**ResNet101**预训练模型提取游戏画面特征。决策生成部分借鉴**Transformer架构的解码器**（类GPT结构）处理序列信息并输出操作。项目基于**PyTorch**深度学习框架，并利用**scrcpy**进行手机屏幕镜像与控制，**pyminitouch**进行精确触摸操作。
*   **WZCQ:** 核心采用**策略梯度 (Policy Gradient)** 强化学习方法，通过优化策略网络直接输出动作概率来学习游戏策略。引入了额外的**神经网络**来判断和处理回报状态，以提升学习效率和效果。

### 应用场景
*   **游戏AI研究与开发:** 为《王者荣耀》等复杂MOBA游戏提供AI训练和测试平台，推动游戏AI技术的发展。
*   **强化学习算法验证:** 作为实际应用场景，验证和改进新的强化学习算法的有效性。
*   **人机对抗及电竞训练:** 训练出具备一定水平的AI玩家，用于人机对战、辅助玩家训练、分析游戏策略等。
*   **自动化游戏测试:** 利用AI进行游戏功能和性能的自动化测试。
*   **AI教育与实践:** 为对游戏AI感兴趣的开发者和研究人员提供学习和实践的开源代码及环境。


- [腾讯强化学习开源王者荣耀](https://github.com/tencent-ailab/hok_env)
- [FengQuanLi/ResnetGPT: 用Resnet101+GPT搭建一个玩王者荣耀的AI](https://github.com/FengQuanLi/ResnetGPT)
- [FengQuanLi/WZCQ: 用基于策略梯度得强化学习方法训练AI玩王者荣耀](https://github.com/FengQuanLi/WZCQ)

------------------------------------------------------------

<a id="ddpg"></a>
## 基于DDPG算法的股票量化交易
<!-- ai-compass:meta status=archived pushed=2024-07-25 stars=3684 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 📦 **已归档** · 🔓 开源 · ⭐ 3.7k · 🕒 2024-07-25 · 🔗 [GitHub](https://github.com/PaddlePaddle/awesome-DeepLearning/blob/master/examples/DDPG%20for%20Stock%20Trading/README.md)
<!-- ai-compass:badge end -->
<!-- ai-compass:status-note start -->
> 📦 **维护状态**：项目已归档或超过 2 年未更新（最近提交：2024-07），仅供历史参考。
<!-- ai-compass:status-note end -->

### 简介
本项目是一个基于深度确定性策略梯度（DDPG）强化学习算法的股票量化交易实践，是教育部产学合作协同育人项目的成果之一。它利用飞桨（PaddlePaddle）深度学习框架实现DDPG算法，旨在通过机器学习方法模拟和优化股票交易策略，以应对股票市场复杂的连续决策问题。项目提供了相关数据集和代码示例，方便学习者理解和实践深度强化学习在金融领域的应用。

### 核心功能
*   **强化学习算法实现**：核心在于实现和应用DDPG算法，解决了传统DQN算法在连续动作空间中的局限性。
*   **股票交易策略优化**：通过DDPG智能体学习市场状态并优化交易策略，生成最优的股票买卖决策。
*   **连续动作空间处理**：允许交易策略在连续的动作空间（如投资比例或持仓量）中进行精细化决策，而非离散选择。
*   **数据驱动的决策**：利用历史股票市场数据进行训练，使模型能够从市场交互中学习并适应市场变化。
*   **飞桨框架支持**：整个项目基于百度飞桨深度学习框架构建，提供高效的开发和运行环境。

### 技术原理
该项目采用**深度确定性策略梯度（DDPG）**算法，这是一种基于**Actor-Critic架构**的离策略（off-policy）强化学习算法，专为连续动作空间设计。
*   **Actor网络（策略网络）**：直接输出确定性动作，即股票交易的具体操作（如买入/卖出量、资金分配比例），以最大化长期累积奖励。
*   **Critic网络（价值网络）**：评估Actor网络所生成动作的价值，通过估算Q值来指导Actor网络的更新方向。
*   **目标网络（Target Networks）**：为了提高训练稳定性，DDPG引入了Actor和Critic的目标网络，用于计算目标Q值，以减少训练过程中的震荡。
*   **经验回放（Replay Buffer）**：存储智能体与环境交互的经验（状态、动作、奖励、下一状态），并从中随机采样进行训练，以打破数据间的相关性，提高训练效率和稳定性。
*   **噪声探索**：在Actor网络的输出中加入高斯噪声，以促进智能体在连续动作空间中的探索，防止陷入局部最优。

### 应用场景
*   **股票量化交易**：应用于股票市场的自动化交易决策，通过智能体学习市场规律，执行买卖操作。
*   **资产配置优化**：在多资产组合中，DDPG可以学习如何动态调整各类资产的权重，以实现收益最大化和风险最小化。
*   **金融风险管理**：通过强化学习对市场波动进行建模，帮助投资者进行风险评估和对冲策略制定。
*   **个性化投资建议**：根据用户的风险偏好和投资目标，生成定制化的投资策略。
*   **智能投顾系统**：构建自动化的投资顾问系统，提供实时的交易信号和投资组合管理。


- [基于DDPG算法的股票量化交易 - 飞桨AI Studio](https://aistudio.baidu.com/aistudio/projectdetail/2221634)
- [数据集：基于DDPG算法的股票量化交易](https://aistudio.baidu.com/aistudio/datasetdetail/102715)
- [使用DDPG算法应用于股票交易](https://github.com/PaddlePaddle/awesome-DeepLearning/blob/master/examples/DDPG%20for%20Stock%20Trading/README.md)

------------------------------------------------------------

<a id="item-40f25058"></a>
## 强化学习下五子棋
<!-- ai-compass:meta status=archived pushed=2022-01-15 stars=9 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 📦 **已归档** · 🔓 开源 · ⭐ 9 · 🕒 2022-01-15 · 🔗 [GitHub](https://github.com/dowdyboy/lin_xiao_five_in_a_row)
<!-- ai-compass:badge end -->
<!-- ai-compass:status-note start -->
> 📦 **维护状态**：项目已归档或超过 2 年未更新（最近提交：2022-01），仅供历史参考。
<!-- ai-compass:status-note end -->

### 核心功能
*   **五子棋对弈系统：** 实现完整的五子棋游戏逻辑，支持棋盘显示、落子判断、胜负判定等基本功能。
*   **深度强化学习AI：** 包含一个通过深度强化学习训练而成的AI对手，能够与玩家进行对弈。
*   **AI训练模块：** 提供训练AI模型的代码和环境，支持通过自我对弈或其他强化学习方法不断提升AI棋力。
*   **服务器部署能力：** 项目结构中包含`server`和`web_server.py`等文件，暗示其可能支持将AI部署为可供访问的服务端。

### 技术原理
该项目的核心技术原理是**深度强化学习（Deep Reinforcement Learning, DRL）**。具体而言，它很可能结合了以下关键技术：
*   **深度神经网络（Deep Neural Networks, DNN）：** 用于对棋盘状态进行特征提取和价值评估，预测最佳落子位置或棋局胜率。
*   **蒙特卡洛树搜索（Monte Carlo Tree Search, MCTS）：** 结合神经网络的评估，用于在搜索空间巨大的棋类游戏中进行高效的决策探索和选择。MCTS通过模拟对弈和反向传播结果来改进对弈策略。
*   **策略网络（Policy Network）与价值网络（Value Network）：** 典型的DRL棋类AI会使用一个策略网络来指导MCTS的探索方向和选择落子动作，同时使用一个价值网络来评估当前棋局的胜率或优势。
*   **自我对弈（Self-Play）：** AI通过与自身的不断对弈，生成大量的训练数据，并利用这些数据来更新和优化其策略网络和价值网络。

### 应用场景
*   **棋类AI研究与开发：** 作为深度强化学习在棋类游戏应用上的一个实践案例，可供研究者和开发者学习、参考和二次开发。
*   **智能游戏开发：** 可将此AI模块集成到五子棋游戏产品中，为玩家提供强大的AI对手。
*   **教学与演示：** 用于展示深度强化学习在复杂决策问题上的应用能力，作为人工智能课程的实践项目或演示工具。
*   **人机对弈平台：** 部署为在线五子棋对弈平台，供用户挑战高水平AI。


- [dowdyboy/lin_xiao_five_in_a_row: “临霄”深度强化学习五子棋](https://github.com/dowdyboy/lin_xiao_five_in_a_row)

------------------------------------------------------------

<a id="item-53555af5"></a>
## 强化学习打扑克
<!-- ai-compass:meta status=archived pushed=2024-06-26 stars=3605 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 📦 **已归档** · 🔓 开源 · ⭐ 3.6k · 🕒 2024-06-26 · 🔗 [官网/文档](https://douzero.org/)
<!-- ai-compass:badge end -->
<!-- ai-compass:status-note start -->
> 📦 **维护状态**：项目已归档或超过 2 年未更新（最近提交：2024-06），仅供历史参考。
<!-- ai-compass:status-note end -->

### 简介

DouZero是一个由快手AI平台开发的强化学习框架，旨在掌握中国最流行的三人卡牌游戏——斗地主。该系统通过自我对弈深度强化学习方法，在斗地主这一信息不完整、状态空间巨大、动作空间复杂且需要竞争与协作并存的挑战性领域取得了显著突破，甚至超越了人类顶尖玩家水平。RLCard则是一个更通用的强化学习工具包，专注于提供卡牌游戏的RL环境，支持多种卡牌游戏，并为实现各种强化学习和搜索算法提供了易于使用的接口，旨在连接强化学习与不完美信息博弈。

### 核心功能

*   **斗地主AI系统:** DouZero能够作为高性能的斗地主AI，在自我对弈和人机对战中表现卓越。
*   **强化学习框架:** DouZero提供了一套用于训练和评估斗地主AI的强化学习框架。
*   **多游戏支持:** RLCard支持包括斗地主、二十一点、德州扑克、麻将、UNO等多种卡牌游戏环境。
*   **RL算法实现接口:** RLCard为研究者和开发者提供了易于使用的接口，以实现和测试各种强化学习和搜索算法。
*   **不完美信息博弈研究平台:** RLCard为研究和开发不完美信息博弈中的AI代理提供了统一且标准化的环境。

### 技术原理

DouZero的核心技术原理是**深度蒙特卡洛 (Deep Monte-Carlo, DMC)** 算法，巧妙结合了传统蒙特卡洛方法的采样探索能力和深度神经网络的函数逼近能力。其关键技术包括：
*   **自我对弈 (Self-Play):** 通过AI程序之间不断对战来积累经验，无需人类专家数据，从而实现持续学习和性能提升。
*   **深度神经网络 (Deep Neural Networks):** 用于函数逼近，处理巨大的状态空间和复杂的动作空间。
*   **高效动作编码 (Efficient Action Encoding):** 将复杂的、变长的合法动作空间映射到固定维度的向量空间，简化了模型学习难度。
*   **并行训练 (Parallel Actors):** 利用多GPU进行并行化训练，大幅提高训练效率，使得DouZero能在短时间内超越现有AI程序。
RLCard则是一个通用工具包，其原理基于强化学习，提供标准的RL环境（如观测、动作空间、奖励机制），使研究者可以在其上构建和测试各类RL算法，如Q-learning、DQN、A2C、PPO等，以解决不完美信息博弈问题。

### 应用场景

*   **游戏AI开发:** DouZero和RLCard可用于开发高度智能的卡牌游戏AI，提升游戏体验或作为游戏测试工具。
*   **强化学习研究与教育:** RLCard作为RL工具包，为学术界和研究人员提供了一个标准化的平台，用于研究强化学习算法在不完美信息博弈中的表现，进行算法验证与创新。
*   **复杂决策系统:** DouZero在斗地主领域的成功经验（处理不完美信息、大状态/动作空间、竞争与协作）可为其他类似复杂决策问题（如金融交易、资源调度、自动驾驶）中的AI系统开发提供参考和方法论。
*   **多智能体系统研究:** 这些框架为研究多智能体协作与竞争机制提供了实践平台。
*   **教学与实践:** 可作为强化学习、深度学习和人工智能课程的实践项目或演示工具。


- [RLcard Showdown斗地主demo展示](https://douzero.org/)
- [kwai/DouZero: [ICML 2021] DouZero: Mastering DouDizhu with Self-Play Deep Reinforcement Learning | 斗地主AI](https://github.com/kwai/DouZero)
- [datamllab/rlcard: Reinforcement Learning / AI Bots in Card (Poker) Games - Blackjack, Leduc, Texas, DouDizhu, Mahjong, UNO.](https://github.com/datamllab/rlcard)
- [[2106.06135] DouZero: Mastering DouDizhu with Self-Play Deep Reinforcement Learning](https://arxiv.org/abs/2106.06135)

------------------------------------------------------------

<a id="item-1d031314"></a>
## 量化交易
<!-- ai-compass:meta status=active pushed=2026-12-30 stars=21881 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 21.9k · 🕒 2026-12-30 · 🔗 [GitHub](https://github.com/AI4Finance-Foundation/FinGPT)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://github.com/AI4Finance-Foundation/FinGPT/assets/31713746/e0371951-1ce1-488e-aa25-0992dafcc139" alt="量化交易 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

- [AI4Finance Foundation](https://github.com/AI4Finance-Foundation)
- [AI4Finance-Foundation/FinGPT: Data-Centric FinGPT. Open-source for open finance! Revolutionize 🔥 We release the trained model on HuggingFace.](https://github.com/AI4Finance-Foundation/FinGPT)
- [AI4Finance-Foundation/RLSolver: Solvers for NP-hard and NP-complete problems with an emphasis on high-performance GPU computing.](https://github.com/AI4Finance-Foundation/RLSolver)
- [AI4Finance-Foundation/FinRL-Meta: FinRL­-Meta: Dynamic datasets and market environments for FinRL.](https://github.com/AI4Finance-Foundation/FinRL-Meta/tree/master)
- [AI4Finance-Foundation/FinRL-Trading：用于交易。 请加星标。](https://github.com/AI4Finance-Foundation/FinRL-Trading)
- [AI4Finance-Foundation/FinRL: FinRL: Financial Reinforcement Learning. 🔥](https://github.com/AI4Finance-Foundation/FinRL)
- [基于深度强化学习的金融交易策略（FinRL+Stable baselines3，以道琼斯30股票为例） - 知乎](https://zhuanlan.zhihu.com/p/563238735)
- [量化投资的强化学习神器！FinRL 入门指南 - 知乎](https://zhuanlan.zhihu.com/p/538026404)
- [强化学习（Reinforcement Learning）在量化交易领域如何应用？ - 知乎](https://www.zhihu.com/question/45116323/answer/2933125710)
- [【FinRL】量化交易深度强化学习库-使用 1 - 知乎](https://zhuanlan.zhihu.com/p/409775057)

------------------------------------------------------------

<a id="curated-2026-mujoco"></a>
## MuJoCo – Google DeepMind 开源的高精度多关节接触动力学通用物理仿真引擎
<!-- ai-compass:meta status=active pushed=2026-12-30 stars=19457 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 19.5k · 🕒 2026-12-30 · 🔗 [GitHub](https://github.com/google-deepmind/mujoco)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://raw.githubusercontent.com/google-deepmind/mujoco/main/banner.png" alt="MuJoCo – Google DeepMind 开源的高精度多关节接触动力学通用物理仿真引擎 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介

MuJoCo（Multi-Joint dynamics with Contact）是由 Google DeepMind 维护的开源通用物理仿真引擎，面向机器人学、生物力学与强化学习等需要高速精确模拟多关节接触动力学的领域。其核心采用预分配低层数据结构的 C API 实现极致性能，并提供 Python 绑定、Unity 插件、浏览器交互查看器及 MJX/Warp 生态。

### 核心功能

- **高精度多关节与复杂接触动力学**：内置 XML 模型编译器与广义坐标动力学求解器，精确高效模拟机器人肢体、灵巧手与环境间的刚柔接触交互。
- **原生 C 性能与多语言生态绑定**：提供高性能 C API、官方开箱即用的 Python 绑定、Unity 插件及 WebAssembly/JavaScript 支持，并支持多线程 `rollout` 采样。
- **桌面与浏览器交互式可视化**：内置 `simulate` 与 MuJoCo Studio 交互式查看器，支持零安装在浏览器通过 WebAssembly 拖放检查模型与物理响应。
- **完整机器人与 GPU 加速强化学习生态**：作为 `dm_control`、MuJoCo Menagerie、MuJoCo XLA（MJX）及 MuJoCo Warp / MuJoCo Playground 的核心物理底座。

### 技术原理

MuJoCo 通过内置 MJCF/XML 编译器在加载期一次性完成低层连续内存数据结构预分配，运行时避免动态内存分配开销，并在广义坐标下求解平滑约束优化接触动力学问题；同时开放大量物理量计算接口与模型程序化编辑 API（`mjspec`），兼顾仿真精度、速度与可微分析需求。

### 应用场景

- **连续控制与机器人强化学习基准**：作为人形机器人运动控制、四足行走与灵巧手操作策略训练的行业标准物理仿真核心。
- **最优控制与系统辨识研究**：依托丰富的物理雅可比与导数计算接口，直接用于 LQR 线性二次控制器综合、轨迹优化与非线性最小二乘辨识。
- **科研教学与跨端模型快速演示**：利用官方 Colab 教程笔记本与浏览器 WebAssembly 版 MuJoCo Studio 零门槛调试和展示机器人模型。

### 开源与使用说明

采用 Apache-2.0 开源协议，按月发布版本化预编译包，覆盖 Linux（x86-64/AArch64）、Windows（x86-64）与 macOS（arm64）。Python 3.11+ 用户执行 `pip install mujoco` 即可安装自带引擎核心的官方绑定，无需单独编译底层 C 库。

* 项目官网：https://mujoco.org
* GitHub 仓库：https://github.com/google-deepmind/mujoco

------------------------------------------------------------

<a id="curated-2026-cleanrl"></a>
## CleanRL – 单文件高可读、基准完备的科研级深度强化学习算法参考实现库
<!-- ai-compass:meta status=active pushed=2026-04-20 stars=10832 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 10.8k · 🕒 2026-04-20 · 🔗 [GitHub](https://github.com/vwxyzjn/cleanrl)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://opengraph.githubassets.com/1/vwxyzjn/cleanrl" alt="CleanRL – 单文件高可读、基准完备的科研级深度强化学习算法参考实现库 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介

CleanRL（Clean Implementation of RL Algorithms）是发表于 JMLR 的开源深度强化学习算法库，以“单文件独立实现”理念著称。每个算法变体（如 `ppo_atari.py` 仅约 340 行）将网络、采样循环、损失与工程技巧完整写入单一脚本，规避过度抽象，并配套公开基准、实验日志与视频录制，是 RL 研读与科研原型的经典参考。

### 核心功能

- **极致清晰的单文件算法实现**：完整涵盖 PPO、DQN、C51、DDPG、TD3、SAC、PPG 等主流算法及其 Atari、连续控制、LSTM、EnvPool 与 JAX 变体。
- **经过严格验证的公开基准表现**：官方维护跨 7+ 算法与 34+ 环境的标准基准记录，帮助研究者直观对齐复现曲线与关键实现细节。
- **科研友好的实验管理与复现工具**：原生集成固定随机种子、TensorBoard 与 Weights & Biases 日志追踪，以及智能体博弈过程自动录屏。
- **原生高速扩展与云端批跑支持**：内置对接 EnvPool（3–4 倍 Atari 加速）、JAX XLA 编译以及 Docker + AWS Batch 千级实验规模化调度方案。

### 技术原理

CleanRL 刻意放弃传统模块化框架的抽象基类与回调机制，采用“以少量代码重复换取全局透明度”的设计，使每个独立脚本自顶向下完整呈现轨迹采样、GAE 优势计算、梯度裁剪与学习率退火等关键工程细节，便于直接对比算法差异或快速注入新科研想法。

### 应用场景

- **深度强化学习核心原理与细节研读**：逐行阅读数百行无封装源码，彻底掌握 PPO、SAC、DQN 在 Atari 与 MuJoCo 上稳定收敛的工程关键点。
- **新 RL 算法快速原型验证与消融**：复制对应单文件脚本直接修改损失函数或网络结构，免去在庞大模块化库中重写多层子类的调试负担。
- **可复现学术实验与云端超参扫描**：结合 W&B 日志、自动视频录制与 Docker/AWS Batch 配置，高效管理多随机种子对照实验。

### 开源与使用说明

采用 MIT 开源协议（见仓库协议标识），核心脚本面向直接克隆修改而非作为黑盒库导入。官方建议使用 `uv` 搭配 Python 3.7.1–3.10 环境安装（`uv pip install .`），并可按需安装 `atari`、`mujoco`、`envpool`、`pettingzoo`、`jax` 等环境分组依赖。

* 项目官网：https://docs.cleanrl.dev/
* GitHub 仓库：https://github.com/vwxyzjn/cleanrl

------------------------------------------------------------

<a id="curated-2026-torchrl"></a>
## TorchRL – PyTorch 官方开源的 TensorDict 原生模块化强化学习与决策框架
<!-- ai-compass:meta status=active pushed=2026-12-30 stars=3670 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 3.7k · 🕒 2026-12-30 · 🔗 [GitHub](https://github.com/pytorch/rl)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://raw.githubusercontent.com/pytorch/rl/main/docs/source/_static/img/icon.png" alt="TorchRL – PyTorch 官方开源的 TensorDict 原生模块化强化学习与决策框架 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介

TorchRL 是 PyTorch 官方维护的原生强化学习、决策优化与机器人仿真工具库。它围绕统一的 `TensorDict` 结构化张量数据模型，将环境、策略、收集器、经验回放池与损失模块拆解为可自由组合的 PyTorch 原语，支持从单机原型平滑扩展至多进程、分布式、编译加速、循环网络、多智能体、基于模型及离线强化学习工作流。

### 核心功能

- **TensorDict 统一命名数据管道**：以 `TensorDict` 统一承载观测、像素、动作、奖励、掩码、循环隐状态与多智能体分组，大幅削减胶水代码。
- **高度可插拔的 RL 核心组件体系**：提供独立可替换的环境封装与变换、同步/异步分布式 Collector、优先级与轨迹级回放池及各类可微损失模块。
- **覆盖前沿控制、离线与序列 RL**：v0.15 原生提供 TD-MPC2、Flow Q-Learning（FQL）、Transitive RL、Transformer 策略及偏好奖励模型训练范例。
- **生态互操作与工程部署闭环**：支持 MuJoCo Menagerie、将回放池直接转为 PyTorch DataLoader、与 LeRobot / Hugging Face Datasets 互通及策略 ONNX 导出。

### 技术原理

TorchRL 以 `TensorDict` 与 `TensorDictModule` 为契约，让普通 `nn.Module` 经显式键名声明融入完整 RL 数据流；结合共享内存、memmap、延迟视图与 `torch.compile` 兼容设计，在保持 PyTorch 原生习惯下实现高吞吐并行采样训练。

### 应用场景

- **通用单/多智能体强化学习系统搭建**：依托统一模块化原语快速组合 PPO、SAC、TD-MPC2、MAPPO 等方案并灵活切换底层仿真环境。
- **机器人学习与具身数据闭环**：结合 MuJoCo Menagerie、轨迹级回放池、LeRobot 数据导出与 ONNX 策略部署，打通仿真训练到实体控制链路。
- **离线强化学习与序列决策研究**：利用标准数据集桥接、离线 RL 算法组件及 Transformer 策略模块，高效开展大规模离线策略优化实验。

### 开源与使用说明

采用 MIT 开源协议。基于 PyTorch 生态运行，通过 `pip install torchrl`（或 `torchrl-nightly` 获取最新特性）即可安装，支持 Linux、macOS 与 Windows 及 CPU/GPU 加速，配套详尽官方 API 文档、知识库与 SOTA 复现目录。

* 项目官网：https://pytorch.org/rl
* GitHub 仓库：https://github.com/pytorch/rl

------------------------------------------------------------

<a id="curated-2026-pettingzoo"></a>
## PettingZoo – Farama 基金会维护的多智能体强化学习（MARL）标准环境接口库
<!-- ai-compass:meta status=active pushed=2026-12-29 stars=3579 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 3.6k · 🕒 2026-12-29 · 🔗 [GitHub](https://github.com/Farama-Foundation/PettingZoo)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://raw.githubusercontent.com/Farama-Foundation/PettingZoo/main/docs/_static/img/pettingzoo-text-transparent.png" alt="PettingZoo – Farama 基金会维护的多智能体强化学习（MARL）标准环境接口库 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介

PettingZoo 是 Farama 基金会维护的 Python 多智能体强化学习（MARL）标准环境库，定位相当于多智能体领域的 Gymnasium。项目提出 Agent Environment Cycle（AEC）博弈抽象，同时提供回合制 AEC API 与同步动作 Parallel API，内置多类合作、竞争与混合博弈基准环境及预处理封装，是 MARL 社区的事实接口标准。

### 核心功能

- **AEC 与 Parallel 双标准接口**：针对顺序轮转博弈提供简洁防错的 AEC（`agent_iter`）接口，针对同时决策场景提供高效 Parallel API。
- **多样化内置多智能体基准环境族**：涵盖多人 Atari 2600 游戏、高协作 Butterfly 图形环境、Classic 经典棋牌博弈以及 SISL 多智能体协作任务。
- **严格环境版本管理与预处理工具**：采用显式 `-v0` 语义版本号确保学术实验可复现，并内置帧堆叠、色彩降维、奖励裁剪等常用环境封装器。
- **主流 RL 框架无缝衔接**：官方配套提供与 CleanRL、Tianshou、Stable-Baselines3 等主流强化学习库的端到端训练教程与动作掩码示例。

### 技术原理

PettingZoo 基于论文提出的智能体-环境循环（AEC）博弈数学模型，将多智能体交互分解为逐智能体顺序步进过程，从接口层面消除同步步进中的竞态与信息泄露等常见实现缺陷；同时为满足同步假设的环境提供并行字典式 API，并与 Gymnasium 观测/动作空间规范保持一致。

### 应用场景

- **多智能体协作与博弈算法评测**：在 Atari 多人对抗、Butterfly 协作与 Classic 棋牌等标准环境中公平验证 IPPO、MAPPO、QMIX 等 MARL 算法。
- **自定义多智能体环境标准化封装**：遵循官方自定义环境规范将企业多机调度、群体无人机或市场博弈仿真封装为通用接口，直接复用社区训练库。
- **多智能体教学与动作掩码策略实践**：通过 Connect Four、Tic-Tac-Toe、Pistonball 等直观案例学习多智能体共享策略与合法动作屏蔽技术。

### 开源与使用说明

采用 MIT 开源协议，官方维护并测试支持 Linux 与 macOS。通过 `pip install pettingzoo` 安装基础核心库，按环境族可选安装如 `pip install 'pettingzoo[atari]'` 或 `pip install 'pettingzoo[all]'` 补全对应依赖。

* 项目官网：https://pettingzoo.farama.org
* GitHub 仓库：https://github.com/Farama-Foundation/PettingZoo

------------------------------------------------------------

<a id="curated-2026-mujoco-playground"></a>
## MuJoCo Playground – MuJoCo 官方打造的 GPU 加速并行强化学习与 Sim-to-Real 机器人套件
<!-- ai-compass:meta status=active pushed=2026-12-30 stars=2460 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 2.5k · 🕒 2026-12-30 · 🔗 [GitHub](https://github.com/google-deepmind/mujoco_playground)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://www.gstatic.com/reaf-sim/banner/0/banner.png" alt="MuJoCo Playground – MuJoCo 官方打造的 GPU 加速并行强化学习与 Sim-to-Real 机器人套件 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介

MuJoCo Playground 是 Google DeepMind MuJoCo 团队推出的开源机器人仿真环境、强化学习任务与硬件工作流套件，构建于 MuJoCo、MuJoCo Warp 与 `reaf-sim` 之上，也是原 Brax 生态的官方演进继任者。项目将单机 GPU 上数千并行环境的高速强化学习训练、系统辨识、遥操作与实体机器人零样本迁移（Sim-to-Real）打通于统一代码库。

### 核心功能

- **单 GPU 数千并行环境极速训练**：依托 MuJoCo Warp 与 PyTorch（及归档的 `rss2025` JAX/MJX 环境），可在单张 CUDA 显卡上并行运行 8,192 个仿真环境。
- **仿真与真机成对映射的 Sim2Real 闭环**：内置 `SO-101`、`YAM` 等机器人仿真与真机配对定义，覆盖遥操作、系统辨识、视觉抓取与全身运动追踪任务。
- **开箱即用的 RL 训练与 Web 可视化**：直接集成 RSL-RL PPO 训练命令行，并支持通过 MuJoCo Studio 浏览器查看器实时回放与检视策略表现。
- **面向编程智能体的桌面操作桥接**：提供 `tabletop_v0` 等智能体操作任务，允许直接通过提示词在仿真或真机环境中驱动桌面机械臂执行任务。

### 技术原理

MuJoCo Playground 以 `reaf-sim` 解耦任务逻辑与硬件/传感器 I/O，底层调用基于 NVIDIA Warp 的 MuJoCo Warp 实现大规模 GPU 并行物理步进，避免 CPU-GPU 数据搬运瓶颈，使同一策略可无缝切换仿真观测与真实机械臂接口完成零样本迁移。

### 应用场景

- **高吞吐 GPU 机器人强化学习训练**：利用单卡数千并行环境在数分钟内完成机械臂抓取、四足/人形全身运动追踪等复杂连续控制策略训练。
- **低成本桌面机器人 Sim-to-Real 验证**：借助 SO-101 等开源桌面臂软硬件配对流程，完整跑通仿真训练、系统辨识到真实腕部相机视觉部署。
- **具身智能与 Agentic 操控探索**：基于多资产仿真场景与智能体操控桥接，验证大语言模型/多模态模型与底层 RL 技能的协同执行。

### 开源与使用说明

采用 Apache-2.0 开源协议，需 Python 3.12–3.15 环境，官方推荐使用 `uv` / `uvx` 一键安装运行 `playground[rl]>=1.1`。支持 CPU 轻量验证与 Linux CUDA 12/13 GPU 大规模并行加速，亦提供零本地安装的官方 Colab 快速体验笔记本。

* 项目官网：https://playground.mujoco.org
* GitHub 仓库：https://github.com/google-deepmind/mujoco_playground

------------------------------------------------------------

<a id="curated-2026-d3rlpy"></a>
## d3rlpy – 兼顾科研与工程落地的 Python 离线深度强化学习代表性算法库
<!-- ai-compass:meta status=stale pushed=2025-09-10 stars=1690 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> ⏳ **停更** · 🔓 开源 · ⭐ 1.7k · 🕒 2025-09-10 · 🔗 [GitHub](https://github.com/takuseno/d3rlpy)
<!-- ai-compass:badge end -->
<!-- ai-compass:status-note start -->
> ⏳ **维护状态**：超过 1 年未更新（最近提交：2025-09），技术选型时建议优先参考本专题活跃项目。
<!-- ai-compass:status-note end -->

### 简介

d3rlpy 是一款面向研究者与工程实践者的开源离线深度强化学习（Offline Deep RL）Python 库，旨在解决机器人、医疗、推荐与工业控制等无法频繁在线试错场景下的策略学习难题。库内不仅系统实现了主流离线 RL 与离线序列决策算法，同时完整支持在线强化学习、全算法分布式 Q 函数以及多 GPU/多节点数据并行离线训练。

### 核心功能

- **最全面的离线与在线 RL 算法集合**：支持 BC、CQL、IQL、Cal-QL、BCQ、BEAR、TD3+BC、ReBRAC、AWAC、CRR、Decision Transformer、QDT 及 DQN/DDPG/TD3/SAC。
- **全算法分布式 Q 函数支持**：率先在全部算法中原生支持 Quantile Regression 与 Implicit Quantile Network 分布式值函数估计，有效提升策略稳健性。
- **多 GPU/多节点分布式离线训练**：支持数据并行分布式离线强化学习训练，并兼容 PyTorch 图编译（`compile_graph=True`）以加速大规模轨迹数据集拟合。
- **极简类 Scikit-Learn 接口与复现基准**：通过统一配置对象与 `fit()` / `fit_online()` / `predict()` 接口零门槛调用，并配套官方论文复现脚本与基准库。

### 技术原理

d3rlpy 基于 PyTorch 2.5+ 构建，针对离线 RL 特有的分布偏移（Out-of-Distribution）与 Q 值过估计痛点，模块化封装了保守正则、隐式期望回归、行为克隆约束与分位数分布值函数等机制；底层集成数据预处理缩放器、HDF5/D4RL 轨迹加载及多卡数据并行同步优化。

### 应用场景

- **高风险领域的纯离线策略学习**：在工业过程控制、医疗辅助决策、金融交易与实体机器人等在线探索成本高昂的场景中，直接从历史日志数据训练安全策略。
- **离线预训练 + 在线微调（Offline-to-Online）**：先利用 CQL、IQL 或 Cal-QL 从静态数据集学习强初始策略，再无缝切换 `fit_online()` 持续在线提升。
- **离线强化学习算法研究与公平基准对比**：结合 D4RL 与 Atari 离线轨迹数据集及内置评估器，快速横向对比经典离线 Q 学习与 Decision Transformer 方案。

### 开源与使用说明

采用 MIT 开源协议，支持 Linux、macOS 与 Windows。需 PyTorch 2.5+ 与 Gymnasium 1.0 等依赖，通过 `pip install d3rlpy`、Conda 或官方 GPU Docker 镜像即可安装；注意 v2.x 与 v1.x 存在破坏性 API 变更，旧项目迁移需核对版本。

* 项目官网：https://takuseno.github.io/d3rlpy
* GitHub 仓库：https://github.com/takuseno/d3rlpy

------------------------------------------------------------

<a id="curated-2026-envpool"></a>
## EnvPool – 基于 C++ 线程池的高吞吐通用强化学习并行环境执行引擎
<!-- ai-compass:meta status=active pushed=2026-12-30 stars=1595 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 1.6k · 🕒 2026-12-30 · 🔗 [GitHub](https://github.com/sail-sg/envpool)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://envpool.readthedocs.io/en/latest/_static/envpool-logo.png" alt="EnvPool – 基于 C++ 线程池的高吞吐通用强化学习并行环境执行引擎 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介

EnvPool 是 Sea AI Lab（SAIL）开源的高性能 C++ 向量化强化学习环境引擎，借助 pybind11 与原生 C++ 线程池突破 Python 多进程环境采样瓶颈。它兼容 Gymnasium、`dm_env` 与 JAX XLA 接口，支持同步/异步执行及单/多智能体任务，在多核服务器上可达百万级 Atari 帧率与三百万级 MuJoCo 步频吞吐。

### 核心功能

- **百万级步频的极致并行吞吐**：在 256 核 CPU 服务器上可达约 1M FPS（Atari）与 3M FPS（MuJoCo），吞吐约达 Python 子进程向量环境的 20 倍，低核数下亦可提速约 3 倍。
- **30+ 主流 RL 环境族全面覆盖**：原生内置 Atari、MuJoCo、DeepMind Control Suite、Box2D、Procgen、Minigrid、Gymnasium-Robotics、PettingZoo、Craftax、MetaWorld 等。
- **同步/异步模式与多生态 API 兼容**：默认提供批处理交互接口，支持同步与异步非阻塞步进、内置批量 `rgb_array` 渲染，并兼容 Gymnasium、`dm_env` 与 JAX `jit` XLA 接口。
- **无缝接入主流 RL 训练框架**：官方提供 Stable-Baselines3、Tianshou、CleanRL、ACME 与 rl_games 集成示例，并开放 C++ 接口便于封装自定义高速环境。

### 技术原理

EnvPool 使用 C++ 模板与无锁/低开销任务队列线程池在原生层直接驱动大批量环境实例步进，通过 pybind11 将批量观测与动作以连续内存零拷贝方式返回 Python 或 XLA 计算图，消除了 Python GIL 锁争用与跨进程 IPC 序列化开销。

### 应用场景

- **大规模强化学习训练采样加速**：在 CPU 多核主机或集群上直接替换标准 Gym/Gymnasium 向量环境，将 Atari 或 MuJoCo 训练耗时从数小时缩短至数分钟。
- **异步高吞吐 Actor-Learner 分布式训练**：利用 EnvPool 异步 `send()`/`recv()` 接口匹配多步推理延迟，让慢速物理环境与高速 GPU 策略更新充分流水线重叠。
- **JAX 端到端编译强化学习工作流**：借助内置 XLA Interface 将高性能 C++ 环境步进直接嵌入 `jax.jit` 编译训练循环，兼顾通用环境生态与极致速度。

### 开源与使用说明

采用 Apache-2.0 开源协议。已提供覆盖 Linux、macOS 与 Windows 的预编译 Python 3.12–3.15 Wheel 包，通过 `pip install envpool` 即可快速安装使用；无需专用 GPU 物理模拟器即可显著加速各类经典与现代 RL 基准环境。

* 项目官网：https://envpool.readthedocs.io
* GitHub 仓库：https://github.com/sail-sg/envpool

------------------------------------------------------------

<a id="curated-2026-rl-games"></a>
## RL-Games – 面向 GPU 向量化仿真与 Sim-to-Real 的高性能 PyTorch 强化学习库
<!-- ai-compass:meta status=active pushed=2026-12-30 stars=1417 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 1.4k · 🕒 2026-12-30 · 🔗 [GitHub](https://github.com/Denys88/rl_games)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://user-images.githubusercontent.com/463063/125262637-328e2100-e2b7-11eb-99af-ea546a53f66a.gif" alt="RL-Games – 面向 GPU 向量化仿真与 Sim-to-Real 的高性能 PyTorch 强化学习库 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介

RL-Games 是一款面向 GPU 大规模向量化仿真环境的高性能 PyTorch 强化学习开源库，在 Isaac Gym、Isaac Lab、MJLab、EnvPool 与 MyoSuite 等平台久经验证。库内高效实现 PPO、SAC、非对称 Actor-Critic、RNN 策略、种群训练（PBT）与自博弈，支撑了 DeXtreme、DexPBT 等知名机器人 Sim-to-Real 成果。

### 核心功能

- **面向 GPU 仿真器深度优化的 PPO 与 SAC**：单进程即可高效驱动数千个 GPU 并行环境，集成 Triton 加速 GAE、`torch.compile` 与多卡 DistributedDataParallel 训练。
- **非对称 Actor-Critic 与循环策略支持**：支持为 Critic 提供特权仿真状态（Central Value）而 Actor 仅依赖部署传感器观测，并内置 RNN 策略应对部分可观测任务。
- **种群训练（PBT）与自博弈机制**：原生内置 Population-Based Training 自动超参演化与 Self-Play 对抗训练能力，攻克高难度灵巧操控与博弈任务。
- **跨仿真生态与实机部署导出**：无缝对接 Isaac Lab、MJLab、EnvPool、MyoSuite 与 Gymnasium，支持 ONNX 模型导出及带键盘指令控制的实时查看器。

### 技术原理

RL-Games 针对 GPU 常驻张量环境消除 CPU 往返拷贝，采用高度向量化的经验收集与小批量更新管线；结合 Triton 融合 GAE 优势估计内核、非对称价值网络结构与 DDP 多卡梯度同步，在相同墙钟时间与算力预算下实现极高样本吞吐与快速策略收敛。

### 应用场景

- **灵巧手与高自由度机器人 Sim-to-Real 训练**：利用非对称 Actor-Critic、域随机化与 PBT 在单/多 GPU 上快速训练可迁移至真实机械手与双足/四足机器人的策略。
- **Isaac Lab 与 MJLab 高速控制基准**：直接作为大规模 GPU 物理仿真平台的默认高性能训练后端，大幅缩短复杂机器人运动与操作任务迭代周期。
- **游戏与连续控制极速基线训练**：结合 EnvPool 在数分钟内攻克 Atari 与 MuJoCo 连续控制基准，并导出 ONNX 模型用于轻量化实时推理。

### 开源与使用说明

采用 MIT 开源协议。最新 2.0 系列面向 Python 3.11–3.14 与 Gymnasium 生态，通过 `pip install rl-games` 或源码安装即可使用；大规模 GPU 仿真训练需搭配 PyTorch CUDA 环境及对应的 Isaac Lab、MJLab 或 EnvPool 仿真后端。

* GitHub 仓库：https://github.com/Denys88/rl_games

------------------------------------------------------------

<a id="curated-2026-pufferlib"></a>
## PufferLib – 面向极速采样与大规模并行训练的开源高性能强化学习库
<!-- ai-compass:meta status=active pushed=2026-12-09 stars=7159 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 7.2k · 🕒 2026-12-09 · 🔗 [GitHub](https://github.com/PufferAI/PufferLib)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://opengraph.githubassets.com/1/PufferAI/PufferLib" alt="PufferLib – 面向极速采样与大规模并行训练的开源高性能强化学习库 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介

PufferLib 是由 PufferAI 开源的高性能强化学习训练与仿真基础设施库，专注于消除传统 RL 环境封装与采样环节的性能瓶颈，帮助开发者在极短时间内训练紧凑高效的强策略模型。项目将自研学习算法、超参数调优与高速并行仿真方法完全开源，致力于让强化学习实验变得更快速、简洁且可控。

### 核心功能

- **极致高速仿真与并行训练闭环**：围绕高吞吐环境交互与向量化采样深度优化，支持在秒级至分钟级时间内完成小型高效策略的快速训练与验证。
- **一体化算法与超参调优工具链**：内置团队自研的强化学习训练算法、系统化超参数调优能力与高性能环境适配方法，开箱即可开展端到端实验。
- **轻量紧凑策略训练导向**：针对需要低推理开销的实时控制与游戏智能体，支持以极小参数规模训练具备强竞争力的策略网络。
- **全栈免费开源与活跃社区文档**：全部核心工具与仿真组件均以宽松协议开源，官方文档托管于 `puffer.ai` 并由活跃社区持续维护迭代。

### 技术原理

PufferLib 通过高效率环境向量化封装与底层采样通信优化，最大化 CPU 仿真步进与 GPU 策略更新之间的流水线吞吐，减少 Python 侧序列化和锁竞争开销，并将自研在线学习算法与自动化超参搜索无缝衔接，实现低硬件门槛下的高采样率强化学习。

### 应用场景

- **高吞吐游戏与复杂多环境 RL 研究**：在有限本地算力上加速大规模并行环境采样与策略迭代，显著缩短实验周期。
- **低延迟嵌入式与实时控制小模型训练**：训练体积精巧、推理迅速的专用强化学习策略以适配实时交互场景。
- **自定义高性能仿真环境工程化接入**：依托 PufferLib 的环境封装与训练框架快速验证自研业务仿真器上的强化学习可行性。

### 开源与使用说明

采用 MIT 开源协议。可通过 PyPI 安装并在官方 `puffer.ai` 查阅完整安装指南、支持环境列表、算法配置与超参调优文档。

* 项目官网：https://puffer.ai/
* GitHub 仓库：https://github.com/PufferAI/PufferLib
------------------------------------------------------------

<a id="curated-2026-rsl-rl"></a>
## RSL-RL – ETH Zurich 开源面向机器人的轻量级 GPU 加速强化学习库
<!-- ai-compass:meta status=active pushed=2026-12-14 stars=3223 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 3.2k · 🕒 2026-12-14 · 🔗 [GitHub](https://github.com/leggedrobotics/rsl_rl)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://opengraph.githubassets.com/1/leggedrobotics/rsl_rl" alt="RSL-RL – ETH Zurich 开源面向机器人的轻量级 GPU 加速强化学习库 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介

RSL-RL 是由苏黎世联邦理工学院机器人系统实验室（ETH Zurich RSL）开源的轻量级、GPU 加速机器人强化学习库。项目刻意保持主干代码精简直观，避免重型 RL 框架的抽象负担，方便研究者快速原型化与修改算法，同时已作为核心训练引擎被 Isaac Lab、Legged Gym、mjlab 与 MuJoCo Playground 等主流机器人仿真平台广泛采用。

### 核心功能

- **精简可读且易于魔改的核心架构**：`main` 分支保持极小且结构清晰的纯 PyTorch 实现，社区贡献的扩展算法与模型则分离维护于 `extras` 分支，兼顾易上手与扩展性。
- **机器人控制优先的核心算法集**：专注足式与具身机器人高频使用的方法，原生内置 PPO、SAC 与师生蒸馏（Student-Teacher Distillation），并经大量顶会机器人论文实证。
- **原生多卡 GPU 高吞吐训练**：全链路张量驻留 GPU 以配合大规模并行物理仿真器，原生支持 Multi-GPU 分布式加速训练。
- **主流机器人仿真生态事实标准**：开箱无缝对接 NVIDIA Isaac Lab、Legged Gym、基于 MuJoCo Warp 的 mjlab 以及 DeepMind MuJoCo Playground。

### 技术原理

RSL-RL 面向千级至万级并行 GPU 物理仿真环境设计，将环境观测采集、经验回放缓冲（Rollout Storage）与策略梯度更新全程保持在 GPU 显存内零拷贝流转，消除了传统 CPU-GPU 频繁同步瓶颈；代码库以极薄抽象层组织 Actor-Critic 与蒸馏流程，便于研究者直接插入特权信息编码器或自定义奖励模块。

### 应用场景

- **四足与人形机器人运动控制训练**：搭配 Isaac Lab、mjlab 或 MuJoCo Playground，在分钟级内训练出高鲁棒性全地形行走与奔跑策略。
- **Sim-to-Real 师生特权信息蒸馏**：先在仿真中利用地形高度等特权信息训练教师策略，再通过内置蒸馏流程迁移至仅依赖本体传感器的真机学生策略。
- **机器人 RL 算法快速原型验证**：依托清晰短小的源码结构，低成本改动网络结构、探索策略或约束损失并立刻在并行仿真中验证。

### 开源与使用说明

代码已在 GitHub 开源并发布官方论文（具体开源协议以仓库 LICENSE 文件为准）。需 Python 3.9+，在对应仿真框架（如 Isaac Lab）虚拟环境中直接执行 `pip install rsl-rl-lib` 即可作为依赖安装，科研定制推荐克隆仓库后 `pip install -e .` 开发模式安装。

* 项目官网：https://leggedrobotics.github.io/rsl_rl/
* GitHub 仓库：https://github.com/leggedrobotics/rsl_rl
* RSL-RL 技术论文：https://arxiv.org/abs/2509.10771

------------------------------------------------------------

<a id="curated-2026-gymnasium-robotics"></a>
## Gymnasium Robotics – Farama 基金会维护的 MuJoCo 标准机器人强化学习仿真环境集
<!-- ai-compass:meta status=active pushed=2026-12-28 stars=1929 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 1.9k · 🕒 2026-12-28 · 🔗 [GitHub](https://github.com/Farama-Foundation/Gymnasium-Robotics)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://raw.githubusercontent.com/Farama-Foundation/Gymnasium-Robotics/main/docs/_static/img/robotics-text-transparent.png" alt="Gymnasium Robotics – Farama 基金会维护的 MuJoCo 标准机器人强化学习仿真环境集 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介

Gymnasium Robotics 是由 Farama Foundation 维护的开源机器人强化学习标准环境集合，基于官方 MuJoCo 物理引擎与 Python 绑定构建，无缝遵循 Gymnasium 接口规范。它整合了经典的 Fetch 机械臂、Shadow 灵巧手、Adroit、Franka Kitchen、迷宫导航以及多智能体 MaMuJoCo 等基准任务，并扩展了面向稀疏奖励学习的多目标 GoalEnv API。

### 核心功能

- **经典机器人操作与导航基准全覆盖**：内置 7 自由度 Fetch 机械臂（Reach/Push/Slide/Pick-and-Place）、24 自由度 Shadow 灵巧手（含 92 触觉传感器变体）、Adroit 灵巧臂、9 自由度 Franka Kitchen 多任务厨房及多难度迷宫导航环境。
- **原生多目标 GoalEnv API 支持 HER**：字典观测统一包含 `observation`、`desired_goal` 与 `achieved_goal`，并暴露可重算的奖励、终止与截断函数，原生适配事后经验回放（Hindsight Experience Replay）。
- **多智能体因子化 MaMuJoCo 集成**：提供将单机器人 MuJoCo 控制拆分为协同多智能体关节控制的因子化框架，直接兼容 `pettingzoo.ParallelEnv` 多智能体标准接口。
- **整合重构版 D4RL 离线基准与免独立引擎安装**：直接依赖官方 `mujoco` Python 包无需手动配置外部引擎，同时纳入重构后的 D4RL 环境并与 Minari 离线数据生态衔接。

### 技术原理

Gymnasium Robotics 以 DeepMind 维护的现代 `mujoco` Python 绑定替代已停更的 `mujoco-py` 作为底层动力学引擎，在标准 Gymnasium 生命周期之上扩展 `GoalEnv` 抽象，允许离线或离策略算法在事后任意替换目标向量并精确重算稀疏/稠密奖励。

### 应用场景

- **目标条件与稀疏奖励强化学习研究**：结合 `GoalEnv` 接口在 Fetch 与 Shadow Hand 任务上验证 HER、对比学习与目标达成算法。
- **灵巧手与多任务机械臂操作评测**：利用带触觉传感器的 24-DoF Shadow Hand、Adroit 与 Franka Kitchen 基准对比精细操控策略。
- **连续控制多智能体协同算法验证**：借助 MaMuJoCo 与 PettingZoo 并行接口，测试多智能体强化学习在连续关节协同控制上的泛化表现。

### 开源与使用说明

采用 MIT 开源协议，官方在 Linux 与 macOS 上持续测试支持。直接执行 `pip install gymnasium-robotics` 即可自动附带安装 `mujoco` 引擎并开始使用（若需兼容旧版 `mujoco-py` 环境可安装 `gymnasium-robotics[mujoco-py]`）。

* 项目官网：https://robotics.farama.org/
* GitHub 仓库：https://github.com/Farama-Foundation/Gymnasium-Robotics

------------------------------------------------------------

<a id="curated-2026-skrl"></a>
## skrl – 支持 PyTorch、JAX 与 NVIDIA Warp 的模块化多框架强化学习库
<!-- ai-compass:meta status=active pushed=2026-12-28 stars=1110 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 1.1k · 🕒 2026-12-28 · 🔗 [GitHub](https://github.com/Toni-SM/skrl)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://raw.githubusercontent.com/Toni-SM/skrl/main/docs/source/_static/data/logo-light-mode.png" alt="skrl – 支持 PyTorch、JAX 与 NVIDIA Warp 的模块化多框架强化学习库 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介

skrl 是一款发表于 JMLR 的开源模块化 Python 强化学习库，设计理念聚焦算法实现的模块化、高可读性、简洁性与透明度。它同时提供 PyTorch、JAX 与 NVIDIA Warp 三大计算后端实现，并原生支持从经典 Gymnasium/PettingZoo 到 NVIDIA Isaac Lab、ManiSkill 与 MuJoCo Playground 等前沿 GPU 并行仿真环境。

### 核心功能

- **PyTorch / JAX / NVIDIA Warp 三后端统一实现**：研究者可依据硬件环境与仿真框架偏好，在相同清晰的模块化接口下灵活选用 PyTorch、JAX 或 NVIDIA Warp 加速训练。
- **前沿机器人与多智能体仿真全兼容**：除 OpenAI Gym、Farama Gymnasium 与 PettingZoo 外，开箱适配 ManiSkill、NVIDIA Isaac Lab 及 Google DeepMind MuJoCo Playground。
- **支持多智能体按作用域（Scopes）并发训练**：允许在同一训练进程中将全部并行环境划分为多个子集作用域，同时训练多个独立或共享资源的不同智能体，提升超参探索与多角色协同效率。
- **高度透明且活跃迭代的组件架构**：清晰解耦模型、记忆缓冲、智能体算法、噪声与训练器组件，持续保持活跃开发并提供详尽的官方指南与范例。

### 技术原理

skrl 采用高度解耦的组件化架构，将网络定义、经验回放、算法更新逻辑与环境包装层清晰分离；针对 Isaac Lab 与 MuJoCo Playground 等全 GPU 仿真器提供零主机拷贝的张量直通包装器，并通过统一接口屏蔽 PyTorch、JAX 与 NVIDIA Warp 三套后端的底层差异。

### 应用场景

- **NVIDIA Isaac Lab 与 MuJoCo Playground 机器人训练**：直接加载现成配置在数千并行 GPU 仿真环境中训练操作与移动策略。
- **多智能体与多任务同场并行训练**：利用 Scopes 机制在单次运行中为不同环境子集分配差异化策略或并行开展多组消融实验。
- **跨计算后端的透明算法研究与教学**：依托可读性强、无黑盒封装的代码结构，对比 PyTorch、JAX 与 Warp 后端的训练吞吐并定制新算法。

### 开源与使用说明

采用 MIT 开源协议。可通过 `pip install skrl`（按需搭配 PyTorch、JAX 或 Warp 后端依赖）安装使用，完整环境接入示例与 API 文档托管于 ReadTheDocs，并可在 Hugging Face 获取配套示例资源。

* 项目官网：https://skrl.readthedocs.io/
* GitHub 仓库：https://github.com/Toni-SM/skrl

------------------------------------------------------------

<a id="curated-2026-jaxmarl"></a>
## JaxMARL – 基于 JAX 的 GPU 端到端向量化多智能体强化学习环境与算法库
<!-- ai-compass:meta status=active pushed=2026-11-30 stars=892 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 892 · 🕒 2026-11-30 · 🔗 [GitHub](https://github.com/bold-lab-ai/JaxMARL)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://raw.githubusercontent.com/FLAIROx/JaxMARL/main/docs/imgs/cramped_room.gif" alt="JaxMARL – 基于 JAX 的 GPU 端到端向量化多智能体强化学习环境与算法库 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介

JaxMARL 是面向多智能体强化学习（MARL）的开源 JAX 框架，致力于将易用性与 GPU 端到端向量化加速融为一体。它将大量经典 MARL 基准环境以纯 JAX 重写并集成单文件 CleanRL 风格的基线算法，同时原创推出无需运行星际争霸 II 引擎的轻量化向量化微操环境 SMAX，大幅降低 MARL 评测与复现的算力门槛。

### 核心功能

- **十余种纯 JAX 向量化 MARL 环境**：全面覆盖 MPE、Overcooked 及部分可观测随机扩展 OvercookedV2、Hanabi、MABrax、STORM 矩阵博弈、JaxNav、Coin Game、Traffic Junction、Predator-Prey 以及支持开源真机迁移的 JaxRobotarium。
- **原创无引擎星际微操基准 SMAX**：提供与经典 SMAC 对应的纯 JAX 向量化简化版微操环境，彻底摆脱对 StarCraft II 游戏客户端与 CPU 进程的依赖，实现成百上千倍采样加速。
- **CleanRL 风格单文件可读基线算法**：提供 IPPO、MAPPO 等主流 MARL 算法的高可读单文件实现，结合 Hydra 管理实验配置与可选 WandB 日志，便于公平对比与快速魔改。
- **全链路 GPU 驻留与教学友好**：环境步进与神经网络更新可在同一 XLA 编译图中端到端运行于 GPU/TPU，并附带详细博客解读与 Colab 漫游教程。

### 技术原理

JaxMARL 利用 JAX 的 `vmap` 自动向量化与 `jit` XLA 即时编译能力，将数千个多智能体环境实例的状态转移、观测构造、奖励计算与策略更新完整编译为单一加速器计算图，彻底消除传统多智能体框架中大量跨进程通信与 CPU 仿真瓶颈。

### 应用场景

- **高效多智能体协作与涌现通信研究**：在单张消费级或科研 GPU 上高速跑通 OvercookedV2、Hanabi、Traffic Junction 等复杂协作基准的多随机种子实验。
- **轻量化 SMAC 替代方案规模化评测**：使用纯 JAX 的 SMAX 替代重型星际争霸 II 引擎，在极短时间内完成 MARL 算法迭代与消融对比。
- **多机器人仿真到真机（Sim2Real）验证**：借助集成的 JaxRobotarium 环境与 Robotarium 开放平台衔接多智能体导航控制研究。

### 开源与使用说明

采用 Apache-2.0 开源协议。支持在配备 JAX（CPU/GPU/TPU）的 Python 环境中安装使用，通过 Hydra 命令行配置即可一键启动 `baselines/` 下的 IPPO/MAPPO 等基线实验，或通过官方 Colab Notebook 直接在线上手。

* 项目官网：https://jaxmarl.foersterlab.com/
* GitHub 仓库：https://github.com/bold-lab-ai/JaxMARL

------------------------------------------------------------

<a id="curated-2026-unitree-rl-mjlab"></a>
## Unitree RL MJLab – 宇树科技官方基于 MuJoCo 与 mjlab 的全系机器人强化学习训练与真机部署库
<!-- ai-compass:meta status=active pushed=2026-12-10 stars=776 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 776 · 🕒 2026-12-10 · 🔗 [GitHub](https://github.com/unitreerobotics/unitree_rl_mjlab)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://opengraph.githubassets.com/1/unitreerobotics/unitree_rl_mjlab" alt="Unitree RL MJLab – 宇树科技官方基于 MuJoCo 与 mjlab 的全系机器人强化学习训练与真机部署库 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介

Unitree RL MJLab 是宇树科技（Unitree Robotics）官方开源的机器人强化学习实现仓库，基于融合 Isaac Lab 易用 API 与 MuJoCo-Warp 物理引擎的 `mjlab` 框架构建。项目完整覆盖从 `Train → Play → Sim2Real` 的工程闭环，支持宇树旗下四足与人形全系多款机型，并进一步推出基于 SuperMimic 的 H2X 全身动作追踪分支。

### 核心功能

- **覆盖宇树全系四足与人形机器人**：原生支持 GO2、A2、AS2 四足机器人以及 G1、R1、H1_2、H2、H2X 等多款人形机器人，内置平地、崎岖地形速度跟踪与动作模仿等丰富注册任务。
- **Train → Play → Sim2Real 完整工程链路**：提供一键千级并发环境训练（默认 4096 环境并支持 `--gpu-ids` 多卡扩展）、策略回放验证与物理真机部署全流程。
- **支持 G1 动作模仿与 H2X SuperMimic 全身追踪**：内置 CSV 到 NPZ 动作重采样管线驱动 G1 模仿舞蹈等参考动作；`supermimic` 分支更开放基于 SuperMimic 的单一策略追踪 100STYLE 动作集及 H2X 真机部署代码与模型。
- **紧跟现代 MuJoCo-Warp 与 RSL-RL 工具链**：适配 `mjlab v1.6.0`、MuJoCo-Warp 与 RSL-RL，默认集成 TensorBoard 训练曲线监控与清晰的 Python 集合语法 CLI 参数。

### 技术原理

项目以 `mjlab` 为核心仿真与任务编排层，将 Isaac Lab 风格的模块化场景、观测与奖励配置接口映射到高性能 MuJoCo-Warp GPU 物理后端，训练端衔接 RSL-RL 执行大规模并行强化学习与动作模仿优化，最终将收敛策略无缝导出部署至宇树真实机器人控制器。

### 应用场景

- **宇树四足与人形机器人自主运控研发**：面向 GO2、G1、H1_2、H2X 等真实硬件快速训练自定义地形适应、步态优化与抗干扰运动策略。
- **人形机器人全身动捕模仿学习**：将人类动捕 CSV 轨迹转换为训练数据，让 G1 或 H2X 在仿真与真机中复现复杂舞蹈与全身动作。
- **轻量化 MuJoCo-Warp Sim2Real 教学与科研**：无需重型闭源仿真器即可在 MuJoCo 生态下跑通工业级人形与四足机器人强化学习部署全流程。

### 开源与使用说明

采用 Apache-2.0 开源协议。支持 Python 3.10–3.13（推荐 3.11），参照 `doc/setup_en.md` 配置 `mjlab`、MuJoCo-Warp 与 RSL-RL 环境后，运行 `python -m pip install --upgrade -e .` 安装，即可通过 `python scripts/train.py Unitree-G1-Flat --env.scene.num-envs=4096` 等命令启动训练并借助 TensorBoard 查看日志。

* GitHub 仓库：https://github.com/unitreerobotics/unitree_rl_mjlab

------------------------------------------------------------

<a id="curated-2026-benchmarl"></a>
## BenchMARL – Meta FAIR 开源基于 TorchRL 的标准化可复现多智能体强化学习基准库
<!-- ai-compass:meta status=active pushed=2026-02-07 stars=702 checked=2026-12-30 -->
<!-- ai-compass:badge start -->
> 🟢 **活跃** · 🔓 开源 · ⭐ 702 · 🕒 2026-02-07 · 🔗 [GitHub](https://github.com/facebookresearch/BenchMARL)
<!-- ai-compass:badge end -->

<!-- ai-compass:cover start -->
<p align="center">
  <img src="https://opengraph.githubassets.com/1/facebookresearch/BenchMARL" alt="BenchMARL – Meta FAIR 开源基于 TorchRL 的标准化可复现多智能体强化学习基准库 预览" width="760" loading="lazy" />
</p>
<!-- ai-compass:cover end -->

### 简介

BenchMARL 是 Meta（Facebook Research）开源的多智能体强化学习（MARL）训练与基准评测库，以“可复现性”和“标准化”为两大核心原则。它基于 PyTorch 官方 TorchRL 高性能后端构建，借助 Hydra 实现算法、环境与网络模型的正交解耦配置，并兼容 `marl-eval` 统计报告规范，帮助研究者在统一基线上公平、严谨地横向比较不同 MARL 方法。

### 核心功能

- **算法、环境与模型彻底正交解耦**：通过 Hydra 配置文件即可自由组合任意 MARL 算法（如 MAPPO 等）、任务环境与神经网络结构（MLP、GNN 等），一行命令启动对比实验。
- **TorchRL 工业级后端支撑**：直接复用 TorchRL 久经考验的张量字典、回放缓冲与高性能算法基础设施，避免重复造轮子并保障训练效率与正确性。
- **广覆盖 MARL 仿真环境按需插拔**：所有环境依赖均设计为可选模块，支持按需接入 VMAS、PettingZoo、DeepMind MeltingPot、MAgent2 与 SMACv2 等主流多智能体基准。
- **标准化统计评测与可复现报告**：原生兼容 `marl-eval` 标准化评估与置信区间绘图协议，内置细粒度日志记录、断点检查点与回调机制，并附带公开调优基线报告与 Colab 教程。

### 技术原理

BenchMARL 将 MARL 实验抽象为 Experiment、Algorithm、Task 与 Model 四大标准维度，依托 TorchRL 的 `TensorDict` 统一表达异构多智能体观测、动作与共享/独立参数策略，再通过 Hydra 声明式配置管理确保每一组超参数与随机种子可精确复现并输出统计学可靠的横向评测曲线。

### 应用场景

- **MARL 论文严谨基线对比与消融实验**：在同一代码基线与统计协议下将新提出的算法与 MAPPO 等经典方法跨多环境横向评估。
- **异构多机器人协同策略探索**：结合 VMAS 向量化多智能体物理仿真器与图神经网络（GNN）策略，研究多构型机器人避障导航与协同任务。
- **团队级可复现强化学习实验管理**：依托 Hydra 配置体系、检查点机制与公开调优基准，沉淀统一可复用的 MARL 实验规范。

### 开源与使用说明

采用 MIT 开源协议。先安装 `pip install torchrl`，再通过 `pip install benchmarl`（或克隆源码 `pip install -e BenchMARL`）安装主包，并按需安装目标环境（如 `pip install vmas` 或 `pip install "pettingzoo[all]"`），运行 `python benchmarl/run.py algorithm=mappo task=vmas/balance` 即可启动标准实验。

* 项目官网：https://benchmarl.readthedocs.io
* GitHub 仓库：https://github.com/facebookresearch/BenchMARL
* 技术论文：https://arxiv.org/abs/2312.01472

------------------------------------------------------------

**[⬆ 返回README目录](../README.md#目录)**
**[⬆ Back to Contents](../README-EN.md#contents)**

### 📱 关注微信公众号「汀丶人工智能」
🔥 精选AI前沿资讯 | 📚 深度技术解读 | 💡 实战案例分享

### 🤝 欢迎加入AI Compass知识星球
🎯 **更深入的内容** - 独家教程、项目实战、面试指导  
⚡ **更高的更新频率** - 高频资讯推送、专家答疑、技术交流  
🎁 **限时优惠** - 与数千名AI学习者一起成长！
  * [AI Compass知识星球](https://t.zsxq.com/xe6tt)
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
