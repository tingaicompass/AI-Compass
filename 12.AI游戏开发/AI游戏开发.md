# 12. AI 游戏开发生态（AI Game Development）

面向 AI 编程智能体时代的游戏开发全景专题：涵盖**主流游戏引擎与 3D DCC 创作基建**、**程序化动画与视频创作引擎**、**AI 3D 资产与角色动画全链路实战**、**Agent Skills / MCP 自动化闭环索引**，以及预留给长期迭代与发布试玩的 **AI-Compass 自研游戏实验室（`games/`）**。

> **归口与交叉引用说明**：为避免跨模块重复维护，本专题承担「游戏引擎选型、AI 游戏开发工作流编排、AI 3D 管线实战与自研作品区」职责；通用 Agent Skills 统一归口 [`11.Skills/11.skills.md`](../11.Skills/11.skills.md)，游戏引擎与 DCC MCP 统一归口 [`3.0 MCP+A2A/3.MCP+A2A.md`](../3.0%20MCP+A2A/3.MCP+A2A.md)，AI 3D 模型、世界模型、角色动画与音效生成分别归口 [`1.4.4 3D与世界模型.md`](../1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.4%203D%E4%B8%8E%E4%B8%96%E7%95%8C%E6%A8%A1%E5%9E%8B.md)、[`1.4.3 数字人与角色动画.md`](../1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.3%20%E6%95%B0%E5%AD%97%E4%BA%BA%E4%B8%8E%E8%A7%92%E8%89%B2%E5%8A%A8%E7%94%BB.md) 与 [`1.4.7 音乐与音效生成.md`](../1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.7%20%E9%9F%B3%E4%B9%90%E4%B8%8E%E9%9F%B3%E6%95%88%E7%94%9F%E6%88%90.md)。

## 目录

1. [子专题与扩展入口](#子专题与扩展入口)
2. [AI Agent 游戏开发闭环架构](#ai-agent-游戏开发闭环架构)
3. [跨专题核心生态速查（Skills / MCP / 资产 / 叙事）](#跨专题核心生态速查skills--mcp--资产--叙事)
4. [AI 3D 创作与角色动画进引擎全链路实战](#ai-3d-创作与角色动画进引擎全链路实战)
5. [游戏宣传片、过场与程序化动画管线速览](#游戏宣传片过场与程序化动画管线速览)
6. [游戏叙事、精灵与程序化关卡配套开源工具](#游戏叙事精灵与程序化关卡配套开源工具)
7. [商用授权与模型权重许可证核查红线](#商用授权与模型权重许可证核查红线)

------------------------------------------------------------

<a id="item-dfa50a59"></a>
## 子专题与扩展入口

| 入口 | 内容定位 | 适用场景 |
| --- | --- | --- |
| [**12.1 主流游戏引擎与 3D 基建**](./12.1%20%E4%B8%BB%E6%B5%81%E6%B8%B8%E6%88%8F%E5%BC%95%E6%93%8E%E4%B8%8E3D%E5%9F%BA%E5%BB%BA.md) | 17 大主流游戏引擎 + 6 款 3D DCC 创作软件完整标准收录、横向选型对比表与 AI Agent 自动化接口/开源边界速查 | 技术选型、DCC 管线对接、对比引擎架构与配套 Skills/MCP |
| [**12.2 程序化动画与视频引擎**](./12.2%20%E7%A8%8B%E5%BA%8F%E5%8C%96%E5%8A%A8%E7%94%BB%E4%B8%8E%E8%A7%86%E9%A2%91%E5%BC%95%E6%93%8E.md) | 11 款程序化视频、2D/3D 动画、实时交互角色与后期合成引擎收录 + AI Coding Agent 视频工作站（Engine Router / Adapter）路由指南 | 游戏宣传片、过场动画、Devlog、交互角色/UI 动效与技术科普视频 |
| [**AI-Compass 自研游戏实验室 (`games/`)**](./games/README.md) | 单人 + AI 编程持续开发游戏的起步路线、作品登记表、轻重分仓与 GitHub Pages 演进指南、标准化 `_template/` 模板 | 启动个人练手游戏、沉淀 Devlog 与长期扩展发布 |

------------------------------------------------------------

## AI Agent 游戏开发闭环架构

AI 辅助游戏开发正从「零散生成代码片段」演进为「**路由技能 → 操控引擎/DCC → 资产流水线 → 自动化试玩验收**」的完整工程闭环：

```text
Game Idea（自然语言创意、玩法规则与明确验收标准）
   │
   ▼
Agent Skills + Router（自动识别引擎与版本，按需挂载开发规范、物理/AI/UI 技能）
   │
   ├──▶ Game Engine + MCP Server（编码 Agent 读写代码，并通过 MCP 操作编辑器、场景与视口）
   │
   ├──▶ AI Asset Pipeline（2D 精灵/贴图、3D 网格/部件/绑骨/动作、BGM/音效、文本化剧情脚本）
   │
   ▼
Build + Headless Test + Playtest（命令行构建、无头测试、真实键鼠/触屏浏览器试玩与截图 QA）
   │
   ▼
Playable Game（可版本回溯、可在线试玩、可持续迭代的完整游戏工程）
```

**核心选型原则**：**AI Agent 友好度 ≠ 引擎画面上限**。对 Coding Agent 而言，决定开发成功率的往往是：项目配置与场景是否纯文本化、API 文档是否稳定清晰、能否通过 CLI 构建与无头测试，以及是否存在成熟的 Skills 或 MCP 工具形成“修改 → 运行 → 观测 → 修复”闭环。

------------------------------------------------------------

<a id="skills-mcp"></a>
## 跨专题核心生态速查（Skills / MCP / 资产 / 叙事）

以下高价值项目已在对应专业专题完成标准收录，此处按游戏开发工作流串联直达：

| 环节 | 代表项目 | 归口专题与直达锚点 | 核心角色 |
| --- | --- | --- | --- |
| **游戏 Agent Skills** | **awesome-gamedev-agent-skills** | [`11.Skills/11.skills.md`](../11.Skills/11.skills.md#curated-2026-awesome-gamedev-agent-skills) | 82 项跨 12 大游戏引擎的 Agent Skills、自动 Router 与 Playtest 闭环 |
| **Web 3D 游戏 Skills** | **Three.js Game Skills** | [`11.Skills/11.skills.md`](../11.Skills/11.skills.md#curated-2026-threejs-game-skills) | 10 项 Three.js 浏览器 3D 游戏全链路技能（玩法/AAA 画面与 VFX/UI/资产生成/Playwright 自动试玩 QA） |
| **3D 创作 Skills** | **blender-skills** | [`11.Skills/11.skills.md`](../11.Skills/11.skills.md#curated-2026-blender-skills) | 面向 Claude Code / Codex / Cursor 的专业 Blender 建模、材质与动画技能集 |
| **视频与动效 Skills** | **Remotion Skills** / **GSAP Skills** / **ffmpeg-skill** | [`Remotion`](../11.Skills/11.skills.md#curated-2026-remotion-skills) · [`GSAP`](../11.Skills/11.skills.md#curated-2026-gsap-skills) · [`FFmpeg`](../1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.2%20%E8%A7%86%E9%A2%91%E7%94%9F%E6%88%90.md#weekly-item-56-item-277242ee31) | 覆盖 React 程序化视频编排、Web 时间轴动效与本地 FFmpeg 剪辑转码的 Agent 技能 |
| **全栈工程 Skills** | **Jeffallan/claude-skills** | [`11.Skills/11.skills.md`](../11.Skills/11.skills.md#curated-2026-jeffallan-claude-skills) | 71 项全栈技能 + Spec 驱动 / Test-first / Common Ground 工程闭环（适合前后端/联机服务与工具链） |
| **3D DCC MCP** | **MCP for Blender** | [`3.0 MCP+A2A/3.MCP+A2A.md`](../3.0%20MCP+A2A/3.MCP+A2A.md#curated-2026-mcp-for-blender) | 自然语言驱动运行中的 Blender 实例执行场景建模与资产批量调整 |
| **Unity MCP** | **Unity MCP (CoplayDev)** | [`3.0 MCP+A2A/3.MCP+A2A.md`](../3.0%20MCP+A2A/3.MCP+A2A.md#curated-2026-coplaydev-unity-mcp) | 桥接 AI 客户端与 Unity Editor，操作场景、资源、脚本与测试 |
| **Godot MCP** | **Godot MCP (Coding-Solo)** | [`3.0 MCP+A2A/3.MCP+A2A.md`](../3.0%20MCP+A2A/3.MCP+A2A.md#curated-2026-coding-solo-godot-mcp) | 启动 Godot 编辑器、运行项目、捕获调试输出并操作场景节点 |
| **Unreal MCP** | **Unreal MCP** | [`3.0 MCP+A2A/3.MCP+A2A.md`](../3.0%20MCP+A2A/3.MCP+A2A.md#curated-2026-unreal-mcp) | 社区插件与 Epic 官方实验性 Unreal Editor MCP，操控 Actor 与蓝图 |
| **Web 3D MCP** | **PlayCanvas Editor MCP Server** | [`3.0 MCP+A2A/3.MCP+A2A.md`](../3.0%20MCP+A2A/3.MCP+A2A.md#curated-2026-playcanvas-editor-mcp) | 官方维护的编辑器 MCP 服务，实时修改场景并通过视口验证运行效果 |
| **AI 3D 网格重建** | **TripoSR** / **TripoSG** / **Tripo H3.5** | [`1.4.4 3D与世界模型.md`](../1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.4%203D%E4%B8%8E%E4%B8%96%E7%95%8C%E6%A8%A1%E5%9E%8B.md#curated-2026-triposr) · [TripoSG](../1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.4%203D%E4%B8%8E%E4%B8%96%E7%95%8C%E6%A8%A1%E5%9E%8B.md#curated-2026-triposg) | 单图快速重建与高保真 Rectified Flow 静态 3D 几何生成 |
| **AI 3D 部件与绑骨** | **HoloPart** / **UniRig** | [`HoloPart`](../1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.4%203D%E4%B8%8E%E4%B8%96%E7%95%8C%E6%A8%A1%E5%9E%8B.md#curated-2026-holopart) · [`UniRig`](../1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.4%203D%E4%B8%8E%E4%B8%96%E7%95%8C%E6%A8%A1%E5%9E%8B.md#curated-2026-unirig) | 复杂物体部件级语义拆解（HoloPart）与通用 3D 网格自动骨骼绑定蒙皮（UniRig） |
| **AI 3D 动作生成** | **NVIDIA Kimodo** | [`1.4.3 数字人与角色动画.md`](../1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.3%20%E6%95%B0%E5%AD%97%E4%BA%BA%E4%B8%8E%E8%A7%92%E8%89%B2%E5%8A%A8%E7%94%BB.md#curated-2026-nvidia-kimodo) | 文本与路径/关节运动学约束驱动的 3D 人体与人形机器人动作扩散模型 |
| **可交互世界模型** | **Hy World 3** / **Matrix-Game 4.0** / **Roblox Cube** | [`1.4.4 3D与世界模型.md`](../1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.4%203D%E4%B8%8E%E4%B8%96%E7%95%8C%E6%A8%A1%E5%9E%8B.md#目录) | 原生可编辑 3D 场景与可交互游戏世界基础模型 |
| **游戏引擎专用 AI** | **OpenGame** / **Tuanjie Cowork** / **CombatVLA** | [`4.AI应用.md`](../4.AI%20%E5%BA%94%E7%94%A8/4.AI%E5%BA%94%E7%94%A8.md) · [`3.2.1 编程Agent.md`](../3.2%20Agent/3.2.1%20%E7%BC%96%E7%A8%8BAgent.md) · [`3.AIRobot.md`](../3.7%20AI%20Robot/3.AIRobot.md) | AI 游戏工作室、引擎专属协同智能体与 3D 动作游戏 VLA 模型 |
| **游戏音乐与音效** | **MusicGen / Stable Audio / AudioLDM2** 等 | [`1.4.7 音乐与音效生成.md`](../1.4%20LLM%E5%90%88%E9%9B%86-%E5%A4%9A%E6%A8%A1%E6%80%81/1.4.7%20%E9%9F%B3%E4%B9%90%E4%B8%8E%E9%9F%B3%E6%95%88%E7%94%9F%E6%88%90.md) | 游戏 BGM、环境音与动作/UI 音效生成模型汇总 |

------------------------------------------------------------

<a id="ai-3d"></a>
## AI 3D 创作与角色动画进引擎全链路实战

> **工程提醒**：AI 生成静态 3D 网格 ≠ 可直接用于游戏的可动角色。静态几何、拓扑边流、UV/PBR 贴图、骨骼树、蒙皮权重与动作重定向分属不同工程阶段，建议采用**有明确中间产物与人工检查点**的分阶段流水线。

### 1. 六步标准化生产管线

```text
Step 1 · 静态 3D 网格生成   TripoSR（快速验证） / TripoSG（高保真几何） → OBJ / GLB
   │
Step 2 · 部件拆分与 DCC 修复 HoloPart（按需拆件） + Blender（清理杂面、重拓扑、UV 展开与烘焙） → .blend
   │
Step 3 · 自动骨骼与蒙皮     UniRig（预测骨骼 → 人工核修 → 蒙皮合并） → *_rigged.glb / .fbx
   │
Step 4 · 动作生成与重定向   NVIDIA Kimodo（输出 NPZ/CSV） → 骨架映射到目标角色 → Blender 关键帧烘焙
   │
Step 5 · 引擎标准交付导出   Blender Export → GLB（Godot / Three.js 首选）或 FBX（Unity 常用）
   │
Step 6 · 游戏引擎运行时集成  动画状态机、Root Motion 对齐、碰撞体配置与实机 Playtest
```

* **Blender MCP 的合理定位**：不要强迫 Blender MCP 替代 PyTorch/CUDA 推理；应由 Python CLI 跑模型推理、Blender Python API 执行批处理清理/导出，再通过 [`MCP for Blender`](../3.0%20MCP+A2A/3.MCP+A2A.md#curated-2026-mcp-for-blender) 让 Agent 以自然语言检查和微调场景。

### 2. 关键文件格式与目标引擎选型

| 格式 | 核心承载内容 | 适用阶段 | 目标引擎建议 |
| --- | --- | --- | --- |
| **`.glb` / `.gltf`** | 网格、PBR 材质、纹理、骨骼、蒙皮、Morph Targets 与动画 | 跨平台实时交付首选 | **Godot**（官方首选 glTF 2.0）、**Three.js / PlayCanvas / Babylon.js**（`GLTFLoader` 原生支持） |
| **`.fbx`** | 网格、骨架、蒙皮权重与动画片段 | 传统 DCC ↔ 商业引擎交换 | **Unity**（官方主推，配合 Humanoid Avatar 与 Animation Clips）、Godot 4.3+（通过 `ufbx` 兼容） |
| **`.obj`** | 静态几何、UV 与法线 | AI 静态网格中间产物 | 仅适合静态道具与白盒，**无法承载骨骼与角色动画** |
| **`.bvh`** | 骨骼层级与动作关键帧 | 动作捕捉与动作数据交换 | 仅含骨架动作不含网格材质，导入后需在 Blender/引擎内做 **Skeleton Retargeting** |
| **`.npz`** | NumPy 关节位姿与旋转数组 | AI 动作模型（如 Kimodo）原始推理输出 | 非游戏交付格式，需经解析脚本映射并烘焙为 GLB/FBX |
| **`.blend`** | Blender 完整可编辑工程 | 资产清理、重拓扑、绑骨与烘焙源文件 | 保留为仓库/资产库的唯一可编辑源工程 |

### 3. 高频工程卡点与排坑速查

* **关节区域拓扑畸变**：AI 生成的高密三角网格直接绑骨易导致肩、肘、膝盖剧烈拉扯，需重拓扑出低模动画网格并将高模法线烘焙到低模。
* **骨骼标准不匹配**：`Kimodo` 主线模型使用 SOMA 77 关节骨架（另有 SMPL-X 与 Unitree G1 变体），与 `UniRig` 对任意角色生成的骨骼命名/层级并不一致，必须经过 **Skeleton Retargeting（骨骼重定向）**。
* **坐标系与 Root Motion 漂移**：Blender（Z-up）与 Godot/Unity/Three.js（Y-up）存在前向轴与单位差异，导出时需统一 Apply Transform 与根节点位移定义，防止角色倒置或滑步。

------------------------------------------------------------

<a id="programmatic-animation-video"></a>
## 游戏宣传片、过场与程序化动画管线速览

在游戏开发、Devlog 宣发、过场演出与实时 UI 动效中，推荐由 AI Coding Agent 充当**引擎路由器（Engine Router）**，按视觉需求串联 [12.1](./12.1%20%E4%B8%BB%E6%B5%81%E6%B8%B8%E6%88%8F%E5%BC%95%E6%93%8E%E4%B8%8E3D%E5%9F%BA%E5%BB%BA.md) 与 [12.2 程序化动画与视频引擎](./12.2%20%E7%A8%8B%E5%BA%8F%E5%8C%96%E5%8A%A8%E7%94%BB%E4%B8%8E%E8%A7%86%E9%A2%91%E5%BC%95%E6%93%8E.md) 的专业工具，而非依赖单一生成模型硬出全片：

* **程序化视频与技术科普（主骨架）**：优先用 **Remotion** 编排多轨字幕、动态卡片、录屏与多画幅批量渲染，复杂算法/数学机制片段交给 **Motion Canvas** 或 **Manim**。
* **3D 过场、产品镜头与实机演示**：由 **Blender**、**Unreal Engine（Sequencer / Movie Render Queue）**、**Godot（Movie Maker）** 或 **Three.js + Theatre.js** 渲染高质量三维与实机素材。
* **游戏交互角色与 UI 动效**：需要随游戏状态或 AI Agent 指令实时切换动作/表情时选用 **Rive**（MIT 开源运行时 + 状态机）；纯展示型轻量图标动效选用 **Lottie** 或 **GSAP**；专业 2D 品牌动效包装选用 **Cavalry**。
* **后期合成与多端交付**：多通道 VFX 合成与抠像跟踪选用 **Natron**，所有成品的拼接、混音、响度对齐与多比例压制统一交由 **FFmpeg** 收口。完整工作站架构、统一 `VideoEngine` 适配器范式与 11 款工具详解请见 [12.2 程序化动画与视频引擎](./12.2%20%E7%A8%8B%E5%BA%8F%E5%8C%96%E5%8A%A8%E7%94%BB%E4%B8%8E%E8%A7%86%E9%A2%91%E5%BC%95%E6%93%8E.md)。

------------------------------------------------------------

<a id="item-63e89b0c"></a>
## 游戏叙事、精灵与程序化关卡配套开源工具

在传统游戏工程工具上叠加 Coding Agent / LLM，往往比“让大模型裸写所有内容”稳定得多：

| 方向 | 开源项目 | 许可证 | 核心定位与 AI 协作优势 |
| --- | --- | --- | --- |
| **2D 像素精灵编辑** | [LibreSprite](https://github.com/LibreSprite/LibreSprite) | GPL-2.0 | 开源像素动画与 Sprite Sheet 编辑器；用于将 AI 生成概念图修整为透明背景、帧对齐的可用精灵表 |
| **分支叙事脚本** | [Ink](https://github.com/inkle/ink)（[Inky 编辑器](https://github.com/inkle/inky)） | MIT | 面向交互叙事与分支剧情的纯文本脚本语言（`.ink`），天然契合 Coding Agent 读写，支持 Unity 与 Web 运行时 |
| **RPG 对话系统** | [Yarn Spinner](https://github.com/YarnSpinnerTool/YarnSpinner) | MIT | 剧本式纯文本对话语言与编译器，支持角色台词、条件选项与命令触发 |
| **Godot 对话插件** | [Dialogic](https://github.com/dialogic-godot/dialogic) | MIT | Godot 生态成熟的视觉小说与 RPG 对话、立绘与事件流管理插件 |
| **程序化地图生成** | [Wave Function Collapse (WFC)](https://github.com/marian42/wavefunctioncollapse) | MIT | 基于局部邻接约束的可复现瓦片/地牢生成算法；建议由 LLM 设计规则与参数，由带固定 Seed 的 WFC/BSP 算法生成可验证地图 |

> **LLM 驱动 NPC 安全边界**：切勿允许大模型直接修改玩家血量、背包或任务状态；应要求 LLM 输出结构化 JSON 意图（如 `dialogue` / `emotion` / `move_to` / `give_quest`），由游戏引擎侧状态机校验合法性后再执行。

------------------------------------------------------------

<a id="item-f1ce841e"></a>
## 商用授权与模型权重许可证核查红线

在游戏项目中引入 AI 模型或开源组件时，**必须分别核查「代码许可证」「模型权重许可证」与「预处理/依赖组件许可证」**：

| 项目 | 代码许可 | 权重 / 依赖与商用注意事项 |
| --- | --- | --- |
| **TripoSR** | MIT | 代码与权重均为 MIT，仍需确保输入参考图版权合规 |
| **TripoSG** | MIT | 代码与核心权重为 MIT，但官方 Demo 使用的背景移除模型 `RMBG-1.4` 含非商业限制，商用管线须替换为合规抠图组件 |
| **HoloPart** | MIT | 代码与模型卡标注 MIT，部署前须核对仓库 `NOTICE` 中的第三方依赖条款 |
| **UniRig** | MIT | 代码与公开模型卡标注 MIT，上线前须核对具体下载权重版本的适用范围 |
| **NVIDIA Kimodo** | Apache-2.0 | **代码许可不等于权重许可**：模型 checkpoint 遵循各自 NVIDIA Open Model 条款；且 **SMPL-X** 人体模型本身为非商业科研许可，商用游戏不得直接采用 SMPL-X 资产 |
| **AudioCraft / MusicGen** | MIT | 仓库注明部分模型权重采用 **CC-BY-NC 4.0（非商业）**，不可仅看代码 MIT 直接用于商业发行 |
| **Blender** | GPL-2.0+ / GPL-3.0 | 软件本身为 GPL，但创作者用 Blender 制作的 3D 模型、贴图与动画资产不受 GPL 传染，可自由商用 |
| **Remotion** | Remotion License | 源码公开但非 OSI 自由协议：个人、非营利及 **≤3 人团队**免费商用；≥4 人公司需购买商业许可 |
| **Rive** | 运行时 MIT / 编辑器商业 | 客户端运行时全部 MIT 开源且无版税；编辑器生产级无限导出与团队协作按订阅档位计费 |
| **FFmpeg** | LGPL-2.1+ / GPL-2.0+ | 命令行处理产出的音视频成品可自由商用；若将底层库静态链接至闭源商业客户端，须核查 `--enable-gpl` 编译项 |
| **商业 DCC（Maya / 3ds Max / ZBrush / Painter / SketchUp）** | 闭源商业订阅 | 厂商 GitHub 组织下公开的 SDK/示例不代表软件本体开源；商业发行需遵守对应席位/Indie 授权门槛 |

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
