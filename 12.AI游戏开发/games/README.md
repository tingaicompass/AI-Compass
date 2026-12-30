# AI-Compass 自研游戏实验室（Game Lab）

本目录用于长期登记、复盘与传播 **AI-Compass 自研 2D/3D 独立游戏与网页互动作品**，打通「**独立单仓开发 → 同根域名 HTML5 在线试玩 → 成品视频与玩法同步回 AI-Compass**」的完整工程与流量闭环。

> 所属专题：[12. AI 游戏开发生态](../AI%E6%B8%B8%E6%88%8F%E5%BC%80%E5%8F%91.md) · [12.1 主流游戏引擎与 3D 基建](../12.1%20%E4%B8%BB%E6%B5%81%E6%B8%B8%E6%88%8F%E5%BC%95%E6%93%8E%E4%B8%8E3D%E5%9F%BA%E5%BB%BA.md)

## 目录

1. [作品登记总表](#作品登记总表)
2. [双轨并行技术选型策略](#双轨并行技术选型策略)
3. [三层解耦架构与流量闭环规范](#三层解耦架构与流量闭环规范)
4. [零污染 AI 工具链与开新项目 SOP](#零污染-ai-工具链与开新项目-sop)
5. [单人 + AI 游戏开发 10 大防坑清单与 9 步闭环](#单人--ai-游戏开发-10-大防坑清单与-9-步闭环)

------------------------------------------------------------

## 作品登记总表

| 编号 | 作品名 | 轨道 | 状态 | 技术栈 / 引擎 | 成品演示视频 | 在线试玩地址 | 源码与复盘 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `game-01` | *（筹备中 · 首款独立作品）* | 主力轨（Godot 4） / 轻量 Web 轨 | `planning` | Godot 4（GDScript）或 Phaser + TS | 待录制 | 待发布 | [使用 `_template/` 创建](./_template/README.md) |

> **状态约定**：`planning`（立项构思）→ `prototype`（可玩原型 MVP）→ `playable`（公开在线试玩 V1）→ `released`（正式版发布）→ `archived`（归档）。

------------------------------------------------------------

## 双轨并行技术选型策略

面向「**长期做有意义的 2D/3D 独立游戏，同时兼顾浏览器一键可玩**」的目标，采用**双轨并行、各司其职**策略，避免技术栈断层与不必要的重构：

| 轨道定位 | 锁定技术栈 | 适用作品类型 | 在线试玩方案 | 长期演进与发行 |
| --- | --- | --- | --- | --- |
| **主力轨（长期 2D/3D 独立游戏）** | **Godot 4（纯 GDScript）** + `gl_compatibility` 渲染器 + `godot-mcp`（按需） | 有完整系统深度与玩法价值的 2D / 3D 独立游戏（平台动作、俯视角 RPG、策略模拟、叙事解谜、轻量 3D 探索） | Godot 4.3+ **单线程 HTML5 导出**（`thread_support=false`，无需 COOP/COEP 响应头，直接跑在 GitHub Pages / itch.io） | 同一套引擎从 2D 无缝进阶到 3D，MIT 零抽成，支持 PC / macOS / Steam / itch.io / 移动端多端发行 |
| **轻量网页轨（秒开传播型互动）** | **Phaser / Three.js + TypeScript + Vite** | 零安装、极小首屏体积、强社交传播或 AI 互动概念验证的网页小游戏 | `vite.config.ts` 锁定 `base: './'`，纯静态产物直出 GitHub Pages | 适合快速验证创意、承接社媒热点与浏览器互动实验 |

> **主力轨关键红线**：如果希望 Godot 4 作品同时提供网页试玩版，**脚本语言必须锁定 GDScript，严禁使用 C#（Mono）**——Godot 4 的 C# 版本目前官方不支持 Web/HTML5 导出。

------------------------------------------------------------

## 三层解耦架构与流量闭环规范

为兼顾「根站极速纯净」「`AI-Compass` 知识库轻量化（不拖慢全球用户 `git clone` 与 Skill 挂载）」「每款游戏自由选择开源或商用闭源」以及「**跨平台双向引流闭环**」，采用以下三层解耦架构：

| 层级 | 对应仓库 / 位置 | 核心职责 | 线上入口 | 资产与体积红线 |
| --- | --- | --- | --- | --- |
| **1. 官方根站层** | `tingaicompass.github.io` | GEO/SEO 官方根站（`robots.txt` / `llms.txt` / 品牌主页），仅放作品总入口链接 | `https://tingaicompass.github.io/` | **严禁放游戏源码、重资产或构建产物**，永远保持极速轻量 |
| **2. 游戏工程层（单游戏单仓）** | 独立仓库 `tingaicompass/<game-slug>` | 维护单款游戏的源码、美术/音频/3D 资产、无头测试与 GitHub Actions 自动构建 | **`https://tingaicompass.github.io/<game-slug>/`**（同根域名子路径自动挂载） | 互不膨胀；开源（MIT）或闭源商业项目（Steam/itch.io）可按仓自由隔离 |
| **3. 展厅与流量枢纽层** | `AI-Compass/12.AI游戏开发/games/<game-slug>/` | 同步每款游戏的**玩法介绍、在线试玩入口、成品视频外链、轻封面图与 AI 制作配方 / DEVLOG** | `https://tingaicompass.github.io/AI-Compass/`（后续可接入 Astro 游戏频道） | **严禁将大体积 `.mp4` 视频或重资产提交入主仓 Git 历史** |

### 成品视频与玩法同步流量闭环（必须遵守）
每款游戏达到 `playable` 或 `released` 里程碑时，执行统一同步动作，把自媒体内容、知识库与网页试玩串成正向循环：
1. **录制成品演示视频（30–90 秒）**：展示核心玩法循环、手感亮点与 AI 辅助开发过程；
2. **多平台分发并获取直链**：发布至 B 站 / YouTube / 小红书 / 抖音（或把精简 MP4 上传至对应**独立游戏仓的 GitHub Release 资产**获取永久外链）；
3. **轻量同步回 `AI-Compass`**：
   - 封面图：压缩为 `< 300 KB` 的 `cover.webp`（或使用外部图床/Release 资产链接）；
   - 成品视频：**仅写入外链卡片与直达链接**（绝不把原始 MP4 提交进 `AI-Compass` 仓库）；
   - 玩法介绍与试玩入口：更新 `12.AI游戏开发/games/<game-slug>/README.md` 与上方[作品登记总表](#作品登记总表)，附上同域名试玩链接 `https://tingaicompass.github.io/<game-slug>/`。
4. **反向引流**：各视频平台简介与置顶评论挂上 `AI-Compass` 项目介绍页与同域名试玩入口，实现「视频种草 → 网页秒玩 → 仓库 Star / 关注 Devlog → 下一款作品预约」的持续复利。

### 后续一键升舱接入 AI-Compass Astro 官网（预留蓝图）
待首批可玩作品上线后，可通过以下最小改动在双语官网（`https://tingaicompass.github.io/AI-Compass/`）展示游戏展厅（**注意：单仓 GitHub Pages 仅保留现有 `.github/workflows/pages-deploy.yml`，不要新建互盖站点的独立 Pages workflow**）：
1. 在 `content-meta/` 新增 `games.yaml` 注册表，统一声明每款作品的 `slug`、轨道、中英文简介、封面图、成品视频外链与同域名试玩链接 `https://tingaicompass.github.io/<game-slug>/`；
2. 在 `site/src/pages/zh/games/` 与 `site/src/pages/en/games/` 上线「AI 游戏实验室」展示页，卡片直连试玩地址与视频演示，并补充 `VideoGame` Schema.org JSON-LD 增强搜索引擎与 AI 引擎收录。

------------------------------------------------------------

## 零污染 AI 工具链与开新项目 SOP

### 1. 按项目挂载游戏 Skills（避免污染全局上下文）
游戏开发技能库（如 `awesome-gamedev-agent-skills`）包含 80+ 细分技能。**不要将全部技能一股脑装进全局 Agent 技能目录**（否则日常编写非游戏代码时也会白白占用上下文）。推荐做法：
- 将技能库统一克隆在独立本地缓存目录；
- 在每个游戏仓库根目录按所选轨道（Godot 轨仅挂载 `router` + GDScript 专属 + 跨引擎通用子集；Web 轨仅挂载 `router` + Web Engines + Playtest + 跨引擎通用子集）软链到项目本地 `.agents/skills/`；
- 将 `.agents/skills/` 写入游戏仓 `.gitignore`，避免提交本机路径软链。

### 2. 启动一款新游戏的标准步骤
1. **从双轨起步底座初始化独立游戏仓**（含 2D/3D 场景切换、存档、音频总线、失焦暂停、无头测试与 GitHub Pages 自动部署 CI）；
2. **复制并填写项目级 `AGENTS.md`**（参考 [`_template/AGENTS.md`](./_template/AGENTS.md)），写死引擎版本、脚本语言与测试命令；
3. **在 `AI-Compass` 登记作品展厅卡片**：
   ```bash
   cp -r "12.AI游戏开发/games/_template" "12.AI游戏开发/games/game-XX-<slug>"
   ```
   模板包含三份核心文件：
   - [`_template/README.md`](./_template/README.md)：作品卡片（玩法、试玩入口、成品视频外链区、AI 制作配方、素材许可证与流量闭环核对表）；
   - [`_template/DEVLOG.md`](./_template/DEVLOG.md)：里程碑拆解、Playtest 实测验收、架构决策与视频/分发复盘；
   - [`_template/AGENTS.md`](./_template/AGENTS.md)：复制到独立游戏仓库根目录的 AI 编程约束参考模板。
4. **开启独立仓库 GitHub Pages（Source: GitHub Actions）**：推送 `main` 后自动测试、导出 HTML5 并发布到 `https://tingaicompass.github.io/<game-slug>/`。

------------------------------------------------------------

## 单人 + AI 游戏开发 10 大防坑清单与 9 步闭环

### 10 大防坑清单
1. **切忌开局做全套大系统**：先用可复用底座跑通核心玩法闭环（MVP），再扩充升级树、装备与多关卡。
2. **一次只交付一个可验收功能**：限制 Agent 单次改动范围，避免一次修改数十个文件引入隐蔽回归。
3. **写死项目架构约束**：在独立游戏仓根目录维护 `AGENTS.md`，锁定引擎版本与目录边界，防止 AI 反复推翻重写。
4. **编译通过 ≠ 游戏好玩**：每次核心改动后必须跑无头自动化测试 + 实机/浏览器试玩（或 `web-game-playtest` 截图验收）。
5. **Godot 网页版禁用 C# 与多线程导出**：坚持 GDScript + `gl_compatibility` + `thread_support=false`，免去跨域隔离响应头阻碍。
6. **先定美术规范再生成素材**：提前锁定分辨率、像素尺寸、调色板与视角，避免多轮 Prompt 拼出割裂画风。
7. **绝不把大体积视频与二进制资产提交进知识库主仓**：成品 MP4 走平台外链或独立游戏仓 GitHub Release，主仓仅留轻量介绍与链接。
8. **小步 Git 提交与里程碑 Tag**：每个可玩节点及时提交，AI 改坏逻辑时可秒级回滚。
9. **从第一天登记素材与模型许可证**：区分开源代码许可（MIT/Apache-2.0）与 AI 模型权重/第三方素材商用授权。
10. **从第一天在真实子路径环境测部署**：尽早验证 `https://tingaicompass.github.io/<game-slug>/` 的相对路径、存档持久化与浏览器兼容性。

### 9 步日常开发闭环
```text
1. Define（写清具体验收标准，如斜向移动速度归一化、越界拦截、失焦自动暂停）
2. Plan（让 Agent 先读项目 AGENTS.md 与核心代码，给出局部改动计划）
3. Implement（一次只实现单个聚焦功能）
4. Test（Godot 跑 --headless 无头测试；Web 跑 typecheck + vitest + build）
5. Playtest（真机/浏览器实际试玩并检查帧率与手感）
6. Review（复核代码边界、存档兼容与资源体积）
7. Commit（独立游戏仓小步提交并更新 DEVLOG.md）
8. Deploy（推送 main 触发 CI 自动发布在线试玩至 tingaicompass.github.io/<slug>/）
9. Showcase（录制实机成品视频分发，将玩法介绍、试玩入口与视频外链同步回 AI-Compass）
```

------------------------------------------------------------

**[⬆ 返回 AI 游戏开发总览](../AI%E6%B8%B8%E6%88%8F%E5%BC%80%E5%8F%91.md)** · **[⬆ 返回 README 目录](../../README.md#目录)**
