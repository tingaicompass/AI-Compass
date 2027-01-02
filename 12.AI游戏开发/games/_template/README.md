# <游戏名称>（`game-XX-<slug>`）

> **一句话定位**：<用一句话概括核心玩法、美术风格与目标体验>
> **English Tagline**: <One-sentence English tagline for the bilingual Game Lab showcase>

- **英文名称**：`<English Title>`
- **作品类型**：`<3D 物理建造 / 3D 解谜 / 动作肉鸽>`
- **所属轨道**：`主力轨（Godot 4 · GDScript）` / `轻量网页轨（Phaser / Three.js · TS）`
- **技术栈**：`<Three.js · TypeScript · Vite 或 Godot 4 · GDScript>`
- **当前状态**：`planning` / `prototype` / `playable` / `released`
- **在线试玩**：`https://tingaicompass.github.io/<game-slug>/`（待发布时填「待发布」）
- **独立源码仓库**：`https://github.com/tingaicompass/<game-slug>`（闭源商业作品可标「闭源仓库 · 公开网页试玩」）
- **当前版本**：`v0.1.0`
- **真机验收日期**：`YYYY-MM-DD`
- **开发复盘**：[DEVLOG.md](./DEVLOG.md)

## 1. 成品演示视频与画面预览（外链规范）

> **体积红线**：严禁将原始 `.mp4` / `.mov` 视频文件直接提交到 `AI-Compass` 仓库。封面图保持 `< 300 KB`（推荐 WebP），成品演示视频统一填写外部平台链接或对应独立游戏仓的 GitHub Release 资产直链。

- **封面 / 实机预览图**：<可选：放置压缩后的 `./cover.webp` 或 Release 图链>
- **B 站实机演示 / Devlog**：<Bilibili 视频链接>
- **YouTube 实机演示**：<YouTube 视频链接>
- **小红书 / 抖音短视频**：<平台链接>
- **高清直链（GitHub Release）**：<独立游戏仓 Release 视频直链>

## 2. 核心玩法与操作说明

- **核心循环与目标**：<玩家做什么、核心乐趣/决策点是什么、如何得分/通关、失败条件是什么>
- **亮点机制**：<相比同类作品最值得体验的 1–3 个设计点>
- **操作方式**：
  - 移动：`WASD` / 方向键
  - 交互 / 攻击：`Space` / 鼠标左键
  - 暂停：`P` / `ESC`（切标签页/失焦自动暂停）
  - 返回主菜单 / 重开：`Q` / `R`

## 3. 技术栈与运行方式

- **游戏引擎 / 框架**：<Godot 4.8+（GDScript · gl_compatibility）或 Phaser 3 / Three.js + TypeScript + Vite>
- **目标发布平台**：<Web (GitHub Pages 同域名试玩) / Desktop (macOS/Windows/Linux) / itch.io / Steam>

```bash
# Godot 4 轨道示例
# godot --headless --path . --import
# godot --headless --path . --script res://tests/test_runner.gd
# godot --path .

# Web 轻量轨道示例
# npm install && npm run dev
# npm run typecheck && npm test && npm run build
```

## 4. AI 制作配方（AI Production Recipe）

记录本项目实际使用的 AI 工具链，确保过程可复现、可沉淀为 AI-Compass 实战案例：

| 环节 | 使用工具 / 仓库 | 具体用途 | 备注 / 版本 |
| --- | --- | --- | --- |
| **Coding Agent** | <Claude Code / Codex / Cursor / Antigravity> | 核心玩法编写、测试与重构 | |
| **Agent Skills** | <按项目挂载的 `awesome-gamedev-agent-skills` 子集> | 引擎规范、游戏手感、无头测试、Playtest | 项目级挂载，零全局污染 |
| **MCP Servers** | <`godot-mcp` / `mcp-for-blender` / 无> | 编辑器操控或调试日志抓取 | |
| **美术 / 3D 资产** | <程序化绘制 / LibreSprite / TripoSR / Blender / Kimodo> | 角色精灵、场景贴图、3D 模型或骨骼动画 | |
| **音效 / BGM** | <开源 CC0 素材 / Web Audio 合成 / 音频工具> | 动作音效与背景音乐 | |

## 5. 素材来源与许可证合规清单

> 上线发布前逐项核对代码、AI 模型权重与外部素材的商用授权。

| 资产 / 依赖 | 来源链接 | 许可证 | 商用状态与注意事项 |
| --- | --- | --- | --- |
| 游戏源码 | 独立游戏仓库 | MIT（或闭源商用，按实际修改） | |
| 引擎 / 框架 | <官网或 GitHub> | <如 MIT> | |
| 外部美术 / 字体 / 音频 | <具体来源 URL> | <如 CC0 / CC-BY-4.0> | <是否需署名> |

## 6. 流量闭环同步核对清单（上线必查）

- [ ] 独立游戏仓 GitHub Actions 自动构建通过，`https://tingaicompass.github.io/<game-slug>/` 可正常加载试玩
- [ ] 已录制 30–90 秒实机成品视频并发布至目标视频平台 / GitHub Release（未提交大 MP4 至本仓）
- [ ] 本页玩法介绍、AI 制作配方与成品视频外链已更新，并已登记到 [已上线作品展厅](../README.md#已上线作品展厅)
- [ ] 各视频平台简介/评论区已回链 `AI-Compass` 作品页与同域名试玩地址

## 7. 版本日志（Changelog）

- **`v0.1.0`（YYYY-MM-DD）**：完成核心玩法 MVP、无头/单元测试与首次同域名网页试玩发布。
