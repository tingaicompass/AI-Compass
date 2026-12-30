# <游戏名称>（`game-XX-<slug>`）

> **一句话定位**：<用一句话概括核心玩法、美术风格与目标体验>

- **当前状态**：`planning` / `prototype` / `playable` / `released`
- **在线试玩**：<待发布 / GitHub Pages URL / itch.io URL>
- **源码仓库**：<当前目录相对路径 或 独立 GitHub 仓库 URL>
- **当前版本**：`v0.1.0`
- **开发复盘**：[DEVLOG.md](./DEVLOG.md)

## 1. 核心玩法与操作说明

- **玩法目标**：<玩家做什么、如何得分/通关、失败条件是什么>
- **操作方式**：
  - 移动：`WASD` / 方向键
  - 交互 / 攻击：`Space` / 鼠标左键
  - 暂停 / 重开：`P` / `R`

## 2. 技术栈与运行方式

- **游戏引擎 / 框架**：<如 Phaser 4 / Godot 4.x / Three.js / PlayCanvas>
- **主力语言与构建**：<如 TypeScript + Vite / GDScript>
- **目标发布平台**：<Web (GitHub Pages) / Desktop / Mobile>

```bash
# 本地安装与运行命令
# npm install && npm run dev

# 生产构建与测试命令
# npm run build
```

## 3. AI 制作配方（AI Production Recipe）

记录本项目实际使用的 AI 工具链，确保过程可复现、可沉淀为 AI-Compass 实战案例：

| 环节 | 使用工具 / 仓库 | 具体用途 | 备注 / 版本 |
| --- | --- | --- | --- |
| **Coding Agent** | <Claude Code / Codex / Cursor / Antigravity> | 核心玩法编写与重构 | |
| **Agent Skills** | <如 `awesome-gamedev-agent-skills` 中的具体子技能> | 引擎规范、游戏手感、Playtest | |
| **MCP Servers** | <如 `godot-mcp` / `mcp-for-blender` / 无> | 编辑器操控或调试日志抓取 | |
| **美术 / 3D 资产** | <程序化绘制 / ComfyUI / LibreSprite / TripoSR / Blender> | 角色精灵、场景贴图或 3D 模型 | |
| **音效 / BGM** | <免费开源素材 / Web Audio 合成 / AudioCraft> | 动作音效与背景音乐 | |

## 4. 素材来源与许可证合规清单

> 上线发布前逐项核对代码、AI 模型权重与外部素材的商用授权。

| 资产 / 依赖 | 来源链接 | 许可证 | 商用状态与注意事项 |
| --- | --- | --- | --- |
| 游戏源码 | 本仓库 | MIT（示例，按实际修改） | |
| 引擎 / 框架 | <官网或 GitHub> | <如 MIT / Apache-2.0> | |
| 外部美术 / 字体 / 音频 | <具体来源 URL> | <如 CC0 / CC-BY-4.0> | <是否需署名> |

## 5. 版本日志（Changelog）

- **`v0.1.0`（YYYY-MM-DD）**：完成核心玩法 MVP 与首次本地试玩。
