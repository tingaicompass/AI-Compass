# AGENTS.md — 独立游戏仓库 AI 协作约束模板

> 使用方式：开新游戏时将本文件复制到**独立游戏仓库根目录**，保留对应轨道（Godot 4 或 Web 轻轨）并补充本游戏专属的目录职责与数值约定。

## 1. 不可妥协的技术红线

### 若为 Godot 4 主力轨（2D / 3D 独立游戏 + HTML5 试玩）
- **引擎与语言锁定**：`Godot 4.8+` + **纯 GDScript** + `gl_compatibility` 渲染器。
- **严禁引入 C#（Mono）**：Godot 4 C# 不支持 Web/HTML5 导出，会破坏同域名网页试玩链路。
- **单线程 Web 导出**：`export_presets.cfg` 保持 `variant/thread_support=false`，确保 GitHub Pages 无需 COOP/COEP 响应头即可游玩。
- **写入路径规范**：运行时存档与配置仅写入 `user://`，严禁写入只读的 `res://`。

### 若为 Web 轻量轨（Phaser / Three.js + TypeScript + Vite）
- **子路径安全**：`vite.config.ts` 保持 `base: './'`，确保部署在 `https://tingaicompass.github.io/<game-slug>/` 时静态资源无 404。
- **首屏与稳定性**：图片优先 WebP、音频优先 OGG/MP3；帧更新使用截断后的 `deltaTime`，监听 `blur` 自动暂停。

## 2. 开发节奏与改动边界

1. **一次只交付一个聚焦功能**：禁止未经要求大范围重写无关场景或更换引擎/依赖。
2. **项目级挂载 Skills**：仅挂载本引擎所需子集至 `.agents/skills/`（已加入 `.gitignore`），不向全局目录堆积无关技能。
3. **小步提交**：每个可验证的小节点及时 `git commit`，确保随时可回滚。

## 3. 每次改动后必跑验证

```bash
# Godot 4 轨道
godot --headless --path . --import
godot --headless --path . --script res://tests/test_runner.gd

# Web 轻量轨道
npm run typecheck
npm test
npm run build
```

无头/单元测试通过后，涉及移动、物理、UI、音效的改动仍须本地实机或浏览器试玩验收。

## 4. 里程碑发布与 AI-Compass 同步

- 推送 `main` 后通过 GitHub Actions 自动部署网页试玩至 `https://tingaicompass.github.io/<game-slug>/`。
- 达到 `playable` / `released` 阶段后，同步玩法介绍、试玩入口、AI 制作配方与成品视频外链至 `AI-Compass/12.AI游戏开发/games/<game-slug>/`（严禁将大体积 MP4 提交进知识库主仓）。
