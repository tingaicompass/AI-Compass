# 安装 AI-Compass 本地知识库 Skill

本说明面向执行安装任务的 Coding Agent。目标是让同一份 AI-Compass 工作副本通过软链接被 Codex、Claude Code 及其他支持 `SKILL.md` 的本地 Coding Agent 发现为知识库 Skill。

## 安装步骤

1. 确认 AI-Compass 是否已克隆到本机。若未克隆，使用默认位置（国内访问 GitHub 较慢时可改用 Gitee 镜像 `https://gitee.com/tingaicompass/ai-compass.git`）：

   ```bash
   git clone https://github.com/tingaicompass/AI-Compass.git "$HOME/AI-Compass"
   ```

   若本机已有工作副本，直接复用该目录并在工作区干净时执行 `git pull --ff-only` 同步最新内容，不要重复克隆。

2. 进入该工作副本并执行根目录安装脚本：

   ```bash
   cd "$HOME/AI-Compass"
   bash ./install.sh
   ```

   如果仓库已在其他位置，保留该工作副本位置并从其根目录执行 `bash ./install.sh`；不要复制整仓内容到 Skill 目录。

3. 验证两个默认软链接都指向同一份工作副本：

   ```bash
   test -L "$HOME/.codex/skills/ai-compass"
   test -L "$HOME/.claude/skills/ai-compass"
   ```

4. **其他支持 `SKILL.md` 的 Coding Agent（可选）**：若当前执行的客户端不读取 `~/.codex/skills` 或 `~/.claude/skills`（例如读取 `~/.agents/skills` 或客户端专属本地 Skill 目录），可在运行完 `bash ./install.sh` 后，按同等安全约束为当前客户端的 Skill 目录创建一个名为 `ai-compass`、指向同一工作副本的软链接，并用 `test -L` 验证。目标若已存在且为普通文件或目录，必须停止并报告，严禁覆盖或复制整仓。

5. 向用户报告工作副本路径、已创建的软链接验证结果，并提示是否需要重启当前客户端使新 Skill 生效。

## 后续更新

在工作副本中执行以下命令同步内容：

```bash
git pull --ff-only
```

软链接会继续指向同一份工作副本，无需重新安装。若 `git pull --ff-only` 因本地修改而停止，保留修改并向用户说明冲突，不要覆盖或删除本地内容。

## 安全约束

- `install.sh` 只创建或更新 `~/.codex/skills/ai-compass` 与 `~/.claude/skills/ai-compass` 两个软链接。
- 若任一目标是普通文件或目录，脚本会停止；安装 Agent 应报告该路径，而不是删除或覆盖它。
- 为其他支持 `SKILL.md` 的 Coding Agent 补充挂载时，同样必须遵守「仅创建软链接、不复制整仓、不覆盖已有普通文件或目录」边界。
