> **摘要**：长程 Coding Agent 跑久就复读、压缩忘约束、瞎喊完成？逐行实探蚂蚁开源 Ling-Harness，拆透 7 个确定性插件源码与 5 条生产边界。

## 1. 长程 Coding Agent 的工程账本：为什么靠提示词祈祷必然撞墙？

如果只是让 Coding Agent 帮写一个单文件工具函数、改几行单元测试，绝大多数主流大模型和轻量终端壳子都能交出不错的结果。但一旦任务进入真实工业仓库——跨十几个模块排查深层并发缺陷、连续自主迭代数小时、跨越三四轮上下文压缩——一线工程师很快就会撞上一组高度一致的崩坏现场：

第一类是**单轮流式退化与脏史污染**。长上下文推理中，模型偶尔会吐出孤立的思考闭合标签、大段无意义单元复读，或者把本该走结构化协议的 `<tool_call>` 文本原封不动漏进普通正文；还有一类更隐蔽的“思考跑飞”，推理链直接吃光最大输出额度导致正文为空。如果框架采用常规流式直写模式，把这类半成品直接落盘进 `context.messages`，后续每一轮推理都在读取自己的故障样本，很快彻底失控。

第二类是**跨轮零信息死循环**。遇到环境报错或难以定位的编译失败，模型容易陷入机械空转：每隔几秒重复跑同一条 `bash` 命令或反复读取同一文件，哪怕 stdout 只有时间戳在变、实质信息量完全为零，依然能把整场会话的 Token 和时间耗尽。

第三类是**有损压缩失忆与尾部截断盲区**。传统压缩多采用固定 token 预留阈值，遇到高 `maxTokens` 模型时输出预算会被压扁；更致命的是，工具日志往往只保留前 2000 字符，而 `pytest`、`cargo test` 或 `tsc` 最关键的失败汇总与断言行恰好落在输出末尾，压完一轮后模型既忘了最初的架构约束，也丢了刚刚的报错现场。

第四类是**工具语义毛刺与自证式假完成**。命令默认无超时挂死、子进程切目录后下一轮丢失 `cd` 状态、把 `grep` 未命中返回 exit 1 误判成命令崩溃、编辑补丁找不到原文只抛一句笼统报错，再加上主 Agent 既写代码又自判通过——随便哪一环松动，数小时的自主运行都会功亏一篑。

2026 年 12 月 23 日，蚂蚁集团 inclusionAI 团队开源了 MIT 协议终端编码框架 **Ling-Harness**（命令行工具 `lingcode`），并于次日发布 `v1.0.0`。我们在 `2026-12-27` 浅克隆了 `main` 分支（commit `de6a1495`）逐行审计源码与分叉文档。开篇先立实证基线，绝不神化：截至核验当日，该仓刚开源 4 天，实测仅 **91 Stars / 12 Forks / 2 Open Issues**，且官方**未公开任何 SWE-bench Verified、Terminal-Bench 或插件消融对比跑分**。把它视作“可直接无脑上生产的成熟商业替代品”为时尚早，但把它当作一份**高密度确定性 Harness 源码参考蓝图**，几乎每一处模块都直击一线痛点。

---

## 2. 架构边界与供应链实测：严守上游 `pi` 底座，7 个插件收敛确定性增量

解读衍生开源项目，首要功课是划清上游基座与自研增量的真实边界，绝不把上游功劳写成自研。核对 `NOTICE`、`docs/lingcode-upstream.md` 与 `docs/lingcode-divergence.md` 可确认：Ling-Harness 衍生自拥有 **129,911 Stars / 16,918 Forks** 的开源编码框架 `earendil-works/pi`（基线 `v0.84.2` / `086c32e74`，MIT 许可，保留 Mario Zechner 2025 与 Ant Group 2026 双版权）。

### 2.1 八个 monorepo 子包的逐文件量化分叉账本

| 子包路径 | 上游文件数 | 零运行时变更占比 | 运行时改动 | 蚂蚁新增 | 删除 | 核心职责边界 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `packages/coding-agent` | 649 | **67%（436）** | 146 (+43 文档配置) | **208** | 24 | 产品主体：据官方文档统计，含 7 个内置扩展 `extensions/lingcode/`（44 文件）+ `src/core/` 工具语义与策略桥接 + 回归用例 |
| `packages/agent` | 86 | **71%（61）** | 22 (+3) | 7 | 0 | 循环内核：`agent-loop.ts`（+352/-59）双通道预览/续写/关思考兜底 + `compact-guard-bridge.ts` + `bash-utils.ts` |
| `packages/ai` | 327 | **87%（286）** | 38 (+3) | 12 | 0 | 流式多厂商适配：新增 `system-reminder.ts` 中段提示注入与离线 `models.dev` 目录入库 |
| `packages/tui` | 92 | **83%（76）** | 14 (+2) | 4 | 0 | 终端交互层：几乎沿用上游，仅改 `.lingcode` 身份配置与日志名 |
| `packages/evals` | 19 | **68%（13）** | 2 (+2) | 2 | 2 | 评测底座重命名为 `createLingcodeHarness` |
| `packages/telemetry` | 12 | **75%（9）** | 0 (+3) | 0 | 0 | 运行时代码零改动 |
| `packages/session-backends` | 37 | **97%（36）** | 0 (+1) | 0 | 0 | SQLite 会话存储后端近乎逐字沿用 |
| `packages/codemode` | — | — | — | 25 | — | 从上游 `8562bcf66` 移植，仅保留 Node/Bun 沙箱（剔除 Cloudflare Worker/DO） |

从工程治理视角看，据 `docs/lingcode-divergence.md` 官方文档统计，这份分叉结构极其克制：8 个子包里 **67%–97%** 的上游文件保持零运行时变更，配合 `// LingCode:` 行内注释规范与 `scripts/check-lingcode-identity.mjs` 守卫脚本，使团队得以在持续跟进上游 `pi` 迭代的同时，将所有长程确定性逻辑收束到 `packages/coding-agent/src/core/lingcode-extension-policy.ts`（L3, L48-55）管理的 **7 个内置插件**：

- **6 个默认开启**：`output-anomaly-guard`、`compact-guard`、`bg-shell`、`task`、`subagent`、`workflow-prompt`；
- **1 个仅显式开启（opt-in-only）**：`verification-v2`；
- 策略遵循「基线 ∪ 追加 − 禁用」集合语义，命令行传入 `--no-lingcode-extensions` 即可一键退回纯 `pi` 行为。

### 2.2 Release `v1.0.0` 打包形态与供应链加固

核查 `.github/workflows/build-binaries.yml`、`scripts/build-binaries.sh` 与 `v1.0.0` 发布页：CI 在 `ubuntu-latest` 上使用 **Bun 1.4.4** 加 `--offline-model-data` 交叉编译 6 端单文件二进制（macOS/Linux/Windows × x64/arm64，体积 **46.77–60.19 MB**），外加 **3.85 MB** 离线源码归档与 `SHA256SUMS`。打包自带运行时免装 Node.js，但刻意**不发布 npm 包、不做内置自更新**（升级须重下新 Release；Linux musl 需 `--platform` 自编且剪贴板能力降级）。

在依赖供应链治理上，仓库配置也颇有章法：`.npmrc` 强制 `save-exact=true` 与 `min-release-age=2`（拒装 48 小时内新发布 npm 包以规避投毒时间窗）；`npm run check` 串行校验精确版本锁定（`check-pinned-deps.mjs`）、lockfile registry 白名单（`check-lockfile-registry.mjs`）与生命周期脚本白名单；`.github/workflows/security.yml` 则拉取固定 SHA-256 哈希的 `gitleaks 8.28.0` 扫描**全量 Git 历史**密钥，且模型目录随仓离线入库，源码构建与离线测试零外网依赖。

---

## 3. 核心源码模块一：`output-anomaly-guard` 预览提交双通道与 FNV-1a 跨轮硬闸

这一模块由内核 `packages/agent/src/agent-loop.ts`（L555-700）与插件 `packages/coding-agent/extensions/lingcode/output-anomaly-guard/{handler.ts,parse.ts,repeat-guard.ts}` 协同构成，专治“单轮退化污染历史”和“跨轮零信息死循环”两大顽疾。

### 3.1 预览与提交双通道：先看后核，退化即撤回

上游 `pi` 的流式输出直接同步入队 `context.messages`。Ling-Harness 在 `streamAssistantResponseBuffered` 中拆出两条状态流：

1. **预览通道（`provisional: true`）**：模型流式输出 Token 时，循环向上层 TUI 推送带临时标记的预览事件保证交互跟手，但**暂不写入正式消息数组**；
2. **提交通道与 7 类退化扫描**：整轮流式完结后，才将完整消息交给 `createOutputGuardHandler`（`handler.ts:L474-775`）依次执行 7 类检测——包括 `stripOrphanThinkClose`（L166 剥离孤立思考闭合标签）、`sanitizeText`（L201）、`detectToolCallLike`（L283 探测正文泄漏的工具帧）、`detectPrematureStop`（L304 截断早停）、`detectUnitRun`（L392）与 `detectMassiveRepetition`（L404 大段复读）；
3. **撤回与破缓存盐**：一旦判定退化且未耗尽预算，内核向前端派发 `message_discard` 撤回预览，并在重试请求头附加 `x-resample: <n>` 随机盐，防止反向代理或推理网关命中相同缓存返回同一份坏响应。

### 3.2 字面工具帧确定性重建与 `thinkingOff` 关思考兜底

不是所有异常都要粗暴重抽。源码在这里设置了两级低成本抢救路径：

- **字面工具帧优先代码重建**：面对部分模型把完整 `<tool_call>...<arg_key>...</tool_call>` 吐进普通文本的情况，`parse.ts:L104` 的 `parseLiteralToolCalls` 直接在客户端确定性解析并还原为标准结构化 `toolCall` 块，**零重试开销**；仅当标签残缺无法解析时才触发 guided retry（预算 `toollike: 2`，若两次重采指纹一致则立即停止并剥离残片兜底）。
- **思考跑飞的单轮断电直出**：各退化类型均设严格重试上限（`silent: 1`、`premature: 1`、`repetition: 1`、`length: 2`、`thinkingOnly: 1`、`lengthThinkingOff: 1`）。当模型因为推理链过长触发 `length` 截断且正文为空、`lengthMax=2` 耗尽后，循环会自动发起一次 `thinkingOff: true` 请求级关闭 reasoning，同时**从请求副本中剥离历史 thinking 块**（避免部分第三方 API 网关因上下文残留 thinking 块直接报 400 错误），强制模型直出正文；若仍穷尽，则落盘 `"(no content)"` 占位保证 wire 协议合法。

```typescript
// 双通道预览、字面工具重建与 thinkingOff 兜底状态流（对照 agent-loop.ts & handler.ts 抽象）
type GuardVerdict =
  | { action: "commit"; message: AssistantMessage }
  | { action: "reconstruct_tools"; message: AssistantMessage }
  | { action: "retry"; reason: string; resampleSalt: number; thinkingOff?: boolean };

async function runBufferedTurn(ctx: LoopContext, budget: AnomalyBudget): Promise<AssistantMessage> {
  let attempt = 0;
  let thinkingOff = false;

  while (true) {
    const draft = await streamWithProvisionalEvents(ctx, {
      resampleSalt: attempt,
      thinkingOff,
      stripHistoryThinking: thinkingOff, // 防止第三方网关 400
    });

    const verdict = evaluateOutputGuard(draft, budget);
    if (verdict.action === "commit" || verdict.action === "reconstruct_tools") {
      return commitToHistory(ctx, verdict.message);
    }

    emitEvent({ type: "message_discard", attempt }); // 撤回坏预览，绝不脏历史
    if (!budget.consume(verdict.reason)) {
      return commitToHistory(ctx, fallbackWireSafePlaceholder(draft));
    }
    attempt += 1;
    thinkingOff = Boolean(verdict.thinkingOff);
  }
}
```

### 3.3 `repeat-guard.ts`：参数模板折叠 + 双 FNV-1a 指纹 + 3-4-8 阶梯熔断

相比单轮退化，跨轮复读更难拿捏分寸——正常写代码反复执行 `pytest tests/test_auth.py` 绝不能误杀。`repeat-guard.ts` 同时监控 `Bash` 与 `Read`/`grep`/`find`/`ls` 四类只读工具，用三步流水线精准锁死**“输出毫无增量的零信息重复”**：

1. **白名单参数模板折叠（`templateizeCommand`, L147）**：将命令中特定易变数字参数折叠为 `#`（如 `sleep 5` → `sleep #`），但**保留引号内字面量与重定向结构**，避免把指向不同文件的两条命令错误归为一类；
2. **输出易变片段归一（`normalizeOutputForFingerprint`, L319）**：据源码实测逻辑，该函数剔除时间戳、带单位耗时（例如毫秒级执行时长）与包含 `a-f` 的十六进制 ID，但**刻意保留纯数字与版本号**（如失败用例数从 `3 failed` 变为 `1 failed` 属于真实进展，绝不视为重复）；
3. **双 32 位 FNV-1a 全量指纹（`outputFingerprint`, L340）与阶梯治理（L364-432, L935-985）**：
   - 连续同输出指纹达 **3 次**：触发 `rule-a` steer 提醒（此外还有全 run 累计 8 次 `rule-b`、32/128 次独立预算升级 `rule-c` 及超时 2 次 `rule-timeout`）；
   - 默认第 **4 次**：在 `tool_call` 执行前直接拦截，返回结构化 JSON `DUPLICATE_CALL_BLOCKED` 硬阻断；
   - 连续被阻断达 **8 次**：发出 `terminate: true` 终止信号，若因单轮混批多个工具未立即生效，第 2 击直接调用 `ctx.abort()` 强制熔断；
   - **进展复位**：仅当会话中成功调用 `Edit` 或 `Write` 产生文件修改时，清空重复计数窗口。

---

## 4. 核心源码模块二：`compact-guard` 7 触点忠实压缩与输出预算耦合

上下文压缩是长程 Coding Agent 的第二道生死门。上游 `pi` 采用固定 `16384` reserve、只保留工具输出头 2000 字符、摘要被截断直接拒收，且 split-turn 固定发两次摘要请求。Ling-Harness 在 `packages/agent/src/harness/compaction/{compact-guard-bridge.ts,compaction.ts}` 与 `packages/coding-agent/extensions/lingcode/compact-guard/{index.ts,anchors.ts,salvage.ts,tool-results.ts}` 中，通过进程级 `Symbol.for` 全局单例桥接（`registerCompactGuardBridge`, L90），把 7 项压缩增强无感透传到主会话乃至关闭插件的隔离 `subagent`：

| 压缩触点 | 精确源码符号 | 上游 `pi` 原行为 | Ling-Harness 确定性改造 |
| --- | --- | --- | --- |
| **1. 动态预留与输出托底** | `deriveReserveTokens` (`compaction.ts:L167`)、`outputRoomBelowFloor` (`L275`) | 固定 `16384` token 预留 | 据官方文档说明，采用动态公式 `min(maxTokens + 2048, 0.25 × window)` + `4096` token 输出托底，防止 200K/32K 模型在 91.8% 处被压成 1K 正文死循环 |
| **2. 原始任务跨代硬锚定** | `applyPinnedAnchorsToSummary` (`anchors.ts:L73`) | 依赖摘要模型自觉保留原需求 | 将初始用户硬约束（上限 8000 字 / 4 条）封装进 `<pinned-user-instructions>` 跨代无条件置顶 |
| **3. 语义历史替代机器清单** | `compact-guard/index.ts` | 仅靠机器追踪读写文件列表（易漏 shell 重定向修改） | 改用 `## All User Messages` + `## Files and Code Sections` 双节忠实还原用户意图与真实改动 |
| **4. 工具输出头尾双保留** | `serializeToolResult` (`tool-results.ts:L25`) | 仅截头 2000 字，尾部测试失败摘要全丢 | 改为 **头 2000 字 + 尾 500 字**（尾部按行首反扩 ≤200 字），同时保住命令路径与底部 `pytest`/编译器报错 |
| **5. 摘要默认关思考** | `compact-guard` 桥接配置 | 随主会话开启 reasoning | 摘要请求默认关闭 thinking，避免压缩调用自身耗尽输出额度 |
| **6. 短前缀折回单次压缩** | `compaction.ts` split-turn 阈值 | split-turn 恒跑两次压缩请求 | 低于 **8000 token** 的短前缀直接折回单次压缩，省半数请求与延迟 |
| **7. 截断摘要抢救与恢复指针** | `salvageTruncatedSummary` (`salvage.ts:L13`) | 摘要遇 `length` 截断直接报错拒收 | 只要有效文本 **≥ 500 字**即剥除末尾残缺半节直接抢救，防止卡死在 context wall；装配期支持按 env 注入 transcript 恢复指针 |

```python
# 忠实压缩动态预留与工具输出头尾截断的确定性核心算法（对照 compaction.ts & tool-results.ts 还原）
def derive_reserve_tokens(context_window: int, max_output_tokens: int) -> int:
    return min(max_output_tokens + 2048, int(context_window * 0.25))

def needs_output_floor_compaction(used_tokens: int, context_window: int, floor: int = 4096) -> bool:
    return (context_window - used_tokens) < floor

def truncate_tool_output_head_tail(text: str, head: int = 2000, tail: int = 500, snap_limit: int = 200) -> str:
    if len(text) <= head + tail:
        return text
    tail_start = len(text) - tail
    # 向前回溯至行首（最多反扩 200 字符），避免把最后一条报错行拦腰截断
    newline_pos = text.rfind("\n", max(head, tail_start - snap_limit), tail_start)
    if newline_pos != -1:
        tail_start = newline_pos + 1
    omitted = tail_start - head
    return f"{text[:head]}\n... [omitted {omitted} chars] ...\n{text[tail_start:]}"
```

这套头尾双留 + 跨代硬锚定的设计，完全脱离了对大模型“听话程度”的赌博——哪怕连续压过五轮上下文，最初的需求硬边界与最后一条测试报错依然稳稳钉在模型视野正中。

---

## 5. 核心源码模块三与四：确定性工具语义、后台执行与不发 PASS 的只读 Verifier

### 5.1 工具层确定性补全（`bash.ts`、`shell-cwd.ts`、`edit-diff.ts`、`bg-shell`）

1. **防挂死超时与信号码映射**：据源码实测，`bash-utils.ts:L14` 将 `BASH_DEFAULT_TIMEOUT_MS` 设为 **600,000ms（10 分钟）**（此前无默认超时极易因交互式阻塞永久挂死），显式传参按实参执行（仅钳位至 Node 32 位 timer 上限，建议上限 900s），`resolveSignalExitCode`（`bash.ts:L80`）规范映射 POSIX 信号退出码；
2. **跨命令 cwd 持久化与越界拉回**：POSIX 环境下 `createLocalBashOperations`（`bash.ts:L174-224`）采用 `eval <quoted> && pwd -P > <tmpfile>` 捕获真实物理工作目录，再由 `ShellCwdTracker`（`shell-cwd.ts:L85-153`）执行边界校验——若子命令意外切出工作区根子树则强制拉回，若目标目录被删则按「原目录 → HOME → tmpdir」三级回退；
3. **6 类命令语义退出码**：`SEMANTIC_EXIT_CODES`（`bash-utils.ts:L153-160`）与 `interpretExitCode`（L240）将 `grep`、`rg`、`find`、`diff`、`test`、`[` 的 exit 1 归类为“无匹配/有差异/条件为假”的非错误语义结果，而 `pytest`、`npm test` 等构建测试命令严守非零即错；
4. **编辑未命中的 Bigram 滑窗诊断**：`edit-diff.ts` 先执行精确匹配，再做归一化模糊匹配；若依然未命中，调用 `findClosestMatchHint`（L314-345）基于 **Bigram 滑窗相似度**定位最接近行号与真实缩进返回给模型，大幅降低“找不到 old_string 瞎蒙重写”的返工率；
5. **后台任务状态投影与 256MB 止损**：`bg-shell/index.ts`（并发上限 32，TTL 72h）以 `done && !deliveredAt && !consumedAt` 状态投影在 `turn_end` 主动注入完结通知，根除模型靠 `sleep` 轮询烧 Token 的陋习；同时监测脱离主进程的 `lingering` 进程组，并在单任务日志达到 `BG_MAX_LOG_BYTES = 256MB`（L113）时强制止损。

### 5.2 任务图、进程内隔离 `subagent` 与独立只读 `verification-v2`

- **`task` 与 `subagent`**：`tasks-store.ts:L131` 内置 `detectCycle` 执行 **DFS 环检测**维护内存任务依赖图，并设置 10/10 轮进度提醒与“完成 ≥3 任务但未跑测试”软提醒；`subagent` 在进程内创建独立子会话，强制 `noExtensions: true` 防止无限套娃，并在达到超时 0.6 阈值时发 steer 催交半成品。
- **`verification-v2`（默认关闭，仅显式开启）**：源码位于 `extensions/lingcode/verification-v2/{constants.ts,session.ts,validate.ts,submit-tool.ts,classify.ts,mutation.ts}`，设计理念堪称“对模型输出零信任”：
  - **工具白名单裁剪**：`CHILD_BUILTIN_TOOL_NAMES`（`constants.ts:L103`）仅开放 `Read`、`Bash` 与自定义 `SubmitReport`，彻底移除了 `Write` 与 `Edit`；
  - **永不发 PASS**：审计子代理只负责提交缺陷证据，绝无权颁发通过印章；最终分类与放行全由确定性代码 `classifyReport`（`classify.ts:L133`）裁决；
  - **机械证据防自证**：`quote` 必须逐字出自原始用户请求；`authority` 引用的源码位置必须落在 git diff 之外（杜绝拿刚改坏的实现为自己背书）；`targeted_tests` 硬拦截 `|| true` 吞退出码写法；
  - **三档 witness 实跑对账与快照防篡改**：外层 Harness 在 `witnessOutputMatches`（`submit-tool.ts:L313`）里亲自复跑审计员上报的复现命令（缓存键绑定 `headSha`），按「归一化子串 → 按行命中 ≥半数且含实质非样板行 → 测试/编译失败数语义对账」三档核验；审计前后由 `detectMutation`（`mutation.ts:L122`）拍摄 git + manifest 双轨快照，只要工作区文件被改动立刻判 `VERIFIER_MUTATION` 阻断；证据不牢的条目由 `downgradeEvidence`（`validate.ts:L141`）降级为 P2 advisory 永不触发修复轮，仅坐实的 P0/P1（`authority` / `witness`）续灌 1 轮修复。

### 5.3 横向对照：Ling-Harness 纵向确定性 vs Claude Code `/batch` 横向并行

把 Ling-Harness 与同期周报热议的 **Claude Code `/batch`**（Claude Code 2.1.63 引入的内置技能：先调研全仓拆出 5–30 个独立单元 → 人工批准计划 → 以 `isolation: "worktree"` 并发跑多个 git worktree 子代理各自提 PR）摆在同一张矩阵里，路线互补性一目了然：

| 维度 | 上游 `pi`（v0.84.2） | 蚂蚁 `Ling-Harness`（v1.0.0） | Claude Code `/batch` |
| --- | --- | --- | --- |
| **解决的核心问题** | 轻量通用终端编码底座与扩展生态 | **纵向深挖**：单次复杂任务跑数小时、跨多次压缩时的退化、失忆、挂死与假完成 | **横向扩宽**：全仓级大规模机械迁移（如 JS→TS、换测试框架） |
| **关键隔离与调度** | 基础循环 + 固定阈值压缩 | 核心钩子 + 6 默认/1 可选确定性插件 + 进程内子会话 | 人工审批计划 + 多 git worktree 物理工作副本与分支隔离 |
| **短板与前提** | 无长程防失控与复核能力 | **无内置 OS 权限沙箱**；重度审计耗时长 | 依赖任务可切分为低耦合独立单元，不针对单点深层长程排障 |

---

## 6. 离线实测记录与 5 条实证工程边界（生产劝退清单）

### 6.1 本机离线实测结果（`2026-12-27`）

在隔离临时目录浅克隆 commit `de6a1495` 后，我们于本机 Node `v26.14.0`（满足仓库 `>= 22.19.0` 要求）执行了零外网脚本实测：

- `node --test scripts/*.test.mjs`：**9 / 9 全部通过（耗时 267ms）**，验证了 `bundled-tools.json` 结构校验、非法目标平台拦截、离线模式校验、版本同步防污染及 HTML 报告 XSS 转义；
- `node scripts/check-pinned-deps.mjs`：通过（exit 0，全部直接依赖精确锁定）；
- `node scripts/check-lingcode-identity.mjs`：通过（`lingcode identity guard: all invariants hold.`）；
- `node scripts/check-lockfile-registry.mjs`：通过（exit 0）。

**未测范围如实披露**：为避免向临时目录拉取完整 monorepo `node_modules`，本次未执行 `npm install --ignore-scripts`，因此全仓跨 8 包合计 **543 个包级 Vitest 测试文件**（含 `packages/coding-agent/test/suite/` 93 个专项回归用例）及 `check-ts-relative-imports.mjs` 均未运行；同时本机 `PATH` 缺失 `rg` 与 `fd`，按 README 说明运行完整 `./test.sh` 时 grep/find 用例亦会自动跳过。

### 6.2 坦诚暴露 5 条实证工程局限与生产劝退

1. **无内置 OS 权限沙箱（高敏环境直接劝退裸跑）**：`README.zh-CN.md` 明文声明框架不含文件系统、进程、网络或凭据访问限制系统，默认以启动进程的用户权限运行；`verification-v2` 虽移除 `Write`/`Edit` 仍保留 `Bash`，仅能事后靠快照捕获篡改并判阻断，无法事前在 OS 层阻拦外联或读私钥。接入不信任仓库或持有云/生产凭据的宿主机，必须自备 Docker/VM 隔离。
2. **宣传措辞与 `workflow-prompt` 存在实现温差**：README 概述称“把探索→复现→修复→验证转为上下文事实与契约，而不是依赖模型遵守提示词”。实查 `workflow-prompt/index.ts`（L32-55）与 `context.ts`（L164）可见，该插件本身实为在系统提示最末位拼接静态 9 步文本 + 启动时刻的 git/env 快照（且快照不随会话 `cd` 或文件修改刷新）；真正构成代码硬契约的是 `task` 环检测与默认关闭的 `verification-v2`。
3. **活跃源码缺陷 Open Issue #18 与启发式盲区**：截至 `de6a1495`，`bash.ts:L712-727` 将 `test` / `[` 的 exit 1 划为非错误语义，却仅把 `"Condition is false"` 写入仅供 UI 展示的 `details.returnCodeInterpretation`，送给模型的 `content` 在 exit 0 与 exit 1 无输出时均为 `(Bash completed with no output)`——导致模型执行 `test -f artifact` 时无法分辨条件真假（PR #19 修复中）。同时，`repeat-guard.ts:L1011-1015` 仅凭任意成功 `Edit`/`Write`（源码注释坦承含写 `/tmp` 草稿）即清零全部重复窗口；`bash.ts:L201` 在 Windows 下主动关闭 `eval + pwd -P` 目录持久化；`bg-shell` 在远端 SSH 自定义 ops 下静默退回前台。
4. **独立审计的时间成本与事件循环阻塞**：`verification-v2` 单次审计硬超时 45 分钟（`2700s`），单次 user run 默认总预算 `5400s`，源码注释明确写出最坏总墙钟可烧 **`8100s`（2.25 小时）**；更关键的是 `submit-tool.ts:L42,L81` 采用同步 **`spawnSync`** 复跑 witness 与 targeted 测试，源码注释直接标注“复跑循环阻塞事件循环，硬限定时器只能等循环结束后排期”。日常 5 分钟小修与探索原型开发绝不建议开启。
5. **超早期项目与缺少公开基准对比**：开源仅 4 天（91 Stars），缺少公开的 SWE-bench 与单插件消融收益数字，无 npm 包无自更新，基于持续演进的 `pi` 维持三路合并也有长期维护成本，贡献 PR 须签署蚂蚁集团 CLA。保守型团队不应在缺乏自有任务集压测的前提下贸然全量替换主力工具。

---

## 7. 自研 Agent Harness 的直接借鉴清单与结语

剥离早期生态滤镜，Ling-Harness 最有价值的地方，在于它把“长程编码稳定性”从玄学 Prompt 调优降维成了四份可直接抄写的设计契约：

- **防脏史双通道**：流式响应默认走 `provisional` 预览，经退化守卫核验才提交历史，字面工具标签优先代码重建，思考耗尽触发单轮 `thinkingOff`；
- **零信息复读熔断**：参数模板折叠 + 剥离易变时间戳保留纯数字 + 双 FNV-1a 指纹，按 3 提醒 / 4 硬阻断 / 8 熔断分级治理；
- **忠实压缩保真**：动态预留耦合模型输出上限并加 `4096` 托底，初始用户需求跨代置顶硬接力，工具输出保留头 2000 + 尾 500 救回尾部报错；
- **证据外置防自证**：重型验收剥离写权限且永不发 PASS，权威依据落在 diff 之外，由外层代码实跑 witness 命令并拍快照防篡改——同时牢记**逻辑护栏不能替代容器/VM 级 OS 权限沙箱**。

如果你的团队正在打造内部 Coding Agent 运行时，上面四道确定性防线里，你们最先遇到痛点的是哪一环？又是如何权衡“独立复跑验证耗时”与“开发者日常体验”的？欢迎在评论区分享你的工程实践。

—— **AI Compass**

---

## 参考来源（精选一手档案）

1. Ant Group inclusionAI 开源仓库 `inclusionAI/Ling-Harness`（MIT，commit `de6a1495`，含 `docs/lingcode-divergence.md` 与全部内置插件源码）：https://github.com/inclusionAI/Ling-Harness
2. `inclusionAI/Ling-Harness` 首个官方发行版 `v1.0.0`（Bun 1.4.4 六端单二进制与 `SHA256SUMS`）：https://github.com/inclusionAI/Ling-Harness/releases/tag/v1.0.0
3. 上游基座仓库 `earendil-works/pi`（`v0.84.2` 基线对照）：https://github.com/earendil-works/pi
4. **AI Compass** 开源技术周报与工程架构专题索引：https://github.com/tingaicompass/AI-Compass
