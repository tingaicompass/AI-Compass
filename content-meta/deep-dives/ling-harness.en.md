# Ant Group's Ling-Harness Source Audit: Deterministic Guards & Compaction for Long-Horizon Agents

> **Summary**: Why do long-horizon coding agents degrade into repetition loops, forget original constraints after compaction, or prematurely declare victory? This code-level audit walks through Ant Group inclusionAI's open-source **Ling-Harness** (`commit de6a1495`, MIT), unpacking its 7 deterministic plugins, offline verification results, and 5 production caveats.

---

## 1. The Long-Horizon Engineering Ledger: Why Prompt Engineering Alone Breaks Down

For single-file helper functions or minor test edits, almost any frontier model paired with a thin terminal wrapper works well. Once a coding agent enters a real production monorepo—debugging concurrency defects across a dozen packages, iterating autonomously for hours, and crossing three or four context compactions—engineers repeatedly hit four failure modes:

1. **Single-turn streaming degradation and history poisoning**: Under deep context, models occasionally emit orphan closing thinking tags, collapse into repetitive token loops, or leak literal `<tool_call>` XML/markup into plain assistant text. Worse, "runaway reasoning" can exhaust `max_tokens` inside the thinking trace and emit an empty body. If the harness appends streamed chunks directly into `context.messages`, every subsequent turn conditions on its own corrupted output and spirals quickly.
2. **Cross-turn zero-information loops**: When stuck on an environment or compiler error, agents mechanically rerun the same `bash` command or re-read the same file every few seconds. Even when only timestamps change in stdout and net new information is zero, the loop burns through the entire token and wall-clock budget.
3. **Lossy compaction amnesia and tail-truncation blind spots**: Fixed token reserve thresholds starve output headroom on high-`maxTokens` models. More critically, truncating tool output to the first 2,000 characters drops the exact failure summary emitted at the bottom of `pytest`, `cargo test`, or `tsc` runs—leaving the agent blind to both the original architecture constraints and the latest failure trace.
4. **Tool semantic friction and self-certified completion**: Unbounded commands hanging indefinitely, lost `cd` working-directory state between shell invocations, treating `grep` exit code `1` (no matches) as a crash, vague edit-patch mismatches, and letting the authoring agent self-certify PASS all sabotage multi-hour autonomous runs.

On December 23, 2026, Ant Group's inclusionAI team open-sourced **Ling-Harness** (CLI `lingcode`, MIT license), cutting release `v1.0.0` the next day. On `2026-12-27`, we shallow-cloned `main` at commit `de6a1495` and audited the source tree and divergence documentation line by line.

First, set an honest baseline: at audit time the repository was four days old with **91 Stars / 12 Forks / 2 Open Issues**, and **no public SWE-bench Verified, Terminal-Bench, or per-plugin ablation scores**. It is too early to treat Ling-Harness as a turnkey production replacement, but as a **dense, readable blueprint for deterministic agent harness engineering**, nearly every module addresses a real operational pain point.

---

## 2. Architecture Boundaries & Supply-Chain Audit: Thin Delta Over Upstream `pi`

Auditing a forked open-source project starts by separating upstream foundations from actual downstream engineering. Checking `NOTICE`, `docs/lingcode-upstream.md`, and `docs/lingcode-divergence.md` confirms that Ling-Harness builds on `earendil-works/pi` (**129,911 Stars / 16,918 Forks**, baseline `v0.84.2` / `086c32e74`, MIT, retaining dual Mario Zechner 2025 and Ant Group 2026 copyright notices).

### 2.1 File-Level Divergence Ledger Across Eight Monorepo Packages

| Package Path | Upstream Files | Zero Runtime Change | Runtime Edits | Ant Additions | Deletions | Core Responsibility |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `packages/coding-agent` | 649 | **67% (436)** | 146 (+43 docs/config) | **208** | 24 | Product core: 7 built-in extensions under `extensions/lingcode/` (44 files), deterministic tool semantics in `src/core/`, and regression suites |
| `packages/agent` | 86 | **71% (61)** | 22 (+3) | 7 | 0 | Loop kernel: `agent-loop.ts` (+352/-59) buffered preview/commit/thinking-off fallback, `compact-guard-bridge.ts`, and `bash-utils.ts` |
| `packages/ai` | 327 | **87% (286)** | 38 (+3) | 12 | 0 | Multi-provider streaming adapters: adds `system-reminder.ts` mid-turn injection and offline `models.dev` catalog |
| `packages/tui` | 92 | **83% (76)** | 14 (+2) | 4 | 0 | Terminal UI: largely untouched beyond `.lingcode` identity and log naming |
| `packages/evals` | 19 | **68% (13)** | 2 (+2) | 2 | 2 | Evaluation harness renamed to `createLingcodeHarness` |
| `packages/telemetry` | 12 | **75% (9)** | 0 (+3) | 0 | 0 | Zero runtime code changes |
| `packages/session-backends` | 37 | **97% (36)** | 0 (+1) | 0 | 0 | SQLite session storage backend kept nearly verbatim |
| `packages/codemode` | — | — | — | 25 | — | Ported from upstream `8562bcf66`, retaining Node/Bun sandbox only (Cloudflare Worker/DO stripped) |

According to `docs/lingcode-divergence.md`, **67%–97%** of upstream files across all eight packages remain untouched at runtime. Combined with inline `// LingCode:` boundary comments and `scripts/check-lingcode-identity.mjs`, this discipline keeps upstream tracking viable while concentrating long-horizon reliability into **7 built-in plugins** governed by `packages/coding-agent/src/core/lingcode-extension-policy.ts` (`L3`, `L48-55`):

- **6 enabled by default**: `output-anomaly-guard`, `compact-guard`, `bg-shell`, `task`, `subagent`, `workflow-prompt`;
- **1 strictly opt-in**: `verification-v2`;
- Policy resolves via set algebra (`baseline ∪ add − disable`), and passing `--no-lingcode-extensions` cleanly reverts to vanilla `pi` behavior.

### 2.2 Release `v1.0.0` Packaging & Dependency Supply-Chain Hardening

Inspecting `.github/workflows/build-binaries.yml`, `scripts/build-binaries.sh`, and the `v1.0.0` release assets shows CI compiling 6 standalone binaries on `ubuntu-latest` with **Bun 1.4.4** and `--offline-model-data` (macOS/Linux/Windows × x64/arm64, **46.77–60.19 MB** each), alongside a **3.85 MB** offline source archive and `SHA256SUMS`. Shipping self-contained binaries removes Node.js installation friction, though the project intentionally publishes **no npm package and no built-in auto-updater** (upgrades require downloading a new release; Linux musl requires manual `--platform` builds with degraded clipboard support).

Supply-chain hygiene is unusually thorough for a young repository: `.npmrc` enforces `save-exact=true` and `min-release-age=2` (blocking npm packages published within the last 48 hours to shrink fresh-compromise windows); `npm run check` chains exact-pin verification (`check-pinned-deps.mjs`), lockfile registry allowlisting (`check-lockfile-registry.mjs`), and lifecycle-script allowlisting; `.github/workflows/security.yml` pins `gitleaks 8.28.0` by SHA-256 to scan the **entire Git history** for secrets; and the model catalog ships offline so builds and tests require zero external network calls.

---

## 3. Core Module 1: `output-anomaly-guard` Dual-Channel Commit & FNV-1a Repeat Breaker

Implemented across `packages/agent/src/agent-loop.ts` (`L555-700`) and `packages/coding-agent/extensions/lingcode/output-anomaly-guard/{handler.ts,parse.ts,repeat-guard.ts}`, this subsystem prevents both single-turn history corruption and cross-turn zero-progress loops.

### 3.1 Preview vs. Commit Channels: Inspect First, Discard on Degradation

Vanilla `pi` writes streamed assistant messages straight into `context.messages`. Ling-Harness splits `streamAssistantResponseBuffered` into two distinct paths:

1. **Provisional preview channel (`provisional: true`)**: Tokens stream to the TUI for responsive display without mutating canonical conversation history.
2. **Post-stream 7-class anomaly scan**: Once streaming finishes, `createOutputGuardHandler` (`handler.ts:L474-775`) runs seven deterministic checks—including `stripOrphanThinkClose` (`L166`), `sanitizeText` (`L201`), `detectToolCallLike` (`L283`), `detectPrematureStop` (`L304`), `detectUnitRun` (`L392`), and `detectMassiveRepetition` (`L404`).
3. **Discard and cache-busting resample**: When a turn fails validation and retry budget remains, the kernel emits `message_discard` to retract the preview and attaches an `x-resample: <n>` salt header so upstream proxies or inference caches do not replay the identical bad completion.

### 3.2 Deterministic Literal Tool Reconstruction & Single-Turn `thinkingOff` Fallback

Not every anomaly warrants an expensive resample. The handler applies two low-cost recovery tiers before burning retries:

- **Zero-retry tool call reconstruction**: When a model prints complete `<tool_call>...<arg_key>...</tool_call>` blocks into plain text, `parseLiteralToolCalls` (`parse.ts:L104`) deterministically parses and upgrades them into structured `toolCall` objects locally. Only malformed fragments trigger guided retry (budget `toollike: 2`, halting early and stripping fragments if two resamples share the same fingerprint).
- **Single-turn reasoning circuit breaker**: Every anomaly class has strict retry caps (`silent: 1`, `premature: 1`, `repetition: 1`, `length: 2`, `thinkingOnly: 1`, `lengthThinkingOff: 1`). If runaway reasoning exhausts `length` with an empty body across `lengthMax=2` attempts, the loop issues one request with `thinkingOff: true` while **stripping historical thinking blocks from the request copy** (preventing HTTP 400 rejections on strict third-party gateways). If that still fails, it commits a wire-safe `"(no content)"` placeholder.

```typescript
// Dual-channel preview, deterministic tool reconstruction, and thinkingOff fallback
// Abstracted from packages/agent/src/agent-loop.ts & output-anomaly-guard/handler.ts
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
      stripHistoryThinking: thinkingOff, // Avoid HTTP 400 on strict gateways
    });

    const verdict = evaluateOutputGuard(draft, budget);
    if (verdict.action === "commit" || verdict.action === "reconstruct_tools") {
      return commitToHistory(ctx, verdict.message);
    }

    emitEvent({ type: "message_discard", attempt }); // Retract bad preview before history write
    if (!budget.consume(verdict.reason)) {
      return commitToHistory(ctx, fallbackWireSafePlaceholder(draft));
    }
    attempt += 1;
    thinkingOff = Boolean(verdict.thinkingOff);
  }
}
```

### 3.3 `repeat-guard.ts`: Argument Folding + Dual FNV-1a Fingerprinting + 3-4-8 Escalation

Blocking cross-turn loops is tricky because rerunning `pytest tests/test_auth.py` while fixing failures is normal debugging. `repeat-guard.ts` monitors both `Bash` and read-only tools (`Read`/`grep`/`find`/`ls`) with a three-stage filter aimed strictly at **zero-information repetition**:

1. **Allowlisted command templating (`templateizeCommand`, `L147`)**: Folds volatile numeric flags into `#` (e.g., `sleep 5` -> `sleep #`) while **preserving quoted string literals and redirection structure** so commands targeting different files are not conflated.
2. **Volatile output normalization (`normalizeOutputForFingerprint`, `L319`)**: Strips timestamps, unit-suffixed durations (such as millisecond timings), and hex IDs containing `a-f`, while **deliberately preserving plain integers and version strings**—so `3 failed` turning into `1 failed` registers as real progress.
3. **Dual 32-bit FNV-1a full-output fingerprint (`outputFingerprint`, `L340`) & 3-4-8 ladder (`L364-432`, `L935-985`)**:
   - **3 consecutive identical fingerprints**: injects a `rule-a` steer reminder (complemented by run-wide cumulative `rule-b` at 8, independent `rule-c` budget escalation at 32/128, and `rule-timeout` at 2 timeouts).
   - **4th consecutive call (default)**: intercepts pre-execution and returns structured JSON `DUPLICATE_CALL_BLOCKED`.
   - **8 consecutive blocks**: sets `terminate: true`, escalating to a forced `ctx.abort()` on the next strike if batched tool calls delay termination.
   - **Progress reset**: clears the repeat window only after a successful `Edit` or `Write` mutation.

---

## 4. Core Module 2: `compact-guard` 7-Point Faithful Compaction & Output-Budget Coupling

Context compaction is the second major failure point for multi-hour coding runs. Upstream `pi` uses a fixed `16,384`-token reserve, keeps only the first 2,000 characters of tool output, rejects truncated summaries outright, and runs two requests on every split-turn compaction. Ling-Harness bridges seven upgrades through a process-wide `Symbol.for` singleton (`registerCompactGuardBridge`, `L90`) across `packages/agent/src/harness/compaction/` and `extensions/lingcode/compact-guard/`, transparently covering both the main session and plugin-free child `subagent` sessions:

| Compaction Touchpoint | Source Symbol | Upstream `pi` Behavior | Ling-Harness Deterministic Upgrade |
| --- | --- | --- | --- |
| **1. Dynamic reserve & output floor** | `deriveReserveTokens` (`compaction.ts:L167`), `outputRoomBelowFloor` (`L275`) | Fixed `16,384` reserve | Uses `min(maxTokens + 2048, 0.25 * window)` plus a `4,096`-token output floor, preventing 200K/32K models from stalling in 1K-output loops at 91.8% fill |
| **2. Cross-generation task anchors** | `applyPinnedAnchorsToSummary` (`anchors.ts:L73`) | Relies on summarizer memory | Pins initial user requirements (up to 8,000 chars / 4 items) unconditionally at the top inside `<pinned-user-instructions>` |
| **3. Semantic history over file lists** | `compact-guard/index.ts` | Tracks tool read/write paths only (misses shell redirects) | Preserves `## All User Messages` and `## Files and Code Sections` to faithfully retain intent and actual edits |
| **4. Head + tail tool retention** | `serializeToolResult` (`tool-results.ts:L25`) | Keeps first 2,000 chars only; loses trailing test failures | Retains **head 2,000 chars + tail 500 chars** (snapping back up to 200 chars to a line boundary) so both command headers and bottom `pytest`/compiler errors survive |
| **5. Thinking off during summarization** | `compact-guard` bridge | Inherits session reasoning mode | Disables thinking on compaction calls so summarization does not exhaust its own token budget |
| **6. Short-prefix single pass** | `compaction.ts` split-turn threshold | Always issues 2 requests on split turns | Collapses prefixes under **8,000 tokens** back to a single compaction call, halving compaction latency |
| **7. Truncated summary salvage** | `salvageTruncatedSummary` (`salvage.ts:L13`) | Fails outright on `length` truncation | Salvages any truncated summary with **>= 500 chars** of usable content by trimming the incomplete tail section; optionally injects transcript recovery pointers |

```python
# Deterministic reserve math and head+tail tool truncation
# Modeled directly on compaction.ts and compact-guard/tool-results.ts
def derive_reserve_tokens(context_window: int, max_output_tokens: int) -> int:
    return min(max_output_tokens + 2048, int(context_window * 0.25))


def needs_output_floor_compaction(used_tokens: int, context_window: int, floor: int = 4096) -> bool:
    return (context_window - used_tokens) < floor


def truncate_tool_output_head_tail(
    text: str, head: int = 2000, tail: int = 500, snap_limit: int = 200
) -> str:
    if len(text) <= head + tail:
        return text
    tail_start = len(text) - tail
    # Snap backward up to 200 chars to a newline boundary to avoid splitting the last error line
    newline_pos = text.rfind("\n", max(head, tail_start - snap_limit), tail_start)
    if newline_pos != -1:
        tail_start = newline_pos + 1
    omitted = tail_start - head
    return f"{text[:head]}\n... [omitted {omitted} chars] ...\n{text[tail_start:]}"
```

Even after five compaction cycles, the original user invariants and the latest compiler or test failure remain pinned in view without gambling on summarizer compliance.

---

## 5. Core Modules 3 & 4: Deterministic Tool Semantics, Background Projection & Zero-Trust Verifier

### 5.1 Tool-Layer Determinism (`bash.ts`, `shell-cwd.ts`, `edit-diff.ts`, `bg-shell`)

1. **Default timeout & POSIX signal mapping**: `bash-utils.ts:L14` sets `BASH_DEFAULT_TIMEOUT_MS` to **600,000 ms (10 minutes)** (replacing unbounded hangs), honoring explicit timeouts up to the Node 32-bit timer cap (900s recommended), while `resolveSignalExitCode` (`bash.ts:L80`) normalizes POSIX signal exits.
2. **Persistent `cwd` with workspace-root clamping**: On POSIX hosts, `createLocalBashOperations` (`bash.ts:L174-224`) runs `eval <quoted> && pwd -P > <tmpfile>`, feeding `ShellCwdTracker` (`shell-cwd.ts:L85-153`). Escaping the workspace subtree clamps back inside the root; deleted directories fall back cleanly (`original -> HOME -> tmpdir`).
3. **Six semantic exit-code commands**: `SEMANTIC_EXIT_CODES` (`bash-utils.ts:L153-160`) and `interpretExitCode` (`L240`) classify exit `1` from `grep`, `rg`, `find`, `diff`, `test`, and `[` as non-error semantic results (no match / diff found / false predicate), while build and test runners remain strictly non-zero-equals-failure.
4. **Bigram sliding-window edit hints**: `edit-diff.ts` tries exact matching followed by normalized fuzzy matching; on miss, `findClosestMatchHint` (`L314-345`) uses **Bigram sliding-window similarity** to return the nearest line number and actual indentation, cutting blind file rewrites.
5. **Background state projection & 256 MB log cap**: `bg-shell/index.ts` (max 32 concurrent jobs, 72h TTL) projects `done && !deliveredAt && !consumedAt` notifications at `turn_end` to eliminate `sleep`-polling loops, tracks detached `lingering` process groups, and caps per-job logs at `BG_MAX_LOG_BYTES = 256 MB` (`L113`).

### 5.2 Task DAG, Isolated `subagent`, and Read-Only `verification-v2`

- **`task` & `subagent`**: `tasks-store.ts:L131` runs DFS `detectCycle` over an in-memory dependency graph with 10-turn progress nudges and a soft warning when >=3 tasks complete without running tests. `subagent` spawns an in-process isolated session with `noExtensions: true` to block infinite recursion and emits a wrap-up steer at 60% of its timeout.
- **`verification-v2` (opt-in only)**: Located under `extensions/lingcode/verification-v2/{constants.ts,session.ts,validate.ts,submit-tool.ts,classify.ts,mutation.ts}`, this auditor adopts zero trust toward model claims:
  - **Stripped write tools**: `CHILD_BUILTIN_TOOL_NAMES` (`constants.ts:L103`) exposes only `Read`, `Bash`, and `SubmitReport`—completely removing `Write` and `Edit`.
  - **No PASS authority**: The child auditor only submits structured defect claims; deterministic host code `classifyReport` (`classify.ts:L133`) owns the final verdict.
  - **Mechanical anti-self-certification checks**: Every `quote` must appear verbatim in the original user request; every `authority` citation must lie outside the current `git diff` (blocking broken edits from citing themselves as proof); and `targeted_tests` rejects `|| true` exit-code masking.
  - **Three-tier witness replay & mutation snapshots**: Outer harness code re-executes reported witness commands in `witnessOutputMatches` (`submit-tool.ts:L313`, cache keyed by `headSha`) using three validation tiers (normalized substring -> >=50% substantive non-boilerplate line match -> semantic failure-count reconciliation). Dual git + manifest snapshots (`detectMutation`, `mutation.ts:L122`) bracket the audit and immediately fail with `VERIFIER_MUTATION` if workspace files change. Weak claims are downgraded to P2 advisories (`downgradeEvidence`, `validate.ts:L141`); only verified P0/P1 findings trigger a single repair turn.

### 5.3 Positioning Matrix: Vertical Determinism vs. Horizontal Worktree Parallelism

Comparing Ling-Harness against **Claude Code `/batch`** (introduced in Claude Code 2.1.63: decompose a repo-wide change into 5–30 independent units -> human approves plan -> spawn parallel `isolation: "worktree"` subagents that each open a PR) clarifies their complementary roles:

| Dimension | Upstream `pi` (`v0.84.2`) | Ant Group `Ling-Harness` (`v1.0.0`) | Claude Code `/batch` |
| --- | --- | --- | --- |
| **Primary Problem Solved** | Lightweight terminal coding base and extension ecosystem | **Vertical depth**: surviving multi-hour debugging and multiple compactions without looping, amnesia, or fake PASS | **Horizontal breadth**: mechanical repo-wide migrations (JS->TS, framework upgrades) |
| **Isolation & Control** | Basic agent loop + fixed-threshold compaction | Core loop hooks + 6 default / 1 opt-in deterministic plugins + in-process child sessions | Human-approved plan + isolated git worktrees and per-unit branches |
| **Key Trade-Off / Prerequisite** | No long-horizon guardrails or independent audit | **No built-in OS sandbox**; heavy verification adds substantial latency | Requires clean decomposition into 5–30 low-coupling units; not tailored for single-thread deep debugging |

---

## 6. Offline Verification Record & Five Candid Production Caveats

### 6.1 Local Offline Test Run (`2026-12-27`)

On an isolated shallow clone of commit `de6a1495` using Node `v26.14.0` (satisfying `>= 22.19.0`) with zero external network access:

- `node --test scripts/*.test.mjs`: **9 / 9 passed (267 ms)**, covering `bundled-tools.json` schema validation, invalid target rejection, offline mode checks, version-sync hygiene, and HTML report XSS escaping.
- `node scripts/check-pinned-deps.mjs`: passed (`exit 0`, all direct dependencies pinned).
- `node scripts/check-lingcode-identity.mjs`: passed (`lingcode identity guard: all invariants hold.`).
- `node scripts/check-lockfile-registry.mjs`: passed (`exit 0`).

**Explicit untested scope**: To avoid installing the full monorepo `node_modules` into the temporary audit sandbox, `npm install --ignore-scripts` was not executed; consequently, the **543 package-level Vitest test files** across all 8 packages (including 93 targeted regressions in `packages/coding-agent/test/suite/`) and `check-ts-relative-imports.mjs` were not run, and `rg`/`fd` were absent from `PATH` (which `./test.sh` skips automatically per the README).

### 6.2 Five Empirical Caveats Before Production Adoption

1. **No built-in OS permission sandbox (do not run bare on sensitive hosts)**: `README.zh-CN.md` explicitly notes that the framework provides no filesystem, process, network, or credential isolation and inherits the launching user's privileges. Even `verification-v2` retains `Bash`; its snapshot catches mutations *after* the fact rather than blocking exfiltration or key reads beforehand. Always wrap untrusted repos in Docker or a VM.
2. **Marketing copy vs. `workflow-prompt` implementation gap**: The README describes turning explore->reproduce->fix->verify into contracts rather than prompt wishes. In source, `workflow-prompt/index.ts` (`L32-55`) and `context.ts` (`L164`) append static 9-step instructions plus a startup-only git/env snapshot (which does not refresh after `cd` or file edits). Actual code-enforced contracts live in `task` cycle detection and opt-in `verification-v2`.
3. **Active source bug (Open Issue #18) and heuristic edge cases**: At `de6a1495`, `bash.ts:L712-727` maps `test`/`[` exit `1` to a non-error semantic note written only to UI-facing `details.returnCodeInterpretation`, while the model-visible `content` for silent exit `0` and exit `1` is identical (`(Bash completed with no output)`)—making `test -f artifact` indistinguishable to the model (fix in flight via PR #19). Additionally, `repeat-guard.ts:L1011-1015` resets the repeat window on *any* successful `Edit`/`Write` (including writing scratch files in `/tmp`); `bash.ts:L201` disables `eval + pwd -P` persistence on Windows; and `bg-shell` silently falls back to foreground execution over custom remote SSH ops.
4. **Heavy verification wall-clock cost and event-loop blocking**: `verification-v2` carries a 45-minute (`2,700s`) per-audit timeout and `5,400s` default user-run budget—worst-case **8,100s (2.25 hours)** per source comments. Worse, `submit-tool.ts:L42,L81` uses synchronous **`spawnSync`** to replay witness and targeted tests, blocking the Node event loop until replay finishes. Never enable it by default for routine 5-minute fixes.
5. **Very early maturity and missing benchmark baselines**: At 4 days old (91 Stars) with zero public SWE-bench or ablation numbers, no npm distribution, ongoing 3-way merge maintenance against upstream `pi`, and an Ant Group CLA for contributors, conservative teams should benchmark on internal task suites rather than switching wholesale.

---

## 7. Four Portable Contracts for In-House Agent Harnesses

Stripping away early-release hype, Ling-Harness's real value is distilling long-horizon coding reliability into four concrete contracts any platform team can adopt independently:

- **Buffered dual-channel commit**: Stream provisional previews to users, gate canonical history behind deterministic anomaly checks, reconstruct literal tool frames locally, and isolate runaway reasoning with single-turn `thinkingOff`.
- **Zero-information loop breaking**: Template volatile command arguments, strip timestamps while preserving numeric counters, hash full outputs with dual FNV-1a, and escalate on a strict 3-steer / 4-block / 8-abort ladder.
- **Faithful compaction**: Couple reserve tokens to model output limits with a `4,096`-token floor, pin original user requirements across generations, and keep head 2,000 + tail 500 characters of tool output.
- **Externalized evidence verification**: Strip write tools from auditors, revoke model PASS authority, require citations outside the diff, replay witness commands in host code with mutation snapshots—and always enforce OS/container sandboxing outside the harness.

---

## Primary References

1. Ant Group inclusionAI `inclusionAI/Ling-Harness` repository (MIT, commit `de6a1495`, including `docs/lingcode-divergence.md` and built-in plugins): https://github.com/inclusionAI/Ling-Harness
2. `inclusionAI/Ling-Harness` Release `v1.0.0` (Bun 1.4.4 6-target binaries and `SHA256SUMS`): https://github.com/inclusionAI/Ling-Harness/releases/tag/v1.0.0
3. Upstream base repository `earendil-works/pi` (`v0.84.2` baseline): https://github.com/earendil-works/pi
4. `inclusionAI/Ling-Harness` Open Issue #18 (`test`/`[` silent exit-code visibility): https://github.com/inclusionAI/Ling-Harness/issues/18
5. **AI Compass** Open-Source Weekly Frontier Digests & Engineering Architecture Index: https://github.com/tingaicompass/AI-Compass
