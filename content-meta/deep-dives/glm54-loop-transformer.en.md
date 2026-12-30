# Inside GLM-5.4's 754B Loop Transformer: Damp Gates, Dual-Bank KV & 780GB Reality

> **Summary**: How does a 754B model run its middle 28 layers twice without blowing up residual norms or doubling 1M-context KV cache memory? Grounded in Z.ai's official blog, `config.json`, vLLM Serving Recipe, and SGLang Cookbook measurements, this teardown unpacks GLM-5.4's Damp Gate math, Two-Bank Sparse MLA, 30B vs. 754B benchmark evidence, and its 780.24 GB deployment ledger.

---

## 1. Inflection Point at the Parameter Wall: Two Simultaneous Pivots to Looped Depth

For three years, frontier model scaling relied on two reliable levers: expanding dense or MoE parameter counts to trade HBM capacity for static knowledge, or lengthening explicit Chain-of-Thought (CoT) traces to trade autoregressive output tokens for test-time compute.

By December 2026, both levers hit steep physical and economic walls. Horizontal parameter scaling collides with HBM capacity and interconnect bandwidth—even at 8-bit weights, trillion-parameter MoEs strain single-node serving. Meanwhile, pushing every intermediate reasoning step into explicit CoT forces a full weight-and-KV memory pass per generated token, stretching end-to-end latency to tens of seconds and linearly inflating output-token bills.

Within 24 hours on December 23–24, 2026, two major labs signaled an aligned architectural shift:

- **Open-weight empirical release**: On December 23, Z.ai open-sourced **GLM-5.4** on Hugging Face (`zai-org/GLM-5.4`, reaching 1,002 Likes and 11,852 downloads by December 27) at **754B** total parameters. Z.ai claims its intelligence ceiling rivals **2T–3T** non-looped models and documents three targeted engineering changes built on the GLM-5 backbone.
- **Closed-weight directional corroboration**: One day later (December 24), Elon Musk confirmed that xAI dropped its planned 1.7T unlooped Grok 4.8 in favor of a **1.8T looped model** currently scaling RL ahead of a post-Christmas beta, while training on a **3.6T looped model** had already started (~20 days to completion).

Draw a strict evidence boundary here: xAI has disclosed no loop count, layer layout, or public benchmark scores for its 1.8T/3.6T models, so it serves strictly as directional corroboration. The only first-hand artifact inference engineers can inspect byte by byte is **GLM-5.4**.

Before diving into internals, anchor three widely debated specifications against `docs.z.ai`, `zai-org/GLM-5.4/config.json`, and the SGLang Cookbook:

1. **Native 1M context is double-verified**: Developer docs specify `Context Length: 1M` and `Max Output: 128K`; `config.json` sets `max_position_embeddings = 1,048,576`; SGLang's Cookbook verifies a `991,232`-token 3-needle recall pass on Blackwell clusters.
2. **Native image & video input are verified; native audio is excluded**: Official docs list `Video / Image / Text / File` input and `Text` output. `config.json` includes a full **24-layer `glm_loop_vision` encoder** (`hidden=1024 -> 6144`, resolution `448`, `patch_size=14`, `spatial_merge_size=2`, `temporal_patch_size=2`, `[8, 12, 12]` MRoPE), and SGLang Cookbook §3.3 demonstrates image and MP4 inference. Although `chat_template.jinja` contains an `emit_audio()` macro, `config.json` has **no `audio_config`** and official docs omit audio—do not assume native audio support.
3. **754B public benchmark transparency gap**: As of December 27, Z.ai has **not** published a raw public benchmark table (no official SWE-bench, LiveCodeBench, or HLE scores) for the 754B flagship—only a **30B iso-parameter 5-benchmark ablation table** and an **undisclosed-size 754B pairwise win-rate chart**. This analysis keeps 30B causal ablations, 754B relative win rates, and engine accuracy smoke tests strictly separated.

---

## 2. Byte-Level `config.json` Breakdown: 78 Physical Layers to 106 Effective Layers

Parsing `zai-org/GLM-5.4/config.json` removes any mystery around the topology. GLM-5.4 evolves directly from the February 2026 78-layer GLM-5 backbone (744B parameters, Multi-head Latent Attention plus DeepSeek Sparse Attention) without adding a single backbone layer, partitioning the 78 physical layers into three stages:

| Network Stage | Physical Layers (1-indexed) | Physical Count | Passes | Effective Layers | MLP & Expert Routing | DSA Sparse Indexer Layout (`config.json`) |
| --- | :---: | :---: | :---: | :---: | --- | --- |
| **Vision Encoder** | ViT 0–23 | 24 ViT | 1 | — | 24-layer `glm_loop_vision` + MLP projector | `H=1024 -> 6144`, spatiotemporal image/video merge |
| **Prelude** | L1–L26 | **26** | 1 | **26** | L1–L3 Dense (`I=12,288`); L4–L26 MoE (256-choose-8 + 1 shared, `I=2,048`) | L1–L2 independent `full` (2); L3–L26 in 6 groups of `1 full + 3 shared` (6 `full` + 18 `shared`) |
| **Loop Pass 1** | L27–L54 | **28** | Pass 1 | **28** | Full MoE (256-choose-8 + 1 shared) | 7 groups of `1 full + 3 shared` (7 `full` + 21 `shared`); populates global KV latent & Top-2048 indices |
| **Damp Gate 1** | After Pass 1 | — | — | — | Per-token progressive gate | `x_1 = x_0 + beta_1 * (h_1 - x_0)` |
| **Loop Pass 2** | L27–L54 (shared weights) | **0 (reused)** | Pass 2 | **28** | Reuses exact L27–L54 MoE weights | **Zero Indexers across all 28 layers**; Two-Bank Sparse MLA (Pass-1 global Top-2048 + Pass-2 **128-token local SWA**) |
| **Damp Gate 2** | After Pass 2 | — | — | — | Per-token progressive gate | `x_2 = x_1 + beta_2 * (h_2 - x_1)` |
| **Coda** | L55–L78 | **24** | 1 | **24** | Full MoE (256-choose-8 + 1 shared) | 6 groups of `1 full + 3 shared` (6 `full` + 18 `shared`) |
| **Built-in MTP Layer** | Physical slot 79 | **+1** | Speculative | — | 1-layer NextN MTP (`num_nextn_predict_layers=1`) | `index_share_for_mtp_iteration=true` (reuses sparse index) |
| **Total** | — | **78 backbone (+1 MTP)** | — | **106 effective** | 3 Dense + 75 MoE | **21 `full` + 57 `shared`** across all 78 layers; Pass 2 adds 0 indexers |

This mapping settles a widespread community confusion: **are active parameters 32B, 42B, or 56B?**

Cross-checking `config.json` (`hidden_size=6144`, `vocab_size=154880`, `kv_lora_rank=512`, `q_lora_rank=2048`, `n_routed_experts=256`, `num_experts_per_tok=8`, `n_shared_experts=1`) with SGLang's Cookbook yields exact numbers:

- **Total disk parameters (~754B)**: 78-layer decoder backbone (~743.1B / ~744B) + 1 NextN MTP layer (~9.9B) + 24-layer ViT (~0.48B) = **~753.5–754B**.
- **Single-pass physical active (~42B; config arithmetic ~40.9B)**: One pass through the 78 physical layers activates ~40.9B–42B routed + shared parameters. (An occasional `~32B` figure on the vLLM overview page does not match the config arithmetic and should not be used for sizing.)
- **Effective compute active (~56B; config arithmetic ~55.1B)**: Because every generated token runs the middle 28 layers twice (106 effective layers), **effective per-token forward FLOPs correspond to ~56B active parameters**.

That distinction matters for capacity planning: looping saves **resident HBM weight footprint** (storing 106 unique layers would exceed 1.1T parameters), **not per-token compute**. Unrolling 78 layers to 106 raises per-token compute depth by roughly **35%** (`106 / 78 ≈ 1.359`, active ratio `56 / 42 ≈ 1.333`). Teams expecting "free intelligence" will get surprised by time-per-output-token (TPOT) regressions.

---

## 3. Solving the 750B Scaling Bottlenecks: Three Targeted Engineering Fixes

Weight-shared looped Transformers date back to Universal Transformers (2018), yet scaling them to 750B production weights took four pragmatic, tightly scoped engineering decisions.

### 3.1 Continued Training Over a Mature Backbone Beats From-Scratch Pretraining

Z.ai's blog reports an important negative result: **at iso-compute, training a looped model from random initialization still trails an unshared baseline.**

Early in pretraining, shallow lexical layers, mid-level syntax layers, and deep semantic layers have not yet differentiated; tying the middle block prematurely constrains representation specialization. GLM-5.4 sidesteps this by starting from the 78-layer **GLM-5** checkpoint (pretrained on 28.5T tokens), wrapping L27–L54 into a two-pass loop, and continuing training with roughly **+10% additional compute** (measured in the 30B controlled ablation). Before committing to 750B, Z.ai validated scaling correctness monotonically across `1B -> 4B -> 30B -> 750B`.

### 3.2 Damp Gate (Gated Progressive Updates): Preventing Residual Norm Explosion

Feeding the raw output `h_1` of a single-pass 28-layer block straight back into the same weights destabilizes the residual stream: downstream Coda layers (L55–L78) expect single-pass activation statistics, so naive double accumulation explodes activation norms and destroys pretrained alignment.

Z.ai inserts a per-token **Damp Gate** at the exit of each loop pass:

```text
beta_k = sigmoid(Linear(RMSNorm(x_{k-1})))
x_k    = x_{k-1} + beta_k * (h_k - x_{k-1})
```

Mathematically, this is a convex interpolation between the incoming state `x_{k-1}` and the block output `h_k`. Near `beta_k -> 0`, the update collapses toward identity, anchoring early continued training inside the pretrained manifold.

Post-training gate histograms reveal two emergent behaviors:

1. **Pass specialization**: Pass-1 gates (`beta_1`) stay conservative to align global context while capping activation norms; Pass-2 gates (`beta_2`) open wide for substantive semantic refinement.
2. **Difficulty-adaptive step size**: Routine, low-entropy tokens keep `beta_1` small, while hard tokens—logical pivots, mathematical steps, cross-file code dependencies—automatically raise `beta_1` to extract deeper progressive computation across both passes.

### 3.3 Two-Bank Sparse MLA: Keeping 1M-Context Loop KV Overhead Under 0.013%

A naive two-pass loop over 1M tokens would double KV cache memory across all 28 looped layers. Conversely, freezing Pass-1 KV with zero Pass-2 state prevents adjacent newly generated tokens from attending to refined Pass-2 representations.

GLM-5.4 introduces **Hybrid KV Cache (Two-Bank Sparse MLA)**:

- **Bank 1 (shared global sparse KV)**: Pass 1 computes standard low-rank KV latents (`kv_lora_rank=512`) and selects up to `index_topk = 2048` global history tokens. Pass 2 **reuses Bank 1 read-only** at zero extra global KV cost.
- **Bank 2 (128-token dedicated local sliding window)**: Configured via `"loop_swa_window": 128`, Pass 2 maintains a fixed 128-token sliding window solely for freshly refined local states.
- **Joint single Softmax with allowed overlap**: Pass-2 attention concatenates Bank 1 (Top-2048 global) and Bank 2 (128 local) into one shared Softmax denominator, deliberately allowing overlapping positions so attention heads can weigh coarse Pass-1 global context against refined Pass-2 local states.

At `1,048,576` tokens, the extra KV cache for the second 28-layer pass shrinks from 1M slots to **128 slots**—under **0.013%** of full context length.

### 3.4 Sparse Attention Index Reuse: Zero Pass-2 Indexers

In DeepSeek Sparse Attention (DSA), selecting Top-2048 keys per layer uses a lightweight Lightning Indexer. `config.json` minimizes indexer overhead aggressively:

1. **1:3 physical sharing**: Beyond independent indexers on L1–L2, layers L3–L78 group into `1 full + 3 shared`, leaving only **21 full indexers** across 78 layers (57 shared).
2. **Zero indexers on Pass 2**: All 28 Pass-2 layers reuse Pass-1's sparse indices directly, and `index_share_for_mtp_iteration: true` extends index reuse to the built-in MTP speculative layer—eliminating second-pass retrieval overhead with negligible accuracy delta per Z.ai's ablations.

---

## 4. Separating Three Tiers of Benchmark Evidence & the "Marathon-Thinking" Tension

Mixing causal ablations, uncalibrated win rates, and deployment smoke tests invalidates model evaluations. Keep GLM-5.4's published evidence in three distinct buckets.

### 4.1 Tier A: Official 30B Iso-Parameter Controlled Ablations (Strongest Causal Evidence)

Z.ai's blog compares a 30B looped model against an identical-parameter unlooped 30B baseline (200K context SFT + Thinking, ~+10% training compute):

| Benchmark | Domain | 30B Unlooped Baseline | 30B + 2-Pass Loop | Net Gain | Output Length Delta |
| --- | --- | :---: | :---: | :---: | :---: |
| **AIME25** | Competition math | 19.17 | **30.42** | **+11.3** | -635 tokens (**-2.0%**) |
| **GPQA-Diamond** | Graduate science reasoning | 47.58 | **56.26** | **+8.7** | -2,473 tokens (**-11.7%**) |
| **AA-LCR** | Long-context reasoning | 40.33 | **47.67** | **+7.3** | -539 tokens (**-9.7%**) |
| **MMLU-Pro** | Broad knowledge & reasoning | 71.65 | **75.05** | **+3.4** | -863 tokens (**-14.9%**) |
| **IFBench** | Complex instruction following | 50.20 | **53.47** | **+3.3** | -763 tokens (**-13.0%**) |

Two clear takeaways emerge:

- **Gains concentrate in multi-step reasoning**: Competition math (+11.3), graduate science (+8.7), and long-context reasoning (+7.3) outpace factual recall (+3.4). Looping does not synthesize new static knowledge; it deepens multi-step state evolution inside a single forward pass.
- **Implicit depth compresses explicit CoT**: Every benchmark posts higher accuracy with **2%–14.9% shorter outputs** (2,473 fewer tokens on GPQA-Diamond), shifting part of explicit scratchpad reasoning into the 106-layer latent trajectory.

### 4.2 Tier B: 754B Official Pairwise Win Rates (Transparency Boundary)

Z.ai's docs publish internal pairwise win rates for the 754B flagship without disclosing dataset size, task mix, or judge rubric:

| Pairwise Matchup (Z.ai Docs) | GLM-5.4 Win | Tie | Loss | Net Margin |
| --- | :---: | :---: | :---: | :---: |
| **GLM-5.4 vs. GLM-5.3** | **51.1%** | 25.7% | 23.1% | +28.0 pp |
| **GLM-5.4 vs. Kimi K3.1 Pro** | **41.8%** | 26.9% | 31.3% | +10.5 pp |
| **GLM-5.4 vs. DeepSeek-V4.1-Flash-1017** | **36.6%** | 30.2% | 33.2% | +3.4 pp |

The generational jump over GLM-5.3 (+28 pp) is substantial, whereas the +3.4 pp edge over DeepSeek-V4.1-Flash-1017 is narrow—and still awaits independent, reproducible raw benchmark tables.

### 4.3 Tier C: Serving Smoke Tests & the Mandatory "Marathon-Thinking" Trap

vLLM and SGLang publish accuracy smoke checks strictly to validate quantized kernels (not general capability rankings):

- **SGLang Cookbook**: Zhenwu M890 MXFP4-FP8 hits **97.42%** on full GSM8K (1,319 items, 100% natural stop) and **30/30** on AIME 2025; Zhenwu 810E W8A8 INT8 hits **97.57%** on full GSM8K.
- **vLLM Recipe**: On 512-token-capped GSM8K, 2×GB200 MXFP8 scores **94.5%** vs. 1×GB200 NVFP4 **93.3%** (**93.6%** with MTP enabled, average acceptance length **3.4**); 8×H200 on the first 200 GSM8K items scores **98.5%** (BF16 KV) and **98.0%** (FP8 KV), with 3/3 pass on 173K needle-in-a-haystack.

Crucially, **why did the 30B SFT ablation shorten outputs while Z.ai admits the 754B flagship can fall into "marathon thinking"?** Long-horizon agentic RL trains aggressive self-verification, and both `docs.z.ai` and SGLang confirm that **GLM-5.4 enforces `thinking.type="enabled"` (ignoring `enable_thinking=False` in `chat_template.jinja`) with default `reasoning_effort="max"`**. Without explicit `reasoning_effort` downgrading, `max_tokens` caps, and gateway timeouts, routine edits can spiral into runaway reasoning at `$4.4 / 1M` output tokens.

---

## 5. Runnable Verification Script & Production Gateway Guardrails

### 5.1 Local `config.json` Topology & Overhead Auditor (Python)

```python
#!/usr/bin/env python3
"""Verify GLM-5.4 config.json physical layers, 106 effective depth, indexers, and modalities."""

from __future__ import annotations

import json
import pathlib
import sys


def inspect_glm54_config(config_path: pathlib.Path) -> dict[str, object]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config", cfg)

    num_layers = int(text_cfg.get("num_hidden_layers", 78))
    prelude = int(text_cfg.get("loop_prelude_layers", 26))
    loop_layers = int(text_cfg.get("loop_middle_layers", 28))
    loop_cycles = int(text_cfg.get("loop_cycles", 2))
    coda = num_layers - prelude - loop_layers
    effective_layers = prelude + loop_layers * loop_cycles + coda

    swa_window = int(text_cfg.get("loop_swa_window", 128))
    max_ctx = int(text_cfg.get("max_position_embeddings", 1048576))
    indexer_types = text_cfg.get("indexer_types") or []
    full_idx = sum(1 for item in indexer_types if item == "full")
    shared_idx = sum(1 for item in indexer_types if item == "shared")

    vision_cfg = cfg.get("vision_config") or {}
    has_audio = "audio_config" in cfg and bool(cfg["audio_config"])

    return {
        "physical_layers": num_layers,
        "effective_compute_layers": effective_layers,
        "compute_depth_overhead_ratio": round(effective_layers / num_layers, 3),
        "topology": f"{prelude} Prelude + {loop_layers} Loop x{loop_cycles} + {coda} Coda",
        "loop_swa_window_tokens": swa_window,
        "kv_increment_vs_max_ctx_pct": round(swa_window / max_ctx * 100.0, 5),
        "max_context_tokens": max_ctx,
        "indexer_full_vs_shared": f"{full_idx} full + {shared_idx} shared (Pass 2 = 0)",
        "vision_layers": vision_cfg.get("depth") or vision_cfg.get("num_hidden_layers"),
        "audio_config_present": has_audio,
    }


if __name__ == "__main__":
    target = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("config.json")
    print(json.dumps(inspect_glm54_config(target), indent=2))
```

### 5.2 Production LLM Gateway Budget & Thinking-Tier Policy

```yaml
# Production gateway policy mitigating mandatory thinking and marathon-thinking tail latency
glm54_gateway_policy:
  # Route short QA, classification, and extraction to a lightweight non-looped model
  fast_non_loop_fallback:
    model: "glm-5.3-flash"
    trigger_intents: ["short_qa", "json_extract", "realtime_chat"]
  # Standard edits: downgrade reasoning_effort explicitly to protect $4.4/1M output spend
  standard_coding:
    model: "glm-5.4"
    thinking:
      type: "enabled"          # disabled is ignored upstream; do not rely on enable_thinking=false
      reasoning_effort: "low"  # reserve max strictly for hard multi-step tasks
    max_tokens: 4096
    request_timeout_sec: 90
  # Deep refactoring / mathematical proofs: stabilize prefix for $0.26/1M cache hits vs $1.4/1M uncached
  deep_reasoning:
    model: "glm-5.4"
    thinking:
      type: "enabled"
      reasoning_effort: "high"
    max_tokens: 16384
    request_timeout_sec: 240
    prompt_cache_prefix_stable: true
```

---

## 6. Self-Hosting Hardware Ledger & the `$1B` MaaS License Clause

Inspecting Hugging Face shard sizes alongside vLLM and SGLang cluster measurements explains why most engineering organizations should consume the API rather than self-host today.

### 6.1 Weight Footprints & Minimum Verified Hardware (`2026-12-27`)

| Checkpoint / Repo | Precision | Shards & Disk Footprint | Minimum Verified Hardware (vLLM / SGLang) | Operational Bottlenecks |
| --- | --- | :---: | --- | --- |
| `zai-org/GLM-5.4` | **MXFP8** (893 layers kept BF16) | 282 shards · **780.24 GB** (726.65 GiB) | 1×4-GPU **GB300** / 2×4-GPU **GB200** / 1×8-GPU **B300** / 8×**MI350X** | **Overflows a single 4×GB200 (768 GB)**; 2-node TP8 cold load + compile takes **~24 min** (`VLLM_ENGINE_READY_TIMEOUT_S=3600` required) |
| `zai-org/GLM-5.4-BF16` | **BF16** | 282 shards · **1,507.98 GB** (1,404.42 GiB) | Multi-node research clusters | Re-quantization and research fine-tuning only |
| `zai-org/GLM-5.4-FP8` | **Block-128 FP8** | 142 shards · **756.95 GB** (704.96 GiB) | 1×8-GPU **H200** (1,128 GB) / 2×8-GPU H100 / TPU7x | SGLang caps single 8×H200 effective context at **~256K–320K** (340,544 FP8 KV slots/GPU); **cannot serve full 1M** |
| `Inferact` / `RadixArk` | **NVFP4** (routed experts FP4) | ~**434–441 GB** | Fits on 1×4-GPU **GB200** | 93.3% vs. 94.5% MXFP8 on 512-token GSM8K; slight accuracy trade-off for single-node density |

### 6.2 Measured Throughput, Preview-Stack Debt & API Economics

1. **8×H200 BF16 KV vs. FP8 KV trade-off**: On 8×H200 TP8 (`GLM-5.4-FP8`), vLLM with default BF16 KV leaves **335K** total KV slots (64 concurrent 1K/1K requests yield **1,386 tok/s** aggregate output, `44.5 ms` median TPOT, `1.75 s` mean TTFT). Switching to FP8 KV expands capacity to **568K** slots, but throughput drops to **1,197 tok/s** and mean TTFT more than doubles to **3.76 s**.
2. **Full 1M context requires Blackwell plus persistent JIT caching**: On SGLang RULER2 `991,232`-token 3-needle runs with warm JIT cache, TTFT measures **`46.93 s`** (`2×4 GB300`), **`49.05 s`** (`8×B300`), and **`59.96 s`** (`4×GB300`). Without persistent JIT mounts, the first >512K request stalls on live DeepGEMM compilation, and cold FlashInfer autotuning adds 5–8 minutes. Disaggregated `4P+4D` on B300/GB300 brings P50 TPOT down to **`2.04 ms`**.
3. **Preview-only inference stack**: As of December 27, neither vLLM nor SGLang ships `glm_loop` in a stable release; both require dedicated preview containers (`vllm/vllm-openai:glm54` or `lmsysorg/sglang:glm-5.4`) and `Transformers >= 5.26.0 / 5.28.0`. Enabling MTP on dual GB200 requires clamping `--max-num-seqs 16` to avoid OOM.
4. **API pricing & `$1B` MaaS compliance boundary**: Official API rates are **$1.4 / 1M input ($0.26 cached) and $4.4 / 1M output** (matching GLM-5.3, ~37.5%–40% above GLM-5), serving up to `200 tok/s` off-peak and `70–80 tok/s` at peak (GLM Coding Plan weekly quota is `1.5x` GLM-5.3). The `GLM-5.4 License` permits free commercial use, fine-tuning, and distribution, **except Clause 2**: licensees or affiliates operating a Model-as-a-Service (MaaS) business with **>$1B trailing-12-month revenue** must pass a Z.AI safety review before commercial deployment (embedding the model inside an end-user application feature or pure pass-through proxying is excluded from MaaS).

---

## 7. Four Engineering Caveats to Put First in Architecture Reviews

1. **Fixed parameters do not mean free inference compute**: Expanding 78 physical layers to 106 effective layers raises active compute from ~42B to ~56B (+~35%) and increases kernel-launch fragmentation. Skip looped architectures for low-latency chat, routing, or simple extraction.
2. **Mandatory thinking + marathon-thinking tail risk**: Ignoring `enable_thinking=False` with default `reasoning_effort="max"` creates severe latency and cost blowups unless guarded by explicit effort routing, `max_tokens`, and gateway timeouts.
3. **Missing 754B raw public benchmarks**: Treat "rivals 2T–3T models" as an unverified vendor claim until public reproducible benchmark tables land; validate on your own repositories via shadow traffic first.
4. **Steep self-hosting floor & preview software debt**: 780.24 GB overflows single 4×GB200, 8×H200 tops out around 256K–320K context, cold compile takes ~24 minutes, serving requires preview images, and hyperscalers face the `$1B` MaaS clause. Default to API consumption until stable engine releases and NVFP4 accuracy audits mature.

---

## Primary References

1. Z.ai Official Blog — *GLM-5.4: Toward Generalized Coding with Our First Loop Transformer* (2026-11-23 / open-weight release 2026-12-23): https://z.ai/blog/glm-5.4
2. Z.ai Developer Docs — *GLM-5.4 Model Guide & Official Pricing*: https://docs.z.ai/guides/llm/glm-5.4
3. Hugging Face — `zai-org/GLM-5.4` (MXFP8 weights, `config.json`, `LICENSE`): https://huggingface.co/zai-org/GLM-5.4
4. vLLM Official Serving Recipe — `zai-org/GLM-5.4`: https://recipes.vllm.ai/zai-org/GLM-5.4
5. SGLang Official Cookbook — `GLM-5.4` (81 Hardware Recipes): https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4
6. **AI Compass** Open-Source Weekly Frontier Digests & LLM Architecture Index: https://github.com/tingaicompass/AI-Compass
