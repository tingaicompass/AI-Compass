# Agentic RAG 生产级工程实战指南：从混合检索、重排评测到可控编排边界

**核心结论**：把普通 Naive RAG 升级为 Agentic RAG，核心不是给模型套一个无限循环的 ReAct 外壳，而是用**「确定性检索基座（混合召回 + RRF + 交叉编码器精排）+ 有界代理决策环（意图路由、查询改写、证据充分性校验与早停熔断）」**解决多跳推理、低召回纠偏与复杂过滤问题。在生产线上，凡是单轮混合检索 + 精排就能满足 90%+ 召回的查询，应走确定性快速路径；仅当证据评分不足或任务需要跨源分解时，才进入上限 2–3 跳的 Agentic 检索循环。

---

## 1. 为什么 Naive RAG 在生产环境中必然撞墙？

典型 Naive RAG 的链路是「固定分块 → 单路稠密向量 Top-K → 拼接 Prompt → 一次生成」。这套原型在 Demo 阶段跑得很快，但进入企业知识库、技术文档和客服工单等真实生产场景后，通常会暴露四类结构性短板：

1. **词汇精确匹配失效**：报错码（如 `ERR_CONNECTION_REFUSED`）、接口参数名、型号编号、合同条款号在稠密向量空间中容易被语义近似词稀释，单路 Dense 检索极易漏召回。
2. **多跳与对比型问题断裂**：例如「对比框架 A 与框架 B 在 100 万向量过滤查询下的内存开销，并结合我们内部的 SLA 给出建议」，单次原始问句无法同时覆盖两个实体的文档块与内部 SLA 规范。
3. **固定 Top-K 噪声污染（Lost in the Middle）**：召回 15–20 段未精排的文本直接塞进上下文，低相关片段不仅拉高 TTFT 与 Token 账单，还会稀释注意力导致模型编造或忽略关键数字。
4. **缺少证据门控与拒答机制**：检索结果为空或与问题无关时，Naive RAG 依然强行生成「看似流畅实则幻觉」的回答，缺乏「改写重查 → 仍无证据则显式拒答」的闭环。

---

## 2. 生产级 Agentic RAG 架构全链路

生产可落地的 Agentic RAG 必须坚持**「默认走确定性快路径，按需触发有界代理循环」**的分层架构：

```text
用户查询 (Query + Tenant ACL Context)
  │
  ▼
[1. 意图路由与查询改写 Router / Query Planner]
  ├── 简单事实/单跳查询 ──▶ 直接进入单轮混合检索快路径（1 跳，低延迟）
  ├── 多跳/对比/聚合查询 ──▶ 拆解为 2–3 个并行子查询（Sub-queries）
  └── 强过滤/结构化查询 ──▶ 抽取元数据过滤条件（时间范围、版本号、租户权限）
  │
  ▼
[2. 权限前置过滤 + 双路混合召回 Hybrid Recall (Pre-filtered)]
  ├── 稠密向量检索 (Dense ANN, Top-50)
  └── 稀疏/词法检索 (BM25 / SPLADE, Top-50)
  │
  ▼
[3. 倒数排名融合 RRF + 交叉编码器精排 Cross-Encoder Rerank]
  └── 压缩至 Top-5~8 高置信证据块（附文档 ID、页码/行号、版本时间戳）
  │
  ▼
[4. 证据充分性校验 Evidence Grader (有界循环门控)]
  ├── 证据充分 (score >= threshold) ──▶ 进入 [5. 带引用生成 + 忠实度校验]
  ├── 证据不足且 hop < MAX_HOPS (<= 2) ──▶ 查询改写 / 放宽过滤 / 切换数据源重查
  └── 达到预算上限仍无可靠证据 ──▶ 触发结构化拒答（说明已检索范围与缺失信息）
  │
  ▼
[5. 严格溯源生成 Grounded Synthesis]
  └── 强制句级引用标注 [doc_id#chunk] + 可选轻量 NLI 幻觉复核 + 全链路 Trace 落盘
```

### 关键架构设计原则

- **ACL 权限必须前置过滤（Pre-filtering）**：租户隔离、部门权限与密级标签必须在向量/倒排索引检索阶段下推过滤，严禁先召回全局 Top-50 再在应用层后置过滤（否则会导致有效召回骤降至 0 条甚至通过侧信道泄露信息）。
- **分块策略与上下文还原解耦**：索引时采用小粒度（如 256–400 tokens，保留标题层级路径作为前缀），精排命中后向父节点扩展（Small-to-Big / Parent Document Retrieval），兼顾检索精度与生成所需的完整上下文。
- **元数据索引与文档版本化**：技术文档与政策库必须写入 `effective_date`、`doc_version` 与 `is_deprecated`，避免历史废弃文档凭更高语义相似度盖过最新版规范。

---

## 3. 混合检索、重排与 Agentic 编排评测对照表

以下对照基于公开 RAG 评测方法论（BEIR / RAGAS 评测范式与常见企业技术文档库 500 题黄金评测集典型区间，使用 1024–1536 维 Embedding + BM25 + 轻量交叉编码器重排，具体数值会随语料分布、切分策略与硬件波动，选型时务必在自有黄金集上复测）：

| 检索与编排层级 | 典型 Recall@10 | 典型 MRR@10 / NDCG@10 | 端到端 P95 延迟增量 | 相对 Token 成本 | 最适用的生产场景 |
| --- | --- | --- | --- | --- | --- |
| **L1 · 纯 BM25 词法检索** | 0.62 – 0.72 | 0.48 – 0.58 | 10 – 25 ms | 1.0x | 错误码、API 名称、法条编号精确匹配 |
| **L2 · 单路 Dense 向量检索** | 0.68 – 0.78 | 0.54 – 0.65 | 15 – 40 ms | 1.0x | 泛语义问答、口语化描述查询 |
| **L3 · Dense + BM25 + RRF 混合召回** | 0.80 – 0.88 | 0.66 – 0.75 | 25 – 60 ms | 1.0x | 通用企业知识库最低生产基线 |
| **L4 · 混合召回 + Cross-Encoder 精排** | 0.84 – 0.92 | 0.76 – 0.85 | 90 – 220 ms | 0.85x – 1.0x（输入块更精炼） | 单跳高准确率 QA、研发文档助手（性价比最高） |
| **L5 · 有界 Agentic RAG（路由 + 最多 2 跳改写/分解）** | 0.89 – 0.95 | 0.81 – 0.90 | 600 – 1,800 ms | 1.8x – 3.2x | 多跳对比、跨库关联排障、复杂调研与合规核验 |

> **工程判断**：从 L2 升级到 L4（混合召回 + 交叉编码器精排）往往带来最稳定、最具性价比的准确率跃升，而且因为精排后只需送入 Top-5 块而非 Top-15 块，反而能降低主 LLM 的输入 Token 费用。L5（Agentic 多跳编排）应通过前置 Router **按需路由**（例如仅 15%–30% 的复杂查询触发多跳），切忌把 100% 流量无差别送进多轮 Agent 循环。

---

## 4. 核心代码落地：RRF 融合与有界 Agentic 检索循环

下面给出可直接迁入生产服务的最小骨架，包含确定性 RRF（Reciprocal Rank Fusion）融合、查询预算硬熔断以及证据不足时的受控重试：

```python
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    score: float


def reciprocal_rank_fusion(
    dense_hits: list[Chunk],
    sparse_hits: list[Chunk],
    *,
    k: int = 60,
    top_n: int = 20,
) -> list[Chunk]:
    """Deterministic RRF fusion combining dense vector and BM25 rankings."""
    fused_scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}

    for ranking in (dense_hits, sparse_hits):
        for rank, chunk in enumerate(ranking, start=1):
            fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            by_id.setdefault(chunk.chunk_id, chunk)

    ranked_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)[:top_n]
    return [
        Chunk(
            chunk_id=cid,
            doc_id=by_id[cid].doc_id,
            text=by_id[cid].text,
            score=fused_scores[cid],
        )
        for cid in ranked_ids
    ]


def bounded_agentic_retrieve(
    user_query: str,
    *,
    hybrid_search_fn: Callable[[str], list[Chunk]],
    rerank_fn: Callable[[str, list[Chunk]], list[Chunk]],
    rewrite_fn: Callable[[str, list[Chunk]], str],
    min_top_score: float = 0.62,
    max_hops: int = 2,
) -> tuple[list[Chunk], dict[str, object]]:
    """Bounded agentic retrieval loop with hard hop limit and evidence threshold."""
    current_query = user_query
    seen_queries: set[str] = set()
    best_chunks: list[Chunk] = []

    for hop in range(1, max_hops + 1):
        norm_q = current_query.strip().lower()
        if norm_q in seen_queries:
            break
        seen_queries.add(norm_q)

        candidates = hybrid_search_fn(current_query)
        reranked = rerank_fn(user_query, candidates)
        if reranked and (not best_chunks or reranked[0].score > best_chunks[0].score):
            best_chunks = reranked

        if best_chunks and best_chunks[0].score >= min_top_score:
            return best_chunks[:6], {"status": "grounded", "hops": hop, "final_query": current_query}

        if hop < max_hops:
            current_query = rewrite_fn(user_query, best_chunks[:3])

    status = "grounded_low_confidence" if best_chunks else "insufficient_evidence"
    return best_chunks[:6], {"status": status, "hops": len(seen_queries), "final_query": current_query}
```

### 生产实现细节清单

- **RRF 的 `k=60` 参数**：对单路排名异常值不敏感，跨不同分数分布（Cosine vs BM25 无界得分）时无需手工标定归一化权重，是工程默认最稳健的起点。
- **精排分数阈值校准**：Cross-Encoder 的 logit / sigmoid 分数随模型而异（如 BGE-Reranker、Qwen3-Reranker、Cohere Rerank），必须在自有标注集上绘制 Precision-Recall 曲线确定 `min_top_score`，不要盲抄经验常量。
- **子查询并行执行**：当 Query Planner 拆出多个子问题时，使用 `asyncio.gather` 并发检索，再用文档 ID 去重合并后统一送精排，避免串行放大尾延迟。

---

## 5. 五条必须守住的生产边界与排障指南

1. **延迟与预算硬熔断（Hard Budget Guardrails）**：
   - 明确约束 `max_hops <= 2~3`、`max_subqueries <= 3`、`retrieval_timeout_ms <= 2500`，以及单次请求总 Token 上限；对交互式对话优先流式返回「正在检索哪些来源」的状态事件，避免用户干等。
2. **禁止让模型自己判断是否“检索失败”而不看分数**：
   - 仅靠 LLM 自评「上下文是否足够」容易出现过度乐观或无休止改写死循环；必须将**精排 Top-1/Top-3 分数阈值 + 重复查询去重集合**作为确定性硬门控。
3. **离线黄金评测集必须先于调优上线**：
   - 上线前至少沉淀 100–300 条覆盖单跳、多跳、否定/不存在问题（应拒答）与权限边界的黄金集，将检索指标（Recall@K、MRR@K、NDCG@K）与生成指标（Faithfulness、Answer Relevancy、Citation Precision）解耦评测——否则你无法判断回答出错是「没搜到」还是「搜到了没用对」。
4. **文档解析 ETL 决定天花板，模型调参救不了脏切片**：
   - PDF 多栏排版错乱、跨页表格被拦腰切断、Markdown 代码块被拆散是生产 RAG 最大的隐形杀手。优先使用版面感知解析器（如 MinerU / Docling / Marker）保留表格 Markdown 结构与标题层级，再做语义边界分块。
5. **间接提示词注入防御（Indirect Prompt Injection）**：
   - 外部抓取的网页、Issue 与用户上传文档均视为**不可信数据**；在生成 Prompt 中显式隔离 `<retrieved_evidence>` 数据边界，严禁检索内容直接触发写工具调用或覆盖系统级安全策略。

---

## 6. 什么时候不该用 Agentic RAG？

- **文档总量 < 5 万 Token 且更新频率低**：直接利用长上下文模型 + **Prompt Prefix Caching**（前缀缓存）往往更简单、准确度更高，无需维护分块与向量库整套基建。
- **严格确定性合规/金融查数**：结构化报表与账务明细应优先走受控 SQL / 语义层查询（Text-to-SQL + 视图白名单），而不是把 Excel 硬切文本块丢进向量库碰运气。
- **毫秒级 SLA 实时搜索**：P99 < 150ms 的搜索推荐入口只适合「混合召回 + 轻量精排」，绝不能在主链路中插入多轮 LLM 推理。
