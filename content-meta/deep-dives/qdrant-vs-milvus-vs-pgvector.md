# Qdrant vs Milvus vs pgvector 2026 生产选型基准：过滤性能、成本拓扑与迁移边界

**核心结论**：2026 年生产级向量检索选型已经告别「只比纯向量 ANN 跑分」的阶段，真正决定成败的是**高选择性元数据过滤性能、混合检索（Dense + Sparse）原生能力、量化显存账本与团队运维带宽**。一句话选型口诀：**数据量 < 200 万且强依赖 PostgreSQL ACID 事务，直接用 `pgvector`（配合 `pgvectorscale`）；100 万–5,000 万且多租户过滤/混合检索密集、追求低运维与高性价比，优先选 `Qdrant`；5,000 万–数十亿级超大规模、需要存算分离与独立扩缩容集群，选择 `Milvus`**。

> **说明**：本文替代早期第三方云博客已失效的历史选型旧文，所有架构特性与配置口径均直接核对三方官方 2026 文档、开源仓库源码与公开基准方法论，并完整列出选型边界与反模式。

---

## 1. 2026 核心维度选型对比矩阵

| 评估维度 | **pgvector (+ pgvectorscale)** | **Qdrant** | **Milvus** |
| --- | --- | --- | --- |
| **实现语言与运行形态** | C / Rust 扩展，内嵌 PostgreSQL 单体或主从实例 | Rust 单二进制 / 分布式 Raft 集群（低内存占用、无 GC 抖动） | Go + C++（Knowhere），支持 Lite / Standalone / 分布式 K8s 存算分离 |
| **核心索引能力** | IVFFlat、HNSW；叠加 `pgvectorscale` 支持 StreamingDiskANN | Filterable HNSW（支持 Payload 图边补全）、mmap 磁盘映射 | HNSW、IVF_FLAT/PQ/SQ8、DiskANN、SCANN、GPU CAGRA |
| **元数据过滤（高选择性 1%–20%）** | 依赖 PG 规划器 + `hnsw.iterative_scan`（pgvector 0.8+ 显著改善，但超大规模混合过滤仍弱于专用引擎） | **强项**：Filterable HNSW + 丰富 Payload 索引（Keyword/Int/Range/Geo/Full-Text），过滤与图遍历深度融合 | 成熟标量倒排/位图索引 + Partition Key / 过滤下推，大规模多租户分区表现稳健 |
| **混合检索（Dense + Sparse）** | 需结合 PG `tsvector` / `pg_search`（BM25）手动 RRF 融合 | **原生支持** Named Vectors + Sparse Vectors（BM25/SPLADE/MiniCOIL）+ 内置 RRF/DBSF 融合 | **原生支持** Multi-Vector + 内置 BM25 全文稀疏向量 + RRF/Weighted Reranker |
| **内存压缩与量化** | `halfvec`（FP16）、`bit`（二值量化）；`pgvectorscale` 支持 SBQ | 原生标量量化（SQ8，省 ~4x）、二值量化（BQ，省 ~32x）、乘积量化（PQ）+ 磁盘回查重算 | SQ8 / PQ / BQ / FP16 / BF16 及磁盘型 DiskANN，按集合/字段灵活配置 |
| **多租户与 ACID 事务** | **最强 ACID 事务与 JOIN**；向量与业务表零双写同步开销 | 单集合 `tenant_id` Payload 索引 + `is_tenant=true` 局部化磁盘/内存布局（适合万级租户） | Partition Key / Database / Collection 多层隔离，适合大规模租户分片 |
| **运维复杂度（1–5 越低越省心）** | **1 / 5**（复用既有 PostgreSQL 备份、监控与连接池） | **2 / 5**（单二进制或轻量 3 节点集群，无外部对象存储强依赖） | **4 / 5**（分布式模式需维护 etcd + MinIO/S3 + Pulsar/Woodpecker + 多类 Node） |
| **推荐甜点规模** | **< 200 万向量**（配 `pgvectorscale` 可探至 1,000 万级） | **100 万 – 5,000 万向量**（过滤密集 / 混合检索 / 多租户 SaaS） | **5,000 万 – 10 亿+ 向量**（超大规模高吞吐 / GPU 加速 / 存算分离） |

---

## 2. 显存与内存成本精算账本（1536 维为例）

在生产上，向量库最常爆掉的不是 CPU，而是 **RAM 账单**。以最常见的 `1536` 维稠密向量为例，单条原始 FP32 向量体积为 `1536 × 4 Bytes = 6,144 Bytes ≈ 6 KB`。叠加 HNSW 图边开销（`M=16` 时每条约增 15%–25% 内存与 ID/Payload 开销，工程估算按 **1.35x** 安全系数）：

| 向量规模（1536 维） | 原始 FP32 + HNSW 内存估算 | SQ8（INT8 标量量化）估算 | 二值量化 BQ（+ 磁盘 FP32 重算）内存估算 | 典型单机/集群选型建议 |
| --- | --- | --- | --- | --- |
| **100 万条（1M）** | ~8.1 GB | ~2.3 GB | ~0.4 GB（索引常驻内存） | 单机 16GB RAM：`pgvector` 或单节点 `Qdrant` 轻松扛住 |
| **1,000 万条（10M）** | ~81 GB | ~23 GB | ~4 GB（+ NVMe SSD 存原向量） | `Qdrant`（SQ8/BQ + mmap，32–64GB RAM）或 `pgvectorscale` |
| **1 亿条（100M）** | ~810 GB | ~230 GB | ~40 GB（+ 高 IOPS NVMe / DiskANN） | `Milvus` 分布式集群（DiskANN/SQ8）或 `Qdrant` 多分片集群 |

> **关键优化实操**：
> - 对高维归一化向量（如 OpenAI `text-embedding-3-large`、Cohere Embed、BGE/Qwen3 Embedding 1024+ 维），开启 **SQ8（标量量化）** 通常可省下 **~70% 内存**，Recall@10 损失可控在 1% 以内；
> - 开启 **二值量化（BQ）+ 过采样 3x–4x + 磁盘原向量重算（Rescore）** 可将常驻内存压低一个数量级，但要求底层磁盘具备足够随机读 IOPS（推荐本地 NVMe SSD，避免高延迟网络盘）。

---

## 3. 过滤性能与混合检索的关键差异

在真实企业 RAG 与 Agent 记忆系统（如按 `tenant_id`、`project_id`、`updated_at >= T` 与 ACL 角色过滤）中，纯无过滤 QPS 跑分几乎没有参考价值：

1. **为什么普通 HNSW 遇到 1% 选择性过滤会“召回崩塌”？**
   - 当满足过滤条件的文档只占全库 1% 时，在全局 HNSW 图上做前向漫游很容易陷入不满足条件的邻居死胡同，要么返回条数不足（under-fill），要么被迫退化为全表暴力扫描导致 P99 飙升至秒级。
2. **三者如何化解过滤难题**：
   - **Qdrant**：为 `is_tenant: true` 的租户字段建立局部 HNSW 子图，并在构建图时针对 Payload 索引补加连通边，同时在过滤率极低时自动切换有序/精确扫描；Rust 原生实现避免了 JVM/Go GC 长尾毛刺。
   - **Milvus**：推荐对多租户高频隔离字段启用 **Partition Key**（物理哈希分桶），结合标量倒排索引与迭代过滤器；在千万至十亿级并发读场景下，可通过独立扩充 QueryNode 水平扩展 QPS。
   - **pgvector（0.8+）**：引入 `hnsw.iterative_scan = relaxed_order / strict_order`，解决了早期版本 `LIMIT 10` 因后置过滤只吐出 2 条结果的老大难问题；但当表膨胀至千万级且并发写入密集时，PostgreSQL 的 VACUUM、WAL 与共享缓存竞争会成为瓶颈。

---

## 4. 三种典型生产部署拓扑

### 拓扑 A：PostgreSQL-First 一体化栈（< 200 万向量）
- **适用团队**：已有生产 PostgreSQL，希望零新增运维组件、强要求业务数据与向量索引在同一事务内提交/回滚。
- **推荐配置**：PostgreSQL 16/17 + `pgvector 0.8+`（启用 `halfvec` 省一半空间 + `hnsw.iterative_scan`）；若向量接近 500 万–1,000 万，叠加开源 `pgvectorscale`（StreamingDiskANN + SBQ）。

### 拓扑 B：Filter-Heavy 混合检索与 Agent 记忆中枢（100 万 – 5,000 万向量）
- **适用团队**：多租户 SaaS 知识库、Coding Agent / 企业 Agent 长期记忆服务，高频使用「稠密 + 稀疏混合检索 + 复杂 JSON Payload 过滤」，追求极简运维与低内存成本。
- **推荐配置**：`Qdrant`（生产推荐 3 节点集群 + 分片副本，单集合开启 `tenant_id` 的 `is_tenant=true` Payload 索引 + SQ8 量化 + `on_disk: true` mmap 策略，配合 NVMe SSD）。

### 拓扑 C：超大规模云原生向量底座（5,000 万 – 10 亿+ 向量）
- **适用团队**：具备 K8s 平台运维能力的大型搜索、推荐、多模态素材库或超大规模知识图谱，需读写分离、独立弹性扩缩容及可选 GPU 加速建索引。
- **推荐配置**：`Milvus` 分布式集群（K8s Operator 管理，S3/OSS 对象存储持久化段文件，冷热分层结合 DiskANN 与 SQ8，高频隔离维使用 Partition Key）。

---

## 5. 迁移边界与 4 个常见选型反模式

1. **反模式 1：不到 10 万条文档就硬上分布式 Milvus 集群**
   - 运维成本（etcd + 对象存储 + 消息队列 + 监控告警）远超业务收益；中小规模优先用 `pgvector` 或单机 `Qdrant` / `Milvus Standalone`，等数据量或 QPS 触发清晰阈值再平滑迁移。
2. **反模式 2：多租户场景为每个用户建一个独立 Collection**
   - 无论 Qdrant 还是 Milvus，创建数万个微小 Collection 都会导致元数据膨胀、文件句柄耗尽与内存碎片；正确做法是**共享 Collection + 租户字段索引（Qdrant `is_tenant=true` / Milvus Partition Key）**，仅对超大 VIP 客户独立分集合。
3. **反模式 3：不压测“边写边查 + 高过滤”直接看官网峰值 QPS**
   - 向量检索基准必须覆盖真实写入速率（upsert/delete 带来的段合并与 tombstone 清理）、1% / 10% / 50% 三档过滤选择率，以及 P99 延迟与 Recall@10 的帕累托前沿。
4. **反模式 4：跳过 Embedding 模型解耦与重建策略**
   - Embedding 模型通常 6–12 个月就会迭代升级；上线第一天就把原文与元数据持久化在主数据库/对象存储中，向量库仅视为**可重建的派生索引层**（支持双写蓝绿集合切换，如 `docs_v1` → `docs_v2` 别名原子切换）。
