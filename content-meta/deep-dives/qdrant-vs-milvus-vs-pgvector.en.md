# Qdrant vs Milvus vs pgvector (2026 Production Selection Benchmark): Filtering, Cost & Deployment Topology

**Bottom line**: Production vector database selection in 2026 is no longer decided by unfiltered ANN leaderboards. The real differentiators are **high-selectivity metadata filtering, native hybrid (dense + sparse) search, quantization memory math, and operational overhead**. Rule of thumb: **under 2M vectors with strict PostgreSQL ACID joins -> `pgvector` (plus `pgvectorscale`); 1M–50M vectors with heavy multi-tenant filtering and hybrid retrieval on lean ops -> `Qdrant`; 50M–1B+ vectors requiring disaggregated storage/compute and independent cluster scaling -> `Milvus`**.

> **Provenance note**: This guide replaces deprecated third-party cloud blog comparisons with an evidence-first benchmark framework aligned to official 2026 documentation, open-source index implementations, and explicit operational boundaries.

---

## 1. 2026 Dimensional Selection Matrix

| Dimension | **pgvector (+ pgvectorscale)** | **Qdrant** | **Milvus** |
| --- | --- | --- | --- |
| **Runtime & Architecture** | C / Rust extensions inside PostgreSQL | Rust single binary or Raft cluster (low RAM footprint, zero GC pauses) | Go + C++ (Knowhere); Lite, Standalone, or disaggregated K8s cluster |
| **Core Index Families** | IVFFlat, HNSW; `pgvectorscale` adds StreamingDiskANN | Filterable HNSW with payload graph links + mmap disk storage | HNSW, IVF_FLAT/PQ/SQ8, DiskANN, SCANN, GPU CAGRA |
| **Metadata Filtering (1%–20% selectivity)** | Improved via PG planner + `hnsw.iterative_scan` (pgvector 0.8+), still trails dedicated engines at high scale | **Standout**: Filterable HNSW tightly coupled with typed payload indexes (keyword, int, range, geo, full-text) | Mature scalar inverted/bitmap indexes + Partition Key isolation for large multi-tenant clusters |
| **Hybrid Search (Dense + Sparse)** | Manual fusion combining vector queries with PG `tsvector` / `pg_search` (BM25) | **Native** Named Vectors + Sparse Vectors (BM25/SPLADE/MiniCOIL) + built-in RRF/DBSF | **Native** Multi-Vector + built-in BM25 full-text sparse vectors + RRF/Weighted rerankers |
| **Quantization & Memory Savings** | `halfvec` (FP16), `bit` (binary); `pgvectorscale` adds SBQ | Native SQ8 (~4x smaller), Binary Quantization (~32x smaller), PQ + disk rescoring | SQ8, PQ, BQ, FP16/BF16, and DiskANN configurable per collection/field |
| **Multi-Tenancy & ACID** | **Strongest ACID & relational JOINs**; zero dual-write sync | Single collection with `tenant_id` payload index (`is_tenant=true`) for tens of thousands of tenants | Partition Key, Database, and Collection tiers built for massive tenant sharding |
| **Ops Complexity (1–5, lower is simpler)** | **1 / 5** (reuses existing Postgres backups, pooling, and observability) | **2 / 5** (single binary or compact 3-node cluster, no external object store required) | **4 / 5** (distributed mode requires etcd + S3/MinIO + log broker + multi-role pods) |
| **Sweet-Spot Scale** | **< 2M vectors** (up to ~10M with `pgvectorscale`) | **1M – 50M vectors** (filter-heavy RAG & Agent memory SaaS) | **50M – 1B+ vectors** (high-throughput, disaggregated, or GPU-accelerated search) |

---

## 2. Memory & RAM Sizing Ledger (1536-Dimensional Vectors)

In production, RAM cost—not CPU—is the primary scaling wall. A raw 1536-dim FP32 vector takes `1536 * 4 bytes = 6,144 bytes (~6 KB)`. Accounting for HNSW graph edges (`M=16`) and ID/payload overhead using a **1.35x** safety factor:

| Scale (1536d) | Raw FP32 + HNSW RAM | SQ8 (INT8 Scalar Quantization) | Binary Quantization (BQ + Disk FP32 Rescore) | Practical Deployment Sizing |
| --- | --- | --- | --- | --- |
| **1M vectors** | ~8.1 GB | ~2.3 GB | ~0.4 GB resident index | Single 16 GB node: `pgvector` or single-node `Qdrant` handles comfortably |
| **10M vectors** | ~81 GB | ~23 GB | ~4 GB (+ NVMe SSD for raw vectors) | `Qdrant` (SQ8/BQ + mmap on 32–64 GB RAM) or `pgvectorscale` |
| **100M vectors** | ~810 GB | ~230 GB | ~40 GB (+ high-IOPS NVMe / DiskANN) | Distributed `Milvus` cluster (DiskANN/SQ8) or sharded `Qdrant` cluster |

> **Quantization takeaways**:
> - For high-dimensional normalized embeddings (1024–1536d+), **SQ8** typically cuts RAM by **~70%** with under 1% Recall@10 loss.
> - **Binary Quantization (BQ)** with 3x–4x oversampling and on-disk FP32 rescoring shrinks resident RAM by an order of magnitude, provided raw vectors sit on low-latency NVMe SSDs rather than high-latency network volumes.

---

## 3. Filtering Selectivity & Hybrid Search Trade-Offs

Enterprise RAG and Agent memory workloads almost always filter by `tenant_id`, ACL roles, and `updated_at` timestamps. Unfiltered ANN QPS benchmarks hide the real bottleneck:

1. **Why naive HNSW collapses at 1% filter selectivity**: When only 1% of vectors pass the filter, standard graph traversal dead-ends in filtered-out neighborhoods—returning too few results (under-filling `LIMIT K`) or falling back to full scans that spike P99 latency into seconds.
2. **How each engine handles high-selectivity filters**:
   - **Qdrant** builds tenant-localized HNSW subgraphs (`is_tenant: true`) and adds payload-aware graph links, switching cleanly to exact indexed scans when filter cardinality is tiny, without GC tail latency.
   - **Milvus** uses **Partition Key** physical bucketing plus scalar inverted indexes and iterative filtering, allowing QueryNodes to scale horizontally under heavy concurrent reads.
   - **pgvector (0.8+)** adds `hnsw.iterative_scan` (`relaxed_order` / `strict_order`) to prevent under-filled result sets, though multi-million-row write-heavy tables still contend with Postgres `VACUUM`, WAL, and shared buffer pressure.

---

## 4. Three Production Deployment Topologies

### Topology A: PostgreSQL-First Unified Stack (< 2M Vectors)
- **Best for**: Teams already running Postgres that require atomic relational + vector transactions and zero new infrastructure.
- **Recommended setup**: PostgreSQL 16/17 + `pgvector 0.8+` (`halfvec` for 50% storage reduction + `hnsw.iterative_scan`), adding `pgvectorscale` (StreamingDiskANN + SBQ) if scaling toward 5M–10M vectors.

### Topology B: Filter-Heavy Hybrid RAG & Agent Memory Hub (1M – 50M Vectors)
- **Best for**: Multi-tenant SaaS knowledge bases and long-horizon Agent memory services running dense + sparse hybrid queries with strict tenant ACL filtering and lean ops teams.
- **Recommended setup**: 3-node `Qdrant` cluster on NVMe instances, shared collection with `tenant_id` (`is_tenant=true`), SQ8 quantization, and `on_disk: true` mmap for raw vectors.

### Topology C: Cloud-Native Disaggregated Scale (50M – 1B+ Vectors)
- **Best for**: Platform engineering teams running Kubernetes that need read/write disaggregation, S3-backed durability, cold/hot tiering, or GPU-accelerated index builds.
- **Recommended setup**: Distributed `Milvus` via Kubernetes Operator, S3/OSS object storage, DiskANN / SQ8 tiered collections, and Partition Keys on high-cardinality tenant columns.

---

## 5. Migration Boundaries & Four Anti-Patterns to Avoid

1. **Running distributed Milvus for under 100K documents**: Operational overhead (etcd, object storage, message log, multi-role pods) dwarfs any performance gain. Start with `pgvector` or single-node `Qdrant` / `Milvus Standalone` and migrate on measured triggers.
2. **One collection per tenant in multi-tenant SaaS**: Creating tens of thousands of tiny collections fragments memory and file descriptors in both Qdrant and Milvus. Use shared collections with indexed tenant keys (`is_tenant=true` or Partition Key), isolating only outlier enterprise whales.
3. **Benchmarking read-only unfiltered QPS**: Always benchmark realistic mixed workloads (concurrent upserts/deletes + 1% / 10% / 50% filter selectivity) and measure the **P99 latency vs Recall@10 Pareto frontier**.
4. **Treating the vector store as the system of record**: Embedding models change every 6–12 months. Keep canonical documents and metadata in your primary database or object store, treat the vector database as a **rebuildable derived index**, and switch versions atomically via collection aliases (`docs_v1` -> `docs_v2`).
