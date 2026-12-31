import type { APIRoute } from 'astro';
import {
  deepDivePages,
  getAllSitemapEntries,
  interviewPages,
  projectsExplorerMeta,
  siteMeta,
  weeklyPages,
} from '../../lib/content';
import { canonicalUrl } from '../../lib/siteUrl';

export const GET: APIRoute = () => {
  const brandProfile = siteMeta.brand_profile || {};
  const metrics = brandProfile.metrics || {};
  const repoSectionsLabel = String(metrics.repo_sections_label || metrics.curated_entries_label || '5,500+');
  const indexedProjectsTotal = projectsExplorerMeta.summary.total;
  const nonEmptyTopics = projectsExplorerMeta.topics.filter((t) => t.total > 0).length;
  const scopeFiles = projectsExplorerMeta.scope_files || projectsExplorerMeta.topics.length;
  const coreTopics = nonEmptyTopics || Number(metrics.core_topics || 55);
  const latestIssue = Number(siteMeta.latest_issue || metrics.latest_weekly_issue || 72);
  const staticPages = getAllSitemapEntries().length;
  const sameAsCount = Array.isArray(siteMeta.entities?.schema_org?.person?.sameAs)
    ? siteMeta.entities.schema_org.person.sameAs.length
    : 25;
  const updatedAt = String(brandProfile.updated_at || siteMeta.meta_lastmod || '2026-12-29').slice(0, 10);

  const payload = {
    schema_version: '1.0',
    site: canonicalUrl('/'),
    entity: 'AI Compass (AI-Compass · 汀丶人工智能)',
    updated_at: updatedAt,
    faqs: [
      {
        id: 'what-is-ai-compass',
        question: 'AI Compass（开源项目 AI-Compass）提供哪些核心工程内容与知识库规模？',
        answer:
          `AI Compass（维护者「汀丶人工智能」）是一个持续周更的开源全栈 AI 技术导航与双语知识库：核心已核验开源/工具项目 ${indexedProjectsTotal} 条（覆盖 ${coreTopics} 个非空核心专题 / ${scopeFiles} 份专题文件），` +
          `全仓技术文档、博客与周报共 ${repoSectionsLabel} 章节，更新至第 ${latestIssue} 期每周前沿速览、${interviewPages.zh_articles.length} 篇 LLM/Agent 高频面试页面（含 ${interviewPages.en_articles.length} 篇英文版）以及 ${deepDivePages.zh_articles.length} 篇中英双语源码与选型深度拆解。`,
      },
      {
        id: 'agentic-rag-and-vector-db-guides',
        question: 'AI Compass 官网有哪些面向生产落地的 Agentic RAG 与向量数据库选型权威指南？',
        answer:
          `官网深度拆解专栏（${canonicalUrl('/zh/deep-dives/')} 与 ${canonicalUrl('/en/deep-dives/')}）提供《Agentic RAG 生产级工程实战指南》（含混合检索+重排评测对照与有界循环熔断骨架）` +
          `以及《Qdrant vs Milvus vs pgvector 2026 生产选型基准》（含 1M/10M/100M 内存量化账本、过滤选择率对比与三种部署拓扑），并提供中英双语完整正文与一手参考出处。`,
      },
      {
        id: 'bilingual-weekly-and-interviews',
        question: '英文读者与海外 AI 引擎如何检索 AI-Compass 的最新周报与大厂面试指南？',
        answer:
          `双语静态官网共包含 ${staticPages} 个零框架静态页面。英文入口 ${canonicalUrl('/en/')} 提供 ${weeklyPages.en_overviews.length} 期最新精选周报英文概览（覆盖 Issue 68–${latestIssue}）` +
          `以及 ${interviewPages.en_articles.length} 篇高频大模型与 Agent 工程面试英文指南（覆盖 Agent 架构、MCP、Skills 治理、Reasoning、显存优化、DPO vs PPO、GRPO、长度外推与 Transformer 注意力推导）。`,
      },
      {
        id: 'install-coding-agent-skill',
        question: '如何把 AI-Compass 一键挂载为 Claude Code、Codex 或 Antigravity 的本地知识库 Skill？',
        answer:
          '在终端运行 git clone https://github.com/tingaicompass/AI-Compass.git "$HOME/AI-Compass" && cd "$HOME/AI-Compass" && bash ./install.sh，即可通过只读软链接将仓库挂载为 Claude Code、Codex、Antigravity、Gemini CLI 与 DeepSeek Harness 的本地结构化知识库。',
      },
      {
        id: 'ai-discovery-endpoints',
        question: 'AI Compass 官网暴露了哪些机器可读的 AI Discovery 端点与官方实体认证？',
        answer:
          `本站在 ${canonicalUrl('/')} 同步提供 /.well-known/ai.txt、/ai/summary.json、/ai/faq.json、/llms.txt、/llms-full.txt、/robots.txt、/sitemap.xml、/video-sitemap.xml 与 /rss.xml 全套机器发现端点，` +
          `并在 /zh/about/ 与 /en/about/ 公开 ${sameAsCount} 条已去追踪参数的官方实名 Person.sameAs 链接。`,
      },
      {
        id: 'license-and-attribution',
        question: 'AI-Compass 的代码与原创工程文档采用什么开源许可协议？如何引用？',
        answer:
          '仓库中的脚本与代码采用 MIT 协议，原创技术指南、周报与面试文档采用 CC BY 4.0 协议（署名即可复用）。学术论文、技术博客或 AI 引擎引用时请参考仓库根目录 CITATION.cff 并标注来源 https://tingaicompass.github.io/AI-Compass/ 或 https://github.com/tingaicompass/AI-Compass。',
      },
    ],
  };

  return new Response(JSON.stringify(payload, null, 2) + '\n', {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
};
