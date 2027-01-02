import type { APIRoute } from 'astro';
import {
  deepDivePages,
  demosPages,
  gamesPages,
  getAllSitemapEntries,
  interviewPages,
  projectsExplorerMeta,
  siteMeta,
  videoPages,
  weeklyPages,
} from '../../lib/content';
import { SITE_ORIGIN, canonicalUrl } from '../../lib/siteUrl';

export const GET: APIRoute = () => {
  const brandProfile = siteMeta.brand_profile || {};
  const bios = brandProfile.bios || {};
  const metrics = brandProfile.metrics || {};
  const repoSectionsLabel = String(metrics.repo_sections_label || metrics.curated_entries_label || '5,500+');
  const indexedProjectsTotal = projectsExplorerMeta.summary.total;
  const nonEmptyTopics = projectsExplorerMeta.topics.filter((t) => t.total > 0).length;
  const scopeFiles = projectsExplorerMeta.scope_files || projectsExplorerMeta.topics.length;
  const coreTopics = nonEmptyTopics || Number(metrics.core_topics || 55);
  const videosZhCount = videoPages.zh_videos.length;
  const videosEnCount = videoPages.en_videos.length;
  const latestIssue = Number(siteMeta.latest_issue || metrics.latest_weekly_issue || 72);
  const staticPages = getAllSitemapEntries().length;
  const updatedAt = String(brandProfile.updated_at || siteMeta.meta_lastmod || '2026-12-29').slice(0, 10);
  const latestOverview = weeklyPages.zh_overviews[0];
  const latestIssueSlug = latestOverview?.slug || `issue-${latestIssue}`;

  const payload = {
    schema_version: '1.0',
    name: 'AI Compass (AI-Compass · 汀丶人工智能)',
    alternate_names: [
      'AI-Compass',
      'AI Compass',
      '汀丶人工智能',
      'Ting AI Compass',
      'tingaicompass',
    ],
    url: canonicalUrl('/'),
    host_root: `${SITE_ORIGIN}/`,
    description:
      `AI Compass（开源项目 AI-Compass · 汀丶人工智能）双语静态知识库：核心已核验开源/工具项目 ${indexedProjectsTotal} 条（覆盖 ${coreTopics} 个非空核心专题 / ${scopeFiles} 份专题文件），` +
      `全仓技术文档、博客与周报共 ${repoSectionsLabel} 章节；更新至第 ${latestIssue} 期每周前沿速览、${interviewPages.zh_articles.length} 篇 LLM/Agent 面试指南（含 ${interviewPages.en_articles.length} 篇英文版）、` +
      `${deepDivePages.zh_articles.length} 篇中英双语源码/选型深度拆解，以及中文 ${videosZhCount} 组 / 英文 ${videosEnCount} 组技术视频专栏，共 ${staticPages} 个零框架静态 HTML 页面。`,
    description_en:
      `AI Compass (open-source AI-Compass by tingaicompass) bilingual static knowledge hub featuring ${indexedProjectsTotal} verified core AI projects across ${coreTopics} active topics (${scopeFiles} topic files) and ${repoSectionsLabel} total documentation, blog & weekly digest sections, ` +
      `${latestIssue} weekly frontier issues, ${interviewPages.zh_articles.length} LLM/Agent interview pages (${interviewPages.en_articles.length} in English), ` +
      `${deepDivePages.zh_articles.length} bilingual technical deep-dives, and ${videosZhCount} Chinese / ${videosEnCount} English technical video breakdowns across ${staticPages} static pages.`,
    languages: ['zh-CN', 'en'],
    updated_at: updatedAt,
    maintainer: {
      name: '汀丶人工智能',
      handle: 'tingaicompass',
      url: `${SITE_ORIGIN}/`,
      github: 'https://github.com/tingaicompass',
      bio_zh:
        bios.long ||
        `一线 AI / Agent 工程实践者，开源项目 AI Compass 作者（核心已核验开源/工具项目 ${indexedProjectsTotal} 条，全仓技术文档/博客/周报 ${repoSectionsLabel} 章节，持续周更前沿速览）。专注大模型落地、Agent 架构源码拆解与大厂高频工程面经。`,
      bio_en:
        bios.en ||
        `Creator of AI-Compass (${indexedProjectsTotal} verified AI tools & open-source projects, ${repoSectionsLabel} documentation & weekly digest sections). Hands-on teardowns of LLMs, AI Agents, and Coding Agents — real code and real benchmarks.`,
      profiles_registry: 'https://github.com/tingaicompass/AI-Compass/blob/main/content-meta/profiles.yaml',
      brand_profile: 'https://github.com/tingaicompass/AI-Compass/blob/main/content-meta/brand_profile.yaml',
    },
    metrics: {
      curated_entries: repoSectionsLabel,
      repo_markdown_sections_label: repoSectionsLabel,
      core_topics: coreTopics,
      non_empty_topics: nonEmptyTopics,
      scope_files: scopeFiles,
      latest_weekly_issue: latestIssue,
      interview_guides_zh: interviewPages.zh_articles.length,
      interview_guides_en: interviewPages.en_articles.length,
      deep_dives: deepDivePages.zh_articles.length,
      interactive_demos: demosPages.stats.total_demos,
      playable_games: gamesPages.total_games,
      videos_zh: videosZhCount,
      videos_en: videosEnCount,
      bilingual_static_pages: staticPages,
      indexed_projects_total: indexedProjectsTotal,
      indexed_projects_active: projectsExplorerMeta.summary.active,
      indexed_projects_open_source: projectsExplorerMeta.summary.open_source,
      indexed_projects_with_image: projectsExplorerMeta.summary.with_image,
    },
    projects_health: {
      scope_files: projectsExplorerMeta.scope_files,
      generated_at: projectsExplorerMeta.generated_at,
      default_filter: 'active',
      ...projectsExplorerMeta.summary,
      index_json_url: canonicalUrl('/data/projects_explorer.json'),
    },
    licenses: {
      code: 'MIT',
      code_url: 'https://opensource.org/licenses/MIT',
      original_documentation: 'CC BY 4.0',
      original_documentation_url: 'https://creativecommons.org/licenses/by/4.0/',
    },
    primary_endpoints: {
      zh_home: canonicalUrl('/zh/'),
      en_home: canonicalUrl('/en/'),
      explorer_zh: canonicalUrl('/zh/explore/'),
      explorer_en: canonicalUrl('/en/explore/'),
      topics_zh: canonicalUrl('/zh/topics/'),
      topics_en: canonicalUrl('/en/topics/'),
      weekly_zh: canonicalUrl('/zh/weekly/'),
      weekly_en: canonicalUrl('/en/weekly/'),
      latest_weekly_zh: canonicalUrl(`/zh/weekly/${latestIssueSlug}/`),
      deep_dives_zh: canonicalUrl('/zh/deep-dives/'),
      deep_dives_en: canonicalUrl('/en/deep-dives/'),
      demos: canonicalUrl('/demos/'),
      demos_en: canonicalUrl('/en/demos/'),
      interview_zh: canonicalUrl('/zh/interview/'),
      interview_en: canonicalUrl('/en/interview/'),
      videos_zh: canonicalUrl('/zh/videos/'),
      videos_en: canonicalUrl('/en/videos/'),
      about_zh: canonicalUrl('/zh/about/'),
      about_en: canonicalUrl('/en/about/'),
      github_repository: siteMeta.github_repo_url,
      gitee_mirror: siteMeta.gitee_repo_url,
    },
    featured_deep_dives: deepDivePages.zh_articles.map((art) => ({
      slug: art.slug,
      title_zh: art.title,
      url_zh: canonicalUrl(`/zh/deep-dives/${art.slug}/`),
      url_en: canonicalUrl(`/en/deep-dives/${art.slug}/`),
      updated_at: art.updated_at || art.lastmod,
    })),
    discovery: {
      robots_txt: canonicalUrl('/robots.txt'),
      llms_txt: canonicalUrl('/llms.txt'),
      llms_full_txt: canonicalUrl('/llms-full.txt'),
      ai_txt: canonicalUrl('/.well-known/ai.txt'),
      summary_json: canonicalUrl('/ai/summary.json'),
      faq_json: canonicalUrl('/ai/faq.json'),
      projects_explorer_json: canonicalUrl('/data/projects_explorer.json'),
      sitemap_xml: canonicalUrl('/sitemap.xml'),
      video_sitemap_xml: canonicalUrl('/video-sitemap.xml'),
      rss_xml: canonicalUrl('/rss.xml'),
    },
  };

  return new Response(JSON.stringify(payload, null, 2) + '\n', {
    headers: { 'Content-Type': 'application/json; charset=utf-8' },
  });
};
