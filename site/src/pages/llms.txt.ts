import type { APIRoute } from 'astro';
import { interviewPages, siteMeta, videoPages, weeklyPages } from '../lib/content';
import { SITE_ORIGIN, canonicalUrl } from '../lib/siteUrl';

export const GET: APIRoute = () => {
  const issue71Subpages = weeklyPages.zh_subpages.filter((s) => s.parent_slug === 'issue-71');
  const modernInterviews = interviewPages.zh_articles.filter((a) => a.track === 'modern');

  const lines = [
    '# AI-Compass',
    '',
    '> AI Compass（开源项目 AI-Compass · 汀丶人工智能）bilingual static knowledge hub for weekly AI frontier digests (AST-split topic sub-pages), LLM/Agent/MCP/Skills/Reasoning interview guides, and verified video companion pages.',
    '',
    `- Canonical Site: ${canonicalUrl('/')}`,
    `- Host Root: ${SITE_ORIGIN}/`,
    `- GitHub Repository: ${siteMeta.github_repo_url}`,
    `- Sitemap: ${canonicalUrl('/sitemap.xml')}`,
    `- Video Sitemap: ${canonicalUrl('/video-sitemap.xml')}`,
    `- RSS Feed: ${canonicalUrl('/rss.xml')}`,
    '',
    '## Bilingual Entry Points',
    '',
    `- [Chinese Home](/zh/ -> ${canonicalUrl('/zh/')})`.replace('/zh/ -> ', ''),
    `- [English Home](${canonicalUrl('/en/')})`,
    `- [Entities & Official Profiles (ZH)](${canonicalUrl('/zh/about/')})`,
    `- [Entities & Official Profiles (EN)](${canonicalUrl('/en/about/')})`,
    `- [Weekly Highlights Archive (ZH)](${canonicalUrl('/zh/weekly/')})`,
    `- [Curated Weekly Digests (EN)](${canonicalUrl('/en/weekly/')})`,
    `- [LLM & Agent Interview Guides (ZH)](${canonicalUrl('/zh/interview/')})`,
    `- [LLM & Agent Interview Guides (EN)](${canonicalUrl('/en/interview/')})`,
    `- [Video Companion Pages (ZH)](${canonicalUrl('/zh/videos/')})`,
    `- [Video Companion Pages (EN)](${canonicalUrl('/en/videos/')})`,
    '',
    '## Issue 71 AST-Split Topic Sub-Pages',
    '',
    ...issue71Subpages.map((sp) => `- [${sp.title}](${canonicalUrl(`/zh/weekly/${sp.slug}/`)})`),
    '',
    '## 2026 Modern Interview Tracks (Bilingual)',
    '',
    ...modernInterviews.flatMap((art) => [
      `- [${art.title}](${canonicalUrl(`/zh/interview/${art.slug}/`)})`,
      ...(art.has_en_twin
        ? [`- [EN · ${art.slug}](${canonicalUrl(`/en/interview/${art.slug}/`)})`]
        : []),
    ]),
    '',
    '## Video Companion Text Pages',
    '',
    ...videoPages.zh_videos.map(
      (v) =>
        `- [${v.title} (${v.schema_type})](${canonicalUrl(`/zh/videos/${v.slug}/`)})`,
    ),
    ...videoPages.en_videos.map(
      (v) =>
        `- [${v.title} (${v.schema_type})](${canonicalUrl(`/en/videos/${v.slug}/`)})`,
    ),
    '',
  ];

  return new Response(lines.join('\n'), {
    headers: { 'Content-Type': 'text/plain; charset=utf-8' },
  });
};
