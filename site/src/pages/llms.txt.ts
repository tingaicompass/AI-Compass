import type { APIRoute } from 'astro';
import { interviewPages, siteMeta, videoPages, weeklyPages } from '../lib/content';
import { SITE_ORIGIN, canonicalUrl } from '../lib/siteUrl';

export const GET: APIRoute = () => {
  const latestOverview = weeklyPages.zh_overviews[0];
  const latestSubpages = latestOverview
    ? weeklyPages.zh_subpages.filter((s) => s.parent_slug === latestOverview.slug)
    : [];
  const modernInterviews = interviewPages.zh_articles.filter((a) => a.track === 'modern');

  const lines = [
    '# AI-Compass',
    '',
    '> AI Compass（开源项目 AI-Compass · 汀丶人工智能）bilingual static knowledge hub for weekly AI frontier digests, LLM/Agent/MCP/Skills/Reasoning interview guides, and bilingual technical video breakdowns.',
    '',
    `- Canonical Site: ${canonicalUrl('/')}`,
    `- Host Root: ${SITE_ORIGIN}/`,
    `- GitHub Repository: ${siteMeta.github_repo_url}`,
    `- Latest Weekly Issue: #${siteMeta.latest_issue}`,
    `- Sitemap: ${canonicalUrl('/sitemap.xml')}`,
    `- Video Sitemap: ${canonicalUrl('/video-sitemap.xml')}`,
    `- RSS Feed: ${canonicalUrl('/rss.xml')}`,
    '',
    '## Bilingual Entry Points',
    '',
    `- [Chinese Home](${canonicalUrl('/zh/')})`,
    `- [English Home](${canonicalUrl('/en/')})`,
    `- [Official Profiles (ZH)](${canonicalUrl('/zh/about/')})`,
    `- [Official Profiles (EN)](${canonicalUrl('/en/about/')})`,
    `- [Weekly Highlights Archive (ZH)](${canonicalUrl('/zh/weekly/')})`,
    `- [Curated Weekly Digests (EN)](${canonicalUrl('/en/weekly/')})`,
    `- [LLM & Agent Interview Guides (ZH)](${canonicalUrl('/zh/interview/')})`,
    `- [LLM & Agent Interview Guides (EN)](${canonicalUrl('/en/interview/')})`,
    `- [Technical Videos (ZH)](${canonicalUrl('/zh/videos/')})`,
    `- [Video Breakdowns (EN)](${canonicalUrl('/en/videos/')})`,
    '',
    ...(latestOverview && latestSubpages.length > 0
      ? [
          `## Issue ${latestOverview.issue} Topic Sub-Pages`,
          '',
          ...latestSubpages.map((sp) => `- [${sp.title}](${canonicalUrl(`/zh/weekly/${sp.slug}/`)})`),
          '',
        ]
      : []),
    '## 2026 Modern Interview Tracks (Bilingual)',
    '',
    ...modernInterviews.flatMap((art) => [
      `- [${art.title}](${canonicalUrl(`/zh/interview/${art.slug}/`)})`,
      ...(art.has_en_twin
        ? [`- [EN · ${art.slug}](${canonicalUrl(`/en/interview/${art.slug}/`)})`]
        : []),
    ]),
    '',
    '## Technical Video Breakdowns (ZH & EN)',
    '',
    ...videoPages.zh_videos.map(
      (v) => `- [${v.title}](${canonicalUrl(`/zh/videos/${v.slug}/`)})`,
    ),
    ...videoPages.en_videos.map(
      (v) => `- [${v.title}](${canonicalUrl(`/en/videos/${v.slug}/`)})`,
    ),
    '',
  ];

  return new Response(lines.join('\n'), {
    headers: { 'Content-Type': 'text/plain; charset=utf-8' },
  });
};
