import type { APIRoute } from 'astro';
import { deepDivePages, interviewPages, siteMeta, videoPages, weeklyPages } from '../lib/content';
import { SITE_ORIGIN, canonicalUrl } from '../lib/siteUrl';

export const GET: APIRoute = () => {
  const brandProfile = siteMeta.brand_profile || {};
  const entriesLabel = String(brandProfile.metrics?.curated_entries_label || '5,100+');
  const latestOverview = weeklyPages.zh_overviews[0];
  const latestEnOverview = weeklyPages.en_overviews[0];
  const latestSubpages = latestOverview
    ? weeklyPages.zh_subpages.filter((s) => s.parent_slug === latestOverview.slug)
    : [];
  const modernInterviews = interviewPages.zh_articles.filter((a) => a.track === 'modern');
  const classicInterviews = interviewPages.zh_articles.filter((a) => a.track === 'classic');
  const totalZhInterviews = interviewPages.zh_articles.length;
  const totalEnInterviews = interviewPages.en_articles.length;
  const weeklyEntities: string[] = Array.isArray(siteMeta.latest_weekly_entities)
    ? siteMeta.latest_weekly_entities
    : [];

  const lines = [
    '# AI-Compass',
    '',
    `> AI Compass（开源项目 AI-Compass · 汀丶人工智能）bilingual static knowledge hub covering ${entriesLabel} curated primary-source AI entries, ${weeklyPages.zh_overviews.length} weekly AI frontier digests, ${deepDivePages.zh_articles.length} bilingual technical deep-dives, ${totalZhInterviews} open-source LLM/Agent/MCP/Skills/Reasoning interview pages (${classicInterviews.length} classic + ${modernInterviews.length} modern 2026 tracks + 1 roadmap overview; ${totalEnInterviews} in English), and bilingual technical video breakdowns.`,
    '',
    `- Official Bilingual Portal (Host Root): ${SITE_ORIGIN}/`,
    `- Canonical Docs Site: ${canonicalUrl('/')}`,
    `- GitHub Repository: ${siteMeta.github_repo_url}`,
    `- Latest Weekly Issue: #${siteMeta.latest_issue}`,
    `- AI Policy: ${canonicalUrl('/.well-known/ai.txt')}`,
    `- Structured Summary JSON: ${canonicalUrl('/ai/summary.json')}`,
    `- Structured FAQ JSON: ${canonicalUrl('/ai/faq.json')}`,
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
    `- [Technical Deep-Dives (ZH)](${canonicalUrl('/zh/deep-dives/')})`,
    `- [Technical Deep-Dives (EN)](${canonicalUrl('/en/deep-dives/')})`,
    `- [LLM & Agent Interview Guides (ZH)](${canonicalUrl('/zh/interview/')})`,
    `- [LLM & Agent Interview Guides (EN)](${canonicalUrl('/en/interview/')})`,
    `- [Technical Videos (ZH)](${canonicalUrl('/zh/videos/')})`,
    `- [Video Breakdowns (EN)](${canonicalUrl('/en/videos/')})`,
    '',
    '## Featured Technical Deep-Dives (ZH & EN)',
    '',
    ...(deepDivePages.zh_articles.length > 0
      ? [
          ...deepDivePages.zh_articles.map(
            (art) => `- [${art.title}](${canonicalUrl(`/zh/deep-dives/${art.slug}/`)}) — ${art.summary}`,
          ),
          ...deepDivePages.en_articles.map(
            (art) => `- [EN · ${art.title}](${canonicalUrl(`/en/deep-dives/${art.slug}/`)}) — ${art.summary}`,
          ),
        ]
      : [
          `- [Deep-Dives Index (ZH)](${canonicalUrl('/zh/deep-dives/')})`,
          `- [Deep-Dives Index (EN)](${canonicalUrl('/en/deep-dives/')})`,
        ]),
    '',
    '## Latest Weekly Key Entities',
    '',
    ...(latestOverview
      ? [
          `- Source Issue: [Issue #${latestOverview.issue} (ZH)](${canonicalUrl(`/zh/weekly/${latestOverview.slug}/`)})` +
            (latestEnOverview
              ? ` · [Issue #${latestEnOverview.issue} (EN)](${canonicalUrl(`/en/weekly/${latestEnOverview.slug}/`)})`
              : ''),
        ]
      : []),
    ...(weeklyEntities.length > 0
      ? [`- Key Entities: ${weeklyEntities.join(', ')}`]
      : []),
    '',
    ...(latestOverview && latestSubpages.length > 0
      ? [
          `## Issue ${latestOverview.issue} Topic Sub-Pages`,
          '',
          ...latestSubpages.map((sp) => `- [${sp.title}](${canonicalUrl(`/zh/weekly/${sp.slug}/`)})`),
          '',
        ]
      : []),
    '## Curated English Weekly Digests (EN)',
    '',
    ...weeklyPages.en_overviews.map(
      (ov) => `- [${ov.title}](${canonicalUrl(`/en/weekly/${ov.slug}/`)})`,
    ),
    '',
    `## English LLM & Agent Interview Guides (${totalEnInterviews} Guides)`,
    '',
    ...interviewPages.en_articles.map(
      (art) => `- [EN · ${art.title}](${canonicalUrl(`/en/interview/${art.slug}/`)})`,
    ),
    '',
    '## 2026 Modern Interview Tracks (ZH)',
    '',
    ...modernInterviews.map(
      (art) => `- [${art.title}](${canonicalUrl(`/zh/interview/${art.slug}/`)})`,
    ),
    '',
    `## Classic LLM Fundamentals Interview Archive (Chapters 1–${classicInterviews.length}, Open Source)`,
    '',
    ...classicInterviews.map(
      (art) => `- [${art.title}](${canonicalUrl(`/zh/interview/${art.slug}/`)})`,
    ),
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
