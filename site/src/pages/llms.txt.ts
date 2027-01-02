import type { APIRoute } from 'astro';
import { deepDivePages, demosPages, gamesPages, interviewPages, projectsExplorerMeta, siteMeta, videoPages, weeklyPages } from '../lib/content';
import { SITE_ORIGIN, canonicalUrl } from '../lib/siteUrl';
import { getAllTopics } from '../lib/topics';

export const GET: APIRoute = async () => {
  const { zh: zhTopics, en: enTopics } = await getAllTopics();
  const brandProfile = siteMeta.brand_profile || {};
  const repoSectionsLabel = String(brandProfile.metrics?.repo_sections_label || brandProfile.metrics?.curated_entries_label || '5,500+');
  const indexedTotal = projectsExplorerMeta.summary.total;
  const nonEmptyTopics = projectsExplorerMeta.topics.filter((t) => t.total > 0).length;
  const scopeFiles = projectsExplorerMeta.scope_files || projectsExplorerMeta.topics.length;
  const videosZh = videoPages.zh_videos.length;
  const videosEn = videoPages.en_videos.length;
  const latestIssue = Number(siteMeta.latest_issue || 72);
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
  const digestCountLabel =
    weeklyPages.zh_overviews.length === latestIssue
      ? `${latestIssue} weekly AI frontier digests (Issues #1–#${latestIssue})`
      : `${weeklyPages.zh_overviews.length} weekly AI frontier digests (Issues #1–#${latestIssue}, including #5 Special Edition)`;

  const enTopicBySlug = new Map(enTopics.map((t) => [t.data.topicSlug, t]));

  const lines = [
    '# AI-Compass',
    '',
    `> AI Compass（开源项目 AI-Compass · 汀丶人工智能）bilingual static knowledge hub covering ${indexedTotal} verified core AI projects (${nonEmptyTopics} active topics / ${scopeFiles} topic files) and ${repoSectionsLabel} documentation, blog & weekly digest sections, Top ${zhTopics.length} bilingual interactive Topic Hubs, ${digestCountLabel}, ${deepDivePages.zh_articles.length} bilingual technical deep-dives, ${totalZhInterviews} open-source LLM/Agent/MCP/Skills/Reasoning interview pages (${classicInterviews.length} classic + ${modernInterviews.length} modern 2026 tracks + 1 roadmap overview; ${totalEnInterviews} in English), and ${videosZh} Chinese / ${videosEn} English technical video breakdowns.`,
    '',
    `- Official Bilingual Portal (Host Root): ${SITE_ORIGIN}/`,
    `- Canonical Docs Site: ${canonicalUrl('/')}`,
    `- GitHub Repository: ${siteMeta.github_repo_url}`,
    `- Latest Weekly Issue: #${latestIssue} (${weeklyPages.zh_overviews.length} total archived issues including Issue #5 Special Edition)`,
    `- Full Context Index (llms-full.txt): ${canonicalUrl('/llms-full.txt')}`,
    `- AI Policy: ${canonicalUrl('/.well-known/ai.txt')}`,
    `- Structured Summary JSON: ${canonicalUrl('/ai/summary.json')}`,
    `- Structured FAQ JSON: ${canonicalUrl('/ai/faq.json')}`,
    `- Projects Index JSON: ${canonicalUrl('/data/projects_explorer.json')}`,
    `- Projects Health Summary: total=${projectsExplorerMeta.summary.total}, active=${projectsExplorerMeta.summary.active}, stale=${projectsExplorerMeta.summary.stale}, archived=${projectsExplorerMeta.summary.archived}, dead=${projectsExplorerMeta.summary.dead}, open_source=${projectsExplorerMeta.summary.open_source}, with_image=${projectsExplorerMeta.summary.with_image} (default recommendation filter: status=active)`,
    `- Interactive Labs & Game Lab Summary: interactive_demos=${demosPages.stats.total_demos}, playable_games=${gamesPages.total_games} (ZH: ${canonicalUrl('/demos/')} · EN: ${canonicalUrl('/en/demos/')})`,
    `- Sitemap: ${canonicalUrl('/sitemap.xml')}`,
    `- Video Sitemap: ${canonicalUrl('/video-sitemap.xml')}`,
    `- RSS Feed: ${canonicalUrl('/rss.xml')}`,
    '',
    '## Bilingual Entry Points',
    '',
    `- [Chinese Home](${canonicalUrl('/zh/')})`,
    `- [English Home](${canonicalUrl('/en/')})`,
    `- [Top 6 Topic Hubs (ZH)](${canonicalUrl('/zh/topics/')})`,
    `- [Top 6 Topic Hubs (EN)](${canonicalUrl('/en/topics/')})`,
    `- [AI 原理 3D 互动实验室 · Interactive 3D Labs (ZH)](${canonicalUrl('/demos/')}) · ${demosPages.stats.total_demos} labs, ${gamesPages.total_games} playable games`,
    `- [AI Interactive 3D Labs & Game Lab Showcase (EN)](${canonicalUrl('/en/demos/')})`,
    `- [Interactive Projects Explorer (ZH)](${canonicalUrl('/zh/explore/')})`,
    `- [Interactive Projects Explorer (EN)](${canonicalUrl('/en/explore/')})`,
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
    '## Interactive 3D Labs & Game Lab Showcase',
    '',
    `- Interactive Labs Count: ${demosPages.stats.total_demos} | Playable Games Count (playable_games): ${gamesPages.total_games}`,
    `- Hubs: [3D Labs & Game Lab (ZH)](${canonicalUrl('/demos/')}) · [3D Labs & Game Lab (EN)](${canonicalUrl('/en/demos/')})`,
    ...(demosPages.demos.length > 0
      ? demosPages.demos.map((d) => `- Lab: [${d.title}](${canonicalUrl(d.url)}) — ${d.summary}`)
      : []),
    ...(gamesPages.games.length > 0
      ? gamesPages.games.map(
          (g) =>
            `- Game: [${g.title_zh} (${g.title_en})](${g.live_url}) [${g.genre}] · [Tech Card](${g.github_url})` +
            (g.repo_url ? ` · [Source Repo](${g.repo_url})` : '') +
            ` — ${g.summary_en}`,
        )
      : ['- Playable Games Status: 0 formally published so far (strict real-device WebGL & license release gate).']),
    '',
    '## Top 6 Bilingual Topic Hubs (ZH & EN)',
    '',
    ...zhTopics.map((zhT) => {
      const enT = enTopicBySlug.get(zhT.data.topicSlug);
      const zhUrl = canonicalUrl(`/zh/topics/${zhT.data.topicSlug}/`);
      const enUrl = canonicalUrl(`/en/topics/${zhT.data.topicSlug}/`);
      return enT
        ? `- [${zhT.data.title} (ZH)](${zhUrl}) · [${enT.data.title} (EN)](${enUrl}) — ${enT.data.tldrHeadline}`
        : `- [${zhT.data.title} (ZH)](${zhUrl}) — ${zhT.data.tldrHeadline}`;
    }),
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
    `## Technical Video Breakdowns (${videosZh} ZH / ${videosEn} EN)`,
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
