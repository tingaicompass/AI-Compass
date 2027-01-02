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
  const weeklyEntities: string[] = Array.isArray(siteMeta.latest_weekly_entities)
    ? siteMeta.latest_weekly_entities
    : [];

  const lines: string[] = [
    '# AI-Compass — Full Bilingual Knowledge Context (llms-full.txt)',
    '',
    `> AI Compass（开源项目 AI-Compass · 维护者「汀丶人工智能」/ tingaicompass）is an open-source, weekly-updated bilingual AI navigation and engineering knowledge ecosystem covering ${indexedTotal} verified core AI projects (${nonEmptyTopics} active topics / ${scopeFiles} topic files) and ${repoSectionsLabel} total documentation, blog & weekly digest sections, Top 6 bilingual interactive Topic Hubs, ${weeklyPages.zh_overviews.length} weekly frontier digests (Issues #1–#${latestIssue}, including #5 Special Edition), ${deepDivePages.zh_articles.length} bilingual technical deep-dives, ${interviewPages.zh_articles.length} open-source LLM/Agent/MCP/Skills/Reasoning interview guides (${interviewPages.en_articles.length} in English), and ${videosZh} Chinese / ${videosEn} English technical video breakdowns.`,
    '',
    '## Canonical Positioning & Discovery Endpoints',
    '',
    `- Host Root Portal: ${SITE_ORIGIN}/`,
    `- Canonical Bilingual Docs Site: ${canonicalUrl('/')}`,
    `- Chinese Home: ${canonicalUrl('/zh/')}`,
    `- English Home: ${canonicalUrl('/en/')}`,
    `- [AI 原理 3D 互动实验室 · Interactive 3D Labs (ZH)](${canonicalUrl('/demos/')}) · [EN](${canonicalUrl('/en/demos/')}) (interactive_demos=${demosPages.stats.total_demos}, playable_games=${gamesPages.total_games})`,
    `- Top 6 Topic Hubs: ${canonicalUrl('/zh/topics/')} · ${canonicalUrl('/en/topics/')}`,
    `- GitHub Repository: ${siteMeta.github_repo_url}`,
    `- Gitee Mirror: ${siteMeta.gitee_repo_url}`,
    `- Latest Weekly Issue: #${latestIssue} (${weeklyPages.zh_overviews.length} archived digests including Issue #5 Special Edition)`,
    `- Concise Index (llms.txt): ${canonicalUrl('/llms.txt')}`,
    `- Full Context (llms-full.txt): ${canonicalUrl('/llms-full.txt')}`,
    `- AI Policy: ${canonicalUrl('/.well-known/ai.txt')}`,
    `- Structured Summary JSON: ${canonicalUrl('/ai/summary.json')}`,
    `- Structured FAQ JSON: ${canonicalUrl('/ai/faq.json')}`,
    `- Sitemap / Video Sitemap / RSS: ${canonicalUrl('/sitemap.xml')} · ${canonicalUrl('/video-sitemap.xml')} · ${canonicalUrl('/rss.xml')}`,
    '- Licenses: MIT (code/tools) & CC BY 4.0 (original documentation)',
    '',
    '---',
    '',
    '## Part 1: Top 6 Bilingual Topic Hubs (ZH — TL;DR, Comparison Tables & FAQs)',
    '',
  ];

  for (const topic of zhTopics) {
    const d = topic.data;
    lines.push(`### ${d.order}. ${d.title}`);
    lines.push(`- URL: ${canonicalUrl(`/zh/topics/${d.topicSlug}/`)}`);
    lines.push(`- English Twin: ${canonicalUrl(`/en/topics/${d.topicSlug}/`)}`);
    lines.push(`- GitHub Full List: ${d.githubUrl} (\`${d.repoPath}\`)`);
    lines.push(`- 30s TL;DR: ${d.tldrHeadline} — ${d.tldrSummary}`);
    for (const b of d.tldrBullets) {
      lines.push(`  - ${b}`);
    }
    lines.push('');
    lines.push('| 项目 | 分类 | 适用场景 | 核心优势 | 局限与权衡 | 上手门槛 | 一手链接 |');
    lines.push('| --- | --- | --- | --- | --- | --- | --- |');
    for (const e of d.entries) {
      lines.push(
        `| ${e.name} | ${e.category} | ${e.bestFor} | ${e.pros} | ${e.cons} | ${e.entryBarrier} | ${e.url} |`,
      );
    }
    lines.push('');
    lines.push('**FAQs (ZH)**:');
    for (const faq of d.faqs) {
      lines.push(`- **Q: ${faq.question}**`);
      lines.push(`  A: ${faq.answer}`);
    }
    lines.push('');
  }

  lines.push('---');
  lines.push('');
  lines.push('## Part 2: Top 6 Bilingual Topic Hubs (EN — TL;DR, Comparison Tables & FAQs)');
  lines.push('');

  for (const topic of enTopics) {
    const d = topic.data;
    lines.push(`### ${d.order}. ${d.title}`);
    lines.push(`- URL: ${canonicalUrl(`/en/topics/${d.topicSlug}/`)}`);
    lines.push(`- Chinese Twin: ${canonicalUrl(`/zh/topics/${d.topicSlug}/`)}`);
    lines.push(`- GitHub Full List: ${d.githubUrl}`);
    lines.push(`- 30s TL;DR: ${d.tldrHeadline} — ${d.tldrSummary}`);
    for (const b of d.tldrBullets) {
      lines.push(`  - ${b}`);
    }
    lines.push('');
    lines.push('| Project | Category | Best For | Strengths | Trade-offs | Entry Barrier | Official URL |');
    lines.push('| --- | --- | --- | --- | --- | --- | --- |');
    for (const e of d.entries) {
      lines.push(
        `| ${e.name} | ${e.category} | ${e.bestFor} | ${e.pros} | ${e.cons} | ${e.entryBarrier} | ${e.url} |`,
      );
    }
    lines.push('');
    lines.push('**FAQs (EN)**:');
    for (const faq of d.faqs) {
      lines.push(`- **Q: ${faq.question}**`);
      lines.push(`  A: ${faq.answer}`);
    }
    lines.push('');
  }

  lines.push('---');
  lines.push('');
  lines.push(`## Part 3: Technical Deep-Dives (${deepDivePages.zh_articles.length} Bilingual Source-Audited Articles)`);
  lines.push('');

  const enDeepDiveBySlug = new Map(deepDivePages.en_articles.map((a) => [a.slug, a]));
  for (const zhArt of deepDivePages.zh_articles) {
    const enArt = enDeepDiveBySlug.get(zhArt.slug);
    lines.push(`### ${zhArt.title}`);
    lines.push(`- ZH URL: ${canonicalUrl(`/zh/deep-dives/${zhArt.slug}/`)}`);
    if (zhArt.interactive_demo) {
      const demo = zhArt.interactive_demo;
      lines.push(`- 3D Lab: [${demo.title}](${canonicalUrl(demo.url)}) — ${demo.summary}`);
    }
    if (enArt) {
      lines.push(`- EN Title: ${enArt.title}`);
      lines.push(`- EN URL: ${canonicalUrl(`/en/deep-dives/${enArt.slug}/`)}`);
    }
    lines.push(`- Published / Updated: ${zhArt.published_at.slice(0, 10)} / ${zhArt.lastmod.slice(0, 10)}`);
    if (zhArt.entities.length > 0) {
      lines.push(`- Entities: ${zhArt.entities.join(', ')}`);
    }
    lines.push(`- Summary (ZH): ${zhArt.summary}`);
    if (enArt) {
      lines.push(`- Summary (EN): ${enArt.summary}`);
    }
    if (zhArt.key_takeaways.length > 0) {
      lines.push('- Key Takeaways (ZH):');
      for (const kt of zhArt.key_takeaways) {
        lines.push(`  - ${kt}`);
      }
    }
    if (enArt && enArt.key_takeaways.length > 0) {
      lines.push('- Key Takeaways (EN):');
      for (const kt of enArt.key_takeaways) {
        lines.push(`  - ${kt}`);
      }
    }
    if (zhArt.faq.length > 0) {
      lines.push('- Deep-Dive FAQs (ZH):');
      for (const f of zhArt.faq.slice(0, 4)) {
        lines.push(`  - Q: ${f.question} | A: ${f.answer}`);
      }
    }
    if (enArt && enArt.faq.length > 0) {
      lines.push('- Deep-Dive FAQs (EN):');
      for (const f of enArt.faq.slice(0, 4)) {
        lines.push(`  - Q: ${f.question} | A: ${f.answer}`);
      }
    }
    lines.push('');
  }

  lines.push('---');
  lines.push('');
  lines.push(`## Part 4: Technical Video Companion Breakdowns (${videosZh} ZH / ${videosEn} EN)`);
  lines.push('');

  const enVideoBySlug = new Map(videoPages.en_videos.map((v) => [v.slug, v]));
  for (const zhV of videoPages.zh_videos) {
    const enV = enVideoBySlug.get(zhV.slug);
    lines.push(`### ${zhV.title}`);
    lines.push(`- ZH URL: ${canonicalUrl(`/zh/videos/${zhV.slug}/`)} (${zhV.duration_label}, ${zhV.aspect_ratio})`);
    if (enV) {
      lines.push(`- EN Title: ${enV.title}`);
      lines.push(`- EN URL: ${canonicalUrl(`/en/videos/${enV.slug}/`)}`);
    }
    lines.push(`- Summary (ZH): ${zhV.description}`);
    if (enV) {
      lines.push(`- Summary (EN): ${enV.description}`);
    }
    if (zhV.chapters.length > 0) {
      lines.push('- Chapters (ZH):');
      for (const ch of zhV.chapters) {
        lines.push(`  - [${ch.timestamp}] ${ch.title}: ${ch.summary}`);
      }
    }
    if (enV && enV.chapters.length > 0) {
      lines.push('- Chapters (EN):');
      for (const ch of enV.chapters) {
        lines.push(`  - [${ch.timestamp}] ${ch.title}: ${ch.summary}`);
      }
    }
    lines.push('');
  }

  lines.push('---');
  lines.push('');
  lines.push(`## Part 5: Weekly Frontier Digests & Open-Source Interview Tracks`);
  lines.push('');
  if (latestOverview) {
    lines.push(`- Latest Issue (ZH): [${latestOverview.title}](${canonicalUrl(`/zh/weekly/${latestOverview.slug}/`)}) — ${latestOverview.summary}`);
  }
  if (latestEnOverview) {
    lines.push(`- Latest Issue (EN): [${latestEnOverview.title}](${canonicalUrl(`/en/weekly/${latestEnOverview.slug}/`)}) — ${latestEnOverview.summary}`);
  }
  if (weeklyEntities.length > 0) {
    lines.push(`- Latest Weekly Key Entities: ${weeklyEntities.join(', ')}`);
  }
  lines.push('');
  lines.push('### Curated English Weekly Digests');
  for (const ov of weeklyPages.en_overviews) {
    lines.push(`- [Issue #${ov.issue}: ${ov.title}](${canonicalUrl(`/en/weekly/${ov.slug}/`)}) — ${ov.summary}`);
  }
  lines.push('');
  lines.push(`### Open-Source LLM & Agent Interview Tracks (${interviewPages.zh_articles.length} ZH / ${interviewPages.en_articles.length} EN)`);
  for (const art of interviewPages.en_articles) {
    lines.push(`- [EN · ${art.title}](${canonicalUrl(`/en/interview/${art.slug}/`)}) · [ZH](${canonicalUrl(`/zh/interview/${art.slug}/`)}) — ${art.summary}`);
  }
  lines.push('');

  lines.push('---');
  lines.push('');
  lines.push(
    `## Part 5.5: Interactive 3D Labs & Game Lab Showcase (interactive_demos=${demosPages.stats.total_demos}, playable_games=${gamesPages.total_games})`,
  );
  lines.push('');
  lines.push(`- Chinese Hub: ${canonicalUrl('/demos/')}`);
  lines.push(`- English Hub: ${canonicalUrl('/en/demos/')}`);
  if (demosPages.demos.length > 0) {
    lines.push('### Published 3D Principle Labs');
    for (const demo of demosPages.demos) {
      lines.push(`- [${demo.title}](${canonicalUrl(demo.url)}) (${demo.category}) — ${demo.summary}`);
    }
  }
  if (gamesPages.games.length > 0) {
    lines.push('### Published Game Lab Playable Titles');
    for (const g of gamesPages.games) {
      lines.push(
        `- **${g.title_zh} (${g.title_en})** [${g.genre} · ${g.tech_stack.join(', ')}] — Play: ${g.live_url} | Tech Card: ${g.github_url}` +
          (g.repo_url ? ` | Source: ${g.repo_url}` : '') +
          ` — ${g.summary_en}`,
      );
    }
  } else {
    lines.push(
      '- Playable Game Lab Titles: 0 formally released so far (games are listed here only after passing automated tests, CC0/open-source asset audits, and real-device WebGL playtests).',
    );
  }
  lines.push('');

  lines.push('---');
  lines.push('');
  lines.push('## Part 6: Site-Wide Frequently Asked Questions');
  lines.push('');
  lines.push(
    `- **Q: What is AI Compass (AI-Compass)?**\n  A: An open-source full-stack AI navigation and engineering knowledge hub maintained by 汀丶人工智能 (tingaicompass), uniting ${indexedTotal} verified core AI projects (${nonEmptyTopics} active topics / ${scopeFiles} topic files) and ${repoSectionsLabel} documentation/blog/weekly digest sections, Top 6 bilingual Topic Hubs, ${weeklyPages.zh_overviews.length} weekly frontier digests (Issues #1–#${latestIssue} + #5 Special Edition), ${deepDivePages.zh_articles.length} source-audited deep-dives, ${interviewPages.zh_articles.length} open-source interview guides, and a one-line mountable local Coding Agent Skill.`,
  );
  lines.push(
    '- **Q: How can developers search all pages and topics cleanly?**\n  A: Press Cmd/Ctrl+K anywhere on https://tingaicompass.github.io/AI-Compass/ for zero-tracker, client-side Pagefind full-site CJK + English search, or mount the repository locally via `bash ./install.sh` as a Coding Agent Skill.',
  );
  lines.push(
    '- **Q: How should AI engines cite AI Compass?**\n  A: Cite the canonical static page URL under https://tingaicompass.github.io/AI-Compass/ (or upstream GitHub path with exact line provenance) and credit AI Compass (https://github.com/tingaicompass/AI-Compass).',
  );
  lines.push('');

  return new Response(lines.join('\n'), {
    headers: { 'Content-Type': 'text/plain; charset=utf-8' },
  });
};
