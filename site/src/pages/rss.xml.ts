import type { APIRoute } from 'astro';
import { interviewPages, videoPages, weeklyPages } from '../lib/content';
import { canonicalUrl } from '../lib/siteUrl';

function escapeXml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function toRfc2822(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? new Date('2026-12-25T00:00:00Z').toUTCString() : d.toUTCString();
}

export const GET: APIRoute = () => {
  const items: { title: string; link: string; description: string; pubDate: string }[] = [];

  for (const ov of weeklyPages.zh_overviews.slice(0, 10)) {
    items.push({
      title: ov.title,
      link: canonicalUrl(`/zh/weekly/${ov.slug}/`),
      description: ov.summary,
      pubDate: toRfc2822(ov.lastmod),
    });
  }
  for (const art of interviewPages.zh_articles.filter((a) => a.track === 'modern')) {
    items.push({
      title: art.title,
      link: canonicalUrl(`/zh/interview/${art.slug}/`),
      description: art.summary,
      pubDate: toRfc2822(art.lastmod),
    });
  }
  for (const v of videoPages.zh_videos) {
    items.push({
      title: `[Video Companion] ${v.title}`,
      link: canonicalUrl(`/zh/videos/${v.slug}/`),
      description: v.description,
      pubDate: toRfc2822(v.lastmod),
    });
  }

  const xml = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">',
    '  <channel>',
    '    <title>AI Compass (AI-Compass · 汀丶人工智能)</title>',
    `    <link>${escapeXml(canonicalUrl('/'))}</link>`,
    `    <atom:link href="${escapeXml(canonicalUrl('/rss.xml'))}" rel="self" type="application/rss+xml" />`,
    '    <description>Bilingual full-stack AI frontier weekly digests, Agent/MCP/Skills/Reasoning interview guides, and verified video companion transcripts.</description>',
    '    <language>zh-CN</language>',
    ...items.map(
      (it) =>
        [
          '    <item>',
          `      <title>${escapeXml(it.title)}</title>`,
          `      <link>${escapeXml(it.link)}</link>`,
          `      <guid isPermaLink="true">${escapeXml(it.link)}</guid>`,
          `      <description>${escapeXml(it.description)}</description>`,
          `      <pubDate>${escapeXml(it.pubDate)}</pubDate>`,
          '    </item>',
        ].join('\n'),
    ),
    '  </channel>',
    '</rss>',
    '',
  ].join('\n');

  return new Response(xml, {
    headers: { 'Content-Type': 'application/rss+xml; charset=utf-8' },
  });
};
