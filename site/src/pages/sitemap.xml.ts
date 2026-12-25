import type { APIRoute } from 'astro';
import { getAllSitemapEntries } from '../lib/content';
import { canonicalUrl } from '../lib/siteUrl';

function escapeXml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

export const GET: APIRoute = () => {
  const entries = getAllSitemapEntries();
  const lines = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
    ...entries.map(
      (e) =>
        `  <url>\n    <loc>${escapeXml(canonicalUrl(e.relPath))}</loc>\n    <lastmod>${escapeXml(e.lastmod)}</lastmod>\n  </url>`,
    ),
    '</urlset>',
    '',
  ];
  return new Response(lines.join('\n'), {
    headers: { 'Content-Type': 'application/xml; charset=utf-8' },
  });
};
