import type { APIRoute } from 'astro';
import { videoPages, type VideoEntry } from '../lib/content';
import { SITE_ORIGIN, canonicalUrl } from '../lib/siteUrl';

function escapeXml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

function renderVideoUrlEntry(video: VideoEntry, relPath: string): string {
  const loc = canonicalUrl(relPath);
  const durationSec = Math.max(1, Math.round(video.duration_ms / 1000));
  const thumb = video.thumbnail_url || `${SITE_ORIGIN}/assets/og-cover.jpg`;
  const playerLoc = video.embed_url!;
  return [
    '  <url>',
    `    <loc>${escapeXml(loc)}</loc>`,
    '    <video:video>',
    `      <video:thumbnail_loc>${escapeXml(thumb)}</video:thumbnail_loc>`,
    `      <video:title>${escapeXml(video.title)}</video:title>`,
    `      <video:description>${escapeXml(video.description)}</video:description>`,
    `      <video:player_loc>${escapeXml(playerLoc)}</video:player_loc>`,
    `      <video:duration>${durationSec}</video:duration>`,
    `      <video:publication_date>${escapeXml(video.upload_date)}</video:publication_date>`,
    '    </video:video>',
    '  </url>',
  ].join('\n');
}

export const GET: APIRoute = () => {
  // ONLY include video pages backed by a REAL embeddable player
  const entries: string[] = [];
  for (const v of videoPages.zh_videos) {
    if (v.include_in_video_sitemap && v.has_real_embeddable_player && v.embed_url) {
      entries.push(renderVideoUrlEntry(v, `/zh/videos/${v.slug}/`));
    }
  }
  for (const v of videoPages.en_videos) {
    if (v.include_in_video_sitemap && v.has_real_embeddable_player && v.embed_url) {
      entries.push(renderVideoUrlEntry(v, `/en/videos/${v.slug}/`));
    }
  }

  const xml = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:video="http://www.google.com/schemas/sitemap-video/1.1">',
    ...entries,
    '</urlset>',
    '',
  ].join('\n');

  return new Response(xml, {
    headers: { 'Content-Type': 'application/xml; charset=utf-8' },
  });
};
