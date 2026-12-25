import type { APIRoute } from 'astro';
import { canonicalUrl } from '../lib/siteUrl';

export const GET: APIRoute = () => {
  const body = [
    '# AI-Compass Static Site robots.txt',
    'User-agent: OAI-SearchBot',
    'Allow: /',
    '',
    'User-agent: Claude-SearchBot',
    'Allow: /',
    '',
    'User-agent: PerplexityBot',
    'Allow: /',
    '',
    'User-agent: *',
    'Allow: /',
    '',
    `Sitemap: ${canonicalUrl('/sitemap.xml')}`,
    `Sitemap: ${canonicalUrl('/video-sitemap.xml')}`,
    '',
  ].join('\n');

  return new Response(body, {
    headers: { 'Content-Type': 'text/plain; charset=utf-8' },
  });
};
