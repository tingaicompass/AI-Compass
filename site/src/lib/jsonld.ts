import { siteMeta, type VideoCompanionEntry } from './content';
import { SITE_ORIGIN, SITE_BASE, canonicalUrl } from './siteUrl';

export const PERSON_ID = `${SITE_ORIGIN}/#person`;
export const PROJECT_ID = `${SITE_ORIGIN}${SITE_BASE}#project`;
export const WEBSITE_ID = `${SITE_ORIGIN}${SITE_BASE}#website`;

/**
 * Three-layer canonical Schema.org graph:
 * 1. Person (maintainer entity + verified cross-platform sameAs)
 * 2. SoftwareSourceCode / CreativeWork (AI-Compass open-source repository)
 * 3. WebSite (AI Compass bilingual static hub)
 */
export function buildCoreEntityGraph(): Record<string, unknown> {
  const schema = siteMeta.entities?.schema_org || {};
  const person = schema.person || {};
  const work = schema.creative_work || {};
  const website = schema.website || {};

  return {
    '@context': 'https://schema.org',
    '@graph': [
      {
        '@type': 'Person',
        '@id': PERSON_ID,
        name: person.name || '汀丶人工智能',
        alternateName: person.alternateName || ['AI Compass', 'Ting AI Compass', 'tingaicompass'],
        url: `${SITE_ORIGIN}/`,
        description:
          person.description ||
          'Maintainer of AI-Compass, an open-source full-stack AI navigation and engineering knowledge ecosystem.',
        sameAs: Array.isArray(person.sameAs) ? person.sameAs : [],
      },
      {
        '@type': ['SoftwareSourceCode', 'CreativeWork'],
        '@id': PROJECT_ID,
        name: work.name || 'AI-Compass',
        alternateName: work.alternateName || ['AI Compass'],
        codeRepository: work.codeRepository || 'https://github.com/tingaicompass/AI-Compass',
        url: work.url || 'https://github.com/tingaicompass/AI-Compass',
        sameAs: [
          'https://gitee.com/tingaicompass/ai-compass',
          canonicalUrl('/'),
        ],
        author: { '@id': PERSON_ID },
        inLanguage: work.inLanguage || ['zh-CN', 'en'],
        keywords: work.keywords || ['AI-Compass', 'LLM', 'AI Agents', 'MCP'],
      },
      {
        '@type': 'WebSite',
        '@id': WEBSITE_ID,
        name: website.name || 'AI Compass',
        alternateName: website.alternateName || ['AI-Compass Bilingual Knowledge Hub'],
        url: canonicalUrl('/'),
        inLanguage: website.inLanguage || ['zh-CN', 'en'],
        publisher: { '@id': PERSON_ID },
        about: { '@id': PROJECT_ID },
      },
    ],
  };
}

export function buildTechArticleJsonLd(opts: {
  title: string;
  description: string;
  relPath: string;
  inLanguage: 'zh-CN' | 'en';
  dateModified: string;
  datePublished?: string;
  keywords?: string[];
}): Record<string, unknown> {
  return {
    '@context': 'https://schema.org',
    '@type': 'TechArticle',
    headline: opts.title,
    description: opts.description,
    url: canonicalUrl(opts.relPath),
    mainEntityOfPage: canonicalUrl(opts.relPath),
    inLanguage: opts.inLanguage,
    datePublished: opts.datePublished || opts.dateModified,
    dateModified: opts.dateModified,
    author: { '@id': PERSON_ID },
    publisher: { '@id': PERSON_ID },
    isPartOf: { '@id': WEBSITE_ID },
    ...(opts.keywords && opts.keywords.length > 0 ? { keywords: opts.keywords } : {}),
  };
}

/**
 * Conditional Video Companion JSON-LD:
 * - Real embeddable player -> VideoObject + hasPart (Clip) chapters
 * - Non-embeddable platform -> honest TechArticle downgrade (NEVER fabricates VideoObject)
 */
export function buildVideoCompanionJsonLd(
  video: VideoCompanionEntry,
  relPath: string,
): Record<string, unknown> {
  const pageUrl = canonicalUrl(relPath);

  if (video.has_real_embeddable_player && video.embed_url) {
    const hasPart = video.chapters.map((ch) => ({
      '@type': 'Clip',
      name: ch.title,
      startOffset: ch.start_sec,
      endOffset: ch.end_sec,
      url: `${pageUrl}?t=${ch.start_sec}`,
    }));

    return {
      '@context': 'https://schema.org',
      '@type': 'VideoObject',
      name: video.title,
      description: video.description,
      thumbnailUrl: video.thumbnail_url || canonicalUrl('/'),
      uploadDate: video.upload_date,
      duration: video.duration_iso,
      embedUrl: video.embed_url,
      ...(video.watch_url ? { contentUrl: video.watch_url } : {}),
      url: pageUrl,
      inLanguage: video.locale,
      author: { '@id': PERSON_ID },
      publisher: { '@id': PERSON_ID },
      isPartOf: { '@id': WEBSITE_ID },
      ...(hasPart.length > 0 ? { hasPart } : {}),
    };
  }

  // Honest downgrade to TechArticle when no real embeddable player exists
  return buildTechArticleJsonLd({
    title: video.title,
    description: video.description,
    relPath,
    inLanguage: video.locale,
    datePublished: video.upload_date,
    dateModified: video.lastmod,
    keywords: video.tags,
  });
}
