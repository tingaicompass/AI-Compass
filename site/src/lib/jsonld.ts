import { siteMeta, demosPages, gamesPages, type InteractiveDemoEntry, type DemosPagesBundle, type GameShowcaseEntry, type DeepDiveArticle, type DeepDiveFaqItem, type VideoEntry } from './content';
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

export function buildBreadcrumbJsonLd(
  items: { name: string; relPath: string }[],
): Record<string, unknown> {
  return {
    '@context': 'https://schema.org',
    '@type': 'BreadcrumbList',
    itemListElement: items.map((it, idx) => ({
      '@type': 'ListItem',
      position: idx + 1,
      name: it.name,
      item: canonicalUrl(it.relPath),
    })),
  };
}

/**
 * Emit FAQPage structured data only when the page visibly renders the same Q&A entries.
 */
export function buildFaqPageJsonLd(
  faq: DeepDiveFaqItem[],
  relPath: string,
): Record<string, unknown> | null {
  const valid = faq.filter((item) => item.question.trim() && item.answer.trim());
  if (valid.length === 0) {
    return null;
  }
  return {
    '@context': 'https://schema.org',
    '@type': 'FAQPage',
    url: canonicalUrl(relPath),
    mainEntity: valid.map((item) => ({
      '@type': 'Question',
      name: item.question,
      acceptedAnswer: {
        '@type': 'Answer',
        text: item.answer,
      },
    })),
  };
}

export function buildInteractiveDemoJsonLd(demo: InteractiveDemoEntry): Record<string, unknown> {
  const url = canonicalUrl(demo.url);
  return {
    '@context': 'https://schema.org',
    '@type': ['SoftwareApplication', 'LearningResource'],
    '@id': `${url}#lab`,
    name: demo.title,
    description: demo.summary,
    url,
    image: canonicalUrl(demo.poster_url),
    applicationCategory: 'EducationalApplication',
    operatingSystem: 'Web',
    isAccessibleForFree: true,
    inLanguage: demo.locale,
    teaches: demo.category,
    dateModified: demo.lastmod,
    ...(demo.tags.length ? { keywords: demo.tags } : {}),
    isBasedOn: canonicalUrl(demo.article_url),
    isPartOf: { '@id': canonicalUrl('/demos/') },
  };
}

export function buildInteractiveDemosHubJsonLd(
  bundle: DemosPagesBundle = demosPages,
  locale: 'zh-CN' | 'en' = 'zh-CN',
): Record<string, unknown> {
  const isEn = locale === 'en';
  const relPath = isEn ? '/en/demos/' : '/demos/';
  const url = canonicalUrl(relPath);
  const demoItems = (bundle.demos || []).map((demo) => buildInteractiveDemoJsonLd(demo));
  const gameItems = (gamesPages.games || []).map((game: GameShowcaseEntry) => ({
    '@type': 'VideoGame',
    name: isEn ? game.title_en : `${game.title_zh} (${game.title_en})`,
    description: isEn ? game.summary_en || game.summary_zh : game.summary_zh,
    url: game.live_url,
    applicationCategory: 'Game',
    operatingSystem: 'Web',
    isAccessibleForFree: true,
    genre: game.genre,
    inLanguage: locale,
    dateModified: game.lastmod,
    ...(game.cover_url ? { image: canonicalUrl(game.cover_url) } : {}),
    ...(game.repo_url ? { codeRepository: game.repo_url } : {}),
    isPartOf: { '@id': url },
  }));
  const allItems = [...demoItems, ...gameItems];
  const baseHub = bundle.json_ld && typeof bundle.json_ld === 'object' ? bundle.json_ld : {};
  return {
    ...baseHub,
    '@context': 'https://schema.org',
    '@type': 'CollectionPage',
    '@id': url,
    name: isEn ? 'AI Interactive 3D Labs & Game Lab Showcase' : 'AI 原理 3D 互动实验室与游戏展厅',
    url,
    inLanguage: locale,
    isPartOf: { '@id': WEBSITE_ID },
    mainEntity: {
      '@type': 'ItemList',
      numberOfItems: allItems.length,
      itemListElement: allItems.map((item, index) => ({
        '@type': 'ListItem',
        position: index + 1,
        item,
      })),
    },
  };
}

/**
 * Deep-dive canonical page structured data:
 * Always emits TechArticle + BreadcrumbList, and conditionally emits FAQPage
 * strictly when visible FAQ entries exist for that locale.
 */
export function buildDeepDiveJsonLd(
  article: DeepDiveArticle,
  relPath: string,
  breadcrumbs: { name: string; relPath: string }[],
): Record<string, unknown>[] {
  const articleSchema: Record<string, unknown> = {
    ...buildTechArticleJsonLd({
      title: article.title,
      description: article.summary,
      relPath,
      inLanguage: article.locale,
      datePublished: article.published_at,
      dateModified: article.updated_at || article.lastmod,
      keywords: article.entities,
    }),
    ...(article.entities.length > 0
      ? {
          about: article.entities.map((name) => ({
            '@type': 'Thing',
            name,
          })),
        }
      : {}),
    ...(article.primary_sources.length > 0
      ? {
          citation: article.primary_sources.map((src) => ({
            '@type': 'CreativeWork',
            name: src.label,
            url: src.url,
          })),
        }
      : {}),
  };

  const blocks: Record<string, unknown>[] = [
    articleSchema,
    buildBreadcrumbJsonLd(breadcrumbs),
  ];

  if (article.interactive_demo) {
    const demo = buildInteractiveDemoJsonLd(article.interactive_demo);
    articleSchema.hasPart = { '@id': demo['@id'] };
    blocks.push(demo);
  }
  const faqSchema = buildFaqPageJsonLd(article.faq, relPath);
  if (faqSchema) {
    blocks.push(faqSchema);
  }
  return blocks;
}

export function buildTopicHubJsonLd(opts: {
  title: string;
  description: string;
  relPath: string;
  inLanguage: 'zh-CN' | 'en';
  dateModified: string;
  githubUrl: string;
  keywords: string[];
  entries: { name: string; bestFor: string; url: string }[];
  faqs: DeepDiveFaqItem[];
  breadcrumbs: { name: string; relPath: string }[];
}): Record<string, unknown>[] {
  const pageUrl = canonicalUrl(opts.relPath);
  const collectionSchema: Record<string, unknown> = {
    '@context': 'https://schema.org',
    '@type': 'CollectionPage',
    name: opts.title,
    description: opts.description,
    url: pageUrl,
    inLanguage: opts.inLanguage,
    dateModified: opts.dateModified,
    author: { '@id': PERSON_ID },
    publisher: { '@id': PERSON_ID },
    isPartOf: { '@id': WEBSITE_ID },
    sameAs: [opts.githubUrl],
    keywords: opts.keywords,
    mainEntity: {
      '@type': 'ItemList',
      numberOfItems: opts.entries.length,
      itemListElement: opts.entries.map((entry, idx) => ({
        '@type': 'ListItem',
        position: idx + 1,
        name: entry.name,
        description: entry.bestFor,
        url: entry.url,
      })),
    },
  };

  const blocks: Record<string, unknown>[] = [
    collectionSchema,
    buildBreadcrumbJsonLd(opts.breadcrumbs),
  ];

  const faqSchema = buildFaqPageJsonLd(opts.faqs, opts.relPath);
  if (faqSchema) {
    blocks.push(faqSchema);
  }
  return blocks;
}

/**
 * Video page structured data:
 * Emits Schema.org VideoObject + Clip chapters when an official embedded player is configured.
 */
export function buildVideoJsonLd(
  video: VideoEntry,
  relPath: string,
): Record<string, unknown> {
  const pageUrl = canonicalUrl(relPath);

  if (video.has_real_embeddable_player && video.embed_url) {
    const hasPart = video.chapters.map((ch) => ({
      '@type': 'Clip',
      name: ch.title,
      startOffset: ch.start_sec,
      endOffset: ch.end_sec,
      url: ch.watch_jump_url || `${pageUrl}#chapter-${ch.start_sec}`,
    }));
    const sameAsUrls = Array.from(
      new Set([
        ...(video.watch_url ? [video.watch_url] : []),
        ...video.platform_links.map((l) => l.url).filter(Boolean),
      ]),
    );

    return {
      '@context': 'https://schema.org',
      '@type': 'VideoObject',
      name: video.title,
      description: video.description,
      thumbnailUrl: video.thumbnail_url || `${SITE_ORIGIN}/assets/og-cover.jpg`,
      uploadDate: video.upload_date,
      duration: video.duration_iso,
      embedUrl: video.embed_url,
      ...(sameAsUrls.length > 0 ? { sameAs: sameAsUrls } : {}),
      url: pageUrl,
      inLanguage: video.locale,
      author: { '@id': PERSON_ID },
      publisher: { '@id': PERSON_ID },
      isPartOf: { '@id': WEBSITE_ID },
      ...(hasPart.length > 0 ? { hasPart } : {}),
    };
  }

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
