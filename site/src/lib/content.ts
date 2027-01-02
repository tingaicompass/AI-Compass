import siteMetaRaw from '../data/generated/site_meta.json';
import weeklyPagesRaw from '../data/generated/weekly_pages.json';
import interviewPagesRaw from '../data/generated/interview_pages.json';
import videoPagesRaw from '../data/generated/video_pages.json';
import demosPagesRaw from '../data/generated/demos_pages.json';
import gamesPagesRaw from '../data/generated/games_pages.json';
import deepDivePagesRaw from '../data/generated/deep_dive_pages.json';
import projectsExplorerMetaRaw from '../data/generated/projects_explorer_meta.json';
import { TOP_TOPIC_SLUGS, TOPICS_LASTMOD } from './topics';

export interface ExternalSource {
  label: string;
  url: string;
}

export interface WeeklyHighlightItem {
  index: string;
  title: string;
  anchor_id: string;
  category: string;
  note: string;
  subpage_slug?: string | null;
}

export interface WeeklySubpageSummary {
  slug: string;
  part_label: string;
  section_heading: string;
  title: string;
  summary: string;
  item_count: number;
  start_line: number;
  end_line: number;
  github_url: string;
}

export interface WeeklyParsedItem {
  title: string;
  anchor_id: string;
  summary: string;
  features: string;
  mechanism: string;
  use_cases: string;
  sources: ExternalSource[];
  start_line: number;
  end_line: number;
  github_url: string;
}

export interface DeepDiveRef {
  slug: string;
  title: string;
  summary: string;
  entities: string[];
  url: string;
}

export interface WeeklyOverviewZh {
  issue: string;
  slug: string;
  title: string;
  summary: string;
  overview_stats: string;
  total_items: number;
  file_size_bytes: number;
  is_ast_split: boolean;
  highlights: WeeklyHighlightItem[];
  subpages: WeeklySubpageSummary[];
  legacy_items: WeeklyParsedItem[];
  related_deep_dives?: DeepDiveRef[];
  repo_path: string;
  start_line: number;
  end_line: number;
  github_url: string;
  lastmod: string;
  has_en_twin: boolean;
}

export interface WeeklySubpageZh {
  issue: string;
  parent_slug: string;
  parent_title: string;
  slug: string;
  part_label: string;
  section_heading: string;
  title: string;
  summary: string;
  item_count: number;
  items: WeeklyParsedItem[];
  repo_path: string;
  start_line: number;
  end_line: number;
  github_url: string;
  lastmod: string;
}

export interface WeeklyOverviewEn {
  issue: string;
  slug: string;
  title: string;
  summary: string;
  key_themes: string[];
  total_items: number;
  section_refs: {
    zh_slug: string;
    en_label: string;
    item_count: number;
    line_range: string;
    github_url: string;
  }[];
  primary_sources: ExternalSource[];
  related_deep_dives?: DeepDiveRef[];
  repo_path: string;
  github_url: string;
  lastmod: string;
}

export interface InterviewArticle {
  slug: string;
  order: number;
  track: 'modern' | 'overview' | 'classic';
  title: string;
  summary: string;
  headings?: string[];
  body_html: string;
  repo_path: string;
  github_url: string;
  lastmod: string;
  has_en_twin?: boolean;
  has_zh_twin?: boolean;
}

export interface VideoChapter {
  title: string;
  summary: string;
  start_sec: number;
  end_sec: number;
  timestamp: string;
  anchor_href: string;
  watch_jump_url: string | null;
}

export interface VideoPlatformLink {
  platform: string;
  label: string;
  url: string;
}

export type VideoSourceKind = 'studio' | 'clipper' | 'remixer';

export interface VideoEntry {
  slug: string;
  locale: 'zh-CN' | 'en';
  source_kind: VideoSourceKind;
  pin_on_root: boolean;
  featured_on_root: boolean;
  local_cover_path: string;
  published_at: string;
  deep_dive_slug?: string | null;
  related_projects?: string[];
  title: string;
  description: string;
  duration_sec: number;
  duration_ms: number;
  duration_iso: string;
  duration_label: string;
  aspect_ratio: string;
  tags: string[];
  embed_platform: 'bilibili' | 'youtube' | null;
  embed_url: string | null;
  watch_url: string | null;
  thumbnail_url: string | null;
  platform_links: VideoPlatformLink[];
  chapters: VideoChapter[];
  has_real_embeddable_player: boolean;
  schema_type: 'VideoObject' | 'TechArticle';
  include_in_video_sitemap: boolean;
  upload_date: string;
  lastmod: string;
  has_bilingual_twin: boolean;
}

export interface ProfileEntry {
  key: string;
  platform: string;
  category: string;
  display_name: string;
  url: string | null;
  status: string;
  note?: string;
  columns?: Record<string, string>;
}

export const siteMeta = siteMetaRaw as any;
export const weeklyPages = weeklyPagesRaw as {
  zh_overviews: WeeklyOverviewZh[];
  zh_subpages: WeeklySubpageZh[];
  en_overviews: WeeklyOverviewEn[];
  stats: Record<string, number>;
};
export const interviewPages = interviewPagesRaw as {
  zh_articles: InterviewArticle[];
  en_articles: InterviewArticle[];
};
export interface DeepDiveFaqItem {
  question: string;
  answer: string;
}

export interface DeepDiveTocItem {
  id: string;
  level: number;
  text: string;
}

export interface DeepDivePlatformLink {
  platform: string;
  label: string;
  url: string;
}

export interface InteractiveDemoScenario {
  id: string;
  label: string;
  summary: string;
}

export interface InteractiveDemoEntry {
  slug: string;
  locale: 'zh-CN' | 'en';
  url: string;
  poster_url: string;
  title: string;
  summary: string;
  category: string;
  topic_id: string;
  tags: string[];
  scenarios: InteractiveDemoScenario[];
  scenarios_en?: InteractiveDemoScenario[];
  gzip_kb: number;
  lastmod: string;
  article_slug: string;
  article_title: string;
  article_url: string;
}

export interface InteractiveDemoCategory {
  topic_id: string;
  name: string;
  name_en: string;
  count: number;
}

export interface DemosPagesBundle {
  demos: InteractiveDemoEntry[];
  categories: InteractiveDemoCategory[];
  stats: { total_demos: number; total_categories: number };
  json_ld: Record<string, unknown>;
}

export const demosPages = demosPagesRaw as DemosPagesBundle;

export interface GameShowcaseEntry {
  slug: string;
  title_zh: string;
  title_en: string;
  summary_zh: string;
  summary_en: string;
  live_url: string;
  repo_url?: string | null;
  genre: string;
  track?: string;
  tech_stack: string[];
  cover_url: string | null;
  doc_path: string;
  github_url: string;
  verified_at?: string;
  lastmod: string;
}

export interface GamesPagesBundle {
  total_games: number;
  updated_at: string;
  games: GameShowcaseEntry[];
}

export const gamesPages = gamesPagesRaw as GamesPagesBundle;

export interface DeepDiveArticle {
  interactive_demo?: InteractiveDemoEntry;
  slug: string;
  episode_id: string;
  locale: 'zh-CN' | 'en';
  title: string;
  summary: string;
  published_at: string;
  updated_at: string;
  lastmod: string;
  entities: string[];
  key_takeaways: string[];
  faq: DeepDiveFaqItem[];
  primary_sources: ExternalSource[];
  platform_links: DeepDivePlatformLink[];
  toc: DeepDiveTocItem[];
  body_html: string;
  has_full_body: boolean;
  reading_minutes: number;
  related_weekly_issue: number | null;
  related_weekly_slug: string | null;
  related_weekly_title: string | null;
  related_weekly_url: string | null;
  has_en_twin: boolean;
  has_zh_twin: boolean;
  repo_path: string;
  github_url: string;
}

export const videoPages = videoPagesRaw as {
  zh_videos: VideoEntry[];
  en_videos: VideoEntry[];
  stats: Record<string, number>;
};
export const deepDivePages = deepDivePagesRaw as {
  zh_articles: DeepDiveArticle[];
  en_articles: DeepDiveArticle[];
  stats: Record<string, number>;
};

export interface ProjectsExplorerSummary {
  total: number;
  active: number;
  stale: number;
  archived: number;
  dead: number;
  with_image: number;
  open_source: number;
}

export interface ProjectsExplorerTopic {
  topic_id: string;
  module_id: string;
  module_title_zh: string;
  module_title_en: string;
  title_zh: string;
  title_en: string;
  repo_path: string;
  total: number;
  active: number;
}

export interface ProjectsExplorerMeta {
  schema_version: number;
  generated_at: string;
  scope_files: number;
  data_path: string;
  media_copied_count: number;
  summary: ProjectsExplorerSummary;
  topics: ProjectsExplorerTopic[];
}

export const projectsExplorerMeta = projectsExplorerMetaRaw as ProjectsExplorerMeta;

export function getProfilesList(): ProfileEntry[] {
  const raw = (siteMeta.profiles?.profiles || {}) as Record<string, any>;
  return Object.entries(raw).map(([key, val]) => ({
    key,
    platform: String(val.platform || key),
    category: String(val.category || 'other'),
    display_name: String(val.display_name || ''),
    url: val.url ? String(val.url) : null,
    status: String(val.status || 'pending_verification'),
    note: val.note ? String(val.note) : undefined,
    columns: val.columns ? (val.columns as Record<string, string>) : undefined,
  }));
}

export function getAllSitemapEntries(): { relPath: string; lastmod: string }[] {
  const latestMod = weeklyPages.zh_overviews[0]?.lastmod || siteMeta.meta_lastmod || '2026-12-25';
  const metaMod = siteMeta.meta_lastmod || latestMod;
  const rawExploreDate = String(projectsExplorerMeta.generated_at || '').slice(0, 10);
  const exploreMod = /^\d{4}-\d{2}-\d{2}$/.test(rawExploreDate) ? rawExploreDate : latestMod;
  // Preparation has already verified the static assets and deduplicated local URLs.
  const pickLaterIso = (a: string, b: string): string => {
    if (!a) return b;
    if (!b) return a;
    const ta = Date.parse(a);
    const tb = Date.parse(b);
    if (!Number.isNaN(ta) && !Number.isNaN(tb)) {
      return ta >= tb ? a : b;
    }
    return a >= b ? a : b;
  };
  const demoMod = demosPages.demos.reduce((latest, demo) => pickLaterIso(latest, demo.lastmod), '');
  const gamesMod = gamesPages.total_games > 0 ? gamesPages.updated_at : '';
  const labsMod = pickLaterIso(gamesMod, demoMod);
  const entries: { relPath: string; lastmod: string }[] = [
    { relPath: '/', lastmod: latestMod },
    { relPath: '/zh/', lastmod: latestMod },
    { relPath: '/en/', lastmod: latestMod },
    { relPath: '/demos/', lastmod: labsMod || latestMod },
    { relPath: '/en/demos/', lastmod: labsMod || latestMod },
    ...demosPages.demos.map(demo => ({ relPath: demo.url, lastmod: demo.lastmod })),
    { relPath: '/zh/explore/', lastmod: exploreMod },
    { relPath: '/en/explore/', lastmod: exploreMod },
    { relPath: '/zh/about/', lastmod: metaMod },
    { relPath: '/en/about/', lastmod: metaMod },
    { relPath: '/zh/weekly/', lastmod: latestMod },
    { relPath: '/en/weekly/', lastmod: latestMod },
    { relPath: '/zh/interview/', lastmod: interviewPages.zh_articles[0]?.lastmod || latestMod },
    { relPath: '/en/interview/', lastmod: interviewPages.en_articles[0]?.lastmod || latestMod },
    { relPath: '/zh/videos/', lastmod: videoPages.zh_videos[0]?.lastmod || latestMod },
    { relPath: '/en/videos/', lastmod: videoPages.en_videos[0]?.lastmod || latestMod },
    { relPath: '/zh/deep-dives/', lastmod: deepDivePages.zh_articles[0]?.lastmod || latestMod },
    { relPath: '/en/deep-dives/', lastmod: deepDivePages.en_articles[0]?.lastmod || latestMod },
    { relPath: '/zh/topics/', lastmod: TOPICS_LASTMOD },
    { relPath: '/en/topics/', lastmod: TOPICS_LASTMOD },
  ];

  for (const slug of TOP_TOPIC_SLUGS) {
    entries.push({ relPath: `/zh/topics/${slug}/`, lastmod: TOPICS_LASTMOD });
    entries.push({ relPath: `/en/topics/${slug}/`, lastmod: TOPICS_LASTMOD });
  }

  for (const ov of weeklyPages.zh_overviews) {
    entries.push({ relPath: `/zh/weekly/${ov.slug}/`, lastmod: ov.lastmod });
  }
  for (const sp of weeklyPages.zh_subpages) {
    entries.push({ relPath: `/zh/weekly/${sp.slug}/`, lastmod: sp.lastmod });
  }
  for (const enOv of weeklyPages.en_overviews) {
    entries.push({ relPath: `/en/weekly/${enOv.slug}/`, lastmod: enOv.lastmod });
  }
  for (const art of interviewPages.zh_articles) {
    entries.push({ relPath: `/zh/interview/${art.slug}/`, lastmod: art.lastmod });
  }
  for (const art of interviewPages.en_articles) {
    entries.push({ relPath: `/en/interview/${art.slug}/`, lastmod: art.lastmod });
  }
  for (const v of videoPages.zh_videos) {
    entries.push({ relPath: `/zh/videos/${v.slug}/`, lastmod: v.lastmod });
  }
  for (const v of videoPages.en_videos) {
    entries.push({ relPath: `/en/videos/${v.slug}/`, lastmod: v.lastmod });
  }
  for (const dd of deepDivePages.zh_articles) {
    entries.push({ relPath: `/zh/deep-dives/${dd.slug}/`, lastmod: dd.lastmod });
  }
  for (const dd of deepDivePages.en_articles) {
    entries.push({ relPath: `/en/deep-dives/${dd.slug}/`, lastmod: dd.lastmod });
  }
  return entries;
}
