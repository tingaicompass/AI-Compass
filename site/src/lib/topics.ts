import { getCollection, type CollectionEntry } from 'astro:content';

export type TopicEntry = CollectionEntry<'topics'>;

export const TOP_TOPIC_SLUGS = [
  'ai-projects',
  'ai-communities',
  'ai-tools-directory',
  'llm-inference-deployment',
  'ai-agents-ecosystem',
  'llm-training-frameworks',
] as const;

export const TOPICS_LASTMOD = '2026-12-30';

export async function getTopicsByLocale(locale: 'zh' | 'en'): Promise<TopicEntry[]> {
  const all = await getCollection('topics', ({ data }) => data.locale === locale);
  return all.sort((a, b) => a.data.order - b.data.order);
}

export async function getAllTopics(): Promise<{ zh: TopicEntry[]; en: TopicEntry[] }> {
  const [zh, en] = await Promise.all([getTopicsByLocale('zh'), getTopicsByLocale('en')]);
  return { zh, en };
}
