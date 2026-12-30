import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const topicEntrySchema = z.object({
  name: z.string(),
  category: z.string(),
  tags: z.array(z.string()).min(1),
  bestFor: z.string(),
  pros: z.string(),
  cons: z.string(),
  entryBarrier: z.string(),
  url: z.string().url(),
  repoHighlight: z.string(),
});

const topicFaqSchema = z.object({
  question: z.string(),
  answer: z.string(),
});

const topics = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/topics' }),
  schema: z.object({
    topicSlug: z.string(),
    locale: z.enum(['zh', 'en']),
    order: z.number().int(),
    topicId: z.string(),
    title: z.string(),
    shortTitle: z.string(),
    description: z.string(),
    kicker: z.string(),
    badge: z.string(),
    repoPath: z.string(),
    githubUrl: z.string().url(),
    lastmod: z.string(),
    tldrHeadline: z.string(),
    tldrSummary: z.string(),
    tldrBullets: z.array(z.string()).min(3),
    filterTags: z.array(z.string()).min(3),
    entries: z.array(topicEntrySchema).min(6),
    faqs: z.array(topicFaqSchema).length(5),
  }),
});

export const collections = { topics };
