#!/usr/bin/env node
/**
 * Zero-dependency static site GEO & discoverability gate for built Astro output.
 * Uses Node.js built-ins only (`node:crypto`, `node:fs`, `node:path`).
 *
 * Usage:
 *   node scripts/check-geo-discoverability.mjs [distDir] [--origin https://tingaicompass.github.io] [--base /AI-Compass/]
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

const AI_CRAWLERS = [
  'OAI-SearchBot',
  'Claude-SearchBot',
  'PerplexityBot',
  'GPTBot',
  'ClaudeBot',
  'Google-Extended',
];

const NON_CONTENT_HTML_RE = /^(?:404\.html|500\.html|google[0-9a-f]+\.html)$/i;
const W3C_DATETIME_RE = /^\d{4}(?:-\d{2}(?:-\d{2}(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2}))?)?)?$/;
const SITEMAP_LINE_RE = /^\s*sitemap\s*:\s*(\S+)/gim;
const MD_LINK_RE = /\[[^\]]+\]\((https?:\/\/[^)\s]+|\/[^)\s]+)\)/g;
const ATTR_RE = /([^\s"'<>/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;

// Generic patterns & SHA-256[:16] token hashes aligned with tools/privacy_guard.py
// so this script stays free of sensitive literals while allowing public 3D game titles.
const PRIVATE_REF_RULES = [
  {
    id: 'local_home_path',
    re: new RegExp('(?:(?<![A-Za-z0-9./:-])/(?:' + 'Us' + 'ers|ho' + 'me)/[A-Za-z0-9._-]+/|[A-Za-z]:\\\\+' + 'Us' + 'ers\\\\+[A-Za-z0-9._-]+\\\\+)'),
  },
  {
    id: 'private_sibling_ref',
    re: new RegExp('(?:\\bAI-Compass-(?:' + 'Inter' + 'nal|Pri' + 'vate)[A-Za-z0-9_-]*\\b|(?<![@A-Za-z0-9_])ai_compass_(?!ai\\b)[a-z0-9_]+\\b)'),
  },
  {
    id: 'private_sibling_ref',
    re: new RegExp('\\bai-compass-[a-z0-9-]+-kit\\b', 'i'),
  },
];

// SHA-256[:16] of lowercased blocked tokens (synced with tools/privacy_guard.py).
const BLOCKED_ASCII_TOKEN_HASHES = new Map([
  ['b5d229aa6293dd7d', 'blocked_internal_workspace_ref'],
  ['0e33138b035c4d2d', 'blocked_internal_domain_ref'],
  ['6b397be52ac0f735', 'blocked_placeholder_video_id'],
  ['b360b39bb1b3a14d', 'blocked_placeholder_video_id'],
  ['186db1f96846c186', 'private_sibling_ref'],
  ['39f2197021d5334a', 'private_sibling_ref'],
  ['8588db6f739a5b1a', 'private_sibling_ref'],
  ['0917d5c7afdde038', 'private_sibling_ref'],
  ['112ae81409516cb2', 'private_sibling_ref'],
  ['349e804c80e3006b', 'private_sibling_ref'],
  ['890e8004180f0c23', 'private_sibling_ref'],
]);

const ASCII_TOKEN_RE = /[A-Za-z0-9][A-Za-z0-9._-]{2,}/g;

function sha16(token) {
  return crypto.createHash('sha256').update(token, 'utf8').digest('hex').slice(0, 16);
}

function parseArgs(argv) {
  let distDir = './dist';
  let origin = 'https://tingaicompass.github.io';
  let base = '/AI-Compass/';
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--origin' && argv[i + 1]) {
      origin = argv[i + 1];
      i += 1;
    } else if (arg === '--base' && argv[i + 1]) {
      base = argv[i + 1];
      i += 1;
    } else if (!arg.startsWith('--')) {
      distDir = arg;
    }
  }
  const normOrigin = origin.replace(/\/+$/, '');
  let normBase = base.trim() || '/';
  if (!normBase.startsWith('/')) normBase = `/${normBase}`;
  if (!normBase.endsWith('/')) normBase = `${normBase}/`;
  normBase = normBase.replace(/\/{2,}/g, '/');
  return { distDir: path.resolve(distDir), origin: normOrigin, base: normBase };
}

function parseAttributes(tagText) {
  const out = {};
  const inner = tagText.replace(/^<\s*[a-zA-Z0-9]+/, '').replace(/\/?>$/, '');
  for (const m of inner.matchAll(ATTR_RE)) {
    out[m[1].toLowerCase()] = m[2] ?? m[3] ?? m[4] ?? '';
  }
  return out;
}

function stripComments(html) {
  return String(html).replace(/<!--[\s\S]*?-->/g, '');
}

function stripInert(html) {
  return stripComments(html).replace(/<(script|style|template|textarea|title)\b(?:[^>"']|"[^"]*"|'[^']*')*>[\s\S]*?<\/\1\s*>/gi, '');
}

function headOf(html) {
  const active = stripInert(html);
  const idx = active.search(/<\/head\s*>/i);
  return idx >= 0 ? active.slice(0, idx) : active;
}

function parseRobots(content) {
  const groups = new Map();
  let agents = [];
  let lastWasAgent = false;
  for (const raw of String(content ?? '').replace(/^\uFEFF+/, '').split(/\r\n|\n|\r/)) {
    const line = raw.split('#')[0].trim();
    if (!line) continue;
    const colon = line.indexOf(':');
    if (colon < 0) continue;
    const key = line.slice(0, colon).trim().toLowerCase();
    const value = line.slice(colon + 1).trim();
    if (key === 'user-agent') {
      if (!lastWasAgent) agents = [];
      const name = value.toLowerCase();
      agents.push(name);
      if (!groups.has(name)) groups.set(name, { allow: [], disallow: [] });
      lastWasAgent = true;
      continue;
    }
    if (key === 'crawl-delay') lastWasAgent = false;
    if (key !== 'allow' && key !== 'disallow') continue;
    lastWasAgent = false;
    for (const name of agents) groups.get(name)[key].push(value);
  }
  return groups;
}

function globMatches(parts, targetPath, anchored) {
  const [first, ...rest] = parts;
  if (!targetPath.startsWith(first)) return false;
  let pos = first.length;
  if (rest.length === 0) return anchored ? pos === targetPath.length : true;
  const last = rest[rest.length - 1];
  for (const piece of rest.slice(0, -1)) {
    const found = targetPath.indexOf(piece, pos);
    if (found < 0) return false;
    pos = found + piece.length;
  }
  if (anchored) return targetPath.length - last.length >= pos && targetPath.endsWith(last);
  return targetPath.indexOf(last, pos) >= 0;
}

function isBotBlocked(robotsTxt, bot, targetPath) {
  const groups = parseRobots(robotsTxt);
  const rules = groups.get(bot.toLowerCase()) ?? groups.get('*');
  if (!rules) return false;
  let bestLen = -1;
  let allowed = null;
  for (const rule of rules.disallow) {
    if (!rule) continue;
    const anchored = rule.endsWith('$');
    const body = anchored ? rule.slice(0, -1) : rule;
    if (globMatches(body.split('*'), targetPath, anchored) && rule.length > bestLen) {
      bestLen = rule.length;
      allowed = false;
    }
  }
  for (const rule of rules.allow) {
    if (!rule) continue;
    const anchored = rule.endsWith('$');
    const body = anchored ? rule.slice(0, -1) : rule;
    if (globMatches(body.split('*'), targetPath, anchored) && rule.length >= bestLen) {
      bestLen = rule.length;
      allowed = true;
    }
  }
  return allowed === false;
}

function walkHtmlFiles(dir, rootDir, acc = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walkHtmlFiles(full, rootDir, acc);
    } else if (entry.isFile() && entry.name.toLowerCase().endsWith('.html')) {
      if (!NON_CONTENT_HTML_RE.test(entry.name)) {
        acc.push({ full, rel: path.relative(rootDir, full).replace(/\\/g, '/') });
      }
    }
  }
  return acc;
}

function relToPageUrl(rel, origin, base) {
  if (rel === 'index.html') return `${origin}${base}`;
  if (rel.endsWith('/index.html')) return `${origin}${base}${rel.slice(0, -'index.html'.length)}`;
  return `${origin}${base}${rel}`;
}

function normUrl(url) {
  try {
    const u = new URL(url);
    const cleanPath = u.pathname.replace(/\/+$/, '') || '/';
    return `${u.protocol.toLowerCase()}//${u.host.toLowerCase()}${cleanPath}`;
  } catch {
    return null;
  }
}

function checkPrivateLeaks(text, target, errors, rulePrefix = 'PRIVATE_LEAK') {
  const seenRules = new Set();
  for (const rule of PRIVATE_REF_RULES) {
    if (seenRules.has(rule.id)) continue;
    const m = rule.re.exec(text);
    if (m) {
      seenRules.add(rule.id);
      errors.push({ rule: `${rulePrefix}_${rule.id}`, target, message: `Detected disallowed private reference: ${m[0].slice(0, 60)}` });
    }
  }
  for (const match of String(text ?? '').matchAll(ASCII_TOKEN_RE)) {
    const low = match[0].toLowerCase().replace(/^[._-]+|[._-]+$/g, '');
    if (!low) continue;
    const candidates = new Set([low]);
    if (low.includes('.')) {
      const parts = low.split('.');
      if (parts.length >= 2) candidates.add(parts.slice(-2).join('.'));
    }
    if (low.includes('_') || low.includes('-')) {
      for (const p of low.split(/[_-]+/)) {
        if (p.length >= 3) candidates.add(p);
      }
      const dashParts = low.split('-').filter(Boolean);
      if (dashParts.length >= 4 && dashParts[0] === 'ai' && dashParts[1] === 'compass') {
        candidates.add(dashParts.slice(0, 3).join('-'));
        candidates.add(dashParts.slice(0, 4).join('-'));
      }
    }
    for (const cand of candidates) {
      const ruleId = BLOCKED_ASCII_TOKEN_HASHES.get(sha16(cand));
      if (ruleId && !seenRules.has(ruleId)) {
        seenRules.add(ruleId);
        errors.push({
          rule: `${rulePrefix}_${ruleId}`,
          target,
          message: `Detected disallowed private reference (${ruleId})`,
        });
      }
    }
  }
}

function checkRobots(distDir, origin, base, errors) {
  const robotsPath = path.join(distDir, 'robots.txt');
  if (!fs.existsSync(robotsPath)) {
    errors.push({ rule: 'ROBOTS_MISSING', target: 'robots.txt', message: 'robots.txt is missing in dist/' });
    return;
  }
  const content = fs.readFileSync(robotsPath, 'utf8').trim();
  if (!content) {
    errors.push({ rule: 'ROBOTS_EMPTY', target: 'robots.txt', message: 'robots.txt is empty' });
    return;
  }
  for (const bot of AI_CRAWLERS) {
    if (isBotBlocked(content, bot, '/') || isBotBlocked(content, bot, base)) {
      errors.push({ rule: 'ROBOTS_AI_BLOCKED', target: 'robots.txt', message: `robots.txt blocks AI crawler ${bot}` });
    }
  }
  const sitemaps = [...content.matchAll(SITEMAP_LINE_RE)].map((m) => m[1].trim());
  if (sitemaps.length === 0) {
    errors.push({ rule: 'ROBOTS_SITEMAP_MISSING', target: 'robots.txt', message: 'robots.txt does not declare any Sitemap directive' });
    return;
  }
  const expectedPrefix = `${origin}${base}`;
  if (!sitemaps.some((u) => u.startsWith(expectedPrefix) && /\.xml$/i.test(u))) {
    errors.push({ rule: 'ROBOTS_SITEMAP_PREFIX', target: 'robots.txt', message: `No Sitemap URL in robots.txt uses expected prefix ${expectedPrefix}` });
  }
}

function parseXmlTag(block, name) {
  const m = block.match(new RegExp(`<(?:[\\w-]+:)?${name}\\b[^>]*>([\\s\\S]*?)</(?:[\\w-]+:)?${name}\\s*>`, 'i'));
  return m ? m[1].replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, '$1').trim() : '';
}

function checkSitemaps(distDir, origin, base, noindexUrls, errors, warnings) {
  const candidates = ['sitemap-index.xml', 'sitemap.xml'];
  const existing = candidates.filter((f) => fs.existsSync(path.join(distDir, f)));
  if (existing.length === 0) {
    errors.push({ rule: 'SITEMAP_MISSING', target: 'sitemap.xml', message: 'Neither sitemap-index.xml nor sitemap.xml found in dist/' });
    return new Set();
  }
  const allLocs = new Set();
  const basePrefix = `${origin}${base}`;
  const doubleBase = `${base}${base.slice(1)}`;
  const doubleSlash = `${base}/`;

  for (const name of existing) {
    const xml = fs.readFileSync(path.join(distDir, name), 'utf8');
    const isIndex = /<(?:[\w-]+:)?sitemapindex\b/i.test(xml);
    const isUrlSet = /<(?:[\w-]+:)?urlset\b/i.test(xml);
    if (!isIndex && !isUrlSet) {
      errors.push({ rule: 'SITEMAP_INVALID_XML', target: name, message: `${name} is missing <urlset> or <sitemapindex> root element` });
      continue;
    }
    const blockRe = isIndex
      ? /<(?:[\w-]+:)?sitemap\b[^>]*>([\s\S]*?)<\/(?:[\w-]+:)?sitemap\s*>/gi
      : /<(?:[\w-]+:)?url\b[^>]*>([\s\S]*?)<\/(?:[\w-]+:)?url\s*>/gi;
    const blocks = [...xml.matchAll(blockRe)];
    if (blocks.length === 0) {
      errors.push({ rule: 'SITEMAP_EMPTY', target: name, message: `${name} contains zero entries` });
      continue;
    }
    for (const b of blocks) {
      const loc = parseXmlTag(b[1], 'loc');
      const lastmod = parseXmlTag(b[1], 'lastmod');
      if (!loc) {
        errors.push({ rule: 'SITEMAP_MISSING_LOC', target: name, message: `${name} entry missing <loc>` });
        continue;
      }
      if (!loc.startsWith(basePrefix)) {
        errors.push({ rule: 'BASE_PATH_001', target: name, message: `Sitemap <loc> missing base prefix ${basePrefix}: ${loc}` });
      }
      if (base !== '/' && (loc.includes(doubleBase) || loc.includes(`${origin}${doubleSlash}`))) {
        errors.push({ rule: 'BASE_PATH_002', target: name, message: `Sitemap <loc> has duplicated base or double slash: ${loc}` });
      }
      if (lastmod && !W3C_DATETIME_RE.test(lastmod)) {
        errors.push({ rule: 'SITEMAP_LASTMOD_INVALID', target: name, message: `Invalid W3C Datetime lastmod: ${lastmod}` });
      }
      const norm = normUrl(loc);
      if (norm) {
        allLocs.add(norm);
        if (noindexUrls.has(norm)) {
          errors.push({ rule: 'SITEMAP_NOINDEX', target: name, message: `Sitemap lists noindex page: ${loc}` });
        }
      }
    }
  }
  if (allLocs.size === 0) {
    warnings.push({ rule: 'SITEMAP_NO_URLS', target: 'sitemap.xml', message: 'No valid <loc> URLs parsed from sitemap files' });
  }
  return allLocs;
}

function checkLlmsTxt(distDir, origin, base, knownPages, errors, warnings) {
  const llmsPath = path.join(distDir, 'llms.txt');
  if (!fs.existsSync(llmsPath)) {
    errors.push({ rule: 'LLMS_TXT_MISSING', target: 'llms.txt', message: 'llms.txt is missing in dist/' });
    return;
  }
  const text = fs.readFileSync(llmsPath, 'utf8').trim();
  if (!text) {
    errors.push({ rule: 'LLMS_TXT_EMPTY', target: 'llms.txt', message: 'llms.txt is empty' });
    return;
  }
  const expectedPrefix = `${origin}${base}`;
  if (!text.includes(expectedPrefix)) {
    errors.push({ rule: 'LLMS_TXT_BASE_MISSING', target: 'llms.txt', message: `llms.txt does not contain any URLs with prefix ${expectedPrefix}` });
  }
  const doubleBase = `${base}${base.slice(1)}`;
  const doubleSlash = `${origin}${base}/`;
  if (base !== '/' && (text.includes(doubleBase) || text.includes(doubleSlash))) {
    errors.push({ rule: 'BASE_PATH_002', target: 'llms.txt', message: 'llms.txt contains duplicated base path or double slash' });
  }
  checkPrivateLeaks(text, 'llms.txt', errors);
  for (const m of text.matchAll(MD_LINK_RE)) {
    const href = m[1].trim();
    const resolved = href.startsWith('/') ? `${origin}${href}` : href;
    if (resolved.startsWith(expectedPrefix)) {
      const norm = normUrl(resolved);
      if (norm && knownPages.size > 0 && !knownPages.has(norm)) {
        warnings.push({ rule: 'LLMS_TXT_DRIFT', target: 'llms.txt', message: `llms.txt link not found in dist/: ${resolved}` });
      }
    }
  }
}

function checkVideoSitemap(distDir, origin, base, htmlFiles, errors) {
  const hasVideoPages = htmlFiles.some((f) => /^(?:zh|en)\/videos\/[^/]+\/index\.html$/i.test(f.rel));
  const vsPath = path.join(distDir, 'video-sitemap.xml');
  if (!fs.existsSync(vsPath)) {
    if (hasVideoPages) {
      errors.push({ rule: 'VIDEO_SITEMAP_MISSING', target: 'video-sitemap.xml', message: 'Video detail pages exist in dist/ but video-sitemap.xml is missing' });
    }
    return 0;
  }
  const xml = fs.readFileSync(vsPath, 'utf8');
  if (!/<(?:[\w-]+:)?urlset\b/i.test(xml)) {
    errors.push({ rule: 'VIDEO_SITEMAP_INVALID_XML', target: 'video-sitemap.xml', message: 'video-sitemap.xml is missing <urlset> root element' });
    return 0;
  }
  const blocks = [...xml.matchAll(/<(?:[\w-]+:)?url\b[^>]*>([\s\S]*?)<\/(?:[\w-]+:)?url\s*>/gi)];
  if (hasVideoPages && blocks.length === 0) {
    errors.push({ rule: 'VIDEO_SITEMAP_EMPTY', target: 'video-sitemap.xml', message: 'video-sitemap.xml contains zero <url> entries' });
    return 0;
  }
  const basePrefix = `${origin}${base}`;
  const doubleBase = `${base}${base.slice(1)}`;
  const doubleSlash = `${base}/`;
  for (const b of blocks) {
    const loc = parseXmlTag(b[1], 'loc');
    const lastmod = parseXmlTag(b[1], 'lastmod');
    if (!loc) {
      errors.push({ rule: 'VIDEO_SITEMAP_MISSING_LOC', target: 'video-sitemap.xml', message: 'video-sitemap.xml entry missing <loc>' });
      continue;
    }
    if (!loc.startsWith(basePrefix)) {
      errors.push({ rule: 'BASE_PATH_001', target: 'video-sitemap.xml', message: `video-sitemap.xml <loc> missing base prefix ${basePrefix}: ${loc}` });
    }
    if (base !== '/' && (loc.includes(doubleBase) || loc.includes(`${origin}${doubleSlash}`))) {
      errors.push({ rule: 'BASE_PATH_002', target: 'video-sitemap.xml', message: `video-sitemap.xml <loc> has duplicated base or double slash: ${loc}` });
    }
    if (lastmod && !W3C_DATETIME_RE.test(lastmod)) {
      errors.push({ rule: 'VIDEO_SITEMAP_LASTMOD_INVALID', target: 'video-sitemap.xml', message: `Invalid W3C Datetime lastmod: ${lastmod}` });
    }
    if (!/<video:video\b/i.test(b[1])) {
      errors.push({ rule: 'VIDEO_SITEMAP_MISSING_VIDEO_TAG', target: 'video-sitemap.xml', message: `video-sitemap.xml entry missing <video:video>: ${loc}` });
    }
  }
  return blocks.length;
}

function checkExtraPrivateLeakFiles(distDir, errors) {
  for (const rel of ['llms-full.txt', 'ai/summary.json']) {
    const full = path.join(distDir, rel);
    if (!fs.existsSync(full)) continue;
    const text = fs.readFileSync(full, 'utf8');
    if (rel.endsWith('.json')) {
      try {
        JSON.parse(text);
      } catch (err) {
        errors.push({ rule: 'SUMMARY_JSON_INVALID', target: rel, message: `Invalid JSON in ${rel}: ${err.message}` });
      }
    }
    checkPrivateLeaks(text, rel, errors);
  }
}

function resolveInternalDistTarget(val, distDir, base) {
  const withoutFrag = val.split('#')[0].split('?')[0];
  if (!withoutFrag || withoutFrag === base || withoutFrag === base.slice(0, -1)) {
    return path.join(distDir, 'index.html');
  }
  if (!withoutFrag.startsWith(base)) return null;
  let rel = withoutFrag.slice(base.length);
  try {
    rel = decodeURIComponent(rel);
  } catch {
    return null;
  }
  const cleanRel = rel.replace(/^\/+/, '');
  const candidate = path.resolve(distDir, cleanRel);
  if (!candidate.startsWith(distDir + path.sep) && candidate !== distDir) return null;
  if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return candidate;
  if (fs.existsSync(path.join(candidate, 'index.html'))) return path.join(candidate, 'index.html');
  if (!path.extname(candidate) && fs.existsSync(`${candidate}.html`)) return `${candidate}.html`;
  return false;
}

function isAllowedRootHref(href) {
  return (
    href === '/' ||
    href === '/llms.txt' ||
    href === '/robots.txt' ||
    href === '/sitemap.xml' ||
    href === '/sitemap-index.xml' ||
    href.startsWith('//')
  );
}

function checkInternalAttrPath(rawVal, attrName, rel, base, errors) {
  const val = String(rawVal || '').trim();
  if (!val || val.startsWith('#') || val.startsWith('data:') || val.startsWith('mailto:') || val.startsWith('tel:') || val.startsWith('javascript:')) {
    return;
  }
  if (/^https?:\/\//i.test(val)) return;
  if (!val.startsWith('/')) return;
  if (isAllowedRootHref(val)) return;
  if (base !== '/') {
    const baseNoTrail = base.slice(0, -1);
    const doubleBase = `${base}${base.slice(1)}`;
    const doubleSlash = `${base}/`;
    if (val === baseNoTrail || val.startsWith(base)) {
      if (val.startsWith(doubleBase) || val.startsWith(doubleSlash)) {
        errors.push({ rule: 'BASE_PATH_002', target: rel, message: `${attrName} has duplicated base or double slash: ${val}` });
      }
    } else {
      errors.push({ rule: 'BASE_PATH_001', target: rel, message: `${attrName} missing base prefix ${base}: ${val}` });
    }
  }
}

function main() {
  const { distDir, origin, base } = parseArgs(process.argv.slice(2));
  const errors = [];
  const warnings = [];

  if (!fs.existsSync(distDir) || !fs.statSync(distDir).isDirectory()) {
    console.error(JSON.stringify({ passed: false, error: `dist directory not found: ${distDir}` }, null, 2));
    process.exit(1);
  }

  const htmlFiles = walkHtmlFiles(distDir, distDir).sort((a, b) => a.rel.localeCompare(b.rel));
  const noindexUrls = new Set();
  const knownPages = new Set();
  const checkedInternalTargets = new Map();
  let jsonLdCount = 0;

  for (const { full, rel } of htmlFiles) {
    const html = fs.readFileSync(full, 'utf8');
    const pageUrl = relToPageUrl(rel, origin, base);
    const pageNorm = normUrl(pageUrl);
    if (pageNorm) knownPages.add(pageNorm);

    const activeHead = headOf(html);
    let hasNoindex = false;
    for (const m of activeHead.matchAll(/<meta\b(?:[^>"']|"[^"]*"|'[^']*')*>/gi)) {
      const a = parseAttributes(m[0]);
      if (['robots', 'googlebot'].includes((a.name || '').toLowerCase())) {
        const tokens = (a.content || '').toLowerCase().split(',').map((t) => t.trim());
        if (tokens.includes('noindex') || tokens.includes('none')) hasNoindex = true;
      }
    }
    if (hasNoindex && pageNorm) noindexUrls.add(pageNorm);

    // 1. Canonical check
    const canonicals = [];
    for (const m of activeHead.matchAll(/<link\b(?:[^>"']|"[^"]*"|'[^']*')*>/gi)) {
      const a = parseAttributes(m[0]);
      const relTokens = (a.rel || '').toLowerCase().split(/\s+/);
      if (relTokens.includes('canonical') && a.href !== undefined) {
        canonicals.push(a.href.trim());
      }
    }
    const uniqueCanon = [...new Set(canonicals)];
    if (uniqueCanon.length === 0) {
      errors.push({ rule: 'CANONICAL_MISSING', target: rel, message: 'Missing <link rel="canonical">' });
    } else if (uniqueCanon.length > 1) {
      errors.push({ rule: 'CANONICAL_MULTIPLE', target: rel, message: `Multiple conflicting canonical URLs: ${uniqueCanon.join(', ')}` });
    } else {
      const href = uniqueCanon[0];
      if (!/^https?:\/\//i.test(href)) {
        errors.push({ rule: 'CANONICAL_RELATIVE', target: rel, message: `Canonical must be absolute: ${href}` });
      } else {
        const basePrefix = `${origin}${base}`;
        const doubleBase = `${base}${base.slice(1)}`;
        if (!href.startsWith(basePrefix)) {
          errors.push({ rule: 'BASE_PATH_001', target: rel, message: `Canonical missing base prefix ${basePrefix}: ${href}` });
        } else if (base !== '/' && (href.includes(doubleBase) || href.includes(`${origin}${base}/`))) {
          errors.push({ rule: 'BASE_PATH_002', target: rel, message: `Canonical has duplicated base or double slash: ${href}` });
        }
        if (pageNorm && normUrl(href) !== pageNorm) {
          warnings.push({ rule: 'CANONICAL_MISMATCH', target: rel, message: `Canonical (${href}) differs from page URL (${pageUrl})` });
        }
      }
    }

    // 2. Internal href/src BASE_PATH_001, BASE_PATH_002 & dist target existence spot-check
    const activeMarkup = stripInert(html);
    for (const m of activeMarkup.matchAll(/<(?:a|link|script|img|iframe|source)\b(?:[^>"']|"[^"]*"|'[^']*')*>/gi)) {
      const a = parseAttributes(m[0]);
      for (const [attrName, rawVal] of [['href', a.href], ['src', a.src]]) {
        if (rawVal === undefined) continue;
        checkInternalAttrPath(rawVal, attrName, rel, base, errors);
        const val = String(rawVal || '').trim();
        if (base !== '/' && val.startsWith(base)) {
          const key = val.split('#')[0].split('?')[0];
          if (!checkedInternalTargets.has(key)) {
            const resolved = resolveInternalDistTarget(val, distDir, base);
            checkedInternalTargets.set(key, resolved !== false);
            if (resolved === false) {
              errors.push({ rule: 'INTERNAL_LINK_BROKEN', target: rel, message: `Internal ${attrName} target not found in dist/: ${val}` });
            }
          }
        }
      }
    }

    // 3. JSON-LD syntax & zero-private-leak checks
    const scriptScanner = /<!--[\s\S]*?-->|<script\b([^>]*)>([\s\S]*?)<\/script\s*>/gi;
    for (const m of html.matchAll(scriptScanner)) {
      if (m[0].startsWith('<!--')) continue;
      const attrs = parseAttributes(`<script ${m[1]}>`);
      const typeVal = (attrs.type || '').toLowerCase().split(';')[0].trim();
      if (typeVal !== 'application/ld+json') continue;
      jsonLdCount += 1;
      const rawBody = m[2].trim();
      if (!rawBody) {
        errors.push({ rule: 'JSONLD_EMPTY', target: rel, message: 'Empty application/ld+json script block' });
        continue;
      }
      try {
        JSON.parse(rawBody);
      } catch (err) {
        errors.push({ rule: 'JSONLD_INVALID', target: rel, message: `Invalid JSON-LD: ${err.message}` });
      }
      checkPrivateLeaks(rawBody, rel, errors, 'JSONLD_PRIVATE_LEAK');
    }
  }

  checkRobots(distDir, origin, base, errors);
  const sitemapLocs = checkSitemaps(distDir, origin, base, noindexUrls, errors, warnings);
  const videoSitemapUrls = checkVideoSitemap(distDir, origin, base, htmlFiles, errors);
  checkLlmsTxt(distDir, origin, base, knownPages, errors, warnings);
  checkExtraPrivateLeakFiles(distDir, errors);

  const report = {
    passed: errors.length === 0,
    distDir,
    origin,
    base,
    pagesChecked: htmlFiles.length,
    jsonLdBlocksChecked: jsonLdCount,
    sitemapUrlsCount: sitemapLocs.size,
    videoSitemapUrlsCount: videoSitemapUrls,
    internalTargetsChecked: checkedInternalTargets.size,
    errorCount: errors.length,
    warningCount: warnings.length,
    errors: errors.slice(0, 50),
    warnings: warnings.slice(0, 50),
  };

  console.log(JSON.stringify(report, null, 2));
  process.exit(report.passed ? 0 : 1);
}

main();
