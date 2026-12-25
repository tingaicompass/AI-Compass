/**
 * Canonical URL and Base-Path helper for AI-Compass Astro SSG.
 *
 * Centralizes `SITE_ORIGIN` (default `https://tingaicompass.github.io`) and
 * `SITE_BASE` (default `/AI-Compass/`) so upgrading to a custom CNAME domain
 * (e.g. `SITE_ORIGIN=https://aicompass.dev SITE_BASE=/`) requires zero template
 * edits and never drops or duplicates the configured base path.
 */

function normalizeOrigin(raw?: string): string {
  const value = (raw || 'https://tingaicompass.github.io').trim();
  return value.replace(/\/+$/, '');
}

export function normalizeBase(raw?: string): string {
  const value = (raw || '/AI-Compass/').trim();
  if (!value || value === '/') return '/';
  const withLead = value.startsWith('/') ? value : `/${value}`;
  return withLead.endsWith('/') ? withLead : `${withLead}/`;
}

export const SITE_ORIGIN: string = normalizeOrigin(
  (typeof process !== 'undefined' && process.env?.SITE_ORIGIN) || import.meta.env.SITE,
);

export const SITE_BASE: string = normalizeBase(
  (typeof process !== 'undefined' && process.env?.SITE_BASE) || import.meta.env.BASE_URL,
);

/**
 * Resolve an internal route relative to `SITE_BASE`, preventing dropped or
 * duplicated base prefixes (`BASE_PATH_001` / `BASE_PATH_002`).
 */
export function sitePath(relPath = '/'): string {
  const clean = String(relPath || '/').trim();
  if (clean === '/' || clean === '') {
    return SITE_BASE;
  }
  const baseNoTrail = SITE_BASE === '/' ? '' : SITE_BASE.slice(0, -1);
  let trimmed = clean.startsWith('/') ? clean : `/${clean}`;
  // Guard against accidentally duplicating base prefix
  if (baseNoTrail && (trimmed === baseNoTrail || trimmed.startsWith(`${baseNoTrail}/`))) {
    trimmed = trimmed.slice(baseNoTrail.length) || '/';
  }
  const joined = `${baseNoTrail}${trimmed}`;
  // Preserve explicit file extensions (.xml, .txt, .css, .png, etc.) and query/hash
  if (/[?#]/.test(joined) || /\.[a-z0-9]{2,5}$/i.test(joined)) {
    return joined;
  }
  return joined.endsWith('/') ? joined : `${joined}/`;
}

/**
 * Resolve a full canonical absolute URL (`SITE_ORIGIN` + `sitePath(relPath)`).
 */
export function canonicalUrl(relPath = '/'): string {
  return `${SITE_ORIGIN}${sitePath(relPath)}`;
}

/**
 * Build bilingual hreflang link descriptors for pages with a 1:1 zh/en twin.
 */
export interface HreflangLink {
  hreflang: string;
  href: string;
}

export function bilingualHreflangs(zhRelPath: string, enRelPath: string, xDefaultRelPath = '/'): HreflangLink[] {
  return [
    { hreflang: 'zh-CN', href: canonicalUrl(zhRelPath) },
    { hreflang: 'en', href: canonicalUrl(enRelPath) },
    { hreflang: 'x-default', href: canonicalUrl(xDefaultRelPath) },
  ];
}
