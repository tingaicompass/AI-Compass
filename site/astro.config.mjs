import { defineConfig } from 'astro/config';

const rawOrigin = (process.env.SITE_ORIGIN || 'https://tingaicompass.github.io').replace(/\/+$/, '');
const rawBase = (process.env.SITE_BASE || '/AI-Compass/').trim();
const normalizedBase =
  !rawBase || rawBase === '/'
    ? '/'
    : `${rawBase.startsWith('/') ? rawBase : `/${rawBase}`}`.replace(/\/+$/, '') + '/';

export default defineConfig({
  site: rawOrigin,
  base: normalizedBase,
  output: 'static',
  trailingSlash: 'always',
  build: {
    format: 'directory',
  },
  compressHTML: true,
});
