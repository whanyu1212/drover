// @ts-check
import { defineConfig } from 'astro/config';

// Configured for GitHub Pages subpath (/drover); override DOCS_SITE / DOCS_BASE for custom domains.
export default defineConfig({
  site: process.env.DOCS_SITE || 'https://whanyu1212.github.io',
  base: process.env.DOCS_BASE ?? '/drover',
});
