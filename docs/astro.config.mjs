// @ts-check
import { defineConfig } from 'astro/config';

const base = process.env.DOCS_BASE ?? '/drover';

/** Astro does not apply `base` to redirect destinations, so prefix it here. */
const toSlide = (/** @type {string} */ id) => `${base.replace(/\/$/, '')}/#${id}`;

// Configured for GitHub Pages subpath (/drover); override DOCS_SITE / DOCS_BASE for custom domains.
export default defineConfig({
  site: process.env.DOCS_SITE || 'https://whanyu1212.github.io',
  base,
  // The site used to carry a three-chapter spec; keep those URLs landing on the matching slide.
  redirects: {
    '/architecture': toSlide('system'),
    '/risk-and-execution': toSlide('guardrails'),
    '/operations': toSlide('progress'),
  },
});
