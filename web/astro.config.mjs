// @ts-check
import { defineConfig } from 'astro/config';

// Static output for Vercel CDN; live data streams directly from PUBLIC_API_URL over SSE.
export default defineConfig({
  output: 'static',
});
