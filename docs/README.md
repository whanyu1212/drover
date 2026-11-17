# Drover Design Specification & Docs (`docs/`)

Editorial Dual-Theme (**Paper** & **Night**) technical documentation site for Drover `v1.0`, built with Astro and configured for **GitHub Pages** (`/drover/` subpath).

## Local Development

```bash
cp .env.example .env
npm install
npx astro dev --background   # http://localhost:4322/drover/
```

## GitHub Pages Deployment

Pushes touching `docs/**` on `main` automatically trigger [`.github/workflows/deploy-docs.yml`](../.github/workflows/deploy-docs.yml).

- Set `PUBLIC_DASHBOARD_URL` (repository variable or `.env`) to point the **Launch Cockpit ↗** button to your live Vercel URL.
- For custom domains (served at `/`), build with `DOCS_BASE=/`.
