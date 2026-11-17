# Drover Design Specification & Docs (`docs/`)

Editorial presentation and design reference for Drover `v1.1`, built with Astro for **GitHub Pages** (`/drover/`). Both support **Paper** and **Night** editions.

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

## Status and evidence

The spec distinguishes implemented code, local test evidence, planned requirements and paper-session validation. Its implementation baseline on `main` is commit `5e21c87`, updated with Gate 3 Phase 3A (`339` Python tests and `18` frontend tests passed on 17 Nov 2026; read-only live probes verified individual Moomoo MCP interfaces, while no full-session live paper run was executed). Operational acceptance gates are documented in the Operations chapter. Update status and evidence together when a capability ships.

## Presentation and reference

- `/` presents seven slides: the idea and name, agent boundary, architecture, trade lifecycle, safety, implementation status, and next milestone. Desktop supports arrow keys, slide links, browser history and direct slide URLs; phones show a continuous reading flow. Without JavaScript, all slides remain readable.
- `/architecture/`, `/risk-and-execution/`, and `/operations/` retain the detailed specification. Each slide links to its relevant section. Legacy architecture hashes on the old home page redirect to the reference.
- The presentation and reference share theme preferences. Printing includes every slide.
