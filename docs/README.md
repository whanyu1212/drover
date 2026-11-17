# Drover Design Deck (`docs/`)

An eleven-slide presentation of Drover `v1.1`, built with Astro for **GitHub Pages** (`/drover/`), in **Paper** and **Night** editions.

## Local Development

```bash
cp .env.example .env
npm install
npx astro dev --background   # http://localhost:4322/drover/
```

## GitHub Pages Deployment

Pushes touching `docs/**` on `main` automatically trigger [`.github/workflows/deploy-docs.yml`](../.github/workflows/deploy-docs.yml).

- Set `PUBLIC_DASHBOARD_URL` (repository variable or `.env`) to point the **Quant Terminal ↗** links to your live Vercel URL.
- For custom domains (served at `/`), build with `DOCS_BASE=/`.

## The story

`src/pages/index.astro` holds every slide, in this order: the idea, the plan/code boundary (and why not wire an LLM straight to orders), finding stocks, the architecture, the whiteboard (one shared plan per stock), a trading day, one trade, the safety model, the live terminal, where we are, and what comes next.

- Desktop shows one slide at a time, with arrow keys, slide links, browser history and direct slide URLs (`/drover/#guardrails`). Phones show a continuous reading flow. Without JavaScript, every slide stays readable, and printing includes every slide.
- The former spec URLs (`/architecture/`, `/risk-and-execution/`, `/operations/`) redirect to the matching slide, and old home-page section hashes map to slides in `src/lib/presentation.ts`.
- Slides 01–05 animate with CSS only. With reduced motion and in print they show a still version; on phones, slides 02 and 04 switch to stacked layouts.
- `public/challenge-poster.jpg` is the official moomoo × Qoder AI Trading Agent Challenge poster (from the moomoo community announcement), shown unaltered on slide 01 to credit the challenge partners.
- `public/cockpit-light.jpg` and `public/cockpit-dark.jpg` are Quant Terminal screenshots taken with demo data (no `PUBLIC_API_URL`); the slide shows whichever matches the edition.

## Status and evidence

The "Where we are" and "What comes next" slides state what is built, what is pending and the local test evidence (441 Python and 18 frontend tests on 17 Nov 2026; no full-session live paper run yet). Update those slides together when a capability ships or a gate's evidence changes.
