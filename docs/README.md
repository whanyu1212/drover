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

- Set `PUBLIC_DASHBOARD_URL` (repository variable or `.env`) to point the **Drover Live ↗** links to your live Vercel URL.
- For custom domains (served at `/`), build with `DOCS_BASE=/`.

## The story

`src/pages/index.astro` holds every slide, in this order: the idea, the plan/code boundary (and why not wire an LLM straight to orders), finding stocks, the hybrid runtime (architecture), the whiteboard (what code hands the agent, what the agent sends back, and how code turns it into orders), the safety model, one illustrative session (entry to exit, open to close), where it runs (the core on Google Cloud, Drover Live on Vercel), where we are, and what comes next.

- Desktop shows one slide at a time, with arrow keys, slide links, browser history and direct slide URLs (`/drover/#guardrails`). Phones show a continuous reading flow. Without JavaScript, every slide stays readable, and printing includes every slide.
- The former spec URLs (`/architecture/`, `/risk-and-execution/`, `/operations/`) redirect to the matching slide, and old home-page section hashes map to slides in `src/lib/presentation.ts`.
- Slides 01–03 and 05–07 animate with CSS only. Slide 04's runtime diagram and log run on one clock in `src/lib/runtime.ts`, only while that slide is showing on desktop. Slide 07's chart is drawn from the illustrative session in `src/lib/session.ts`; replace its data to show a recorded session instead. With reduced motion and in print, the animated slides show a still version; on phones, slides 02 and 04–07 switch to stacked layouts.
- `public/challenge-poster.jpg` is the official moomoo × Qoder AI Trading Agent Challenge poster (from the moomoo community announcement), shown unaltered on slide 01 to credit the challenge partners.
- `public/cockpit-light.jpg` and `public/cockpit-dark.jpg` are Drover Live screenshots taken with demo data (no `PUBLIC_API_URL`); slide 08 shows whichever matches the edition.

## Status and evidence

The "Where we are" and "What comes next" slides state what is built, what is pending and the local test evidence (441 Python and 18 frontend tests on 17 Nov 2026; no full-session live paper run yet). Update those slides together when a capability ships or a gate's evidence changes.
