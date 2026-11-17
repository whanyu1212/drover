# Drover Quant Terminal (`web/`)

Live trading cockpit and execution/MCP audit log built with Astro and designed for deployment on **Vercel**.

- **`/`** — Cockpit: Net Liquidation & drawdown shield telemetry, interactive `DROVER` vs. `SPY` + Gross Exposure chart, 3-Lane Runtime Matrix + live `state_store.events` console tail, and the `SymbolPlan` Whiteboard matrix with laser price rulers.
- **`/decisions`** — Execution & Mediated MCP Log: 4-node causal pipeline (`TRIGGER_BURST` → `PLAN_UPDATE` → `RISK_ENGINE` → `CONVERGENCE_EXEC`) with per-call millisecond latency telemetry.
- **`/design`** — Redirects to the standalone Editorial Architecture & Spec site (`PUBLIC_DOCS_URL`).

## Local Development

```bash
cp .env.example .env
npm install
npx astro dev --background   # http://localhost:4321
```

## Deploying to Vercel

1. Set **Root Directory** to `web` in your Vercel project settings.
2. Build Command: `npm run build` · Output Directory: `dist`.
3. Optional Environment Variables:
   - `PUBLIC_API_URL`: TLS origin of the read-only FastAPI SSE backend (e.g. via Cloudflare Tunnel or Caddy). When unset or offline, the terminal automatically stays interactive in `MOCK · REPLAY READY` / `OFFLINE · REPLAY FALLBACK` mode.
   - `PUBLIC_DOCS_URL`: URL of the GitHub Pages docs site (defaults to `https://whanyu1212.github.io/drover/`).
