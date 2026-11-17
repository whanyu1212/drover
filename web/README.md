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
   - `PUBLIC_API_URL`: Origin of the read-only FastAPI backend. For local sessions use `http://127.0.0.1:8000` with `scripts/run_dashboard.py`; remote access requires an authenticated HTTPS proxy. When unset, the terminal shows demo fixtures. After accepting a real snapshot it keeps last-known values on disconnect, marks them stale, and reconnects automatically. Missing values and history remain unavailable; recorded-session replay is not implemented.
   - `PUBLIC_DOCS_URL`: URL of the GitHub Pages docs site (defaults to `https://whanyu1212.github.io/drover/`).
