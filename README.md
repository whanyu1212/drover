<p align="center"><img src="docs/public/favicon.svg" alt="Drover logo: a longhorn bull with a rising price line" width="96" /></p>

# drover

AI writes the trading plan. Deterministic Python handles risk, sizing, and broker execution.

Built for the **Moomoo SG × Qoder AI Trading Agent Challenge**:

- **Design Deck (12 slides):** [whanyu1212.github.io/drover](https://whanyu1212.github.io/drover/)
- **Drover Live Dashboard:** [drover-web-seven.vercel.app](https://drover-web-seven.vercel.app) *(live GCE stream + hosted session replay)*
- **Operations & Deploy:** [Operator Runbook](RUNBOOK.md) · [GCE VM Delivery](deploy/gce/README.md)

<table>
  <tr>
    <td width="50%">
      <a href="https://drover-web-seven.vercel.app">
        <img src="docs/public/readme-live.jpg" alt="Drover Live Night Desk cockpit showing equity, 3-lane strip, discipline scorecard, and watchlist" />
      </a>
      <br /><sub><strong>Drover Live (Vercel)</strong> — live GCE stream, 3-lane status, and SPY comparison</sub>
    </td>
    <td width="50%">
      <a href="https://whanyu1212.github.io/drover/#week1">
        <img src="docs/public/readme-deck.jpg" alt="Drover 12-slide design deck showing Week 1 live performance chart and scorecard" />
      </a>
      <br /><sub><strong>Design Deck (GitHub Pages)</strong> — architecture, guardrails, and Week 1 field report</sub>
    </td>
  </tr>
</table>

## How It Works

Instead of wiring an LLM directly to an order pipe (`Event → LLM → Order`), SQLite (`StateStore` in WAL mode) acts as a **shared whiteboard** holding one structured `SymbolPlan` per watched or held US stock:

```text
                  SHARED WHITEBOARD (SQLite StateStore)
        ┌───────────────────────────────────────────────────────┐
        │  Regime Quotes/Bars: SPY, QQQ, IWM, TLT, XLK, SOXX    │
        │  Portfolio State:    Positions, Cash, RiskMode        │
        │  Active SymbolPlans: target_weight, stop_price,       │
        │                      watch_levels, urgency, thesis    │
        └──────────▲─────────────────────────────────┬──────────┘
                   │                                 │
      Reads state &│writes                           │Reads every 5s &
      PlanUpdates  │(via Risk Engine)                │converges book
                   │                                 ▼
        ┌──────────┴──────────┐           ┌─────────────────────┐
        │   SLOW BRAIN        │           │   FAST REFLEXES     │
        │   (Lanes 1 & 2)     │           │   (Lane 0 Core)     │
        │                     │           │                     │
        │ • Qoder Agent SDK   │           │ • Pure Python       │
        │ • Mediated tools    │           │ • Virtual stops     │
        │ • Coalesced mailbox │           │ • Risk state machine│
        │ • Zero broker creds │           │ • Order convergence │
        └─────────────────────┘           └──────────┬──────────┘
                                                     │ Sole holder of
                                                     │ broker credentials
                                                     ▼
                                          ┌─────────────────────┐
                                          │  moomoo Paper MCP   │
                                          └─────────────────────┘
```

- **Plans, not one-shot orders:** Agents submit `PlanUpdate`s (`TARGET` weight, `KEEP` to trail stops/levels without trading, or `EXIT`), never raw share counts or broker calls. Deterministic code clamps weights, enforces `NORMAL → DEFENSIVE → HALTED` drawdown modes, fires tick-level stops, and converges limit orders.
- **Three-lane scheduler:** **Lane 0** runs Python risk checks, virtual stops, and order convergence on a 5-second quote loop (decoupled from slower account, bar, and headline polls). **Lane 1** runs scheduled `08:45` / `10:05 ET` screens and pre-close reviews; **Lane 2** coalesces per-symbol triggers (`PRICE_BREAK`, `BAR_CLOSE`, `NEWS`) with rate-limited flat-symbol wakes.
- **Zero-credential agent boundary:** Agents connect only to Drover's in-process `drover` MCP server—never to `mcp.moomoo.com`. Broker tokens stay in the Python core, and recorded sessions replay deterministically offline at zero LLM cost.

## Week 1 Live Results (Nov 23–27, 2026)

Four supervised regular sessions on the GCE challenge paper account (Nov 26 was Thanksgiving; Nov 27 closed at `13:00 ET`):

| Date (ET) | Net Return | SPY | Max DD | Fill Ratio | Slippage | Agent Credits (Runs) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mon 11/23** | `-0.61%` | `-0.07%` | `0.76%` | `67.9%` | `-25.9 bps` | `131.9` (`989`) |
| **Tue 11/24** | `-0.09%` | `+0.58%` | `0.29%` | `75.1%` | `-25.5 bps` | `43.5` (`353`) |
| **Wed 11/25** | `+0.19%` | `+2.07%` | `0.26%` | `83.4%` | `-3.7 bps` | `39.8` (`255`) |
| **Fri 11/27** | `+0.04%` | `+0.47%` | `0.17%` | `100.0%` | `-5.7 bps` | `22.0` (`137`) |

**Week-to-date:** `-0.57%` (`$99,984 → $99,417`) vs. SPY `+3.06%`, staying in `NORMAL` mode all week with `0` stale-data buys and `0` duplicate order refs while between-session fixes cut credit burn ~75% and raised fills from `68%` to `100%`.

## Repository Layout

| Path | Responsibility |
| :--- | :--- |
| `src/drover/core` | `StateStore` (SQLite WAL), decoupled quote/bar/account ingestion, domain models, 3-lane scheduler |
| `src/drover/broker` | `BrokerAdapter` protocol, guarded moomoo hosted MCP client, headless PKCE OAuth refresh, `FakeBroker` |
| `src/drover/agent` | Qoder Agent SDK sandbox, mediated `drover` MCP tools, Decision & Shortlist agents |
| `src/drover/risk` | Pure-code `NORMAL / DEFENSIVE / HALTED` state machine, exposure/pace guards, stop/TP clamps |
| `src/drover/execution` | Urgency-aware limit order convergence, `ref`-idempotent retries, fill & cancel reconciliation |
| `src/drover/screener` | Two-pass US universe filter, quantitative factor ranker, sector diversity, shortlist seeding |
| `src/drover/research` | Zero-credit preset backtests, session acceptance & attribution reports, deterministic session export/replay |
| `src/drover/dashboard` | Read-only FastAPI backend streaming live `StateStore` snapshots, causal traces, and discipline metrics over SSE |
| `src/drover/diagnostics` | Read-only Moomoo polling latency, receipt-gap, and quote-age measurement harness |
| `web/` | Drover Live Astro app (Night Desk workspace, expandable decision ledger, scorecard, hosted session replay) |
| `docs/` | 12-slide design deck in Paper & Night editions on GitHub Pages |
| `deploy/gce/` | Compute Engine delivery guide and manual-start `systemd` user units (`drover-core@`, `drover-dashboard@`) |
| `scripts/` & `spikes/` | Runners for core, dashboard, replay, acceptance reports, broker smoke checks, and OAuth probes |

## Quickstart

### Python core & checks

```bash
uv sync
cp .env.example .env   # set QODER_PERSONAL_ACCESS_TOKEN

uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run pyright
```

### Broker login & supervised paper run

Each SQLite database (`--db`, default `data/drover.db`) binds to a single broker account on first startup; never share one moomoo login across two running processes. See [RUNBOOK.md](RUNBOOK.md) for pre-session backups, drills, and close checks, or [deploy/gce/README.md](deploy/gce/README.md) for VM staging.

```bash
# 1. One-time browser PKCE login (~/.config/drover/moomoo_oauth.json)
uv run python spikes/moomoo_oauth.py login

# 2. Verify account access and place/cancel a $1.00 non-filling test order
uv run python scripts/broker_smoke.py --account <PAPER_ACCOUNT_ID>

# 3. Run the quant screener (0 credits) or full Shortlist dry run (read-only)
uv run python scripts/screen_dry_run.py --account <PAPER_ACCOUNT_ID> --quant-only
uv run --env-file .env python scripts/screen_dry_run.py --account <PAPER_ACCOUNT_ID> --phase post_open

# 4. Run the paper core (08:45 / 10:05 ET discovery; pass --fixed-watchlist to opt out)
uv run --env-file .env python scripts/run_core.py --account <PAPER_ACCOUNT_ID> --db data/drover.db --config data/session.json

# 5. Print post-close acceptance and SPY attribution report
uv run python scripts/session_acceptance.py --db data/drover.db --session-date YYYY-MM-DD --config data/session.json
```

### Offline replay & polling diagnostics

```bash
# Replay an example fixed-watchlist fixture (no broker or LLM credentials required)
uv run python scripts/replay_session.py replay tests/research/fixtures/fixed_watchlist_replay.json

# Export a recorded session from a database backup and replay it deterministically
uv run python scripts/replay_session.py export copy-of-drover.db YYYY-MM-DD \
  --initial-db data/backups/drover-YYYYMMDD-HHMM.db --config data/session.json --output session.json
uv run python scripts/replay_session.py replay session.json --initial-db data/backups/drover-YYYYMMDD-HHMM.db

# Measure read-only polling latency and receipt gaps
uv run python scripts/measure_polling.py --account <PAPER_ACCOUNT_ID> --seconds 1800 --symbols US.AAPL,US.SPY --output reports/polling-market-hours
```

### Drover Live (`web/`) & Design Deck (`docs/`)

```bash
# Local read-only dashboard API + frontend (http://localhost:4321)
uv run python scripts/run_dashboard.py --db data/drover.db --config data/session.json
(cd web && npm install && PUBLIC_API_URL=http://127.0.0.1:8000 npx astro dev --background)
node --experimental-strip-types --test 'web/src/lib/*.test.mjs'

# Design deck preview (http://localhost:4322/drover/)
(cd docs && npm install && npx astro dev --background)
```
