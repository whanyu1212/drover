<p align="center"><img src="docs/public/favicon.svg" alt="Drover logo: a longhorn bull with a rising price line" width="96" /></p>

# drover

Plan-driven AI paper-trading system for the **Moomoo SG x Qoder AI Trading Agent Challenge**.

**Drover Live (dashboard):** [drover-web-seven.vercel.app](https://drover-web-seven.vercel.app). It shows demo data unless connected to a local dashboard API.

## How It Works

Instead of wiring an LLM directly to an order pipe (`Event → LLM → Order`), SQLite (`StateStore`) acts as a **shared whiteboard** holding one structured `SymbolPlan` per watched or held US stock:

```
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

- **Plans, not one-shot orders:** Agents submit `PlanUpdate`s (`TARGET` weight, `KEEP` to trail stops/levels without trading, or `EXIT`), never raw share counts. Deterministic code clamps weights, enforces `NORMAL → DEFENSIVE → HALTED` drawdown modes, fires tick-level stops, and converges limit orders.
- **Three-lane scheduler:** **Lane 0** runs Python risk checks, stops, and order convergence on the ingestion loop; **Lane 1** runs scheduled portfolio reviews and `08:45` / `10:05 ET` screens; **Lane 2** coalesces per-symbol triggers into fresh snapshots built at pull time. Headline polling runs in a separate task, so the quote and stop loop does not await headline requests. Both paths still share broker authentication, and the 5-second quote cadence is nominal, not an end-to-end latency guarantee.
- **Zero-credential agent boundary:** Agents connect only to Drover's in-process MCP server (`drover`), never directly to `mcp.moomoo.com`. Broker tokens stay in the core, and news HTML is stripped in Python. Fixture replay runs the same core offline with recorded decisions and receipt-time market inputs.

## Repository Layout

| Path | Responsibility |
| --- | --- |
| `src/drover/core` | `StateStore` (SQLite WAL), two-tier quote/bar/account ingestion, domain models, 3-lane scheduler |
| `src/drover/broker` | `BrokerAdapter` protocol, guarded moomoo hosted MCP client, headless PKCE OAuth refresh, `FakeBroker` |
| `src/drover/agent` | Qoder Agent SDK runtime sandbox, mediated `drover` MCP context tools, Decision & Shortlist agents |
| `src/drover/risk` | Pure-code `NORMAL / DEFENSIVE / HALTED` state machine, weight clamping, asymmetric hysteresis |
| `src/drover/execution` | Urgency-aware limit order convergence, `ref`-idempotent retries, fill reconciliation |
| `src/drover/screener` | Two-pass US universe filter, quantitative factor ranker, shortlist seeding |
| `src/drover/diagnostics` | Sanitized read-only Moomoo polling latency, receipt-gap, and quote-age measurement harness |
| `src/drover/research` | Zero-credit preset backtests, session attribution, fixed-watchlist replay, and the recorded-session exporter |
| `src/drover/dashboard` | Read-only FastAPI backend streaming live `StateStore` updates over Server-Sent Events |
| `web/` | Drover Live Astro app (`/` Cockpit + `/decisions` Execution & MCP log; Vercel-ready with mock/replay fallback) |
| `docs/` | Eleven-slide design deck in Paper & Night editions (GitHub Pages-ready) |
| `scripts/` & `spikes/` | Live broker smoke checks, ingestion runner, moomoo PKCE OAuth login, Qoder SDK probes |

## Setup & Development

### Python core

```bash
uv sync
cp .env.example .env   # set QODER_PERSONAL_ACCESS_TOKEN

# Run tests, linter, formatter check, and type checker
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run pyright
```

### Broker login & live smoke checks (paper account)

```bash
# One-time browser PKCE login (stores refresh token at ~/.config/drover/moomoo_oauth.json)
uv run python spikes/moomoo_oauth.py login

# Verify paper account, poll quotes/bars, and place/find/cancel a $1.00 non-filling test order
uv run python scripts/broker_smoke.py --account <PAPER_ACCOUNT_ID>

# Poll live quotes, bars, and account state into SQLite (read-only on orders)
uv run python scripts/run_ingestion.py --account <PAPER_ACCOUNT_ID> --seconds 60

# Run Pass-1/2 quantitative screener (zero LLM credits) or full Shortlist dry run (read-only)
uv run python scripts/screen_dry_run.py --account <PAPER_ACCOUNT_ID> --quant-only
uv run --env-file .env python scripts/screen_dry_run.py --account <PAPER_ACCOUNT_ID> --phase post_open

# Run closed-loop paper core with scheduled 08:45 / 10:05 ET discovery (--fixed-watchlist opts out)
uv run --env-file .env python scripts/run_core.py --account <PAPER_ACCOUNT_ID>
```

Each state database (`--db`, default `data/drover.db`) belongs to one account. The first
account to open it, after the broker confirms that account, is bound to it. Later runs with
a different `--account` stop before writing, so give each account its own file, for
example `--db data/drover-challenge.db`. The file stores a SHA-256 of the account ID, not
the ID itself. This prevents mix-ups; it does not hide the ID, because short numeric IDs
are easy to enumerate. Databases from before schema v8 are bound on their next run, with
a warning if they already hold history.

The core records point-in-time history for later replay: every polled quote with its
receipt time, each order status or fill change as first seen, every version of each bar
(forming and closed) as received, each screen's ranked candidates, every watchlist
revision including the one in force at startup, the agent identity per run (model,
prompt and tool hashes, SDK version), and data-quality ages on equity snapshots.

Schema v9 also records cash and the full position snapshot on every successful account
publication, including startup, regular polls, and partial order reconciliation. Each
observation has a receipt time and a publication ID that orders receipts with the same
timestamp. Only a full reconciliation updates account freshness. Upgraded databases start
this history on their first publication after migration. Nothing is pruned yet.

Schema v10 captures structured Decision turns at the scheduler boundary. Each turn
keeps its run label, evaluated symbols, output availability time, and validated
submissions in call order. Risk processing still sees the last submission per symbol.
The audit record distinguishes empty returns, timeouts, runner failures, observed
cancellations, and returned turns whose proposals could not finish processing.
Older runs retain their existing audit entries.

### Offline fixed-watchlist replay

```bash
uv run python scripts/replay_session.py replay tests/research/fixtures/fixed_watchlist_replay.json
```

The replay runs the core against a fresh in-memory SQLite store, or a copy of the
pre-session database a fixture names, and prints plan revisions, order intents, observed
fills, and the session report as JSON. The example starts flat,
partially fills an entry, and exits at a stop before the close. Replay reads the JSON fixture
without broker or agent credentials.

Each frame's `at` is the receipt time for its quotes and bar revisions. Use one New York
trading date covered by the project calendar and strictly increasing frame times. The first
frame seeds market data and needs a quote for each watchlist symbol and starting position.
Later frames may include 15-minute bar observations, fills by order reference, recorded
`NEWS` triggers, and decision turns in invocation order. Market observations and news cover
the symbols on the watchlist at any point in the session, starting positions and the core's
regime benchmarks.
Each turn identifies its run label and evaluated symbols, including turns without a plan
submission. A frame without a quote leaves the previous quote's receipt unchanged. A forming
bar cannot become a closed bar until a closing observation arrives. Daily bars provide context.
A frame with quotes may also give `tick_at`, the time the live tick that polled them started:
at or before `at`, after the previous tick's quotes, and never on the first frame, a restart
frame or a frame that delivers a screen, whose quotes no tick polled.

The fixture supplies starting cash and positions, decision turns, and explicit fill
quantities and prices, and optionally the session's risk config. The broker fake derives
account state from those fills. Structured Decision turns supply
replay decisions, including timeouts that apply zero plans. Each decision keeps the time its
turn started and the time its output became available. Replay runs a turn inside one frame
and refuses a turn that started at or before the frame preceding its output, because the
recorded turn was already running when that frame arrived. A window that ends before the
close returns a null report.

### Exporting a recorded session

```bash
uv run python scripts/replay_session.py export copy-of-drover.db 2026-11-16 --output session.json
uv run python scripts/replay_session.py replay session.json

# A later session starts from the backup taken before its startup
uv run python scripts/replay_session.py export copy-of-drover.db 2026-11-17 \
  --initial-db data/backups/drover-20261117-0855.db --config data/session.json \
  --output session.json
uv run python scripts/replay_session.py replay session.json \
  --initial-db data/backups/drover-20261117-0855.db
```

`export` reads a state database read-only and writes the replay input for one New York
session date. Run it on a copy, never on the database a core is writing. Copy the `-wal`
and `-shm` files with a database that is still open; a file with no `-wal` beside it is
read as a standalone snapshot. Exporting and replaying the same database twice gives
byte-identical output.

Every record enters at the time Drover received it: quotes and bar revisions at their
receipt, fills when their order event was first seen, and decisions when their output
became available. Records the core received while starting, up to its first quotes, form
the startup frame, together with the latest revision of each bar an earlier session left
in the store. Starting cash and positions come from the account observation of that
startup.

`--initial-db` names the pre-session database: the copy of the state database taken before
the session's startup, which is the backup the [runbook](RUNBOOK.md) takes before every
session start. The core then replays on a temporary copy of it, so it starts with the plans,
risk state, pending triggers and plan numbering that the earlier sessions left, and
positions carried into the session start in the broker fake. The fixture records the file's
SHA-256, and `replay` refuses a file with another digest, a missing file when the fixture
names one, and a file when it names none. `export` refuses a pre-session database with a
`-wal` beside it, one holding a plan revision, order event, fill, agent run or screen
watchlist revision at or after the session's startup, and one missing any such record that
the recorded database holds from before the startup. Records are compared field by field, so
a file with the same record numbers and times but another stop or weight is refused, as is
one whose active plans are not its latest plan revisions. Startup watchlist revisions, quotes,
bars and account observations are not compared, since a startup writes those without
changing trading state.

`--config` takes the session config JSON the core ran with. `export` refuses it when the
session recorded plans and none carries its `config_hash`, and stores it in the fixture
without `kill_switch_path`, so a replay never reads a kill switch file. Without it, replay
runs the default risk config.

`--until HH:MM` ends the exported window at that New York time: later frames are dropped,
and so is any turn or screen whose output arrives after it. Records after the cutoff are not
checked, so the part of a session before it stops being reproducible can still be replayed.
A window that ends before the close replays without a closing report.

A session can be exported when the database is schema v10 or later and holds, for that date:

- a first core startup, with a fixed watchlist or in discovery mode, and any later
  restarts in the same mode; a restart without a stored watchlist must trade the first
  startup's watchlist, since replay restarts the core with it;
- an account observation from the first startup; positions in it need `--initial-db`;
- no plan revision from before the startup, unless `--initial-db` is given;
- quotes for every startup watchlist symbol and held position in the first poll, and only
  15-minute and daily bars;
- orders placed by that session's cores, each with its fills recorded;
- only Decision turns that returned or timed out and finished processing, and screens with
  their Shortlist run, one at a time: none starts before the previous one delivered its
  output, and none runs across a restart.

Replay starts each turn at a frame at its recorded start time and delivers its output at
the frame of its recorded output time. Frames that arrive while a turn runs reach the core
as they did live, so a stop can still supersede the turn's late output.

Replay polls no headlines; it plays back the `NEWS` triggers recorded in the window instead.
A trigger a Decision turn consumed is enqueued at that turn's start frame and dropped with
the turn; one the core retired or never consumed is enqueued at the first frame at or after
its poll time. Enqueueing after the live poll changes no turn: news only raises its symbol's
rank in the scheduler, so a turn that picked another symbol while it was pending picks the
same one without it.

A live tick reads the clock before it polls, and the trigger detector and Lane 0 stamp the
`PRICE_BREAK` and `STOP_EXIT` triggers it finds with that start, a moment before its quotes
arrive. When a tick fired such a trigger, `export` gives its quote frame that start as
`tick_at`, and replay runs the frame's trigger detection and Lane 0 checks at it, so the
45-second trigger cooldown and the scheduler's oldest-trigger order match the recording.
`export` refuses a quote receipt preceded by such triggers with different times. A frame
where no such trigger fired has no recorded tick start and runs at its receipt time, which
is later: a break that fell just inside the cooldown live can then fire in replay.

In a discovery session the core starts in discovery mode, and replay serves its screens
from the recording without running the ranker, the broker screen or the Shortlist agent.
A screen starts at the frame of its recorded screen time, holds the agent worker like a
turn, and delivers at its output: the receipt of the quotes it primed for the symbols it
added, the time it committed when it added none, or the end of its Shortlist run when it
committed nothing and the prior watchlist stayed. Delivery commits the recorded watchlist,
drops the plans and pending triggers of symbols it removed (held symbols and symbols with
open orders stay tradable), stores the bars and quotes it primed, and records a Shortlist
run with the recorded credits. The primed bars go straight to the store, as they did live,
so they never fire bar-close triggers. One approximation remains: replay commits at the
output frame, a moment after the recorded commit, and does not prime the trigger detector
for added symbols, so their first tick anchors their watch levels instead.

A later core startup on the same date becomes a restart frame at the restarting core's
first quotes, carrying what it received while starting, including fills first seen in its
rebuild. There replay builds a new core on the same store and broker fake and starts it, so
in-memory scheduler state resets as it did live; orders still open at the restart carry
over in the broker fake. The broker fake stamps a fill when replay applies it, so a fill
that arrived while the core was down carries the restart's time rather than the broker's.

The fixture's `rejected_cancels` names the orders whose cancel the live broker rejected,
typically one that had already filled before the core saw the fill; the replay broker
rejects every cancel of them. A cancel whose outcome was unknown is refused at export.

A position closed during the replay stays in the replay broker's positions with zero
quantity for the rest of the day, as moomoo reports it, so a closed symbol stays tradable as
it did live.

Anything else stops the export with an error that names the record. That covers a core
running across midnight, a restart in the other watchlist mode, open orders carried into
the session from before its first startup, orders first seen through a broker sync,
unmapped order statuses, failed or interrupted turns, and screens cut short before their
Shortlist run or their prime quotes. Without `--initial-db`, a replay starts from an empty
store and a flat account, so an earlier session's plans would shift the plan IDs that order
references name; `export` refuses such a session and asks for the pre-session database.

### Read-only polling measurements

Measure the current ingestion schedule before choosing execution freshness thresholds:

```bash
uv run python scripts/measure_polling.py --account <PAPER_ACCOUNT_ID> \
  --seconds 1800 --symbols US.AAPL,US.SPY --output reports/polling-market-hours

# Rebuild the summary from retained measurements without contacting the broker
uv run python scripts/measure_polling.py --summarize --output reports/polling-market-hours
```

The probe uses the existing 5-second quote and 15-second account polling schedule,
including bar polling and regime benchmarks. It uses a temporary database and a
read-only tool allowlist; it never starts the trading core or dashboard servers.
Reports contain timing metrics rather than account balances, order details, credentials,
or raw broker responses. Use a new output directory for each run.

Collect a 30-minute regular-session sample, including the open and a bar boundary, then
repeat in a quieter trading window. An off-hours run is a connection baseline only.
Compare per-tool latency, complete account-refresh latency, successful receipt gaps,
per-symbol quote timestamp age, missing quotes, and failures. The broker's `data_time`
age is not proven exchange-to-client latency; repeated timestamps can reflect inactive
trading or feed behavior. Receipt gaps also expose contention in the sequential scheduler.
A recoverable poll failure delays only that poll's next attempt: quotes and account retry at
least one normal polling interval after failure, and bars retry after 15 seconds. The other due
polls still run, but a slow in-flight request can delay the rest of that tick.

Do not tune the current 15-second quote and 45-second account receipt-age gates based on
request latency alone: account for polling gaps, source age, failures, and sample size. This
probe does not include strategy execution or order-submission load, so validate again during
a supervised paper session.

**Results, 18 Nov 2026.** About 68 error-free minutes were measured: the open (09:30–10:33
ET) and five minutes at noon (11:54–11:59 ET). They support keeping the 15-second and
45-second gates:

| Receipt gap | Typical | 99th percentile | Worst | Gate |
| --- | --- | --- | --- | --- |
| Quotes | 5.0s | 7.8s | 12.3s | 15s |
| Account | 15.0s | 18.5s | 21.3s | 45s |

A quote call typically took 0.34s; two took over 5s, and the slowest took 7.6s. Each worst gap
came from a single slow call, not from other polls queued ahead of it. Midday, the close and
order-submission load are not yet measured; the supervised sessions cover them.

The outages later that morning were not latency. moomoo revokes a login's earlier access
tokens a few minutes after any process refreshes the same login. Before #34, Drover read the
resulting 401 as a transport error and failed every call until its next scheduled refresh.
It now refreshes and retries. Keep the login for one process during a session (see
[RUNBOOK.md](RUNBOOK.md)).

### Drover Live dashboard (`web/`, Vercel)

For a supervised local session, run the read-only API alongside the core:

```bash
# In one terminal; reads the same SQLite file as scripts/run_core.py
uv run python scripts/run_dashboard.py --db data/drover.db --config data/session.json

# In another terminal
cd web
PUBLIC_API_URL=http://127.0.0.1:8000 npx astro dev --background
```

The API binds to loopback and never calls the broker or writes to the database. Start the
matching core to create or migrate its database. A missing database or schema mismatch is
shown as unavailable. The API can start first and picks up the database on its next poll.
Use `--origin` to allow a specific frontend origin; CORS is not authentication. Remote
access needs an authenticated HTTPS proxy and is outside this local-session setup.

`GET /api/snapshot` and `GET /api/stream` serve the same versioned full snapshot every two
seconds by default. `/healthz` checks the API; `/readyz` returns 503 unless core telemetry
is fresh. Default age limits are 15 seconds for quote receipts, 45 seconds for account
refreshes, and 150 seconds for the core heartbeat (written every 60 seconds).
The **New buys** strip independently reports the market session, portfolio risk and
input checks for current tradable symbols. Use the same session config as the core to
match freshness limits. Individual plans and order limits still apply.

Drover Live keeps last-known values on disconnection, marks them stale, and reconnects
with bounded backoff. Live views show recorded equity/exposure, plans, working orders,
run summaries, and unresolved execution issues. Missing values stay unavailable. SPY
comparison, full causal traces, per-tool timing, and recorded-session replay remain planned.
Histories are bounded (100 audit records, 2,500 equity points); current orders and unresolved
execution issues take priority, with a warning when they exceed the display limit.

Before each paper session, follow [RUNBOOK.md](RUNBOOK.md): back up the database, start the
core and dashboard, check freshness and outstanding issues, and compare the displayed account
state to the broker after the close. This dashboard does not establish session reliability or
authorize unattended operation.

Frontend contract and reconnect tests:

```bash
node --experimental-strip-types --test web/src/lib/*.test.mjs
```

For standalone demo mode:

```bash
cd web
npm install
npx astro dev --background   # http://localhost:4321
```

### Design Deck (`docs/`, GitHub Pages)

```bash
cd docs
npm install
npx astro dev --background   # http://localhost:4322/drover/
```
