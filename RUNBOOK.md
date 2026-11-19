# Supervised paper session runbook

How to run one supervised regular session on a moomoo paper account. Times are New York
(ET); Singapore is 13 hours ahead in winter. Commands run from the repository root.

| ET | SGT | Event |
| --- | --- | --- |
| 08:30 | 21:30 | Pre-session checks, start the core and dashboard |
| 08:45 | 21:45 | Pre-market screen (discovery mode only) |
| 09:30 | 22:30 | Open |
| 10:05 | 23:05 | Post-open screen (discovery mode only) |
| 15:45 | 04:45 | Pre-close review and overnight gate |
| 16:00 | 05:00 | Close: working orders cancelled, equity snapshot, session report |

Early closes (13:00 ET, such as the day after Thanksgiving) move the gate to 12:45 ET.

## Before the session

1. **Choose the database for the account.** Each account has its own file and stays bound to
   it. Use the same `--db` for the same account every day:

   | Account | `--db` |
   | --- | --- |
   | Test account | `data/drover.db` |
   | Challenge account | `data/drover-challenge.db` |

   The commands below use `data/drover.db`; substitute the account's file throughout.

2. **Back up the database** (skip on its first run, when the file does not exist yet):

   ```bash
   mkdir -p data/backups
   sqlite3 data/drover.db ".backup 'data/backups/drover-$(date +%Y%m%d-%H%M).db'"
   ```

3. **Write the session config.** It enables the kill switch and the daily credit budget, which
   are both off by default. Keep it in `data/` so it is not committed:

   ```bash
   cat > data/session.json <<'EOF'
   {"kill_switch_path": "data/KILL", "max_daily_credits": 200}
   EOF
   rm -f data/KILL
   ```

   The 200 is an example: set `max_daily_credits` from the previous session's spend, shown in
   its session report. When it runs out, agent work stops for the day and the deterministic
   risk handling continues.

4. **Check the broker login and the account.** If the refresh token has expired, log in again
   with `uv run python spikes/moomoo_oauth.py login`. Confirm in the moomoo app that the paper
   account has no positions or open orders you do not expect.

5. **Keep the moomoo login for the core alone.** While the core runs, do not start any other
   process that uses the stored login: smoke checks, polling probes, screen dry runs or a
   second core. Each one refreshes the login, and moomoo then revokes the core's access token
   a few minutes later. The core refreshes and retries when that happens, but every
   such refresh costs a failed poll, and an order placed at that moment goes through the
   look-up-by-ref path. The dashboard does not use the login and is safe to run.

## Start

In one terminal, start the core. A fixed watchlist trades only `--watchlist`; without
`--fixed-watchlist` the 08:45 and 10:05 screens choose the symbols.

```bash
uv run --env-file .env python scripts/run_core.py --account <PAPER_ACCOUNT_ID> \
  --db data/drover.db --config data/session.json 2>&1 | tee -a "data/core-$(date +%Y%m%d).log"
```

Check the first lines of the log:

- `core started: account=…, config=…, discovery=…, watchlist=…` shows the run's settings.
- `AccountBindingError` means the database belongs to another account. Stop, and fix `--db`;
  do not delete the binding.
- The first run on a new or pre-v8 database logs that the account was bound.

In a second and third terminal, start the dashboard:

```bash
uv run python scripts/run_dashboard.py --db data/drover.db
cd web && PUBLIC_API_URL=http://127.0.0.1:8000 npx astro dev --background
```

Open <http://localhost:4321>. `curl -s http://127.0.0.1:8000/readyz` returns 200 once quote
receipts, the account refresh and the core heartbeat are fresh.

## During the session

Watch for:

- **Stale data:** a stale badge on the dashboard, or `/readyz` returning 503. New risk is
  blocked while quotes are over 15s or the account sync is over 45s old. Quotes normally
  arrive every 5s, and a slow broker call can stretch one gap to about 12s. Stops are checked
  only when a quote arrives, so stale quotes that persist mean the stops are not being
  checked; look at the log for broker errors.
- **Risk mode:** `DEFENSIVE` (day loss 2%, or drawdown 2.5%) blocks new risk; `HALTED` (day
  loss 3.5%, or the kill switch) cancels working orders and sells the long positions.
- **Execution issues:** the dashboard's unresolved issues, such as `EXIT_BLOCKED`,
  `STOP_UNPROTECTED`, `OUTCOME_UNKNOWN` or `AGENT_BUDGET_EXHAUSTED`.

The core log records each completed `account_refresh` with the UTC receipt time used for
freshness and the refresh duration in milliseconds. Consecutive `received_at` values give
account receipt gaps. `order_submit` records the time spent on a submission call and its
plan reference. `outcome=acknowledged` measures a direct acknowledgement. A
`lookup_required` line marks an error before reconciliation and is excluded from
acknowledgement timings.

## Stopping

There are two ways to stop, and they leave the account in different states.

- **Kill switch: flatten and stay flat.** Run `touch data/KILL`. The core enters `HALTED` on its
  next tick, cancels its working orders and sells the long positions with marketable limit
  orders during regular hours. Fills are not guaranteed; check the broker until the positions
  are gone. `HALTED` lasts for the rest of the New York day unless you reset it (below).
  Remove `data/KILL` before the next session, or the core halts again at startup.
- **Ctrl-C: stop the process, keep the positions.** Positions and any working orders stay at
  the broker. Stops exist only in Drover, so **nothing protects a position while the core is
  down.** Use this for a restart, not to get out of the market.

To restart, run the same start command. The core rebuilds orders, fills and positions from the
broker before it trades again, and its order references prevent duplicate submissions.

**Resuming the same day after a halt or `DEFENSIVE`:** remove `data/KILL` if it exists, stop
the core with Ctrl-C, and start it once with `--reset-risk` added to the start command. The core
returns to `NORMAL` and measures the rest of the day's loss limits from current equity. Sell
orders the halt placed keep working, and the agents must re-enter. Leave the flag off later
restarts, or it would also clear a new halt.

## After the close

1. **Wait for the close to be processed:** the log shows `completed session_close housekeeping`.
2. **Compare with the broker.** Check that the positions and cash in the moomoo app match the
   dashboard, and that no orders are still working.
3. **Read the session report.** It includes net return against SPY, drawdown, fills,
   slippage, alerts and agent credits.

   ```bash
   sqlite3 -readonly data/drover.db \
     "SELECT report_json FROM session_reports ORDER BY session_date DESC LIMIT 1" \
     | python3 -m json.tool
   ```

4. **Stop the core** with Ctrl-C, then stop the dashboard.
5. **Back up the database** again, as in step 2 of the pre-session checks.

## Drills

Run these on the test account before relying on the challenge account:

- **Restart:** during the session, press Ctrl-C, wait a minute, and start the core again. Check
  that the dashboard becomes fresh, no order is submitted twice, and positions match the
  broker.
- **Kill switch:** with a small position open, `touch data/KILL`. Check that `HALTED` is
  recorded, working orders are cancelled and the position is sold. Remove the file afterwards.
