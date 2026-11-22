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

For the VM instead of the local Mac, see [Compute Engine delivery](deploy/gce/README.md).
The same rehearsal, startup reconciliation, and operator handoff requirements apply.

## Challenge cutover checklist

Use this checklist before the first supervised challenge session. Run the [drills](#drills)
on the test account and review the dated evidence before switching accounts.

### Sign off on the rehearsal

- [ ] Keep acceptance reports for three complete supervised test-account sessions. Each report
  covers the regular session from open through close. Keep the startup and close logs, the
  broker comparison and the commit and configuration used for each run.
- [ ] Record a controlled restart. Include stop and restart times, the first fresh dashboard
  snapshot, the broker comparison after recovery, and evidence that no order was submitted
  twice. Check duplicate references in the acceptance report.
- [ ] Record a kill-switch drill during regular hours with a small test position. Confirm that
  the core entered `HALTED`, that working entry orders were cancelled and that the intended
  exit filled in moomoo. Record any residual position and how it was resolved.
- [ ] Verify that the pre-close review ran when holdings or working targets needed review.
  Verify overnight approvals and stops for positions carried forward, then compare closing
  positions, cash and working orders with moomoo. Investigate stale-input flags and verify
  that no orders added exposure on stale inputs. Resolve outstanding execution alerts.
- [ ] Record the date, operator and go/no-go decision. Keep a missing drill, an unexplained
  order outcome or a broker mismatch open until there is evidence to close it.

Start the challenge after the rehearsal checklist is complete and the operator records a
go decision. Keep the reports and notes under `data/` and redact account identifiers before
sharing them.

### Prepare the challenge session

- [ ] Name the operator who will watch the core and the broker through the close. Make sure
  everyone supervising knows who can halt it and who authorizes a same-day resume.
- [ ] Finish the test session and stop its core and any other process that uses the same
  broker login. Confirm the selected challenge **paper** account in moomoo and compare its
  opening positions, cash and working orders with what you expect.
- [ ] Use `data/drover-challenge.db` and a separate `data/challenge-session.json`. Keep using the
  same challenge database on subsequent days and back it up before starting. If the database
  binding rejects the account, stop and verify the account and file.
- [ ] Set `kill_switch_path` to `data/KILL-challenge`, set `max_daily_credits` from the rehearsal
  evidence, and record `reserved_review_credits`. Record the effective freshness, loss and
  exposure limits and the discovery or fixed-watchlist settings. Check that the designated
  kill-switch file is absent before startup and that the review reserve fits within the cap.

Use the challenge database, config and kill-switch paths throughout the
[pre-session checks](#before-the-session). Start before the regular open so you have time
to reconcile the rebuilt state. Enter the account identifier from moomoo when prompted:

```zsh
read "CHALLENGE_ACCOUNT_ID?Challenge paper account ID: "
caffeinate -is uv run --env-file .env python scripts/run_core.py \
  --account "$CHALLENGE_ACCOUNT_ID" --db data/drover-challenge.db \
  --config data/challenge-session.json 2>&1 | tee -a "data/core-challenge-$(date +%Y%m%d).log"
```

Start the dashboard with the challenge database. Check the startup settings in the core log,
wait for `/readyz` to return 200, and compare the rebuilt state to moomoo before signing off on
the startup.

### Halt and close

- **Halt.** If reconciliation fails, broker access is lost or a position is unprotected,
  check moomoo directly. To request a halt, run `touch data/KILL-challenge`. Confirm
  `HALTED` and verify orders and positions in moomoo. If the core cannot reach the broker,
  use the broker app to manage remaining exposure. Keep supervision until it is resolved.
- **Resume.** The designated operator confirms fresh data, broker reconciliation and the
  intended risk state before following the [same-day reset procedure](#stopping) with the
  challenge paths. Record the reason for the reset.
- **Close.** Follow the [close checklist](#after-the-close) with `data/drover-challenge.db` and
  `data/challenge-session.json`. Keep the acceptance report for that New York date alongside
  the broker comparison and challenge database backup.

## Before the session

1. **Choose the database for the account.** Each account has its own file and stays bound to
   it. Use the same `--db` for the same account every day:

   | Account | `--db` |
   | --- | --- |
   | Test account | `data/drover.db` |
   | Challenge account | `data/drover-challenge.db` |

   The commands below use `data/drover.db`; substitute the account's file throughout.

2. **Update the checkout, then leave it alone.** With the core stopped, bring `main` up to
   date:

   ```bash
   git switch main && git pull --ff-only
   ```

   While the core runs, do not pull, switch branches or edit files in this checkout: the
   running process would load a mix of old and new code. Do other work in a separate worktree.

3. **Back up the database** (skip on its first run, when the file does not exist yet):

   ```bash
   mkdir -p data/backups
   sqlite3 data/drover.db ".backup 'data/backups/drover-$(date +%Y%m%d-%H%M).db'"
   ```

   The first start after an update that changes the schema migrates the file in place, and
   this backup is the only way back.

4. **Write the session config.** It enables the kill switch and the daily credit budget, which
   are both off by default. Keep it in `data/` so it is not committed:

   ```bash
   cat > data/session.json <<'EOF'
   {"kill_switch_path": "data/KILL", "max_daily_credits": 200}
   EOF
   rm -f data/KILL
   ```

   The 200 is an example. Set `max_daily_credits` from the previous session's spend, shown in
   its session report. Routine work stops at the cap minus `reserved_review_credits` (0.5 by
   default). The portfolio risk and pre-close reviews can use that reserve. When the full
   cap is exhausted, agent work stops and deterministic risk handling continues.

5. **Check the broker login and the account.** If the refresh token has expired, log in again
   with `uv run python spikes/moomoo_oauth.py login`. Confirm in the moomoo app that the paper
   account has no positions or open orders you do not expect. A position held overnight
   should be there, and the core picks it up with its stop when it starts.

6. **Keep the moomoo login for the core alone.** While the core runs, do not start any other
   process that uses the stored login: smoke checks, polling probes, screen dry runs or a
   second core. Each one refreshes the login, and moomoo then revokes the core's access token
   a few minutes later. The core refreshes and retries when that happens, but every
   such refresh costs a failed poll, and an order placed at that moment goes through the
   look-up-by-ref path. The dashboard does not use the login and is safe to run.

7. **Keep the Mac awake.** Plug in the power and leave the lid open. The start command runs
   the core under `caffeinate`, which stops the machine from sleeping until the core exits. A
   sleeping machine checks no stops.

## Start

In one terminal, start the core. A fixed watchlist trades only `--watchlist`; without
`--fixed-watchlist` the 08:45 and 10:05 screens choose the symbols.

```bash
caffeinate -is uv run --env-file .env python scripts/run_core.py --account <PAPER_ACCOUNT_ID> \
  --db data/drover.db --config data/session.json 2>&1 | tee -a "data/core-$(date +%Y%m%d).log"
```

Check the first lines of the log:

- `core started: account=…, config=…, discovery=…, watchlist=…` shows the run's settings.
- `AccountBindingError` means the database belongs to another account. Stop, and fix `--db`;
  do not delete the binding.
- The first run on a new or pre-v8 database logs that the account was bound.
- `rebuilt state: N symbols, M new fills` shows what was rebuilt from the broker. After an
  overnight hold or a restart, check the positions against the moomoo app.

In a second and third terminal, start the dashboard:

```bash
uv run python scripts/run_dashboard.py --db data/drover.db --config data/session.json
cd web && PUBLIC_API_URL=http://127.0.0.1:8000 npx astro dev --background
```

Open <http://localhost:4321>. `curl -s http://127.0.0.1:8000/readyz` returns 200 once quote
receipts, the account refresh and the core heartbeat are fresh.

The **New buys** strip shows whether the market, portfolio and input checks permit a new buy.
Open **Blocked symbols** when some tracked symbols have stale or missing prices. Use the core's
session config for matching freshness thresholds. A clear strip means the displayed checks
pass. Individual plans and order limits still apply.

## During the session

Watch for:

- **Stale data:** a stale badge on the dashboard, or `/readyz` returning 503. New risk is
  blocked while quotes are over 15s or the account sync is over 45s old. Quotes normally
  arrive every 5s, and a slow broker call can stretch one gap to about 12s. Stops are checked
  only when a quote arrives, so stale quotes that persist mean the stops are not being
  checked; look at the log for broker errors. New buys also pause when broker market value
  differs from the reported position values beyond the allowance for price drift (5 basis
  points of broker market value, with a $1 minimum). The risk meter uses broker total assets
  while the values disagree. If
  the first refresh is mismatched, the day-start baseline stays provisional until the
  account reconciles. The core applies the normal risk limits to the recomputed baseline
  before allowing buys again.
- **Risk mode:** `DEFENSIVE` (day loss 2%, or drawdown 2.5%) blocks new risk; `HALTED` (day
  loss 3.5%, or the kill switch) cancels working orders and sells the long positions.
- **Execution issues:** the dashboard's unresolved issues, such as `EXIT_BLOCKED`,
  `STOP_UNPROTECTED`, `OUTCOME_UNKNOWN` or `AGENT_BUDGET_EXHAUSTED`.
- **Refused cancels:** a single `CANCEL_FAILED` usually means the order filled a few seconds
  before the cancel reached the broker; the next sync records the fill and resolves it. The
  same order failing on every tick means the core cannot sync with the broker: look for
  `tick processing failed` in the log.
- **Repeated tick failures:** `tick processing failed` on every tick means the core is not
  reading the account, so it is not managing positions. Stop it and investigate.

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

**Applying a fix during the session:** stop the core with Ctrl-C first, then update the
checkout, then start it again. Positions are unprotected in between, so have the fix merged
before stopping.

**Resuming the same day after a halt or `DEFENSIVE`:** remove `data/KILL` if it exists, stop
the core with Ctrl-C, and start it once with `--reset-risk` added to the start command. The core
returns to `NORMAL` and measures the rest of the day's loss limits from current equity. Sell
orders the halt placed keep working, and the agents must re-enter. Leave the flag off later
restarts, or it would also clear a new halt.

## After the close

1. **Wait for the close to be processed:** the log shows `completed session_close housekeeping`.
2. **Compare with the broker.** Check that the positions and cash in the moomoo app match the
   dashboard, and that no orders are still working.
3. **Read the session acceptance report.** Pass the New York trading date explicitly.
   The report shows account and quote receipt gaps, plan buys near stale data, portfolio
   risk transitions, restarts, pre-close review and closing state. It includes the day's
   return against SPY when a closing attribution report was saved.

   ```bash
   uv run python scripts/session_acceptance.py --db data/drover.db \
     --session-date YYYY-MM-DD --config data/session.json
   ```

   Use the configuration from the session under review. Without `--config`, the report
   uses the default freshness and risk limits and leaves remaining credits unspecified.
   Each recorded risk transition includes the reason, valuation, and receipt timestamps for
   the account, cash and oldest held quote, plus a count of missing held quotes. The risk
   tick timestamp can precede a receipt collected during that tick. Databases
   before schema v11 lack this evidence. Recorded order creation times provide an estimate
   for checking freshness at submission.
   Keep the broker comparison and drill results with the report.

4. **Stop the core** with Ctrl-C, then stop the dashboard.
5. **Back up the database** again, as in step 3 of the pre-session checks.

## Drills

Run these on the test account before relying on the challenge account:

- **Restart:** during the session, press Ctrl-C, wait a minute, and start the core again. Check
  that the dashboard becomes fresh, no order is submitted twice, and positions match the
  broker.
- **Kill switch:** with a small position open, `touch data/KILL`. Check that `HALTED` is
  recorded, working orders are cancelled and the position is sold. Remove the file afterwards.
