"""Run the v1.0 decision agent on hand-written triggers against live moomoo data through
Drover's mediated MCP tools, and log the resulting `PlanUpdate`s. Nothing is placed.

Usage (after `spikes/moomoo_oauth.py login`, with QODER_PERSONAL_ACCESS_TOKEN in .env):
    uv run --env-file .env python scripts/agent_dry_run.py --account <ACCOUNT_ID>
    uv run --env-file .env python scripts/agent_dry_run.py --account <ACCOUNT_ID> --timeout-test
"""

import argparse
import asyncio
import dataclasses
import logging
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from drover.agent.decision import (
    SymbolContext,
    build_prompt,
    decision_role,
    submit_plan_tool,
)
from drover.agent.runtime import AgentRole, AgentRun, run_agent
from drover.agent.tools import ContextToolbox
from drover.broker.moomoo import MoomooBroker
from drover.broker.moomoo_auth import MoomooTokenProvider
from drover.broker.moomoo_mcp import HostedMcpCaller, PaperAccount
from drover.core.models import (
    BarInterval,
    PendingTrigger,
    PlanUpdate,
    TriggerType,
    WatchlistEntry,
)
from drover.core.store import StateStore

logger = logging.getLogger("agent_dry_run")

FRIDAY_CLOSE = datetime(2026, 11, 13, 21, 0, tzinfo=UTC)
REGIME = ("US.SPY", "US.QQQ")


@dataclass(frozen=True)
class Scenario:
    label: str
    triggers: tuple[PendingTrigger, ...]
    entry: WatchlistEntry


SCENARIOS = [
    Scenario(
        "AAPL routine bar close, below entry watch level",
        (
            PendingTrigger(
                type=TriggerType.BAR_CLOSE,
                symbol="US.AAPL",
                ts=FRIDAY_CLOSE,
            ),
        ),
        WatchlistEntry(
            symbol="US.AAPL",
            thesis="Pulled back from 360.8 intraday. Enter only on a clean reclaim of 358.",
            watch_levels=(358.0,),
            stop_price=350.0,
            screen_score=0.62,
        ),
    ),
    Scenario(
        "AAPL breaks above 356 watch level on volume",
        (
            PendingTrigger(
                type=TriggerType.PRICE_BREAK,
                symbol="US.AAPL",
                ts=FRIDAY_CLOSE,
                details={"level": 356.0, "direction": "up", "price": 356.27},
            ),
            PendingTrigger(
                type=TriggerType.VOL_SPIKE,
                symbol="US.AAPL",
                ts=FRIDAY_CLOSE,
                details={"rvol": 2.4},
            ),
        ),
        WatchlistEntry(
            symbol="US.AAPL",
            thesis="Based at 355-356 all afternoon. Buy a break above 356; stop below 352.",
            watch_levels=(356.0, 360.0),
            stop_price=352.0,
            screen_score=0.71,
        ),
    ),
]


async def _run_scenario(
    scenario: Scenario,
    role: AgentRole,
    store: StateStore,
    broker: MoomooBroker,
    qoder_token: str,
) -> tuple[AgentRun, list[PlanUpdate], list[str]]:
    symbol = scenario.entry.symbol
    quotes = await broker.get_quotes([symbol, *REGIME])
    await asyncio.to_thread(store.upsert_quotes, quotes)
    bars = await broker.get_bars(symbol, BarInterval.M15, 16)
    await asyncio.to_thread(store.upsert_bars, bars, FRIDAY_CLOSE)

    quote_by_sym = {q.symbol: q for q in quotes}
    regime_quotes = [quote_by_sym[s] for s in REGIME if s in quote_by_sym]
    ctx = SymbolContext(
        symbol=symbol,
        quote=quote_by_sym.get(symbol),
        bars=bars,
        triggers=scenario.triggers,
        watchlist_entry=scenario.entry,
    )
    prompt = build_prompt(
        [ctx],
        at=FRIDAY_CLOSE,
        cash=await broker.get_cash(),
        positions=await broker.get_positions(),
        regime_quotes=regime_quotes,
    )
    accepted: list[PlanUpdate] = []
    rejected: list[str] = []
    toolbox = ContextToolbox(store, broker)
    run = await run_agent(
        role,
        prompt,
        drover_tools=[*toolbox.read_tools(), submit_plan_tool(accepted, rejected)],
        qoder_token=qoder_token,
    )
    return run, accepted, rejected


def _report(label: str, run: AgentRun, accepted: list[PlanUpdate], rejected: list[str]) -> None:
    logger.info("=== %s", label)
    logger.info(
        "  %.1fs, turns=%s, credits=%s, timed_out=%s",
        run.duration_s,
        run.num_turns,
        run.credits,
        run.timed_out,
    )
    for call in run.tool_calls:
        verdict = f"DENIED ({call.denied_because})" if call.denied_because else "allowed"
        logger.info("  tool %s %s %s", call.name, call.args, verdict)
    for problem in rejected:
        logger.info("  rejected submission: %s", problem)
    for p in accepted:
        logger.info(
            "  PLAN %s %s weight=%s urgency=%s stop=%s watch=%s conf=%.2f: %s",
            p.stance,
            p.symbol,
            p.target_weight,
            p.urgency,
            p.stop_price,
            list(p.watch_levels),
            p.confidence,
            p.reason,
        )
    if not accepted:
        logger.warning("  NO PLAN SUBMITTED (run failed closed)")
    if run.final_text:
        logger.info("  final text: %s", run.final_text[:300])


async def _qoder_processes() -> int:
    proc = await asyncio.create_subprocess_exec(
        "pgrep", "-f", "qodercli", stdout=asyncio.subprocess.PIPE
    )
    stdout, _ = await proc.communicate()
    return len(stdout.split())


async def main(account_id: str, timeout_test: bool) -> None:
    qoder_token = os.environ.pop("QODER_PERSONAL_ACCESS_TOKEN", "")
    if not qoder_token:
        raise SystemExit("QODER_PERSONAL_ACCESS_TOKEN is not set; run with --env-file .env")
    tokens = MoomooTokenProvider()
    caller = HostedMcpCaller(tokens)
    broker = MoomooBroker(caller, PaperAccount(account_id))
    await broker.verify_account()
    role = decision_role({scenario.entry.symbol for scenario in SCENARIOS})

    with tempfile.TemporaryDirectory(prefix="drover-dry-run-") as tmp:
        store = StateStore(Path(tmp) / "dry_run.db")
        try:
            if timeout_test:
                before = await _qoder_processes()
                short = dataclasses.replace(role, timeout_s=3.0)
                started = time.monotonic()
                run, _, _ = await _run_scenario(SCENARIOS[1], short, store, broker, qoder_token)
                after = await _qoder_processes()
                logger.info(
                    "timeout test: timed_out=%s, returned after %.1fs, qodercli processes %d -> %d",
                    run.timed_out,
                    time.monotonic() - started,
                    before,
                    after,
                )
                return

            for scenario in SCENARIOS:
                run, accepted, rejected = await _run_scenario(
                    scenario, role, store, broker, qoder_token
                )
                _report(scenario.label, run, accepted, rejected)
        finally:
            store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", required=True, help="moomoo paper account id")
    parser.add_argument("--timeout-test", action="store_true", help="check the run is killed")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "mcp", "qoder_agent_sdk"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    asyncio.run(main(args.account, args.timeout_test))
