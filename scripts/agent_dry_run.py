"""Run the decision agent on hand-written events against live moomoo data, and log what it
decides. Nothing is placed: no executor is attached.

Usage (after `spikes/moomoo_oauth.py login`, with QODER_PERSONAL_ACCESS_TOKEN in .env):
    uv run --env-file .env python scripts/agent_dry_run.py --account 5817449
    uv run --env-file .env python scripts/agent_dry_run.py --account 5817449 --timeout-test
"""

import argparse
import asyncio
import dataclasses
import logging
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from drover.agent.decision import build_prompt, decision_role, submit_decision_tool
from drover.agent.runtime import AgentRole, AgentRun, run_agent
from drover.broker.moomoo import MoomooBroker
from drover.broker.moomoo_auth import MoomooTokenProvider
from drover.broker.moomoo_mcp import HostedMcpCaller, PaperAccount
from drover.core.models import BarInterval, Decision, Event, EventType, WatchlistEntry

logger = logging.getLogger("agent_dry_run")

# Friday 13 Nov 2026, 16:00 New York: the last close before this was written.
FRIDAY_CLOSE = datetime(2026, 11, 13, 21, 0, tzinfo=UTC)


@dataclass(frozen=True)
class Scenario:
    label: str
    event: Event
    entry: WatchlistEntry


SCENARIOS = [
    Scenario(
        "AAPL routine bar close, no trigger",
        Event(
            id="dry-run:BAR_CLOSE:US.AAPL:20261113T2100",
            type=EventType.BAR_CLOSE,
            symbol="US.AAPL",
            ts=FRIDAY_CLOSE,
        ),
        WatchlistEntry(
            symbol="US.AAPL",
            thesis="Pulled back from 360.8 intraday. Buy only a reclaim of 358 on rising volume.",
            entry_level=358.0,
            exit_level=350.0,
            screen_score=0.62,
        ),
    ),
    Scenario(
        "AAPL breaks above its entry level",
        Event(
            id="dry-run:PRICE_BREAK:US.AAPL:356",
            type=EventType.PRICE_BREAK,
            symbol="US.AAPL",
            ts=FRIDAY_CLOSE,
            payload={"level": 356.0, "direction": "up", "price": 356.27},
        ),
        WatchlistEntry(
            symbol="US.AAPL",
            thesis="Based at 355-356 all afternoon. Buy a break above 356; stop below 352.",
            entry_level=356.0,
            exit_level=352.0,
            screen_score=0.71,
        ),
    ),
    Scenario(
        "SPY breaks below a warning level",
        Event(
            id="dry-run:PRICE_BREAK:US.SPY:755",
            type=EventType.PRICE_BREAK,
            symbol="US.SPY",
            ts=FRIDAY_CLOSE,
            payload={"level": 755.0, "direction": "down", "price": 754.37},
        ),
        WatchlistEntry(
            symbol="US.SPY",
            thesis="Uptrend intact above 755. A close below is a warning, not a short.",
            entry_level=760.0,
            exit_level=745.0,
            screen_score=0.40,
        ),
    ),
]


async def _run_scenario(
    scenario: Scenario,
    role: AgentRole,
    broker: MoomooBroker,
    tokens: MoomooTokenProvider,
    offered: list[str],
    qoder_token: str,
) -> tuple[AgentRun, list[Decision], list[str]]:
    symbol = scenario.entry.symbol
    [quote] = await broker.get_quotes([symbol])
    bars = await broker.get_bars(symbol, BarInterval.M15, 16)
    prompt = build_prompt(
        scenario.event,
        scenario.entry,
        quote,
        bars,
        await broker.get_positions(),
        await broker.get_cash(),
    )
    accepted: list[Decision] = []
    rejected: list[str] = []
    run = await run_agent(
        role,
        prompt,
        output_tools=[submit_decision_tool(accepted, rejected)],
        qoder_token=qoder_token,
        moomoo_token=await tokens.access_token(),
        offered_moomoo_tools=offered,
    )
    return run, accepted, rejected


def _report(label: str, run: AgentRun, accepted: list[Decision], rejected: list[str]) -> None:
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
    for d in accepted:
        logger.info(
            "  DECISION %s %s %s @ %s (%s, conf %.2f): %s",
            d.action,
            d.qty,
            d.symbol,
            d.limit_price,
            d.order_type,
            d.confidence,
            d.reason,
        )
    if not accepted:
        logger.info("  DECISION HOLD (no submit_decision call)")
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
    offered = await caller.list_tool_names()
    role = decision_role({scenario.entry.symbol for scenario in SCENARIOS})
    logger.info(
        "moomoo offers %d tools; the decision role may call %d",
        len(offered),
        len(role.moomoo_tools),
    )

    if timeout_test:
        before = await _qoder_processes()
        short = dataclasses.replace(role, timeout_s=3.0)
        started = time.monotonic()
        run, _, _ = await _run_scenario(SCENARIOS[1], short, broker, tokens, offered, qoder_token)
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
            scenario, role, broker, tokens, offered, qoder_token
        )
        _report(scenario.label, run, accepted, rejected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", required=True, help="moomoo paper account id")
    parser.add_argument("--timeout-test", action="store_true", help="check the run is killed")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "mcp", "qoder_agent_sdk"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    asyncio.run(main(args.account, args.timeout_test))
