"""Read-only dry run of the Pass-1/2 quantitative screener and Shortlist agent.

Usage (after `spikes/moomoo_oauth.py login`):
    uv run python scripts/screen_dry_run.py --account <ACCOUNT_ID> --quant-only
    uv run --env-file .env python scripts/screen_dry_run.py --account <ACCOUNT_ID> --phase post_open
"""

import argparse
import asyncio
import logging
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from drover.agent.runtime import run_agent
from drover.agent.shortlist import (
    build_shortlist_prompt,
    shortlist_role,
    submit_watchlist_tool,
)
from drover.agent.tools import ContextToolbox
from drover.broker.moomoo import MoomooBroker
from drover.broker.moomoo_auth import MoomooTokenProvider
from drover.broker.moomoo_mcp import HostedMcpCaller, PaperAccount
from drover.core.ingestion import DEFAULT_REGIME_SYMBOLS
from drover.core.models import WatchlistSubmission
from drover.core.store import StateStore
from drover.screener import DEFAULT_SCREENER_CONFIG, reconcile_watchlist, run_quant_screen

logger = logging.getLogger("screen_dry_run")


async def main(
    account_id: str,
    *,
    phase: Literal["pre_open", "post_open"],
    quant_only: bool,
) -> None:
    qoder_token = ""
    if not quant_only:
        qoder_token = os.environ.pop("QODER_PERSONAL_ACCESS_TOKEN", "")
        if not qoder_token:
            raise SystemExit(
                "QODER_PERSONAL_ACCESS_TOKEN is not set; pass --quant-only or --env-file .env"
            )

    broker = MoomooBroker(HostedMcpCaller(MoomooTokenProvider()), PaperAccount(account_id))
    await broker.verify_account()
    config = DEFAULT_SCREENER_CONFIG
    quant = await run_quant_screen(broker, config, phase=phase)

    logger.info(
        "Pass 1+2 (%s): %d screened -> top %d candidates, %d sector movers",
        phase,
        quant.universe_count,
        len(quant.candidates),
        len(quant.sector_movers),
    )
    for idx, cand in enumerate(quant.candidates, start=1):
        sector = f" [{cand.sector_name} {cand.sector_change_pct:+.2f}%]" if cand.sector_name else ""
        logger.info(
            "  %2d. %-8s $%7.2f (%+6.2f%%) RVOL %5.2fx rng %4.2f%% score %.3f watch=%s stop=%s%s",
            idx,
            cand.symbol,
            cand.last_price,
            cand.move_pct,
            cand.rvol,
            cand.range_pct,
            cand.screen_score,
            list(cand.seed_watch_levels),
            cand.seed_stop_price,
            sector,
        )

    if quant_only:
        return

    with tempfile.TemporaryDirectory(prefix="drover-screen-dry-") as tmp:
        store = StateStore(Path(tmp) / "screen_dry.db")
        try:
            now = datetime.now(UTC)
            regime_quotes = await broker.get_quotes(sorted(DEFAULT_REGIME_SYMBOLS))
            store.upsert_quotes(regime_quotes, received_at=now)
            cash = await broker.get_cash()
            positions = await broker.get_positions()
            macro = await broker.get_macro_calendar(limit=6)
            pinned = {p.symbol for p in positions if p.qty > 0}
            effective_max = max(config.max_watchlist_size, len(pinned))
            effective_min = min(
                config.min_watchlist_size,
                max(1, len({c.symbol for c in quant.candidates} | pinned)),
            )

            prompt = build_shortlist_prompt(
                phase=phase,
                at=now,
                universe_count=quant.universe_count,
                candidates=quant.candidates,
                sector_movers=quant.sector_movers,
                pinned_symbols=pinned,
                positions=positions,
                cash=cash,
                regime_quotes=regime_quotes,
                macro_events=macro,
                min_picks=effective_min,
                max_picks=effective_max,
                max_post_open_replacements=config.max_post_open_replacements,
            )
            role = shortlist_role(
                min_picks=effective_min,
                max_picks=effective_max,
                excluded_symbols=config.excluded_symbols,
            )
            accepted: list[WatchlistSubmission] = []
            rejected: list[str] = []
            toolbox = ContextToolbox(store, broker)
            tools = [
                *toolbox.shortlist_read_tools(),
                submit_watchlist_tool(
                    accepted,
                    rejected,
                    min_picks=effective_min,
                    max_picks=effective_max,
                    excluded_symbols=config.excluded_symbols,
                ),
            ]
            run = await run_agent(role, prompt, drover_tools=tools, qoder_token=qoder_token)
            logger.info(
                "Shortlist run: %.1fs, turns=%s, credits=%s, timed_out=%s",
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
            if not accepted:
                logger.warning("  NO WATCHLIST SUBMITTED")
                return
            entries = reconcile_watchlist(
                [c.to_entry() for c in accepted[-1].entries],
                prior_watchlist=(),
                pinned_symbols=pinned,
                quotes_by_symbol={c.symbol: c.last_price for c in quant.candidates},
                phase=phase,
                config=config,
                fallback_candidates=quant.candidates,
            )
            logger.info("Final reconciled watchlist (%d):", len(entries))
            for entry in entries:
                logger.info(
                    "  %-8s score=%.2f watch=%s stop=%s | %s",
                    entry.symbol,
                    entry.screen_score,
                    list(entry.watch_levels),
                    entry.stop_price,
                    entry.thesis,
                )
        finally:
            store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", required=True, help="moomoo paper account id")
    parser.add_argument(
        "--phase",
        choices=("pre_open", "post_open"),
        default="pre_open",
        help="screen phase to simulate",
    )
    parser.add_argument(
        "--quant-only",
        action="store_true",
        help="run Pass 1+2 deterministic screening without invoking Qoder",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "mcp", "qoder_agent_sdk"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    asyncio.run(main(args.account, phase=args.phase, quant_only=args.quant_only))
