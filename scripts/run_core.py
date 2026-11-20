"""Run the closed-loop v1.0 Drover core against a moomoo paper account.

Starts ingestion, Lane 0 reflexes (virtual stops, risk state machine, order convergence),
intraday trigger detection and the 3-lane scheduler driving the Qoder decision agent.

Usage (after `spikes/moomoo_oauth.py login`, with QODER_PERSONAL_ACCESS_TOKEN in .env):
    uv run --env-file .env python scripts/run_core.py --account <PAPER_ACCOUNT_ID>
    uv run --env-file .env python scripts/run_core.py --account <PAPER_ACCOUNT_ID> --seconds 120
"""

import argparse
import asyncio
import contextlib
import logging
import os
import signal
from datetime import UTC, datetime
from pathlib import Path

from drover.broker.moomoo import MoomooBroker
from drover.broker.moomoo_auth import MoomooTokenProvider
from drover.broker.moomoo_mcp import HostedMcpCaller, PaperAccount
from drover.core.ingestion import IngestionConfig, Ingestor
from drover.core.scheduler import DroverCore, qoder_decision_runner
from drover.core.store import StateStore
from drover.risk.config import DEFAULT_RISK_CONFIG, RiskConfig

logger = logging.getLogger("run_core")


async def main(
    account_id: str,
    db_path: Path,
    watchlist: list[str],
    config_path: Path | None,
    seconds: float | None,
    fixed_watchlist: bool,
    reset_risk: bool,
) -> None:
    qoder_token = os.environ.pop("QODER_PERSONAL_ACCESS_TOKEN", "")
    if not qoder_token:
        raise SystemExit("QODER_PERSONAL_ACCESS_TOKEN is not set; run with --env-file .env")

    risk_config = RiskConfig.from_json_file(config_path) if config_path else DEFAULT_RISK_CONFIG
    store = StateStore(db_path)
    try:
        broker = MoomooBroker(HostedMcpCaller(MoomooTokenProvider()), PaperAccount(account_id))
        await broker.verify_account()
        # Before anything writes: refuse a database that belongs to another account.
        store.bind_account(account_id, at=datetime.now(UTC))
        ingestor = Ingestor(broker, store, watchlist, IngestionConfig())
        core = DroverCore.build(
            store=store,
            broker=broker,
            ingestor=ingestor,
            decision_runner=qoder_decision_runner(qoder_token),
            risk_config=risk_config,
            enable_discovery=not fixed_watchlist,
        )
        fills = await core.startup(reset_risk=reset_risk)
        logger.info(
            "core started: account=%s, config=%s, discovery=%s, watchlist=%s, rebuild_fills=%d",
            account_id,
            risk_config.config_hash(),
            not fixed_watchlist,
            ingestor.tradable_symbols(),
            len(fills),
        )

        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, stop.set)
        if seconds is not None:
            loop.call_later(seconds, stop.set)

        await core.run(stop)
    finally:
        store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", required=True, help="moomoo paper account id")
    parser.add_argument("--db", type=Path, default=Path("data/drover.db"))
    parser.add_argument("--watchlist", default="US.NVDA,US.AAPL,US.MSFT,US.AMZN")
    parser.add_argument("--config", type=Path, default=None, help="optional strategy_config JSON")
    parser.add_argument("--seconds", type=float, default=None, help="optional bounded run length")
    parser.add_argument(
        "--fixed-watchlist",
        action="store_true",
        help="disable scheduled SCREEN discovery and trade only --watchlist",
    )
    parser.add_argument(
        "--reset-risk",
        action="store_true",
        help="clear today's DEFENSIVE or HALTED mode at startup; loss limits restart from "
        "current equity",
    )
    args = parser.parse_args()
    # An import that logs before this point (hashlib does, when a hash library is missing)
    # installs a default WARNING handler, and without `force` this call is then ignored.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    for noisy in ("httpx", "mcp", "qoder_agent_sdk"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    symbols = [s.strip() for s in args.watchlist.split(",") if s.strip()]
    asyncio.run(
        main(
            args.account,
            args.db,
            symbols,
            args.config,
            args.seconds,
            args.fixed_watchlist,
            args.reset_risk,
        )
    )
