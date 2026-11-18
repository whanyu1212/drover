"""Run ingestion against the live paper account for a while, read-only (no orders).

Prints what the store already holds before any poll, so running it twice shows the state
surviving a restart.

Usage (after `spikes/moomoo_oauth.py login`):
    uv run python scripts/run_ingestion.py --account 5817449 --seconds 60
"""

import argparse
import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path

from drover.broker.moomoo import MoomooBroker
from drover.broker.moomoo_auth import MoomooTokenProvider
from drover.broker.moomoo_mcp import HostedMcpCaller, PaperAccount
from drover.core.ingestion import IngestionConfig, Ingestor
from drover.core.models import BarInterval
from drover.core.store import StateStore

logger = logging.getLogger("run_ingestion")


def _report(label: str, store: StateStore, symbols: list[str]) -> None:
    cash = store.cash()
    logger.info("%s: schema v%d", label, store.schema_version)
    logger.info("  cash: %s", f"{cash.total_assets:,.2f} total" if cash else "none")
    logger.info("  positions: %s", [(p.symbol, p.qty) for p in store.positions()])
    logger.info("  orders: %d stored, %d fills", len(store.orders()), len(store.fills()))
    logger.info("  equity points: %d", len(store.equity_points()))
    for symbol in symbols:
        bars = store.bars(symbol, BarInterval.M15, 1000)
        quote = store.quote(symbol)
        last = f"last bar ends {bars[-1].end.isoformat()}" if bars else "no bars"
        logger.info(
            "  %s: %d bars, %s, quote %s", symbol, len(bars), last, quote and quote.last_price
        )


async def main(account_id: str, db_path: Path, watchlist: list[str], seconds: float) -> None:
    store = StateStore(db_path)
    _report("before any poll", store, watchlist)
    broker = MoomooBroker(HostedMcpCaller(MoomooTokenProvider()), PaperAccount(account_id))
    await broker.verify_account()
    # Before anything writes: refuse a database that belongs to another account.
    store.bind_account(account_id, at=datetime.now(UTC))
    ingestor = Ingestor(broker, store, watchlist, IngestionConfig())
    fills = await ingestor.rebuild()
    logger.info("rebuild recorded %d new fills", len(fills))

    stop = asyncio.Event()
    asyncio.get_running_loop().call_later(seconds, stop.set)
    await ingestor.run(stop)
    _report(f"after {seconds:.0f}s", store, ingestor.symbols())
    store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", required=True, help="moomoo paper account id")
    parser.add_argument("--db", type=Path, default=Path("data/drover.db"))
    parser.add_argument("--watchlist", default="US.AAPL,US.SPY")
    parser.add_argument("--seconds", type=float, default=60)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "mcp"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    asyncio.run(main(args.account, args.db, args.watchlist.split(","), args.seconds))
