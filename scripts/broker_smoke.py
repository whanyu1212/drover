"""Milestone 1 check against the live paper account: poll quotes and bars, then place, find
and cancel a 1-share limit buy at $1.00, which cannot fill.

Usage (after `spikes/moomoo_oauth.py login`):
    uv run python scripts/broker_smoke.py --account 5817449
"""

import argparse
import asyncio
import logging
import time
from collections.abc import Awaitable
from datetime import UTC, datetime, timedelta

from drover.broker.moomoo import MoomooBroker
from drover.broker.moomoo_auth import MoomooTokenProvider
from drover.broker.moomoo_mcp import HostedMcpCaller, PaperAccount
from drover.core.models import BarInterval, OrderRequest, OrderSide, OrderStatus

logger = logging.getLogger("broker_smoke")


async def _timed[T](label: str, call: Awaitable[T]) -> T:
    started = time.monotonic()
    result = await call
    logger.info("%-22s %5.2fs", label, time.monotonic() - started)
    return result


async def main(account_id: str) -> None:
    broker = MoomooBroker(HostedMcpCaller(MoomooTokenProvider()), PaperAccount(account_id))
    await _timed("verify_account", broker.verify_account())

    quotes = await _timed("get_quotes", broker.get_quotes(["US.AAPL", "US.SPY"]))
    for quote in quotes:
        logger.info("  %s last=%s at %s", quote.symbol, quote.last_price, quote.ts.isoformat())
    bars = await _timed("get_bars", broker.get_bars("US.AAPL", BarInterval.M15, 3))
    for bar in bars:
        logger.info("  bar ending %s close=%s", bar.end.isoformat(), bar.close)
    cash = await _timed("get_cash", broker.get_cash())
    logger.info("  cash=%s buying_power=%s", cash.cash, cash.buying_power)
    positions_before = await _timed("get_positions", broker.get_positions())
    logger.info("  %d positions", len(positions_before))

    started = datetime.now(UTC) - timedelta(minutes=1)
    request = OrderRequest(
        symbol="US.AAPL",
        side=OrderSide.BUY,
        qty=1,
        limit_price=1.00,
        ref=f"drover smoke {int(time.time())} - cancel",
    )
    order_id = await _timed("place_limit_order", broker.place_limit_order(request))
    found = await _timed("find_order", broker.find_order(request.ref, since=started))
    if found is None or found.order_id != order_id:
        raise SystemExit(f"order {order_id} ({request.ref}) not found in order history")
    logger.info("  %s %s %s status=%s", found.order_id, found.symbol, found.side, found.status)

    await _timed("cancel_order", broker.cancel_order(order_id))
    for _ in range(5):
        found = await broker.find_order(request.ref, since=started)
        if found is not None and found.status is OrderStatus.CANCELLED:
            break
        await asyncio.sleep(1)
    else:
        raise SystemExit(f"order {order_id} did not show as cancelled: {found}")
    logger.info("  %s cancelled", order_id)

    positions_after = await broker.get_positions()
    if positions_after != positions_before:
        raise SystemExit(f"positions changed: {positions_before} -> {positions_after}")
    logger.info("PASS: quotes, bars, cash, positions, place, find and cancel all worked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--account", required=True, help="moomoo paper account id")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "mcp"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    asyncio.run(main(parser.parse_args().account))
