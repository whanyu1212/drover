from datetime import UTC, datetime

import pytest

from drover.broker.base import BrokerAdapter, BrokerApiError
from drover.broker.fake import FakeBroker
from drover.core.models import (
    OrderRequest,
    OrderSide,
    OrderStatus,
    Quote,
    ScreenFilter,
    ScreenSortField,
    SectorMover,
)

NOW = datetime(2026, 11, 16, 15, 0, tzinfo=UTC)


def _buy(qty: int, ref: str = "evt-1") -> OrderRequest:
    return OrderRequest(symbol="US.AAPL", side=OrderSide.BUY, qty=qty, limit_price=100.0, ref=ref)


async def test_partial_then_full_fill() -> None:
    broker = FakeBroker(cash=10_000.0, clock=lambda: NOW)
    order_id = await broker.place_limit_order(_buy(10))

    broker.fill(order_id, 4, 100.0)
    partial = await broker.find_order("evt-1", since=NOW)
    broker.fill(order_id, 6, 101.0)
    filled = await broker.find_order("evt-1", since=NOW)

    assert partial is not None and partial.status is OrderStatus.PARTIALLY_FILLED
    assert filled is not None and filled.status is OrderStatus.FILLED
    assert filled.avg_fill_price == pytest.approx(100.6)
    [position] = await broker.get_positions()
    assert (position.qty, position.avg_cost) == (10, pytest.approx(100.6))
    assert (await broker.get_cash()).cash == pytest.approx(10_000.0 - 1006.0)


async def test_selling_all_closes_position() -> None:
    broker = FakeBroker(clock=lambda: NOW)
    buy_id = await broker.place_limit_order(_buy(5))
    broker.fill(buy_id, 5, 100.0)
    sell = OrderRequest(symbol="US.AAPL", side=OrderSide.SELL, qty=5, limit_price=110.0, ref="x")
    sell_id = await broker.place_limit_order(sell)

    broker.fill(sell_id, 5, 110.0)

    assert await broker.get_positions() == []


def test_satisfies_broker_adapter() -> None:
    adapter: BrokerAdapter = FakeBroker()

    assert adapter is not None


async def test_cannot_cancel_filled_order() -> None:
    broker = FakeBroker(clock=lambda: NOW)
    order_id = await broker.place_limit_order(_buy(1))
    broker.fill(order_id, 1, 100.0)

    with pytest.raises(BrokerApiError):
        await broker.cancel_order(order_id)


async def test_fake_broker_synthesizes_screen_snapshots_and_sectors() -> None:
    broker = FakeBroker(clock=lambda: NOW)
    broker.set_quote(
        Quote(
            symbol="US.SPY",
            last_price=600.0,
            prev_close=595.0,
            open=596.0,
            high=601.0,
            low=595.0,
            volume=50_000_000,
            ts=NOW,
        )
    )
    broker.set_quote(
        Quote(
            symbol="US.NVDA",
            last_price=160.0,
            prev_close=150.0,
            open=152.0,
            high=161.0,
            low=151.0,
            volume=2_000_000,
            ts=NOW,
        )
    )
    broker.set_quote(
        Quote(
            symbol="US.AMD",
            last_price=140.0,
            prev_close=145.0,
            open=144.0,
            high=145.0,
            low=139.0,
            volume=1_000_000,
            ts=NOW,
        )
    )
    broker.set_sector_movers(
        [
            SectorMover(
                plate_code="US.LIST1",
                plate_name="Semiconductors",
                change_pct=3.5,
                turnover=5e9,
                leaders=("US.NVDA", "US.AMD", "US.AVGO"),
            )
        ]
    )

    screened = await broker.screen_stocks(
        ScreenFilter(sort_by=ScreenSortField.CHANGE_1D, min_avg_turnover_20d=0.0)
    )
    snaps = await broker.get_market_snapshots(["US.NVDA", "US.AMD"])
    movers = await broker.get_sector_movers(limit=5, leaders_per_sector=2)

    assert [s.symbol for s in screened] == ["US.NVDA", "US.AMD"]
    assert [s.symbol for s in snaps] == ["US.NVDA", "US.AMD"]
    assert movers[0].leaders == ("US.NVDA", "US.AMD")
