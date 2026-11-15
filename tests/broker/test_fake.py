from datetime import UTC, datetime

import pytest

from drover.broker.base import BrokerAdapter, BrokerApiError
from drover.broker.fake import FakeBroker
from drover.core.models import OrderRequest, OrderSide, OrderStatus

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
