from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import pytest

from drover.broker.base import (
    AccountMismatchError,
    BrokerAdapter,
    BrokerApiError,
    BrokerResponseError,
    BrokerTransportError,
    OrderOutcomeUnknownError,
)
from drover.broker.moomoo import MoomooBroker
from drover.broker.moomoo_mcp import PaperAccount
from drover.core.models import BarInterval, OrderRequest, OrderSide, OrderStatus
from tests.broker import payloads
from tests.broker.recorded import RecordedCaller

NOW = datetime(2026, 11, 15, 13, 0, tzinfo=UTC)
START_OF_DAY = datetime(2026, 11, 15, tzinfo=UTC)
REQUEST = OrderRequest(
    symbol="US.AAPL", side=OrderSide.BUY, qty=1, limit_price=1.0, ref="evt-1:US.AAPL:0"
)

type Replies = Mapping[str, list[dict[str, Any] | BaseException]]


async def _verified_broker(replies: Replies) -> tuple[MoomooBroker, RecordedCaller]:
    caller = RecordedCaller({"sim_trade_account_list": [payloads.ACCOUNT_LIST], **replies})
    broker = MoomooBroker(caller, PaperAccount(payloads.ACCOUNT_ID), clock=lambda: NOW)
    await broker.verify_account()
    return broker, caller


async def test_unknown_account_fails_verification() -> None:
    caller = RecordedCaller({"sim_trade_account_list": [payloads.ACCOUNT_LIST]})
    broker = MoomooBroker(caller, PaperAccount("9999999"), clock=lambda: NOW)

    with pytest.raises(AccountMismatchError, match="9999999"):
        await broker.verify_account()


async def test_account_calls_need_verification() -> None:
    caller = RecordedCaller({})
    broker = MoomooBroker(caller, PaperAccount(payloads.ACCOUNT_ID), clock=lambda: NOW)

    with pytest.raises(AccountMismatchError):
        await broker.place_limit_order(REQUEST)

    assert caller.calls == []


async def test_parses_quotes() -> None:
    broker, _ = await _verified_broker({"quote_stock_quote": [payloads.QUOTES]})

    [quote] = await broker.get_quotes(["US.AAPL"])

    assert (quote.symbol, quote.last_price, quote.prev_close) == ("US.AAPL", 356.27, 354.88)
    assert quote.ts == datetime(2026, 11, 13, 21, 0, 0, 521000, tzinfo=UTC)


async def test_bars_oldest_first_stamped_at_close() -> None:
    broker, caller = await _verified_broker({"quote_cur_kline": [payloads.BARS_15M]})

    bars = await broker.get_bars("US.AAPL", BarInterval.M15, 2)

    assert [bar.close for bar in bars] == [356.03, 356.27]
    # The session's last 15-minute bar closes at 16:00 New York time, 21:00 UTC in November.
    assert bars[-1].end == datetime(2026, 11, 13, 21, 0, tzinfo=UTC)
    assert caller.calls[-1] == ("quote_cur_kline", {"symbol": "US.AAPL", "ktype": 7, "num": 2})


async def test_parses_cash() -> None:
    broker, _ = await _verified_broker({"sim_trade_cash_info": [payloads.CASH_INFO]})

    cash = await broker.get_cash()

    assert (cash.cash, cash.buying_power, cash.total_assets) == (1e6, 2e6, 1e6)


async def test_unobserved_position_shape_names_keys() -> None:
    reply = {"ret_code": 0, "data": {"positions": [{"code": "AAPL", "quantity": "1"}]}}
    broker, _ = await _verified_broker({"sim_trade_position_list": [reply]})

    with pytest.raises(BrokerResponseError, match="quantity"):
        await broker.get_positions()


async def test_order_symbol_normalised() -> None:
    page = payloads.order_page([payloads.order_item()])
    broker, _ = await _verified_broker({"sim_trade_history_order_list": [page]})

    [order] = await broker.list_orders(since=START_OF_DAY)

    assert order.symbol == "US.AAPL"
    assert order.status is OrderStatus.CANCELLED
    assert order.ref == "drover fixture capture - cancel"
    assert order.created_at == datetime(2026, 11, 15, 12, 43, 29, tzinfo=UTC)


async def test_order_list_follows_pages() -> None:
    first = payloads.order_page([payloads.order_item(order_id="2")], next_key="2")
    second = payloads.order_page([payloads.order_item(order_id="1")])
    broker, caller = await _verified_broker({"sim_trade_history_order_list": [first, second]})

    orders = await broker.list_orders(since=START_OF_DAY)

    assert [order.order_id for order in orders] == ["2", "1"]
    assert caller.calls[-1][1]["next_key"] == "2"
    assert caller.calls[-1][1]["time_begin"] == 1_794_700_800_000_000  # START_OF_DAY in µs


async def test_order_list_stops_without_more() -> None:
    page = payloads.order_page([payloads.order_item()])
    page["pagination"] = {"has_more": False, "next_key": "3376370"}
    broker, caller = await _verified_broker({"sim_trade_history_order_list": [page]})

    await broker.list_orders(since=START_OF_DAY)

    assert caller.tools_called().count("sim_trade_history_order_list") == 1


@pytest.mark.parametrize("count", [0, 371])
async def test_bar_count_out_of_range(count: int) -> None:
    broker, caller = await _verified_broker({})

    with pytest.raises(ValueError, match="count"):
        await broker.get_bars("US.AAPL", BarInterval.M15, count)

    assert "quote_cur_kline" not in caller.tools_called()


async def test_order_list_drops_older_orders() -> None:
    old = payloads.order_item(order_id="1", create_time="1794600000000000")
    page = payloads.order_page([payloads.order_item(), old])
    broker, _ = await _verified_broker({"sim_trade_history_order_list": [page]})

    orders = await broker.list_orders(since=START_OF_DAY)

    assert [order.order_id for order in orders] == ["3376370"]


@pytest.mark.parametrize(
    ("status", "qty", "cum_qty", "expected"),
    [
        (2, "1", "0", OrderStatus.SUBMITTED),
        (5, "1", "0", OrderStatus.CANCELLED),
        (2, "10", "4", OrderStatus.PARTIALLY_FILLED),
        (2, "10", "1", OrderStatus.PARTIALLY_FILLED),
        (99, "10", "10", OrderStatus.FILLED),
        (2, "1", "1", OrderStatus.FILLED),
        (99, "1", "0", OrderStatus.UNKNOWN),
    ],
)
async def test_order_status_from_fills(
    status: int, qty: str, cum_qty: str, expected: OrderStatus
) -> None:
    item = payloads.order_item(status=status, qty=qty, cum_qty=cum_qty, avg_fill_price="356.1")
    page = payloads.order_page([item])
    broker, _ = await _verified_broker({"sim_trade_history_order_list": [page]})

    [order] = await broker.list_orders(since=START_OF_DAY)

    assert order.status is expected
    assert order.status_code == status
    assert order.avg_fill_price == (356.1 if cum_qty != "0" else None)


async def test_place_sends_limit_order() -> None:
    broker, caller = await _verified_broker({"sim_trade_input_order": [payloads.PLACED]})

    order_id = await broker.place_limit_order(REQUEST)

    assert order_id == "3376370"
    assert caller.calls[-1] == (
        "sim_trade_input_order",
        {
            "acc_id": payloads.ACCOUNT_ID,
            "market": 100,
            "symbol": "US.AAPL",
            "order_type": 1,
            "order_side": 1,
            "qty": "1",
            "price": "1.00",
            "order_trade_time_type": 1,
            "text": "evt-1:US.AAPL:0",
        },
    )


async def test_lost_place_finds_existing_order() -> None:
    placed = payloads.order_item(
        order_id="77", text=REQUEST.ref, status=2, create_time=str(int(NOW.timestamp() * 1e6))
    )
    broker, caller = await _verified_broker(
        {
            "sim_trade_input_order": [BrokerTransportError("timed out")],
            "sim_trade_history_order_list": [payloads.order_page([placed])],
        }
    )

    assert await broker.place_limit_order(REQUEST) == "77"
    assert caller.tools_called().count("sim_trade_input_order") == 1


async def test_lost_place_without_order_is_unknown() -> None:
    other = payloads.order_item(order_id="78", text="someone else")
    broker, caller = await _verified_broker(
        {
            "sim_trade_input_order": [BrokerTransportError("timed out")],
            "sim_trade_history_order_list": [payloads.order_page([other])],
        }
    )

    with pytest.raises(OrderOutcomeUnknownError):
        await broker.place_limit_order(REQUEST)

    assert caller.tools_called().count("sim_trade_input_order") == 1


async def test_rejected_place_without_order_raises() -> None:
    other = payloads.order_item(order_id="78", text="someone else")
    broker, caller = await _verified_broker(
        {
            "sim_trade_input_order": [payloads.BUSINESS_ERROR],
            "sim_trade_history_order_list": [payloads.order_page([other])],
        }
    )

    with pytest.raises(BrokerApiError):
        await broker.place_limit_order(REQUEST)

    assert caller.tools_called().count("sim_trade_input_order") == 1


async def test_failed_lookup_is_unknown() -> None:
    """The network that broke the place usually breaks the lookup too."""
    broker, caller = await _verified_broker(
        {
            "sim_trade_input_order": [BrokerTransportError("timed out")],
            "sim_trade_history_order_list": [BrokerTransportError("timed out")],
        }
    )

    with pytest.raises(OrderOutcomeUnknownError):
        await broker.place_limit_order(REQUEST)

    assert caller.tools_called().count("sim_trade_input_order") == 1


def test_satisfies_broker_adapter() -> None:
    adapter: BrokerAdapter = MoomooBroker(RecordedCaller({}), PaperAccount(payloads.ACCOUNT_ID))

    assert adapter is not None
