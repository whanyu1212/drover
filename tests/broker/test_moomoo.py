from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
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
from drover.core.models import (
    BarInterval,
    OrderRequest,
    OrderSide,
    OrderStatus,
    ScreenFilter,
    ScreenSortField,
)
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


async def test_parses_live_position_fields() -> None:
    """Field names are the ones moomoo returned for the first held position (19 Nov 2026).

    Only the names were captured; the values here are illustrative.
    """
    item = {
        "buy_avg_price": "541.64",
        "cost_price": "541.64",
        "cur_price": "542.10",
        "market": 100,
        "mv": "39573.3",
        "profit": "33.58",
        "profit_ratio": "0.0008",
        "pstn_id": "1",
        "pstn_type": 0,
        "qty": "73",
        "qty_avbl": "73",
        "realized_profit": "0",
        "stock_name": "Advanced Micro Devices",
        "symbol": "AMD",
        "today_buy_avg_price": "541.64",
        "today_buy_qty": "73",
        "today_buy_turnover": "39539.72",
        "today_profit": "33.58",
        "today_sell_avg_price": "0",
        "today_sell_qty": "0",
        "today_sell_turnover": "0",
        "today_turnover": "39539.72",
        "unrealized_profit": "33.58",
    }
    reply = {"ret_code": 0, "data": {"positions": [item]}}
    broker, _ = await _verified_broker({"sim_trade_position_list": [reply]})

    [position] = await broker.get_positions()

    assert (position.symbol, position.qty, position.avg_cost, position.market_value) == (
        "US.AMD",
        73,
        541.64,
        39573.3,
    )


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


async def test_place_sends_limit_order(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker, caller = await _verified_broker({"sim_trade_input_order": [payloads.PLACED]})
    readings = iter((10.0, 10.25))
    monkeypatch.setattr("drover.broker.moomoo.monotonic", lambda: next(readings))
    caplog.set_level("INFO", logger="drover.broker.moomoo")

    order_id = await broker.place_limit_order(REQUEST)

    assert order_id == "3376370"
    [submission] = [message for message in caplog.messages if message.startswith("order_submit ")]
    assert submission == f"order_submit ref={REQUEST.ref} outcome=acknowledged duration_ms=250.000"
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


async def test_lost_place_finds_existing_order(caplog: pytest.LogCaptureFixture) -> None:
    placed = payloads.order_item(
        order_id="77", text=REQUEST.ref, status=2, create_time=str(int(NOW.timestamp() * 1e6))
    )
    broker, caller = await _verified_broker(
        {
            "sim_trade_input_order": [BrokerTransportError("timed out")],
            "sim_trade_history_order_list": [payloads.order_page([placed])],
        }
    )
    caplog.set_level("INFO", logger="drover.broker.moomoo")

    assert await broker.place_limit_order(REQUEST) == "77"
    assert caller.tools_called().count("sim_trade_input_order") == 1
    [submission] = [message for message in caplog.messages if message.startswith("order_submit ")]
    assert submission.startswith(f"order_submit ref={REQUEST.ref} outcome=lookup_required ")
    assert "error_class=BrokerTransportError" in submission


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


async def test_merges_multi_venue_order_book() -> None:
    broker, caller = await _verified_broker({"quote_order_book": [payloads.ORDER_BOOK]})

    book = await broker.get_order_book("US.AAPL", depth=2)

    assert caller.calls[-1] == ("quote_order_book", {"code": "US.AAPL", "num": 2})
    assert [(b.price, b.volume) for b in book.bids] == [(357.26, 1), (357.20, 25)]
    assert [(a.price, a.volume) for a in book.asks] == [(357.40, 9), (357.44, 5)]
    assert book.ts == datetime(2026, 11, 16, 13, 44, 43, 191000, tzinfo=UTC)


async def test_strips_html_and_prefix_in_news() -> None:
    broker, caller = await _verified_broker(
        {"news_search": [payloads.NEWS_SEARCH, payloads.NEWS_SEARCH]}
    )

    [item] = await broker.get_news("US.AAPL", limit=3)
    await broker.get_news("US.BRK.B", limit=2)

    assert caller.calls[-2] == (
        "news_search",
        {"keyword": "AAPL", "lang": "en", "page_size": 3},
    )
    assert caller.calls[-1] == (
        "news_search",
        {"keyword": "BRK.B", "lang": "en", "page_size": 2},
    )
    assert item.title == "Apple launches HomeView hub"
    assert "<p>" not in item.summary and "<nnstock" not in item.summary
    assert "7-inch HomeView smart display & speaker" in item.summary
    assert item.source == "MarketWire"


async def test_parses_fundamentals_and_etf_fallback() -> None:
    broker, _ = await _verified_broker(
        {
            "quote_market_snapshot": [payloads.MARKET_SNAPSHOT, payloads.MARKET_SNAPSHOT],
            "quote_research_analyst_consensus": [
                payloads.ANALYST_CONSENSUS,
                BrokerApiError("quote_research_analyst_consensus", -5, "unsupported"),
            ],
        }
    )

    equity = await broker.get_fundamentals("US.AAPL")
    etf = await broker.get_fundamentals("US.SPY")

    assert equity.consensus_rating == "Buy (n=25)"
    assert equity.target_price == pytest.approx(357.77)
    assert equity.pe_ttm == pytest.approx(39.673)
    assert etf.consensus_rating is None
    assert etf.pe_ttm == pytest.approx(39.673)


async def test_parses_macro_calendar_seconds() -> None:
    broker, caller = await _verified_broker(
        {"quote_economic_calendar_hot": [payloads.ECONOMIC_CALENDAR]}
    )

    [event] = await broker.get_macro_calendar(date_yyyymmdd="20261112", limit=5)

    assert caller.calls[-1] == (
        "quote_economic_calendar_hot",
        {"date": "20261112", "limit": 5, "timezone": "America/New_York"},
    )
    assert (event.title, event.importance, event.actual, event.forecast) == (
        "Initial Jobless Claims",
        "3/3",
        "200K",
        "194K",
    )
    assert event.scheduled_at == datetime(2026, 11, 12, 13, 30, tzinfo=UTC)


@pytest.mark.parametrize(
    ("raw_symbol", "market", "expected"),
    [
        ("AAPL", 2, "US.AAPL"),
        ("AAPL", 100, "US.AAPL"),
        ("BRK.B", 2, "US.BRK.B"),
        ("BRK.B", None, "US.BRK.B"),
        ("US.BRK.B", 2, "US.BRK.B"),
        ("US.AAPL", None, "US.AAPL"),
    ],
)
async def test_normalises_position_and_share_class_symbols(
    raw_symbol: str, market: int | None, expected: str
) -> None:
    pos_item: dict[str, Any] = {
        "symbol": raw_symbol,
        "qty": "5",
        "cost_price": "350",
        "mv": "1780",
    }
    if market is not None:
        pos_item["market"] = market
    pos_reply = {"ret_code": 0, "data": {"positions": [pos_item]}}
    order_page = payloads.order_page([payloads.order_item(symbol="BRK.B", market=2)])
    broker, _ = await _verified_broker(
        {
            "sim_trade_position_list": [pos_reply],
            "sim_trade_history_order_list": [order_page],
        }
    )

    [pos] = await broker.get_positions()
    [order] = await broker.list_orders(since=START_OF_DAY)

    assert (pos.symbol, pos.qty, pos.avg_cost) == (expected, 5, 350.0)
    assert order.symbol == "US.BRK.B"


async def test_rejects_foreign_prefixed_position_symbol() -> None:
    reply = {
        "ret_code": 0,
        "data": {
            "positions": [{"symbol": "HK.00700", "qty": "100", "cost_price": "400", "mv": "40000"}]
        },
    }
    broker, _ = await _verified_broker({"sim_trade_position_list": [reply]})

    with pytest.raises(BrokerResponseError, match=r"HK\.00700"):
        await broker.get_positions()


async def test_screen_stocks_paginates_scales_and_normalises() -> None:
    page1 = payloads.stock_screen_page(
        [payloads.stock_screen_item(code="US.NVDA", name="NVIDIA")],
        has_more=True,
        next_key="1",
    )
    page2 = payloads.stock_screen_page(
        [
            payloads.stock_screen_item(
                code="MU",
                name="Micron Technology",
                last_price_milli="719020",
                mktcap_milli="812056263432020",
                chg_1d_milli="-7617",
                chg_20d_milli=None,
                amp_1d_milli="2921",
                turnover_1d_milli="19707709950000",
                turnover_20d_sum_milli="498930557689000",
            )
        ],
        has_more=False,
        next_key="-1",
    )
    broker, caller = await _verified_broker({"quote_stock_screen": [page1, page2]})

    stocks = await broker.screen_stocks(
        ScreenFilter(
            min_price=15.0,
            min_market_cap=5_000_000_000.0,
            min_avg_turnover_20d=50_000_000.0,
            sort_by=ScreenSortField.ABS_CHANGE_1D,
            limit=2,
        )
    )

    assert len(stocks) == 2
    assert stocks[0].symbol == "US.NVDA"
    assert stocks[0].last_price == pytest.approx(156.14)
    assert stocks[0].change_1d_pct == pytest.approx(-4.12)
    assert stocks[0].change_20d_pct == pytest.approx(-28.075)
    assert stocks[0].avg_turnover_20d == pytest.approx(799_872_280_897.0 / 20.0)
    assert stocks[1].symbol == "US.MU"
    assert stocks[1].change_20d_pct == 0.0
    screen_calls = [args for tool, args in caller.calls if tool == "quote_stock_screen"]
    assert len(screen_calls) == 2
    assert screen_calls[1]["next_key"] == "1"
    # 50M/day threshold converts to 1B 20-day sum scaled by 1,000 -> 1_000_000_000_000.
    turnover_query = next(
        q["cumulative_property_query"]
        for q in screen_calls[0]["screen_queries"]
        if "cumulative_property_query" in q
    )
    assert turnover_query["lower"]["value"] == 1_000_000_000_000


async def test_market_snapshots_parses_regular_and_premarket() -> None:
    inactive_pre = {
        **payloads.MARKET_SNAPSHOT["data"]["snapshot_list"][0],
        "code": "MSFT",
        "pre_price": 0,
        "pre_volume": 0,
        "suspension": True,
        "equity_valid": False,
    }
    snap_reply = {
        "ret_code": 0,
        "data": {
            "snapshot_list": [
                *payloads.MARKET_SNAPSHOT["data"]["snapshot_list"],
                inactive_pre,
            ]
        },
    }
    broker, caller = await _verified_broker({"quote_market_snapshot": [snap_reply]})

    snaps = await broker.get_market_snapshots(["US.AAPL", "US.AAPL", "US.MSFT"])

    assert caller.calls[-1] == ("quote_market_snapshot", {"code_list": ["US.AAPL", "US.MSFT"]})
    assert len(snaps) == 2
    assert snaps[0].pre_price == pytest.approx(358.10)
    assert snaps[0].pre_change_pct == pytest.approx(0.907)
    assert snaps[0].volume_ratio == pytest.approx(1.32)
    assert snaps[1].symbol == "US.MSFT"
    assert snaps[1].pre_price is None
    assert snaps[1].suspended is True
    assert snaps[1].equity_valid is False


async def test_sector_movers_ranks_plates_and_filters_non_stocks() -> None:
    broker, caller = await _verified_broker(
        {
            "quote_plate_list": [payloads.PLATE_LIST],
            "quote_stock_quote": [payloads.PLATE_QUOTES],
            "quote_plate_stock": [payloads.PLATE_STOCK],
        }
    )

    movers = await broker.get_sector_movers(limit=1, leaders_per_sector=2, pre_market=True)

    assert len(movers) == 1
    assert movers[0].plate_code == "US.LIST2431"
    assert movers[0].plate_name == "Internet Retail"
    assert movers[0].change_pct == pytest.approx(2.0)
    assert movers[0].leaders == ("US.AMZN", "US.BABA")
    plate_call = next(args for tool, args in caller.calls if tool == "quote_plate_stock")
    assert plate_call["sort_field"] == "PRE_TURNOVER"
    assert plate_call["price_type"] == "BEFORE"


async def test_sector_movers_skips_null_plate_quotes() -> None:
    plate_quotes = {
        "ret_code": 0,
        "data": {
            "quote_list": [
                {"code": "US.LIST2511", "last_price": None, "prev_close_price": 100.0},
                *payloads.PLATE_QUOTES["data"]["quote_list"][1:],
            ]
        },
    }
    broker, _ = await _verified_broker(
        {
            "quote_plate_list": [payloads.PLATE_LIST],
            "quote_stock_quote": [plate_quotes],
            "quote_plate_stock": [payloads.PLATE_STOCK],
        }
    )

    movers = await broker.get_sector_movers(limit=2, leaders_per_sector=1)

    assert [m.plate_code for m in movers] == ["US.LIST2431"]


async def test_get_history_bars_day_and_intraday_end_date_handling() -> None:
    # 2026-11-16 09:45 ET (1794840300000 ms) and 2026-11-17 09:45 ET (1794926700000 ms)
    m15_reply = payloads.history_kline_page(
        [
            payloads.history_kline_item(time_key_ms=1794840300000, close_px=155.8),
            payloads.history_kline_item(time_key_ms=1794926700000, close_px=157.2),
        ]
    )
    broker, caller = await _verified_broker(
        {"quote_history_kline": [payloads.HISTORY_KLINE_DAY, m15_reply]}
    )

    daily = await broker.get_history_bars(
        "US.NVDA", BarInterval.DAY, start=date(2026, 11, 13), end=date(2026, 11, 16)
    )
    m15 = await broker.get_history_bars(
        "US.NVDA", BarInterval.M15, start=date(2026, 11, 16), end=date(2026, 11, 16)
    )

    hist_calls = [args for tool, args in caller.calls if tool == "quote_history_kline"]
    assert hist_calls[0] == {
        "symbol": "US.NVDA",
        "ktype": 2,
        "start": "2026-11-13",
        "end": "2026-11-16",
    }
    # Intraday advances `end` by +1 day for Moomoo while locally filtering 11-17 out.
    assert hist_calls[1] == {
        "symbol": "US.NVDA",
        "ktype": 7,
        "start": "2026-11-16",
        "end": "2026-11-17",
    }
    assert [b.close for b in daily] == [162.85, 156.14]
    assert all(b.symbol == "US.NVDA" for b in daily)
    assert [b.close for b in m15] == [155.8]


async def test_get_history_bars_paginates_forward_at_1000_cap_and_stops_on_stall() -> None:
    t0 = datetime(2026, 9, 1, 13, 45, tzinfo=UTC)  # 09:45 ET
    page1_items = [
        payloads.history_kline_item(
            time_key_ms=int((t0 + timedelta(minutes=15 * i)).timestamp() * 1000),
            close_px=100.0 + i * 0.01,
        )
        for i in range(1000)
    ]
    # Include overlapping bar (999) + 2 new bars on page 2.
    page2_items = [
        payloads.history_kline_item(
            time_key_ms=int((t0 + timedelta(minutes=15 * (999 + j))).timestamp() * 1000),
            close_px=109.99 + j * 0.01,
        )
        for j in range(3)
    ]
    broker, caller = await _verified_broker(
        {
            "quote_history_kline": [
                payloads.history_kline_page(page1_items),
                payloads.history_kline_page(page2_items),
                # Simulate stall: two identical 1000-bar pages terminate cleanly without looping.
                payloads.history_kline_page(page1_items),
                payloads.history_kline_page(page1_items),
            ]
        }
    )

    bars = await broker.get_history_bars(
        "US.NVDA", BarInterval.M15, start=date(2026, 9, 1), end=date(2026, 11, 16)
    )
    stalled = await broker.get_history_bars(
        "US.NVDA", BarInterval.M15, start=date(2026, 9, 1), end=date(2026, 11, 16)
    )

    assert len(bars) == 1002
    assert bars[0].end < bars[-1].end
    assert len(stalled) == 1000
    assert len([c for c in caller.calls if c[0] == "quote_history_kline"]) == 4

    with pytest.raises(ValueError, match="precedes start"):
        await broker.get_history_bars(
            "US.NVDA", BarInterval.DAY, start=date(2026, 11, 16), end=date(2026, 11, 15)
        )


async def test_get_history_bars_stops_when_page_max_exceeds_end() -> None:
    t0 = datetime(2026, 10, 1, 13, 45, tzinfo=UTC)  # 09:45 ET on 2026-10-01
    items = [
        payloads.history_kline_item(
            time_key_ms=int((t0 + timedelta(minutes=15 * i)).timestamp() * 1000),
            close_px=150.0 + i * 0.01,
        )
        for i in range(999)  # ends 2026-10-11 19:15 ET
    ]
    # 1000th bar lands on 2026-10-12 09:45 ET (> requested end=2026-10-11).
    items.append(
        payloads.history_kline_item(
            time_key_ms=int(datetime(2026, 10, 12, 13, 45, tzinfo=UTC).timestamp() * 1000),
            close_px=160.0,
        )
    )
    broker, caller = await _verified_broker(
        {"quote_history_kline": [payloads.history_kline_page(items)]}
    )

    bars = await broker.get_history_bars(
        "US.NVDA", BarInterval.M15, start=date(2026, 10, 1), end=date(2026, 10, 11)
    )

    assert len(bars) == 999
    assert len([c for c in caller.calls if c[0] == "quote_history_kline"]) == 1
