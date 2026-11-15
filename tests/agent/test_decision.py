from datetime import UTC, datetime
from typing import Any

import pytest

from drover.agent.decision import (
    DECISION_TOOLS,
    build_prompt,
    decision_role,
    submit_decision_tool,
)
from drover.core.models import (
    Bar,
    BarInterval,
    CashBalance,
    Decision,
    Event,
    EventType,
    Position,
    Quote,
    WatchlistEntry,
)

CLOSE = datetime(2026, 11, 13, 21, 0, tzinfo=UTC)
BUY: dict[str, Any] = {
    "action": "BUY",
    "symbol": "US.AAPL",
    "qty": 10,
    "order_type": "LIMIT",
    "limit_price": 356.3,
    "confidence": 0.6,
    "reason": "Broke 356 on rising volume.",
}


def test_role_cannot_write() -> None:
    assert not {name for name in DECISION_TOOLS if "sim_trade" in name or "trading" in name}


@pytest.mark.parametrize(
    ("tool", "args", "denied"),
    [
        ("quote_stock_quote", {"code_list": ["US.AAPL"]}, False),
        ("quote_stock_quote", {"code_list": ["US.AAPL", "US.TSLA"]}, True),
        ("quote_order_book", {"code": "US.TSLA"}, True),
        ("quote_cur_kline", {"symbol": "US.AAPL", "num": 100}, False),
        ("quote_cur_kline", {"symbol": "US.AAPL", "num": 370}, True),
        ("quote_economic_calendar_hot", {"date": "20261116"}, False),
    ],
)
def test_args_limited_to_watchlist(tool: str, args: dict[str, Any], denied: bool) -> None:
    role = decision_role({"US.AAPL"})

    assert (role.check_args(tool, args) is not None) is denied


async def test_valid_submission_recorded() -> None:
    accepted: list[Decision] = []
    rejected: list[str] = []
    submit = submit_decision_tool(accepted, rejected)

    reply = await submit.handler(BUY)

    assert not reply.get("is_error")
    assert [d.action for d in accepted] == ["BUY"]
    assert rejected == []


async def test_invalid_submission_explained() -> None:
    accepted: list[Decision] = []
    rejected: list[str] = []
    submit = submit_decision_tool(accepted, rejected)

    reply = await submit.handler({**BUY, "limit_price": None})

    assert reply["is_error"] is True
    assert "limit_price" in reply["content"][0]["text"]
    assert accepted == []


def test_prompt_carries_snapshot() -> None:
    event = Event(
        id="e1",
        type=EventType.PRICE_BREAK,
        symbol="US.AAPL",
        ts=CLOSE,
        payload={"level": 356.0},
    )
    quote = Quote(
        symbol="US.AAPL",
        last_price=356.27,
        prev_close=354.88,
        open=357.96,
        high=360.83,
        low=355.75,
        volume=40_027_467,
        ts=CLOSE,
    )
    bar = Bar(
        symbol="US.AAPL",
        interval=BarInterval.M15,
        end=CLOSE,
        open=356.04,
        high=356.94,
        low=355.75,
        close=356.27,
        volume=9_289_916,
    )
    entry = WatchlistEntry(
        symbol="US.AAPL",
        thesis="Buy above 356.",
        entry_level=356.0,
        exit_level=352.0,
        screen_score=0.7,
    )
    cash = CashBalance(cash=1e6, buying_power=2e6, total_assets=1e6, market_value=0)
    held = Position(symbol="US.AAPL", qty=20, avg_cost=350.0, market_value=7125.4)

    prompt = build_prompt(event, entry, quote, [bar], [held], cash)

    assert "PRICE_BREAK on US.AAPL at Fri 13 Nov 16:00 ET" in prompt
    assert "(+0.39%)" in prompt
    assert "Buy above 356." in prompt
    assert "16:00 ET  356.04 356.94 355.75 356.27  9,289,916" in prompt
    assert "Held in US.AAPL: 20 shares at 350.0" in prompt
