from datetime import UTC, date, datetime, timedelta

import pytest

from drover.core.models import (
    EquitySnapshot,
    ExecutionEvent,
    Fill,
    Order,
    OrderSide,
    OrderStatus,
    PlanStance,
    PortfolioRiskMode,
    Position,
    Quote,
    SessionActivity,
    SessionReport,
    SymbolPlan,
    Urgency,
)
from drover.execution.reflex import HALT_EXIT_REASON
from drover.research.attribution import build_session_report, summary_line

OPEN = datetime(2026, 11, 17, 14, 30, tzinfo=UTC)  # 09:30 ET
CLOSE = datetime(2026, 11, 17, 21, 0, tzinfo=UTC)  # 16:00 ET


def _quote(symbol: str, last: float, prev_close: float) -> Quote:
    return Quote(
        symbol=symbol,
        last_price=last,
        prev_close=prev_close,
        open=prev_close,
        high=last,
        low=last,
        volume=1,
        ts=CLOSE,
    )


def _fill(order_id: str, symbol: str, side: OrderSide, qty: int, price: float, minute: int) -> Fill:
    return Fill(
        order_id=order_id,
        symbol=symbol,
        side=side,
        qty=qty,
        price=price,
        ts=OPEN + timedelta(minutes=minute),
        ref=f"plan-1:{order_id}",
    )


def _order(
    order_id: str, symbol: str, side: OrderSide, qty: int, filled: int, arrival: float | None
) -> Order:
    return Order(
        order_id=order_id,
        symbol=symbol,
        side=side,
        qty=qty,
        limit_price=100.0,
        status=OrderStatus.FILLED if filled == qty else OrderStatus.CANCELLED,
        status_code=0,
        filled_qty=filled,
        avg_fill_price=None,
        ref=f"plan-1:{order_id}",
        created_at=OPEN,
        updated_at=OPEN,
        arrival_price=arrival,
    )


def _snap(minute: int, equity: float, spy: float | None, mode: PortfolioRiskMode) -> EquitySnapshot:
    return EquitySnapshot(
        at=OPEN + timedelta(minutes=minute),
        total_assets=equity,
        cash=0.0,
        market_value=0.0,
        spy_price=spy,
        risk_mode=mode,
    )


def _plan(reason: str) -> SymbolPlan:
    return SymbolPlan(
        plan_id=1,
        symbol="US.NVDA",
        stance=PlanStance.EXIT,
        approved_weight=0.0,
        urgency=Urgency.IMMEDIATE,
        confidence=1.0,
        thesis="t",
        invalidation="i",
        reason=reason,
        updated_at=OPEN,
    )


@pytest.fixture
def activity() -> SessionActivity:
    """AAPL: 100 carried in from a 200 close, 50 more bought, 120 sold, 30 held at close.
    NVDA: bought 10 today and still held. MSFT: an order that never filled."""
    S = OrderSide
    return SessionActivity(
        fills=(
            _fill("1", "US.AAPL", S.BUY, 50, 202.0, 10),
            _fill("2", "US.AAPL", S.SELL, 120, 205.0, 60),
            _fill("3", "US.NVDA", S.BUY, 10, 101.0, 30),
            _fill("9", "US.AAPL", S.SELL, 1, 205.0, 61),  # an order placed yesterday
        ),
        orders=(
            _order("1", "US.AAPL", S.BUY, 50, 50, 201.0),
            _order("2", "US.AAPL", S.SELL, 120, 120, 206.0),
            _order("3", "US.NVDA", S.BUY, 20, 10, 100.0),
            _order("4", "US.MSFT", S.BUY, 5, 0, None),
        ),
        plan_revisions=(
            _plan("Lane 0 stop_loss triggered at 95.0 (level 96.0)."),
            _plan("Lane 0 take_profit triggered at 110.0 (level 109.0)."),
            _plan("15:45 ET overnight gate: hold_overnight/stop_price not satisfied."),
            _plan(HALT_EXIT_REASON),
            _plan("Agent: trim into strength."),
        ),
        events=(
            ExecutionEvent(kind="EXIT_BLOCKED", symbol="US.NVDA", detail="d", at=OPEN),
            ExecutionEvent(kind="EXIT_BLOCKED", symbol="US.AAPL", detail="d", at=OPEN),
            ExecutionEvent(kind="CANCELLED", symbol="US.MSFT", detail="d", at=OPEN),
        ),
        equity=(
            _snap(-60, 999_000, 590.0, PortfolioRiskMode.NORMAL),  # pre-open: outside the window
            _snap(0, 1_000_000, 600.0, PortfolioRiskMode.NORMAL),
            _snap(60, 1_020_000, 603.0, PortfolioRiskMode.NORMAL),
            _snap(120, 1_005_000, 601.0, PortfolioRiskMode.DEFENSIVE),
            _snap(390, 1_010_000, 606.0, PortfolioRiskMode.DEFENSIVE),
        ),
        agent_runs=4,
        agent_credits=1.25,
    )


def _report(activity: SessionActivity) -> SessionReport:
    return build_session_report(
        activity,
        positions=[
            Position(symbol="US.AAPL", qty=29, avg_cost=150.0, market_value=0.0),
            Position(symbol="US.NVDA", qty=10, avg_cost=101.0, market_value=0.0),
        ],
        quotes={
            "US.AAPL": _quote("US.AAPL", 206.0, 200.0),
            "US.NVDA": _quote("US.NVDA", 103.0, 99.0),
        },
        session_date=date(2026, 11, 17),
        window_start=OPEN,
        window_end=CLOSE,
    )


def test_returns_against_spy_on_same_snapshots(activity: SessionActivity) -> None:
    report = _report(activity)

    assert (report.start_equity, report.end_equity) == (1_000_000, 1_010_000)
    assert report.net_return_pct == pytest.approx(1.0)
    assert report.spy_return_pct == pytest.approx(1.0)  # 600 -> 606 over the same window
    assert report.excess_return_pct == pytest.approx(0.0)
    assert report.max_drawdown_pct == pytest.approx((1_020_000 - 1_005_000) / 1_020_000 * 100)
    assert report.risk_modes == (PortfolioRiskMode.NORMAL, PortfolioRiskMode.DEFENSIVE)


def test_orders_fills_and_slippage(activity: SessionActivity) -> None:
    report = _report(activity)

    assert (report.orders_placed, report.ordered_qty, report.filled_qty) == (4, 195, 180)
    assert report.fill_ratio == pytest.approx(180 / 195)
    assert report.unfilled_orders == 1
    # Buy 50 @202 vs 201 (+49.75bps), sell 120 @205 vs 206 (+48.54bps), buy 10 @101 vs 100
    # (+100bps); the fill of yesterday's order has no arrival price and is only counted.
    costs = [(50 * 202.0, 1 / 201 * 1e4), (120 * 205.0, 1 / 206 * 1e4), (10 * 101.0, 100.0)]
    expected = sum(v * c for v, c in costs) / sum(v for v, _ in costs)
    assert report.slippage_bps == pytest.approx(expected)
    assert report.fills_without_arrival == 1
    filled_value = 50 * 202.0 + 120 * 205.0 + 10 * 101.0 + 1 * 205.0
    assert report.turnover == pytest.approx(filled_value / ((1e6 + 1.02e6 + 1.005e6 + 1.01e6) / 4))


def test_interventions_alerts_and_credits(activity: SessionActivity) -> None:
    report = _report(activity)

    assert (report.stop_exits, report.target_exits, report.gate_exits, report.halt_flattens) == (
        1,
        1,
        1,
        1,
    )
    assert report.alerts == {"EXIT_BLOCKED": 2}
    assert (report.agent_runs, report.agent_credits) == (4, 1.25)


def test_symbol_pnl_marks_to_prior_close(activity: SessionActivity) -> None:
    aapl, nvda = _report(activity).symbols

    # AAPL: 100 carried @200, buy 50 @202 -> avg 200.6667; sell 120 @205 realises
    # 120*(205-200.6667)=520; sell 1 @205 realises 4.3333; 29 held @206 -> 29*5.3333.
    assert (aapl.start_qty, aapl.end_qty, aapl.bought_qty, aapl.sold_qty) == (100, 29, 50, 121)
    assert aapl.realized_pnl == pytest.approx(121 * (205 - 30100 / 150))
    assert aapl.unrealized_pnl == pytest.approx(29 * (206 - 30100 / 150))
    # Equals plain mark-to-market: end value - start value + sells - buys.
    mtm = 29 * 206 - 100 * 200 + 121 * 205 - 50 * 202
    assert aapl.day_pnl == pytest.approx(mtm)
    assert (nvda.start_qty, nvda.realized_pnl, nvda.unrealized_pnl) == (0, 0.0, 10 * (103 - 101))


def test_quiet_day(activity: SessionActivity) -> None:
    empty = SessionActivity(
        fills=(), orders=(), plan_revisions=(), events=(), equity=(), agent_runs=0, agent_credits=0
    )

    report = build_session_report(
        empty,
        positions=[],
        quotes={},
        session_date=date(2026, 11, 17),
        window_start=OPEN,
        window_end=CLOSE,
    )

    assert (report.net_return_pct, report.fill_ratio, report.slippage_bps) == (None, None, None)
    assert (report.symbols, report.alerts, report.risk_modes) == ((), {}, ())
    assert "net n/a vs SPY n/a" in summary_line(report)


def test_unpriced_symbol_has_no_pnl(activity: SessionActivity) -> None:
    report = build_session_report(
        activity,
        positions=[Position(symbol="US.TSLA", qty=5, avg_cost=1.0, market_value=0)],
        quotes={},
        session_date=date(2026, 11, 17),
        window_start=OPEN,
        window_end=CLOSE,
    )

    tsla = next(s for s in report.symbols if s.symbol == "US.TSLA")
    assert (tsla.realized_pnl, tsla.unrealized_pnl, tsla.day_pnl) == (None, None, None)


def test_agent_plans_excluded_from_interventions(activity: SessionActivity) -> None:
    agent_keep = SymbolPlan(
        plan_id=2,
        symbol="US.TXN",
        stance=PlanStance.KEEP,
        approved_weight=None,
        urgency=Urgency.NORMAL,
        confidence=0.6,
        thesis="t",
        invalidation="i",
        reason="Hold through the overnight gate: structure intact.",
        updated_at=OPEN,
        originating_run_id=984,
    )
    agent_exit = SymbolPlan(
        plan_id=3,
        symbol="US.TSM",
        stance=PlanStance.EXIT,
        approved_weight=0.0,
        urgency=Urgency.IMMEDIATE,
        confidence=0.6,
        thesis="t",
        invalidation="i",
        reason="15:45 ET overnight gate: Lane 0 stop_loss invalidation hit.",
        updated_at=OPEN,
        originating_run_id=988,
    )
    core_keep = SymbolPlan(
        plan_id=4,
        symbol="US.AAPL",
        stance=PlanStance.KEEP,
        approved_weight=None,
        urgency=Urgency.NORMAL,
        confidence=1.0,
        thesis="t",
        invalidation="i",
        reason="15:45 ET overnight gate: carried note.",
        updated_at=OPEN,
        originating_run_id=None,
    )
    agent_stop_reason = SymbolPlan(
        plan_id=5,
        symbol="US.AMD",
        stance=PlanStance.EXIT,
        approved_weight=0.0,
        urgency=Urgency.IMMEDIATE,
        confidence=0.6,
        thesis="t",
        invalidation="i",
        reason="Lane 0 stop_loss threshold approached; exiting early.",
        updated_at=OPEN,
        originating_run_id=989,
    )
    agent_target_reason = SymbolPlan(
        plan_id=6,
        symbol="US.MRVL",
        stance=PlanStance.EXIT,
        approved_weight=0.0,
        urgency=Urgency.IMMEDIATE,
        confidence=0.6,
        thesis="t",
        invalidation="i",
        reason="Lane 0 take_profit target reached; taking gains.",
        updated_at=OPEN,
        originating_run_id=990,
    )
    agent_halt_reason = SymbolPlan(
        plan_id=7,
        symbol="US.MU",
        stance=PlanStance.EXIT,
        approved_weight=0.0,
        urgency=Urgency.IMMEDIATE,
        confidence=0.6,
        thesis="t",
        invalidation="i",
        reason=HALT_EXIT_REASON,
        updated_at=OPEN,
        originating_run_id=991,
    )
    extra = SessionActivity(
        fills=activity.fills,
        orders=activity.orders,
        plan_revisions=(
            *activity.plan_revisions,
            agent_keep,
            agent_exit,
            core_keep,
            agent_stop_reason,
            agent_target_reason,
            agent_halt_reason,
        ),
        events=activity.events,
        equity=activity.equity,
        agent_runs=activity.agent_runs,
        agent_credits=activity.agent_credits,
    )

    report = _report(extra)

    assert (report.stop_exits, report.target_exits, report.gate_exits, report.halt_flattens) == (
        1,
        1,
        1,
        1,
    )
