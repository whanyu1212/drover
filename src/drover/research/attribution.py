"""End-of-session attribution report (spec: daily attribution in the evaluation contract).

`build_session_report` is a pure function over one session's recorded activity, so every metric
can be tested without a broker; `session_report` reads that activity from the store.

Returns run over the regular session (first to last equity snapshot from the open), with SPY
measured over the same two snapshots so the comparison is like for like. Per-symbol P&L is
marked to market against the prior close on an average-cost basis.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time, timedelta

from drover.core import market_calendar
from drover.core.market_calendar import NEW_YORK
from drover.core.models import (
    EquitySnapshot,
    Fill,
    OrderSide,
    PlanStance,
    PortfolioRiskMode,
    Position,
    Quote,
    SessionActivity,
    SessionReport,
    SymbolAttribution,
    SymbolPlan,
)
from drover.core.store import ALERT_KINDS, StateStore
from drover.execution.reflex import HALT_EXIT_REASON

REPORT_VERSION = 1
# Reasons the core writes on plans it forces (see execution.reflex and the overnight gate).
STOP_EXIT_PREFIX = "Lane 0 stop_loss"
_TARGET_EXIT_PREFIX = "Lane 0 take_profit"
_GATE_EXIT_MARK = " overnight gate:"


def is_core_exit(plan: SymbolPlan) -> bool:
    """Whether `plan` is a core-authored EXIT revision rather than an agent decision."""
    return plan.stance is PlanStance.EXIT and plan.originating_run_id is None


def session_report(store: StateStore, at: datetime) -> SessionReport | None:
    """The report for the session on `at`'s New York date, or None on a non-trading day."""
    session = market_calendar.session_at(at)
    if session is None:
        return None
    # Activity covers the whole New York date, not just up to `at`: a fill found while the close
    # cancels orders carries the broker's update time, which can be later than the close tick.
    day_start = datetime.combine(session.day, time(0), tzinfo=NEW_YORK)
    day_end = datetime.combine(session.day + timedelta(days=1), time(0), tzinfo=NEW_YORK)
    return build_session_report(
        store.session_activity(day_start, day_end),
        positions=store.positions(),
        quotes={q.symbol: q for q in store.quotes()},
        session_date=session.day,
        window_start=session.open,
        window_end=at,
    )


def build_session_report(
    activity: SessionActivity,
    *,
    positions: Sequence[Position],
    quotes: Mapping[str, Quote],
    session_date: date,
    window_start: datetime,
    window_end: datetime,
) -> SessionReport:
    """Attribute one session from its recorded activity and the positions held at the close."""
    curve = [s for s in activity.equity if window_start <= s.at <= window_end]
    start, end = (curve[0], curve[-1]) if curve else (None, None)
    ordered_qty = sum(o.qty for o in activity.orders)
    filled_qty = sum(o.filled_qty for o in activity.orders)
    slippage_bps, without_arrival = _slippage(activity)
    core_exit_reasons = [p.reason for p in activity.plan_revisions if is_core_exit(p)]
    return SessionReport(
        report_version=REPORT_VERSION,
        session_date=session_date,
        window_start=window_start,
        window_end=window_end,
        start_equity=start.total_assets if start else None,
        end_equity=end.total_assets if end else None,
        net_return_pct=_pct_change(start.total_assets, end.total_assets) if start and end else None,
        spy_return_pct=_spy_return(start, end),
        max_drawdown_pct=_max_drawdown_pct(curve),
        turnover=_turnover(activity.fills, curve),
        orders_placed=len(activity.orders),
        ordered_qty=ordered_qty,
        filled_qty=filled_qty,
        fill_ratio=filled_qty / ordered_qty if ordered_qty else None,
        unfilled_orders=sum(1 for o in activity.orders if o.filled_qty == 0),
        slippage_bps=slippage_bps,
        fills_without_arrival=without_arrival,
        risk_modes=_mode_sequence(curve),
        stop_exits=sum(r.startswith(STOP_EXIT_PREFIX) for r in core_exit_reasons),
        target_exits=sum(r.startswith(_TARGET_EXIT_PREFIX) for r in core_exit_reasons),
        gate_exits=sum(_GATE_EXIT_MARK in r for r in core_exit_reasons),
        halt_flattens=sum(r == HALT_EXIT_REASON for r in core_exit_reasons),
        alerts=dict(Counter(e.kind for e in activity.events if e.kind in ALERT_KINDS)),
        agent_runs=activity.agent_runs,
        agent_credits=activity.agent_credits,
        symbols=_symbol_attribution(activity.fills, positions, quotes),
    )


def summary_line(report: SessionReport) -> str:
    """One log line with the headline numbers."""

    def pct(value: float | None) -> str:
        return f"{value:+.2f}%" if value is not None else "n/a"

    fill = f"{report.fill_ratio:.0%}" if report.fill_ratio is not None else "n/a"
    slip = f"{report.slippage_bps:.1f}bps" if report.slippage_bps is not None else "n/a"
    turnover = f"{report.turnover:.2f}x" if report.turnover is not None else "n/a"
    drawdown = f"{report.max_drawdown_pct:.2f}%" if report.max_drawdown_pct is not None else "n/a"
    return (
        f"session {report.session_date}: net {pct(report.net_return_pct)} vs SPY "
        f"{pct(report.spy_return_pct)}, max drawdown {drawdown}, turnover {turnover}, "
        f"fills {fill}, slippage {slip}, exits stop/target/gate/halt "
        f"{report.stop_exits}/{report.target_exits}/{report.gate_exits}/{report.halt_flattens}, "
        f"credits {report.agent_credits:.2f} over {report.agent_runs} runs"
    )


def _pct_change(start: float, end: float) -> float | None:
    return (end - start) / start * 100 if start > 0 else None


def _spy_return(start: EquitySnapshot | None, end: EquitySnapshot | None) -> float | None:
    if start is None or end is None or start.spy_price is None or end.spy_price is None:
        return None
    return _pct_change(start.spy_price, end.spy_price)


def _max_drawdown_pct(curve: Sequence[EquitySnapshot]) -> float | None:
    if not curve:
        return None
    peak = curve[0].total_assets
    worst = 0.0
    for snapshot in curve:
        peak = max(peak, snapshot.total_assets)
        if peak > 0:
            worst = max(worst, (peak - snapshot.total_assets) / peak * 100)
    return worst


def _turnover(fills: Sequence[Fill], curve: Sequence[EquitySnapshot]) -> float | None:
    if not curve:
        return None
    average_equity = sum(s.total_assets for s in curve) / len(curve)
    if average_equity <= 0:
        return None
    return sum(f.qty * f.price for f in fills) / average_equity


def _slippage(activity: SessionActivity) -> tuple[float | None, int]:
    """Value-weighted fill price against each order's arrival price, in bps (positive = cost).

    Fills whose order has no recorded arrival price are counted, not guessed.
    """
    arrival = {o.order_id: o.arrival_price for o in activity.orders}
    weighted = 0.0
    value = 0.0
    missing = 0
    for fill in activity.fills:
        reference = arrival.get(fill.order_id)
        if reference is None or reference <= 0:
            missing += 1
            continue
        sign = 1.0 if fill.side is OrderSide.BUY else -1.0
        notional = fill.qty * fill.price
        weighted += sign * (fill.price - reference) / reference * 1e4 * notional
        value += notional
    return (weighted / value if value else None), missing


def _mode_sequence(curve: Sequence[EquitySnapshot]) -> tuple[PortfolioRiskMode, ...]:
    modes: list[PortfolioRiskMode] = []
    for snapshot in curve:
        if snapshot.risk_mode is not None and (not modes or modes[-1] is not snapshot.risk_mode):
            modes.append(snapshot.risk_mode)
    return tuple(modes)


def _symbol_attribution(
    fills: Sequence[Fill], positions: Sequence[Position], quotes: Mapping[str, Quote]
) -> tuple[SymbolAttribution, ...]:
    held = {p.symbol: p.qty for p in positions if p.qty > 0}
    by_symbol: dict[str, list[Fill]] = {}
    for fill in fills:
        by_symbol.setdefault(fill.symbol, []).append(fill)
    return tuple(
        _attribute(symbol, by_symbol.get(symbol, []), held.get(symbol, 0), quotes.get(symbol))
        for symbol in sorted(set(by_symbol) | set(held))
    )


def _attribute(
    symbol: str, fills: Sequence[Fill], end_qty: int, quote: Quote | None
) -> SymbolAttribution:
    bought = sum(f.qty for f in fills if f.side is OrderSide.BUY)
    sold = sum(f.qty for f in fills if f.side is OrderSide.SELL)
    start_qty = end_qty - bought + sold
    realized: float | None = None
    unrealized: float | None = None
    if quote is not None and start_qty >= 0:
        # Carried shares start at the prior close; buys average in, sells realise against it.
        qty, avg, realized = start_qty, quote.prev_close, 0.0
        for fill in fills:
            if fill.side is OrderSide.BUY:
                total = qty + fill.qty
                avg = (qty * avg + fill.qty * fill.price) / total if total else fill.price
                qty = total
            else:
                realized += fill.qty * (fill.price - avg)
                qty -= fill.qty
        unrealized = end_qty * (quote.last_price - avg)
    return SymbolAttribution(
        symbol=symbol,
        start_qty=start_qty,
        end_qty=end_qty,
        bought_qty=bought,
        sold_qty=sold,
        realized_pnl=realized,
        unrealized_pnl=unrealized,
    )
