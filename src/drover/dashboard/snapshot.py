"""Project a consistent database view into the terminal's public snapshot."""

import sqlite3
from datetime import datetime
from pathlib import Path

from drover.core.ingestion import DEFAULT_REGIME_SYMBOLS
from drover.core.market_calendar import NEW_YORK, UnsupportedCalendarDateError, session_at
from drover.core.models import (
    AgentRunRecord,
    DashboardState,
    EquitySnapshot,
    OrderStatus,
    PortfolioRiskMode,
    Position,
    Quote,
    RiskInputs,
    SymbolPlan,
)
from drover.core.store import STATE_SCHEMA_VERSION, StateStore
from drover.dashboard.models import (
    BlockedSymbol,
    BuyStatus,
    ChartSeries,
    ChartTick,
    ConsoleLogItem,
    EquityTick,
    ExecutionRecord,
    Health,
    Issue,
    MarketSession,
    RegimeQuote,
    SymbolPlanItem,
    TerminalSnapshot,
    WorkingOrder,
)
from drover.risk.config import DEFAULT_RISK_CONFIG, RiskConfig
from drover.risk.engine import mark_equity
from drover.risk.freshness import InputFreshness

_OPEN = {OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED}
_ALERTS = {
    "OUTCOME_UNKNOWN",
    "CANCEL_FAILED",
    "EXIT_BLOCKED",
    "STOP_UNPROTECTED",
    "AGENT_BUDGET_EXHAUSTED",
}
_FAILURES = {"REJECTED", *_ALERTS}


def read_snapshot(
    path: Path,
    *,
    at: datetime,
    stream_id: str,
    sequence: int,
    quote_stale_seconds: float = DEFAULT_RISK_CONFIG.max_quote_age_s,
    account_stale_seconds: float = DEFAULT_RISK_CONFIG.max_account_age_s,
    core_stale_seconds: float = 150,
) -> TerminalSnapshot:
    """Read without creating/migrating a database; expose safe unavailability on I/O errors."""
    envelope = TerminalSnapshot(
        stream_id=stream_id,
        sequence=sequence,
        generated_at=at,
        session_date=at.astimezone(NEW_YORK).date().isoformat(),
        clock_label=at.astimezone(NEW_YORK).strftime("%H:%M:%S ET"),
        health=Health(status="unavailable", reasons=("Core database unavailable",)),
        buy_status=BuyStatus(status="unavailable", reason="Core database unavailable"),
    )
    try:
        store = StateStore(path, read_only=True)
        try:
            if store.schema_version != STATE_SCHEMA_VERSION:
                return envelope.model_copy(
                    update={
                        "health": Health(
                            status="unavailable",
                            reasons=("Database schema mismatch; start the matching core",),
                        ),
                        "buy_status": BuyStatus(
                            status="unavailable", reason="Database schema mismatch"
                        ),
                    }
                )
            state = store.dashboard_state()
        finally:
            store.close()
    except sqlite3.Error:
        # Database paths and underlying exception text are not part of the public API.
        return envelope
    return project_snapshot(
        state,
        envelope,
        quote_stale_seconds=quote_stale_seconds,
        account_stale_seconds=account_stale_seconds,
        core_stale_seconds=core_stale_seconds,
    )


def _is_recent(value: datetime | None, at: datetime, limit: float) -> bool:
    return value is not None and -5 <= (at - value).total_seconds() <= limit


def _core_problems(state: DashboardState, at: datetime, core_stale_seconds: float) -> list[str]:
    reasons: list[str] = []
    if state.runtime is None or state.runtime.status != "running":
        reasons.append("Core is not reporting running status")
    if not _is_recent(state.heartbeat_at, at, core_stale_seconds):
        reasons.append("Core heartbeat unavailable or stale")
    return reasons


def _market_session(at: datetime) -> MarketSession:
    try:
        session = session_at(at)
    except UnsupportedCalendarDateError:
        return "unknown"
    return "regular" if session is not None and session.open <= at < session.close else "closed"


def _health(
    state: DashboardState,
    at: datetime,
    *,
    quote_stale_seconds: float,
    account_stale_seconds: float,
    core_problems: list[str],
    market_session: MarketSession,
) -> Health:
    reasons = core_problems.copy()
    if not _is_recent(state.account_updated_at, at, account_stale_seconds):
        reasons.append("Account refresh unavailable or stale")
    if not _is_recent(state.quotes_received_at, at, quote_stale_seconds):
        reasons.append("Quote polling unavailable or stale")
    symbols = {p.symbol for p in state.positions} | {p.symbol for p in state.plans}
    symbols.update(entry.symbol for entry in state.watchlist)
    symbols.update(q.symbol for q in state.quotes if q.symbol in DEFAULT_REGIME_SYMBOLS)
    if any(not _is_recent(state.quote_receipts.get(s), at, quote_stale_seconds) for s in symbols):
        reasons.append("One or more displayed symbols lack recent quote receipts")
    if state.risk_state is None:
        reasons.append("Risk state unavailable")
    if any(lane.status == "failed" for lane in state.lane_activity):
        reasons.append("A core lane reported failure")
    return Health(
        status="unavailable" if state.cash is None else "stale" if reasons else "live",
        reasons=tuple(reasons),
        market_session=market_session,
        core_heartbeat_at=state.heartbeat_at,
        quote_sync_at=state.quotes_received_at,
        account_sync_at=state.account_updated_at,
    )


def _buy_status(
    state: DashboardState,
    core_problems: list[str],
    market_session: MarketSession,
    config: RiskConfig,
    at: datetime,
) -> BuyStatus:
    if core_problems:
        return BuyStatus(status="unavailable", reason=core_problems[0])
    if state.risk_state is None:
        return BuyStatus(status="unavailable", reason="Risk state unavailable")
    if state.risk_state.mode is not PortfolioRiskMode.NORMAL:
        return BuyStatus(status="blocked", reason=f"{state.risk_state.mode} blocks open buy orders")
    if market_session == "unknown":
        return BuyStatus(status="unavailable", reason="Date outside market calendar coverage")
    if market_session == "closed":
        return BuyStatus(status="blocked", reason="Regular market session is closed")
    if state.buy_inputs is None:
        return BuyStatus(status="unavailable", reason="Tradable symbols exceed dashboard limit")
    return _input_buy_status(state.tradable_symbols, state.buy_inputs, config, at)


def _input_buy_status(
    symbols: tuple[str, ...], inputs: RiskInputs, config: RiskConfig, at: datetime
) -> BuyStatus:
    if inputs.cash is None:
        return BuyStatus(status="unavailable", reason="Account balance unavailable")
    freshness = InputFreshness.from_inputs(inputs, config, at=at)
    if reason := freshness.account_stale_reason:
        return BuyStatus(status="blocked", reason=reason)
    quotes = {q.symbol: q for q in inputs.quotes}
    equity = mark_equity(inputs.cash, inputs.positions, quotes)
    if equity <= 0:
        return BuyStatus(status="blocked", reason=f"non-positive portfolio equity {equity:.2f}")
    if not symbols:
        return BuyStatus(status="unavailable", reason="No tradable symbols recorded")
    return _quote_buy_status(symbols, quotes, freshness)


def _quote_buy_status(
    symbols: tuple[str, ...], quotes: dict[str, Quote], freshness: InputFreshness
) -> BuyStatus:
    blocked: list[BlockedSymbol] = []
    for symbol in symbols:
        reason = freshness.quote_stale_reason(symbol)
        quote = quotes.get(symbol)
        if reason is None and (quote is None or quote.last_price <= 0):
            reason = f"no usable price for {symbol}"
        if reason is not None:
            blocked.append(BlockedSymbol(symbol=symbol, reason=reason))
    if not blocked:
        return BuyStatus(status="clear", reason="Portfolio and quote checks pass")
    return BuyStatus(
        status="blocked" if len(blocked) == len(symbols) else "partial",
        reason=f"Quote checks block {len(blocked)} of {len(symbols)} tradable symbols",
        blocked_symbols=tuple(blocked),
    )


def _plan_item(
    symbol: str,
    plan: SymbolPlan | None,
    position: Position | None,
    quote: Quote | None,
    equity: float | None,
) -> SymbolPlanItem:
    qty = position.qty if position else 0
    last = quote.last_price if quote else None
    return SymbolPlanItem(
        sym=symbol.removeprefix("US."),
        name=symbol,
        plan_id=str(plan.plan_id) if plan else "",
        stance=plan.stance.value if plan else "WATCH",
        hold_overnight=plan.hold_overnight if plan else False,
        qty=qty,
        avg_cost=position.avg_cost if position else None,
        last=last,
        day_pct=(quote.last_price / quote.prev_close - 1) * 100
        if quote and quote.prev_close > 0
        else None,
        current_weight=(position.market_value if position else 0) / equity * 100
        if equity is not None and equity > 0
        else None,
        approved_weight=plan.approved_weight * 100
        if plan and plan.approved_weight is not None
        else None,
        stop=plan.stop_price if plan else None,
        band=plan.limit_band if plan else None,
        watch=plan.watch_levels[0] if plan and plan.watch_levels else None,
        tp=plan.take_profit_price if plan else None,
        pl=(last - position.avg_cost) * qty if position and last is not None else None,
        order_ref="",
        confidence=plan.confidence if plan else None,
        urgency=plan.urgency.value if plan else "NORMAL",
        thesis=plan.thesis if plan else "No active plan",
        invalidation=plan.invalidation if plan else "Unavailable",
    )


def _chart(points: tuple[EquitySnapshot, ...]) -> ChartSeries | None:
    valid = [point for point in points if point.total_assets > 0]
    if not valid:
        return None
    low = min(point.total_assets for point in valid)
    high = max(point.total_assets for point in valid)
    padding = max((high - low) * 0.1, high * 0.001)
    low, high = low - padding, high + padding
    ticks = tuple(sorted({0, len(valid) // 2, len(valid) - 1}))
    return ChartSeries(
        y_min=low,
        y_max=high,
        y_labels=(low, (low + high) / 2, high),
        points=tuple(
            EquityTick(
                t=p.at.astimezone(NEW_YORK).strftime("%b %d %H:%M ET"),
                eq=p.total_assets,
                exp=p.market_value / p.total_assets * 100,
            )
            for p in valid
        ),
        x_ticks=tuple(
            ChartTick(idx=i, label=valid[i].at.astimezone(NEW_YORK).strftime("%b %d %H:%M"))
            for i in ticks
        ),
    )


def _execution(run: AgentRunRecord) -> ExecutionRecord:
    rejected = len(run.rejected_errors)
    return ExecutionRecord(
        id=f"run-{run.run_id}",
        time=run.started_at.astimezone(NEW_YORK).strftime("%b %d %H:%M:%S"),
        lane="L1" if run.lane == 1 else "L2",
        sym=", ".join(s.removeprefix("US.") for s in run.symbols),
        pill_text="Timed out" if run.timed_out else "Recorded",
        pill_tone="amber" if run.timed_out or rejected else "emerald",
        n1=f"{run.role} run #{run.run_id}",
        n2=f"{run.accepted_count} accepted submissions",
        n3=f"{rejected} recorded errors",
        n4="Order linkage unavailable; see working orders and execution events",
        thesis="Recorded run summary; per-plan causal trace is not yet available.",
        stats=f"{run.duration_s:.1f}s · {run.num_turns if run.num_turns is not None else '—'} turns"
        + (f" · {run.credits:g} credits" if run.credits is not None else " · credits unavailable"),
    )


def _logs(state: DashboardState) -> tuple[ConsoleLogItem, ...]:
    records = [
        (
            e.at,
            ConsoleLogItem(
                ts=e.at.astimezone(NEW_YORK).strftime("%H:%M:%S"),
                tag="EXEC",
                tone="amber" if e.kind in _FAILURES and e.resolved_at is None else "cyan",
                msg=f"{e.symbol} {e.kind}: {e.detail}" + (" · reconciled" if e.resolved_at else ""),
            ),
        )
        for e in state.execution_events
    ]
    records.extend(
        (
            f.ts,
            ConsoleLogItem(
                ts=f.ts.astimezone(NEW_YORK).strftime("%H:%M:%S"),
                tag="EXEC",
                tone="emerald",
                msg=f"{f.symbol} FILL {f.side.value} {f.qty} @ {f.price:g} · order {f.order_id}",
            ),
        )
        for f in state.fills
    )
    return tuple(
        item for _, item in sorted(records, key=lambda record: record[0], reverse=True)[:100]
    )


def project_snapshot(
    state: DashboardState,
    envelope: TerminalSnapshot,
    *,
    quote_stale_seconds: float,
    account_stale_seconds: float,
    core_stale_seconds: float,
) -> TerminalSnapshot:
    """Calculate display values from recorded state, without filling gaps with demo data."""
    at = envelope.generated_at
    cash, risk = state.cash, state.risk_state
    equity = cash.total_assets if cash else None
    baseline = (
        risk.day_start_equity
        if risk and risk.updated_at.astimezone(NEW_YORK).date() == at.astimezone(NEW_YORK).date()
        else None
    )
    pnl = equity - baseline if equity is not None and baseline else None
    plans = {p.symbol: p for p in state.plans}
    positions = {p.symbol: p for p in state.positions}
    quotes = {q.symbol: q for q in state.quotes}
    symbols = sorted(set(plans) | set(positions) | {w.symbol for w in state.watchlist})
    held = [p for p in state.positions if p.qty > 0]
    covered = sum(1 for p in held if p.symbol in plans and plans[p.symbol].stop_price is not None)
    dates = sorted({p.at.astimezone(NEW_YORK).date() for p in state.equity})[-5:]
    history = tuple(p for p in state.equity if p.at.astimezone(NEW_YORK).date() in dates)
    today = tuple(
        p for p in history if p.at.astimezone(NEW_YORK).date() == at.astimezone(NEW_YORK).date()
    )
    core_problems = _core_problems(state, at, core_stale_seconds)
    market_session = _market_session(at)
    health = _health(
        state,
        at,
        quote_stale_seconds=quote_stale_seconds,
        account_stale_seconds=account_stale_seconds,
        core_problems=core_problems,
        market_session=market_session,
    )
    buy_status = _buy_status(
        state,
        core_problems,
        market_session,
        RiskConfig(max_quote_age_s=quote_stale_seconds, max_account_age_s=account_stale_seconds),
        at,
    )
    snapshot = envelope.model_copy(
        update={
            "health": health,
            "buy_status": buy_status,
            "core_instance_id": state.runtime.instance_id if state.runtime else None,
            "mode": risk.mode if risk else None,
            "nlv": equity,
            "nlv_ret_text": f"{pnl / baseline * 100:+.2f}% today"
            if pnl is not None and baseline
            else "Daily baseline unavailable",
            "day_pnl": pnl,
            "day_pnl_pct": pnl / baseline * 100 if pnl is not None and baseline else None,
            "drawdown_text": f"{(equity / risk.session_peak_equity - 1) * 100:.2f}% from peak"
            if equity is not None and risk and baseline
            else "Drawdown unavailable",
            "gross_exposure_pct": cash.market_value / equity * 100
            if cash and equity and equity > 0
            else None,
            "deployed_usd": cash.market_value if cash else None,
            "cash_usd": cash.cash if cash else None,
            "stops_summary": f"{covered}/{len(held)} held symbols have a recorded stop",
            "runs_summary": f"{len(state.agent_runs)} recent recorded runs",
            "plans": tuple(
                _plan_item(s, plans.get(s), positions.get(s), quotes.get(s), equity)
                for s in symbols
            ),
            "regime": tuple(
                RegimeQuote(
                    sym=q.symbol.removeprefix("US."),
                    price=f"{q.last_price:.2f}",
                    pct=f"{(q.last_price / q.prev_close - 1) * 100:+.2f}%"
                    if q.prev_close > 0
                    else "Unavailable",
                    up=q.last_price >= q.prev_close,
                )
                for q in state.quotes
                if q.symbol in DEFAULT_REGIME_SYMBOLS
            ),
            "series5d": _chart(history),
            "series1d": _chart(today),
            "executions": tuple(_execution(run) for run in state.agent_runs),
            "orders": tuple(
                WorkingOrder(
                    id=o.order_id,
                    symbol=o.symbol,
                    side=o.side.value,
                    quantity=o.qty,
                    status=o.status.value,
                    order_type="LIMIT" if o.limit_price is not None else "Unknown",
                    limit_price=o.limit_price,
                    filled_quantity=o.filled_qty,
                )
                for o in state.orders
                if o.status in _OPEN
            ),
            "issues": tuple(
                Issue(
                    id=f"event-{e.event_id}",
                    severity="error",
                    message=f"{e.kind}: {e.detail}",
                    symbol=e.symbol or None,
                    created_at=e.at,
                )
                for e in state.execution_events
                if e.kind in _FAILURES and e.resolved_at is None
            ),
            "logs": _logs(state),
        }
    )
    lane_fields: dict[str, str] = {}
    for lane in state.lane_activity:
        current = state.runtime is not None and lane.instance_id == state.runtime.instance_id
        badge = lane.status.upper() if current and health.status == "live" else "STALE"
        lane_fields[f"lane{lane.lane}_badge"] = badge
        lane_fields[f"lane{lane.lane}_summary"] = (
            f"{lane.operation} · {lane.updated_at.astimezone(NEW_YORK):%H:%M:%S ET}"
        )
    overflow: list[Issue] = []
    omitted_orders = state.open_order_count - len(snapshot.orders)
    returned_unresolved = sum(
        e.kind in _ALERTS and e.resolved_at is None for e in state.execution_events
    )
    omitted_issues = state.unresolved_execution_count - returned_unresolved
    for name, count in (("working orders", omitted_orders), ("unresolved issues", omitted_issues)):
        if count > 0:
            overflow.append(
                Issue(
                    id=f"overflow-{name}",
                    severity="warning",
                    message=f"{count} additional {name} exceed the display limit; "
                    "inspect core records",
                    symbol=None,
                    created_at=at,
                )
            )
    return snapshot.model_copy(update={**lane_fields, "issues": snapshot.issues + tuple(overflow)})
