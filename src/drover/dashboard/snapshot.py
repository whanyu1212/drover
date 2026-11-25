"""Project a consistent database view into the terminal's public snapshot."""

import json
import math
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

from drover.core.ingestion import DEFAULT_REGIME_SYMBOLS
from drover.core.market_calendar import NEW_YORK, UnsupportedCalendarDateError, session_at
from drover.core.models import (
    AgentRunRecord,
    DashboardState,
    EquitySnapshot,
    Fill,
    Order,
    OrderSide,
    OrderStatus,
    PendingTrigger,
    PlanStance,
    PortfolioRiskMode,
    Position,
    Quote,
    RiskInputs,
    RiskTransition,
    ScreenRecord,
    SymbolPlan,
    WatchlistRevision,
)
from drover.core.store import STATE_SCHEMA_VERSION, StateStore
from drover.dashboard.models import (
    BlockedSymbol,
    BuyStatus,
    ChartFillMarker,
    ChartSeries,
    ChartTick,
    ConsoleLogItem,
    DisciplineMetrics,
    EquityTick,
    ExecutionPlanDiff,
    ExecutionRecord,
    Health,
    Issue,
    MarketSession,
    McpCallTrace,
    RegimeQuote,
    SymbolPlanItem,
    TerminalSnapshot,
    WorkingOrder,
)
from drover.execution.executor import parse_order_ref
from drover.execution.reflex import HALT_EXIT_REASON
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

_TOOL_SRC_MAP: dict[str, str] = {
    "get_market_context": "SQLite Cache",
    "get_order_book": "Broker MCP",
    "get_news_digest": "News Cache",
    "get_fundamentals_digest": "Daily Cache",
    "get_macro_calendar": "Calendar",
    "screen_market": "Screener",
    "get_sector_movers": "Screener",
    "run_backtest": "Local Backtest",
    "submit_plan": "Pydantic + Risk",
    "submit_watchlist": "Shortlist Gate",
}

_VETO_PATTERNS: tuple[tuple[str, str], ...] = (
    ("minimum hold period", "VETO: min-hold period"),
    ("extended move cap", "VETO: extended move cap"),
    ("entry pace limit", "VETO: entry pace limit"),
    ("re-entry cooldown", "VETO: re-entry cooldown"),
    ("gross exposure budget", "VETO: exposure budget cap"),
    ("portfolio is HALTED", "VETO: portfolio HALTED"),
    ("DEFENSIVE blocks", "VETO: DEFENSIVE mode"),
    ("stale inputs:", "VETO: stale inputs"),
    ("no-trade band", "VETO: inside no-trade band"),
    ("not on the active watchlist", "VETO: not on watchlist"),
    ("must be below last_price", "VETO: invalid stop >= last"),
    ("missing live quote", "VETO: missing live quote"),
)


def _short(symbol: str) -> str:
    return symbol.removeprefix("US.")


def _parse_mcp_calls(tool_calls_json: str) -> tuple[McpCallTrace, ...]:
    """Extract safe tool name, data source, and latency; never expose raw args or outputs."""
    try:
        raw: Any = json.loads(tool_calls_json)
    except (ValueError, TypeError):
        return ()
    if not isinstance(raw, list):
        return ()
    traces: list[McpCallTrace] = []
    for item in cast(list[Any], raw):
        if not isinstance(item, dict):
            continue
        entry = cast(dict[str, Any], item)
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        short = name.removeprefix("mcp__drover__").strip()
        if not short:
            continue
        src = _TOOL_SRC_MAP.get(short, "Drover MCP")
        if entry.get("denied_because"):
            src = f"{src} (denied)"
        dur = entry.get("duration_ms")
        ms = (
            round(float(dur), 1)
            if isinstance(dur, (int, float))
            and not isinstance(dur, bool)
            and math.isfinite(dur)
            and dur >= 0
            else 0.0
        )
        traces.append(McpCallTrace(tool=short, src=src, ms=ms))
    return tuple(traces)


def _classify_rejection(error: str) -> tuple[str, bool]:
    """Map deterministic RiskEngine rejections to safe labels; redact unknown errors."""
    for needle, label in _VETO_PATTERNS:
        if needle in error:
            return label, True
    if "TARGET after" in error and "overnight" in error:
        return "VETO: overnight gate", True
    return "Recorded error", False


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
            state = store.dashboard_state(at=at)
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
    spark: tuple[float, ...] = (),
    open_order: Order | None = None,
) -> SymbolPlanItem:
    qty = position.qty if position else 0
    last = quote.last_price if quote else None
    stop_dist = (
        round((plan.stop_price - last) / last * 100, 2)
        if last is not None and last > 0 and plan is not None and plan.stop_price is not None
        else None
    )
    if open_order is not None:
        prefix = f"{open_order.ref} · " if open_order.ref else ""
        order_ref = f"{prefix}{open_order.side.value} {open_order.qty}"
    elif plan is not None:
        order_ref = f"plan-{plan.plan_id}"
    else:
        order_ref = ""
    return SymbolPlanItem(
        sym=_short(symbol),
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
        stop_distance_pct=stop_dist,
        band=plan.limit_band if plan else None,
        watch=plan.watch_levels[0] if plan and plan.watch_levels else None,
        tp=plan.take_profit_price if plan else None,
        pl=(last - position.avg_cost) * qty if position and last is not None else None,
        order_ref=order_ref,
        confidence=plan.confidence if plan else None,
        urgency=plan.urgency.value if plan else "NORMAL",
        spark=spark,
        thesis=plan.thesis if plan else "No active plan",
        invalidation=plan.invalidation if plan else "Unavailable",
    )


def _chart(points: tuple[EquitySnapshot, ...], fills: Sequence[Fill] = ()) -> ChartSeries | None:
    valid = [point for point in points if point.total_assets > 0]
    if not valid:
        return None
    benchmark_available = all(p.spy_price is not None and p.spy_price > 0 for p in valid)
    spy_base = valid[0].spy_price if benchmark_available else None
    eq_base = valid[0].total_assets
    values = [point.total_assets for point in valid]
    if benchmark_available and spy_base is not None and spy_base > 0:
        values.extend(eq_base * (p.spy_price / spy_base) for p in valid if p.spy_price is not None)
    low = min(values)
    high = max(values)
    padding = max((high - low) * 0.1, high * 0.001)
    low, high = low - padding, high + padding
    ticks = tuple(sorted({0, len(valid) // 2, len(valid) - 1}))

    fill_by_idx: dict[int, ChartFillMarker] = {}
    if fills:
        window_start = valid[0].at - timedelta(seconds=60)
        window_end = valid[-1].at + timedelta(seconds=60)
        for fill in fills:
            if not window_start <= fill.ts <= window_end:
                continue
            nearest_idx = min(
                range(len(valid)),
                key=lambda idx: abs((valid[idx].at - fill.ts).total_seconds()),
            )
            fill_by_idx[nearest_idx] = ChartFillMarker(
                kind="up" if fill.side is OrderSide.BUY else "down",
                label=f"{fill.side.value} {_short(fill.symbol)} {fill.qty}",
            )

    return ChartSeries(
        y_min=low,
        y_max=high,
        y_labels=(low, (low + high) / 2, high),
        benchmark_available=benchmark_available,
        points=tuple(
            EquityTick(
                t=p.at.astimezone(NEW_YORK).strftime("%b %d %H:%M ET"),
                eq=p.total_assets,
                spy_ret=(
                    (p.spy_price / spy_base - 1) * 100
                    if benchmark_available and spy_base and p.spy_price is not None
                    else None
                ),
                exp=p.market_value / p.total_assets * 100,
                fill=fill_by_idx.get(idx),
            )
            for idx, p in enumerate(valid)
        ),
        x_ticks=tuple(
            ChartTick(idx=i, label=valid[i].at.astimezone(NEW_YORK).strftime("%b %d %H:%M"))
            for i in ticks
        ),
    )


def _alpha_text(series: ChartSeries | None) -> str:
    if series is None or not series.benchmark_available or len(series.points) < 2:
        return ""
    start = series.points[0]
    end = series.points[-1]
    if start.eq <= 0 or end.spy_ret is None:
        return ""
    eq_ret = (end.eq / start.eq - 1) * 100
    alpha_bps = round((eq_ret - end.spy_ret) * 100)
    sign = "+" if alpha_bps >= 0 else "-"
    return f"{sign}{abs(alpha_bps)} bps vs SPY"


def _fills_slippage_bps(fills: Sequence[Fill], order_by_id: Mapping[str, Order]) -> float | None:
    weighted = 0.0
    value = 0.0
    for fill in fills:
        order = order_by_id.get(fill.order_id)
        arrival = order.arrival_price if order is not None else None
        if arrival is None or arrival <= 0:
            continue
        sign = 1.0 if fill.side is OrderSide.BUY else -1.0
        notional = fill.qty * fill.price
        weighted += sign * (fill.price - arrival) / arrival * 1e4 * notional
        value += notional
    return round(weighted / value, 2) if value > 0 else None


def _summarize_triggers(triggers: Sequence[PendingTrigger]) -> str:
    types = list(dict.fromkeys(t.type.value for t in triggers))
    head = " + ".join(types[:3])
    if len(types) > 3:
        head = f"{head} + …"
    if len(triggers) > 1:
        return f"{head} ({len(triggers)} coalesced)"
    return head


def _summarize_plans(plans: Sequence[SymbolPlan]) -> str:
    if len(plans) == 1:
        plan = plans[0]
        wt = f" {plan.approved_weight * 100:.1f}%" if plan.approved_weight is not None else ""
        stp = f" · stop ${plan.stop_price:.2f}" if plan.stop_price is not None else ""
        return f"{plan.stance.value}{wt}{stp}"
    items = ", ".join(f"{_short(p.symbol)} {p.stance.value}" for p in plans[:3])
    suffix = ", …" if len(plans) > 3 else ""
    return f"{len(plans)} plans ({items}{suffix})"


def _summarize_fills(fills: Sequence[Fill], slippage_bps: float | None) -> str:
    grouped: dict[tuple[str, OrderSide], tuple[int, float]] = {}
    for fill in fills:
        key = (fill.symbol, fill.side)
        prev_qty, prev_notional = grouped.get(key, (0, 0.0))
        grouped[key] = (prev_qty + fill.qty, prev_notional + fill.qty * fill.price)
    slip = f" · {slippage_bps:+.1f} bps" if slippage_bps is not None else ""
    if len(grouped) == 1:
        (_, side), (qty, notional) = next(iter(grouped.items()))
        avg_px = notional / qty if qty > 0 else fills[-1].price
        return f"{side.value} {qty} filled @ ${avg_px:.2f}{slip}"
    parts = [
        f"{side.value} {qty} {_short(sym)} @ ${notional / qty:.2f}"
        for (sym, side), (qty, notional) in list(grouped.items())[:2]
        if qty > 0
    ]
    extra = f" (+{len(grouped) - 2} more)" if len(grouped) > 2 else ""
    return f"{', '.join(parts)}{extra}{slip}"


def _summarize_execution(
    orders: Sequence[Order],
    fills: Sequence[Fill],
    plans: Sequence[SymbolPlan],
    slippage_bps: float | None,
) -> str:
    if fills:
        return _summarize_fills(fills, slippage_bps)
    if orders:
        order = orders[0]
        px = f" @ ${order.limit_price:.2f}" if order.limit_price is not None else ""
        return f"{order.side.value} {order.qty} {order.status.value}{px}"
    if plans and all(p.stance is PlanStance.KEEP for p in plans):
        stop = next((p.stop_price for p in plans if p.stop_price is not None), None)
        return f"0 orders · stop armed @ ${stop:.2f}" if stop is not None else "0 orders · KEEP"
    if plans:
        return "0 orders placed"
    return "Order linkage unavailable; see working orders and execution events"


def _plan_diff(plan: SymbolPlan, prev: SymbolPlan | None) -> ExecutionPlanDiff:
    return ExecutionPlanDiff(
        symbol=_short(plan.symbol),
        plan_id=plan.plan_id,
        prev_stance=prev.stance.value if prev is not None else None,
        stance=plan.stance.value,
        prev_weight=(
            round(prev.approved_weight * 100, 1)
            if prev is not None and prev.approved_weight is not None
            else None
        ),
        requested_weight=(
            round(plan.requested_weight * 100, 1) if plan.requested_weight is not None else None
        ),
        approved_weight=(
            round(plan.approved_weight * 100, 1) if plan.approved_weight is not None else None
        ),
        prev_stop=prev.stop_price if prev is not None else None,
        stop=plan.stop_price,
        tp=plan.take_profit_price,
        adjustments=plan.adjustments,
    )


def _is_guardrail_adjustment(adjustment: str) -> bool:
    """Return True when an adjustment is a risk clamp/tightening rather than carry-forward."""
    return not adjustment.startswith("carried forward ")


def _agent_execution(
    run: AgentRunRecord,
    *,
    triggers: Sequence[PendingTrigger],
    linked_plans: Sequence[SymbolPlan],
    prev_by_plan_id: Mapping[int, SymbolPlan | None],
    orders_by_plan_id: Mapping[int, Sequence[Order]],
    fills_by_plan_id: Mapping[int, Sequence[Fill]],
    order_by_id: Mapping[str, Order],
) -> tuple[datetime, ExecutionRecord]:
    linked_orders = [o for p in linked_plans for o in orders_by_plan_id.get(p.plan_id, ())]
    linked_fills = [f for p in linked_plans for f in fills_by_plan_id.get(p.plan_id, ())]
    slippage = _fills_slippage_bps(linked_fills, order_by_id)

    classified = [_classify_rejection(err) for err in run.rejected_errors]
    vetoes = [label for label, is_veto in classified if is_veto]
    unrecognized_errors = sum(1 for _, is_veto in classified if not is_veto)
    all_adjustments = [adj for p in linked_plans for adj in p.adjustments]
    guardrail_adjustments = [adj for adj in all_adjustments if _is_guardrail_adjustment(adj)]

    n1 = (
        _summarize_triggers(triggers)
        if triggers
        else f"{run.role} run #{run.run_id}"
        if run.run_id is not None
        else f"{run.role} run"
    )
    n2 = (
        _summarize_plans(linked_plans)
        if linked_plans
        else f"{run.accepted_count} accepted submissions"
    )
    if vetoes or guardrail_adjustments:
        n3 = "; ".join([*guardrail_adjustments[:2], *vetoes[:2]])
    elif unrecognized_errors > 0:
        n3 = f"{len(run.rejected_errors)} recorded errors"
    elif linked_plans:
        n3 = "PASS"
    else:
        n3 = "0 recorded errors"
    n4 = _summarize_execution(linked_orders, linked_fills, linked_plans, slippage)

    has_clamp = bool(guardrail_adjustments)
    has_veto = bool(vetoes)
    has_target_exit = any(p.stance in (PlanStance.TARGET, PlanStance.EXIT) for p in linked_plans)
    has_keep = any(p.stance is PlanStance.KEEP for p in linked_plans)
    is_noop = (
        run.role == "decision"
        and run.completed
        and run.accepted_count == 0
        and not linked_plans
        and not run.rejected_errors
        and not run.timed_out
    )

    tags: list[Literal["target_exit", "keep", "clamped_blocked", "l0_screen", "noop"]] = []
    if has_target_exit:
        tags.append("target_exit")
    if has_keep:
        tags.append("keep")
    if has_clamp or has_veto:
        tags.append("clamped_blocked")
    if is_noop:
        tags.append("noop")

    pill_tone: Literal["emerald", "amber", "crimson"]
    if run.timed_out:
        pill_text, pill_tone = "Timed out", "amber"
    elif has_veto:
        pill_text, pill_tone = "VETOED", "crimson"
    elif has_clamp:
        pill_text, pill_tone = "CLAMPED", "amber"
    elif linked_fills:
        sides = {fill.side for fill in linked_fills}
        pill_text = f"FILLED · {linked_fills[-1].side.value}" if len(sides) == 1 else "FILLED"
        pill_tone = "emerald"
    elif linked_orders:
        pill_text, pill_tone = "CONVERGING", "amber"
    elif has_target_exit:
        pill_text, pill_tone = linked_plans[0].stance.value, "amber"
    elif has_keep:
        pill_text, pill_tone = "KEEP · 0 CHURN", "emerald"
    elif not run.completed:
        pill_text, pill_tone = "Interrupted", "amber"
    elif is_noop:
        pill_text, pill_tone = "NO-OP", "emerald"
    else:
        pill_text = "Recorded"
        pill_tone = "amber" if run.rejected_errors else "emerald"

    if linked_plans:
        thesis = linked_plans[0].thesis
        invalidation = linked_plans[0].invalidation
    elif not run.completed:
        thesis = "Run interrupted before completion."
        invalidation = ""
    elif is_noop:
        thesis = "Routine check — no plan changes proposed."
        invalidation = ""
    else:
        thesis = "Recorded run summary; no plan revisions submitted."
        invalidation = ""

    sym_text = (
        ", ".join(_short(s) for s in run.symbols)
        if run.symbols
        else ", ".join(_short(p.symbol) for p in linked_plans[:3])
    )
    headline = (
        f"{n4}"
        if linked_fills or linked_orders
        else vetoes[0]
        if vetoes
        else guardrail_adjustments[0]
        if guardrail_adjustments
        else n2
        if linked_plans or run.accepted_count > 0
        else "Interrupted"
        if not run.completed
        else "No plan changes"
        if is_noop
        else n3
    )

    return run.started_at, ExecutionRecord(
        id=f"run-{run.run_id}"
        if run.run_id is not None
        else f"run-{int(run.started_at.timestamp())}",
        time=run.started_at.astimezone(NEW_YORK).strftime("%b %d %H:%M:%S"),
        lane="L1" if run.lane == 1 else "L2",
        sym=sym_text,
        tags=tuple(tags),
        pill_text=pill_text,
        pill_tone=pill_tone,
        n1=n1,
        n2=n2,
        n3=n3,
        n4=n4,
        thesis=thesis,
        invalidation=invalidation,
        headline=headline,
        is_noop=is_noop,
        model=run.model,
        slippage_bps=slippage,
        plan_diffs=tuple(_plan_diff(p, prev_by_plan_id.get(p.plan_id)) for p in linked_plans),
        stats=f"{run.duration_s:.1f}s · {run.num_turns if run.num_turns is not None else '—'} turns"
        + (f" · {run.credits:g} credits" if run.credits is not None else " · credits unavailable"),
        mcp=_parse_mcp_calls(run.tool_calls_json),
    )


def _l0_plan_execution(
    plan: SymbolPlan,
    *,
    prev: SymbolPlan | None,
    orders: Sequence[Order],
    fills: Sequence[Fill],
    order_by_id: Mapping[str, Order],
) -> tuple[datetime, ExecutionRecord]:
    slip = _fills_slippage_bps(fills, order_by_id)
    pill_tone: Literal["emerald", "amber", "crimson"]
    if plan.reason.startswith("Lane 0 stop_loss"):
        pill_text, pill_tone, trigger_lbl = "STOP EXIT", "crimson", "Lane 0 virtual stop triggered"
    elif plan.reason.startswith("Lane 0 take_profit"):
        pill_text, pill_tone, trigger_lbl = "TP EXIT", "emerald", "Lane 0 take-profit triggered"
    elif plan.reason == HALT_EXIT_REASON:
        pill_text, pill_tone, trigger_lbl = "HALT FLATTEN", "crimson", "Portfolio HALTED flatten"
    elif "overnight gate" in plan.reason:
        pill_text, pill_tone, trigger_lbl = "O/N GATE", "amber", "Pre-close overnight gate"
    else:
        pill_text, pill_tone, trigger_lbl = "L0 EXIT", "amber", "Lane 0 core plan"

    n4 = _summarize_execution(orders, fills, [plan], slip)
    return plan.updated_at, ExecutionRecord(
        id=f"l0-plan-{plan.plan_id}",
        kind="l0_exit",
        time=plan.updated_at.astimezone(NEW_YORK).strftime("%b %d %H:%M:%S"),
        lane="L0",
        sym=_short(plan.symbol),
        tags=("target_exit", "l0_screen"),
        pill_text=pill_text,
        pill_tone=pill_tone,
        n1=trigger_lbl,
        n2=f"{plan.stance.value} 0.0% · {plan.urgency.value}",
        n3="AUTO (Lane 0 deterministic)",
        n4=n4,
        thesis=plan.thesis,
        invalidation=plan.invalidation,
        headline=f"{trigger_lbl} · {n4}",
        slippage_bps=slip,
        plan_diffs=(_plan_diff(plan, prev),),
        stats="0 credits · deterministic",
    )


def _screen_execution(
    rev: WatchlistRevision, screen: ScreenRecord | None
) -> tuple[datetime, ExecutionRecord]:
    short_syms = ", ".join(_short(s) for s in rev.symbols[:4])
    if len(rev.symbols) > 4:
        short_syms = f"{short_syms}, …"
    n1 = (
        f"{screen.phase.upper()} SCREEN ({screen.universe_count} scanned)"
        if screen is not None
        else "SHORTLIST SCREEN"
    )
    thesis = rev.entries[0].thesis if rev.entries else "Shortlist rotation committed to whiteboard."
    return rev.updated_at, ExecutionRecord(
        id=f"screen-{rev.revision_id}",
        kind="screen",
        time=rev.updated_at.astimezone(NEW_YORK).strftime("%b %d %H:%M:%S"),
        lane="L1",
        sym=short_syms or "WATCHLIST",
        tags=("l0_screen",),
        pill_text=f"SCREEN · {len(rev.symbols)} ARMED",
        pill_tone="emerald",
        n1=n1,
        n2=f"{len(rev.symbols)} watchlist slots armed",
        n3="PASS (liquidity & sector filters)",
        n4=short_syms or "Empty watchlist",
        thesis=thesis,
        headline=f"{n1} → {short_syms or '0 symbols'}",
        stats=f"{len(screen.candidates)} ranked" if screen is not None else "Watchlist revision",
    )


def _risk_transition_execution(rt: RiskTransition) -> tuple[datetime, ExecutionRecord]:
    tone: Literal["emerald", "amber", "crimson"] = (
        "crimson"
        if rt.mode is PortfolioRiskMode.HALTED
        else "amber"
        if rt.mode is PortfolioRiskMode.DEFENSIVE
        else "emerald"
    )
    dd_pct = (rt.equity / rt.session_peak_equity - 1) * 100 if rt.session_peak_equity > 0 else 0.0
    day_pct = (rt.equity / rt.day_start_equity - 1) * 100 if rt.day_start_equity > 0 else 0.0
    return rt.at, ExecutionRecord(
        id=f"risk-{int(rt.at.timestamp() * 1_000_000)}-{rt.mode.value}",
        kind="risk_transition",
        time=rt.at.astimezone(NEW_YORK).strftime("%b %d %H:%M:%S"),
        lane="L0",
        sym="PORTFOLIO",
        tags=("clamped_blocked", "l0_screen"),
        pill_text=f"{rt.previous_mode.value if rt.previous_mode else 'NONE'} → {rt.mode.value}",
        pill_tone=tone,
        n1=f"Risk state check ({rt.reason})",
        n2=f"Mode → {rt.mode.value}",
        n3=f"Day {day_pct:+.2f}% · DD {dd_pct:.2f}%",
        n4="Order gates updated in Lane 0",
        thesis=f"Portfolio risk mode transitioned to {rt.mode.value} on {rt.reason}.",
        headline=f"Risk circuit: {rt.mode.value} ({rt.reason})",
        stats="0 credits · deterministic",
    )


def _executions(
    state: DashboardState,
    *,
    prev_by_plan_id: Mapping[int, SymbolPlan | None],
    plans_by_run_id: Mapping[int, Sequence[SymbolPlan]],
    orders_by_plan_id: Mapping[int, Sequence[Order]],
    fills_by_plan_id: Mapping[int, Sequence[Fill]],
    order_by_id: Mapping[str, Order],
) -> tuple[ExecutionRecord, ...]:
    items: list[tuple[datetime, ExecutionRecord]] = []
    for run in state.agent_runs:
        triggers = state.consumed_triggers.get(run.run_id, ()) if run.run_id is not None else ()
        linked = plans_by_run_id.get(run.run_id, ()) if run.run_id is not None else ()
        items.append(
            _agent_execution(
                run,
                triggers=triggers,
                linked_plans=linked,
                prev_by_plan_id=prev_by_plan_id,
                orders_by_plan_id=orders_by_plan_id,
                fills_by_plan_id=fills_by_plan_id,
                order_by_id=order_by_id,
            )
        )
    for plan in state.plan_history:
        if plan.originating_run_id is None:
            items.append(
                _l0_plan_execution(
                    plan,
                    prev=prev_by_plan_id.get(plan.plan_id),
                    orders=orders_by_plan_id.get(plan.plan_id, ()),
                    fills=fills_by_plan_id.get(plan.plan_id, ()),
                    order_by_id=order_by_id,
                )
            )
    screen_by_id = {s.screen_id: s for s in state.screens}
    for rev in state.watchlist_revisions:
        if rev.source == "screen":
            items.append(
                _screen_execution(rev, screen_by_id.get(rev.screen_id) if rev.screen_id else None)
            )
    for rt in state.risk_transitions:
        if rt.previous_mode is not None and rt.previous_mode != rt.mode:
            items.append(_risk_transition_execution(rt))
    items.sort(key=lambda pair: pair[0], reverse=True)
    return tuple(record for _, record in items[:100])


def _discipline_metrics(
    state: DashboardState,
    *,
    at: datetime,
    covered: int,
    held_count: int,
    order_by_id: Mapping[str, Order],
) -> DisciplineMetrics:
    if state.session_summary is not None:
        summary = state.session_summary
        clamps = sum(
            1
            for adjs in summary.plan_adjustments
            if any(_is_guardrail_adjustment(adj) for adj in adjs)
        )
        vetoes = sum(1 for err in summary.rejected_errors if _classify_rejection(err)[1])
        return DisciplineMetrics(
            stops_covered=covered,
            held_count=held_count,
            guardrails_fired=clamps + vetoes,
            clamps_count=clamps,
            vetoes_count=vetoes,
            zero_churn_keeps=summary.keeps,
            avg_slippage_bps=summary.avg_slippage_bps,
            session_credits=round(summary.credits, 4) if summary.credits is not None else None,
            session_runs=summary.runs,
            pending_triggers=len(state.triggers),
        )
    session_date = at.astimezone(NEW_YORK).date()
    session_runs = [
        r for r in state.agent_runs if r.started_at.astimezone(NEW_YORK).date() == session_date
    ]
    session_plans = [
        p
        for p in state.plan_history
        if p.updated_at.astimezone(NEW_YORK).date() == session_date
        and p.originating_run_id is not None
    ]
    clamps = sum(
        1 for p in session_plans if any(_is_guardrail_adjustment(adj) for adj in p.adjustments)
    )
    vetoes = sum(
        1 for r in session_runs for err in r.rejected_errors if _classify_rejection(err)[1]
    )
    keeps = sum(1 for p in session_plans if p.stance is PlanStance.KEEP)
    session_fills = [f for f in state.fills if f.ts.astimezone(NEW_YORK).date() == session_date]
    credits = [r.credits for r in session_runs if r.credits is not None]
    return DisciplineMetrics(
        stops_covered=covered,
        held_count=held_count,
        guardrails_fired=clamps + vetoes,
        clamps_count=clamps,
        vetoes_count=vetoes,
        zero_churn_keeps=keeps,
        avg_slippage_bps=_fills_slippage_bps(session_fills, order_by_id),
        session_credits=round(sum(credits), 4) if credits else None,
        session_runs=len(session_runs),
        pending_triggers=len(state.triggers),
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
    series5d = _chart(history, state.fills)
    series1d = _chart(today, state.fills)

    chronological_plans = sorted(state.plan_history, key=lambda p: p.plan_id)
    prev_by_plan_id: dict[int, SymbolPlan | None] = {}
    last_by_sym: dict[str, SymbolPlan] = {}
    plans_by_run_id: dict[int, list[SymbolPlan]] = {}
    for plan in chronological_plans:
        prev_by_plan_id[plan.plan_id] = last_by_sym.get(plan.symbol)
        last_by_sym[plan.symbol] = plan
        if plan.originating_run_id is not None:
            plans_by_run_id.setdefault(plan.originating_run_id, []).append(plan)

    orders_by_plan_id: dict[int, list[Order]] = {}
    fills_by_plan_id: dict[int, list[Fill]] = {}
    open_order_by_symbol: dict[str, Order] = {}
    for order in state.orders:
        if order.status in _OPEN and order.symbol not in open_order_by_symbol:
            open_order_by_symbol[order.symbol] = order
        if parsed := parse_order_ref(order.ref):
            orders_by_plan_id.setdefault(parsed[0], []).append(order)
    for fill in state.fills:
        if parsed := parse_order_ref(fill.ref):
            fills_by_plan_id.setdefault(parsed[0], []).append(fill)
    order_by_id = {o.order_id: o for o in state.orders}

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
            "alpha_text": _alpha_text(series1d),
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
            "discipline": _discipline_metrics(
                state,
                at=at,
                covered=covered,
                held_count=len(held),
                order_by_id=order_by_id,
            ),
            "plans": tuple(
                _plan_item(
                    s,
                    plans.get(s),
                    positions.get(s),
                    quotes.get(s),
                    equity,
                    state.sparkline_bars.get(s, ()),
                    open_order_by_symbol.get(s),
                )
                for s in symbols
            ),
            "regime": tuple(
                RegimeQuote(
                    sym=_short(q.symbol),
                    price=f"{q.last_price:.2f}",
                    pct=f"{(q.last_price / q.prev_close - 1) * 100:+.2f}%"
                    if q.prev_close > 0
                    else "Unavailable",
                    up=q.last_price >= q.prev_close,
                    pts=state.sparkline_bars.get(q.symbol, ()),
                )
                for q in state.quotes
                if q.symbol in DEFAULT_REGIME_SYMBOLS
            ),
            "series5d": series5d,
            "series1d": series1d,
            "executions": _executions(
                state,
                prev_by_plan_id=prev_by_plan_id,
                plans_by_run_id=plans_by_run_id,
                orders_by_plan_id=orders_by_plan_id,
                fills_by_plan_id=fills_by_plan_id,
                order_by_id=order_by_id,
            ),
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
