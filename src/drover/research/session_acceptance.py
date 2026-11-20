"""Post-session operational evidence from Drover's recorded history."""

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime, time, timedelta

from drover.core.budget import BUDGET_ALERT_KIND
from drover.core.ingestion import DEFAULT_REGIME_SYMBOLS
from drover.core.market_calendar import NEW_YORK, Session
from drover.core.models import (
    AccountObservation,
    AgentRunRecord,
    Order,
    OrderEvent,
    OrderSide,
    OrderStatus,
    PendingTrigger,
    PlanStance,
    RiskTransition,
    SessionActivity,
    SessionReport,
    WatchlistRevision,
)
from drover.core.store import STATE_SCHEMA_VERSION, StateStore
from drover.execution.executor import parse_order_ref
from drover.research.attribution import summary_line
from drover.risk.config import RiskConfig
from drover.risk.freshness import InputFreshness

type Span = tuple[datetime, datetime]
type ReceiptGap = tuple[datetime, datetime, bool]  # start, end, missing baseline
_STEP = timedelta(microseconds=1)
_RISK_TRANSITION_SCHEMA = 11


def session_acceptance_report(store: StateStore, session: Session, config: RiskConfig) -> str:
    """Summarize one New York date from a consistent read-only database snapshot."""
    start = datetime.combine(session.day, time.min, tzinfo=NEW_YORK)
    end = min(start + timedelta(days=1), datetime.now(UTC))
    if end < session.open:
        raise ValueError(f"the {session.day} trading session has not started")
    market_end = min(session.close, end)
    with store.read_snapshot():
        version = store.schema_version
        if not 9 <= version <= STATE_SCHEMA_VERSION:
            raise ValueError(
                f"session acceptance supports state schema v9 to v{STATE_SCHEMA_VERSION}; "
                f"the database is v{version}"
            )
        activity = store.session_activity(start, end)
        risk_transitions = (
            store.risk_transitions(start, end) if version >= _RISK_TRANSITION_SCHEMA else None
        )
        attribution = store.session_report(session.day)
        observations = store.account_history(as_of=end - _STEP, since=start)
        tracking_observations = store.account_history(as_of=start - _STEP, limit=1) + observations
        history = store.watchlist_history()
        revisions = [r for r in history if start <= r.updated_at < end]
        previous_watchlist = next((r for r in reversed(history) if r.updated_at < start), None)
        tracking_revisions = [previous_watchlist, *revisions] if previous_watchlist else revisions
        orders = [o for o in store.orders() if o.created_at < end]
        order_events = store.order_events()
        quote_times: defaultdict[str, list[datetime]] = defaultdict(list)
        for received in store.quote_history(since=start, until=end):
            quote_times[received.quote.symbol].append(received.received_at)
        for times in quote_times.values():
            times.sort()
        review_triggers, reviews = store.pre_close_review_history(start, end)
        close_event = store.last_session_event("session_close")
        marker = close_event if close_event is not None and start <= close_event < end else None
        complete = [o for o in observations if o.complete]
        closing_lines = _close_lines(
            store, session, marker, attribution, complete, orders, order_events
        )

    account_times = [o.received_at for o in complete]
    lines = [
        f"Session acceptance | {session.day} New York",
        f"Regular session {_et(session.open)} to {_et(session.close)} ET",
    ]
    lines += _feed_lines(
        session,
        market_end,
        config,
        account_times,
        quote_times,
        tracking_revisions,
        tracking_observations,
    )
    lines += _order_lines(activity, orders, quote_times, account_times, config)
    lines += _risk_lines(risk_transitions, config)

    startups = [r.updated_at for r in revisions if r.source in ("fixed", "startup")]
    lines += [
        "",
        "Startup and recovery",
        "  Recorded startups (ET): " + (", ".join(map(_et, startups)) or "none"),
        f"  Additional startups after the first recorded today: {max(0, len(startups) - 1)}",
        "  Broker-to-local reconciliation: unverified; compare against the broker app.",
    ]
    lines += _review_lines(session, review_triggers, reviews, activity, config)

    lines += closing_lines
    return "\n".join(lines)


def _risk_lines(transitions: Sequence[RiskTransition] | None, config: RiskConfig) -> list[str]:
    lines = ["", "Portfolio risk transitions"]
    if transitions is None:
        return [*lines, "  Risk transition evidence unavailable in this database schema."]
    if not transitions:
        return [*lines, "  No risk transitions recorded for this date."]
    lines.append(
        f"  Limits from report config: defensive day loss {config.defensive_day_loss_pct:.2%}, "
        f"defensive drawdown {config.defensive_drawdown_pct:.2%}, "
        f"halted day loss {config.halted_day_loss_pct:.2%}."
    )
    for transition in transitions:
        previous = transition.previous_mode or "unrecorded"
        equity = transition.equity
        day_start = transition.day_start_equity
        peak = transition.session_peak_equity
        baseline = " (provisional)" if transition.day_start_provisional else ""
        day_loss = (day_start - equity) / day_start if day_start > 0 else 0.0
        drawdown = (peak - equity) / peak if peak > 0 else 0.0
        lines += [
            f"  Risk tick {_et(transition.at)} ET: {previous} -> {transition.mode} "
            f"({transition.reason}).",
            f"    Risk equity {equity:,.2f}, day start {day_start:,.2f}{baseline}, "
            f"session peak {peak:,.2f}, day loss {day_loss:.2%}, drawdown {drawdown:.2%}.",
            f"    Broker equity {transition.broker_equity:,.2f}, broker market value "
            f"{transition.broker_market_value:,.2f}, position market value "
            f"{transition.position_market_value:,.2f}.",
            f"    Full account receipt {_receipt_label(transition.account_received_at)}, "
            f"cash receipt {_receipt_label(transition.cash_received_at)}, "
            f"oldest held quote receipt {_receipt_label(transition.oldest_held_quote_at)}, "
            f"missing held quotes {transition.missing_held_quotes}.",
        ]
    return lines


def _receipt_label(at: datetime | None) -> str:
    if at is None:
        return "unavailable"
    return f"{at.astimezone(NEW_YORK).date()} {_et(at)} ET"


def _feed_lines(
    session: Session,
    market_end: datetime,
    config: RiskConfig,
    account_times: Sequence[datetime],
    quote_times: dict[str, list[datetime]],
    revisions: Sequence[WatchlistRevision],
    observations: Sequence[AccountObservation],
) -> list[str]:
    lines = [
        "",
        f"Feed coverage | receipt limits: {config.max_account_age_s:g}s account, "
        f"{config.max_quote_age_s:g}s quote",
    ]
    if market_end < session.close:
        lines.append(f"  Regular-session assessment through {_et(market_end)} ET.")
    account_gaps = _receipt_gaps(
        account_times, (session.open, market_end), config.max_account_age_s
    )
    lines += _gap_lines({gap: ["account"] for gap in account_gaps})

    quote_gaps: defaultdict[ReceiptGap, list[str]] = defaultdict(list)
    windows = _tracking_windows(revisions, observations, session.open, market_end)
    # run_core uses the default benchmarks. Keep missing benchmarks visible in the report.
    if market_end > session.open:
        for symbol in DEFAULT_REGIME_SYMBOLS:
            windows[symbol] = [(session.open, market_end)]
    for symbol, spans in sorted(windows.items()):
        for span in spans:
            for gap in _receipt_gaps(quote_times.get(symbol, []), span, config.max_quote_age_s):
                quote_gaps[gap].append(symbol)
    if not revisions or revisions[0].updated_at > session.open:
        lines.append("  No watchlist baseline at the open; tracked quote coverage is partial.")
    if market_end > session.open and not account_gaps:
        lines.append("  No recorded account gaps over limit.")
    if windows and not quote_gaps:
        lines.append("  No recorded quote gaps over limit for assessed symbols.")
    lines += _gap_lines(quote_gaps)
    return lines


def _close_lines(
    store: StateStore,
    session: Session,
    close_event: datetime | None,
    attribution: SessionReport | None,
    complete: Sequence[AccountObservation],
    orders: Sequence[Order],
    order_events: Sequence[OrderEvent],
) -> list[str]:
    lines = ["", "Close"]
    if close_event is not None:
        lines.append(f"  Close housekeeping marker: {_et(close_event)} ET.")
    else:
        lines.append("  No close housekeeping marker retained for this date.")
    if attribution is None:
        lines.append("  No attribution report for this date.")
    else:
        lines.append(f"  {summary_line(attribution)}")
    # The report and close marker use the tick timestamp from before the final account refresh.
    # Use the first full account observation at/after that timestamp when reconstructing state.
    close_at = attribution.window_end if attribution is not None else session.close
    close_at = max(close_at, close_event or session.close, session.close)
    closing = next((o for o in complete if o.received_at >= close_at), None)
    if closing is None:
        lines.append("  Closing account observation unavailable.")
    if complete:
        observation = closing or complete[-1]
        if closing is not None and attribution is None:
            lines.append("  First full account observation at/after the close cutoff.")
        elif closing is None:
            lines.append("  Showing the last recorded full account observation.")
        lines += _position_lines(store, observation, session)
        for event in store.execution_alerts_as_of(observation.received_at):
            if event.kind != BUDGET_ALERT_KIND:
                lines.append(
                    f"  Open alert at account observation: {event.kind} "
                    f"{event.symbol}: {event.detail}"
                )
        lines += _working_order_lines(orders, order_events, observation.received_at)
    return lines


def _review_lines(
    session: Session,
    triggers: Sequence[tuple[PendingTrigger, int | None]],
    reviews: Sequence[AgentRunRecord],
    activity: SessionActivity,
    config: RiskConfig,
) -> list[str]:
    lines = [
        "",
        f"Pre-close review | scheduled {_et(session.pre_close_start)} ET",
    ]
    linked = {run_id for _, run_id in triggers if run_id}
    recorded = {run.run_id for run in reviews}
    for trigger, run_id in triggers:
        status = (
            "skipped by core (no linked agent run)"
            if run_id == 0
            else "pending or interrupted before completion"
            if run_id is None
            else f"linked to agent run {run_id}"
            if run_id in recorded
            else f"linked agent run {run_id} unavailable"
        )
        lines.append(f"  Trigger {_et(trigger.ts)} ET: {status}.")
    if not triggers:
        lines.append("  No pre-close trigger recorded.")
    for review in reviews:
        outcome = review.decision_turn.outcome if review.decision_turn else "outcome unavailable"
        if review.timed_out:
            outcome = "timed_out"
        link = "linked" if review.run_id in linked else "unlinked"
        status = "completed" if review.completed else "incomplete"
        lines.append(
            f"  Run {review.run_id}, {_et(review.started_at)} ET: {outcome}, {status}, "
            f"{link}, {review.accepted_count} accepted."
        )
    spent = activity.agent_credits
    credit_line = f"  Recorded credits: {spent:.2f} across {activity.agent_runs} runs."
    if config.max_daily_credits is not None:
        remaining = max(0, config.max_daily_credits - spent)
        credit_line += f" Remaining against supplied cap: {remaining:.2f}."
    lines.append(credit_line)
    for event in activity.events:
        if event.kind == BUDGET_ALERT_KIND:
            lines.append(f"  {_et(event.at)} ET: {event.detail}.")
    return lines


def _et(at: datetime) -> str:
    return at.astimezone(NEW_YORK).strftime("%H:%M:%S.%f").rstrip("0").rstrip(".")


def _latest(times: Sequence[datetime], at: datetime) -> datetime | None:
    index = bisect_right(times, at)
    return times[index - 1] if index else None


def _receipt_gaps(times: Sequence[datetime], window: Span, age_s: float) -> list[ReceiptGap]:
    start, end = window
    if start >= end:
        return []
    first = bisect_right(times, start)
    last = bisect_right(times, end)
    gaps: list[ReceiptGap] = []
    previous = times[first - 1] if first else None
    for next_at in (*times[first:last], end):
        if previous is None:
            if next_at > start:
                gaps.append((start, next_at, True))
        elif (next_at - previous).total_seconds() > age_s:
            expiry = max(start, previous + timedelta(seconds=age_s))
            gaps.append((expiry, next_at, False))
        previous = next_at
    return gaps


def _gap_lines(gaps: dict[ReceiptGap, list[str]]) -> list[str]:
    return [
        f"  {_et(start)} to {_et(end)} ET ({(end - start).total_seconds():.1f}s): "
        f"{'no prior receipt' if missing else 'over age limit'} — {', '.join(symbols)}"
        for (start, end, missing), symbols in sorted(gaps.items())
    ]


def _tracking_windows(
    revisions: Sequence[WatchlistRevision],
    observations: Sequence[AccountObservation],
    start: datetime,
    end: datetime,
) -> dict[str, list[Span]]:
    """Track each symbol while it is watched or held, within regular hours."""
    changes = [(r.updated_at, "watch", set(r.symbols)) for r in revisions]
    previous_holdings: set[str] | None = None
    for observation in observations:
        held = {p.symbol for p in observation.positions if p.qty}
        if held != previous_holdings:
            changes.append((observation.received_at, "held", held))
            previous_holdings = held
    active: dict[str, set[str]] = {"watch": set(), "held": set()}
    windows: defaultdict[str, list[Span]] = defaultdict(list)
    cursor = start
    for at, source, symbols in sorted(changes, key=lambda change: change[0]):
        if at >= end:
            break
        _extend_windows(windows, active["watch"] | active["held"], cursor, at)
        active[source] = symbols
        cursor = max(cursor, at)
    _extend_windows(windows, active["watch"] | active["held"], cursor, end)
    return windows


def _extend_windows(
    windows: dict[str, list[Span]], symbols: set[str], start: datetime, end: datetime
) -> None:
    if end <= start:
        return
    for symbol in symbols:
        spans = windows[symbol]
        if spans and spans[-1][1] == start:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))


def _order_lines(
    activity: SessionActivity,
    orders: Sequence[Order],
    quote_times: dict[str, list[datetime]],
    account_times: Sequence[datetime],
    config: RiskConfig,
) -> list[str]:
    plan_orders = [o for o in activity.orders if parse_order_ref(o.ref) is not None]
    buys = [o for o in plan_orders if o.side is OrderSide.BUY]
    lines = [
        "",
        f"Orders | {len(buys)} recorded plan buys, {len(activity.fills)} fill records",
        "  Freshness uses recorded order creation times as a timing estimate.",
    ]
    flagged = 0
    for order in buys:
        account = _latest(account_times, order.created_at)
        quote = _latest(quote_times.get(order.symbol, []), order.created_at)
        freshness = InputFreshness(
            order.created_at,
            {order.symbol: quote} if quote is not None else {},
            account,
            config.max_quote_age_s,
            config.max_account_age_s,
        )
        problems = [freshness.account_stale_reason, freshness.quote_stale_reason(order.symbol)]
        reasons = ", ".join(reason for reason in problems if reason is not None)
        if reasons:
            flagged += 1
            lines.append(f"  {_et(order.created_at)} ET {order.symbol} {order.ref}: {reasons}.")
    lines.append(f"  Plan buys with stale or missing receipt evidence: {flagged}/{len(buys)}.")
    refs = {o.ref for o in plan_orders}
    counts = Counter(o.ref for o in orders if o.ref in refs)
    duplicates = [f"{ref} ({count} orders)" for ref, count in sorted(counts.items()) if count > 1]
    lines.append("  Duplicate recorded plan references: " + (", ".join(duplicates) or "none"))
    unknown = [e for e in activity.events if e.kind == "OUTCOME_UNKNOWN"]
    for event in unknown:
        lines.append(
            f"  {_et(event.at)} ET {event.symbol} {event.ref}: broker outcome unknown at submit."
        )
    return lines


def _position_lines(
    store: StateStore, observation: AccountObservation, session: Session
) -> list[str]:
    held = [p for p in observation.positions if p.qty]
    lines = [
        f"  Account observed {_et(observation.received_at)} ET: {len(held)} positions, "
        f"cash {observation.cash.cash:,.2f}."
    ]
    for position in held:
        approval = _overnight_approval(store, position.symbol, observation.received_at, session)
        lines.append(f"    {position.symbol} {position.qty:+d} shares — {approval}.")
    return lines


def _overnight_approval(store: StateStore, symbol: str, at: datetime, session: Session) -> str:
    revisions = store.plan_history(symbol, limit=1, as_of=at)
    if not revisions:
        return "no recorded approval for this close"
    plan = revisions[0]
    if (
        plan.overnight_session != session.day
        or plan.stance is PlanStance.EXIT
        or plan.stop_price is None
    ):
        return "no recorded approval for this close"
    quotes = store.quote_history(symbol, since=session.open, until=at + _STEP)
    received = max(quotes, key=lambda q: q.received_at, default=None)
    approval = f"approval dated {session.day}, stop {plan.stop_price:g}"
    if received is None:
        return f"{approval} (no session quote to check stop)"
    if plan.stop_price >= received.quote.last_price:
        return f"{approval} (invalid against last recorded price {received.quote.last_price:g})"
    return approval


def _working_order_lines(
    orders: Sequence[Order], events: Sequence[OrderEvent], at: datetime
) -> list[str]:
    statuses = {e.order_id: e.status for e in events if e.seen_at <= at}
    recorded_ids = {e.order_id for e in events}
    working: list[str] = []
    unknown: list[str] = []
    for order in orders:
        if order.created_at > at:
            continue
        status = statuses.get(order.order_id)
        if status is None and order.updated_at <= at and order.order_id not in recorded_ids:
            status = order.status
        if status in (OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED):
            working.append(f"{order.symbol} {order.ref}")
        elif status in (None, OrderStatus.UNKNOWN):
            unknown.append(f"{order.symbol} {order.ref}")
    return [
        "  Working orders at account observation: " + (", ".join(working) or "none recorded"),
        "  Orders with unavailable or unknown status at observation: "
        + (", ".join(unknown) or "none"),
    ]
