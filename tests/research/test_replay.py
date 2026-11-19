"""Exercise fixed-watchlist replay with a controlled, synthetic session."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from drover.core.models import AgentRunRecord, BarInterval, DecisionTurn, OrderSide, PlanStance
from drover.research.replay import (
    ReplayBroker,
    ReplayDecision,
    ReplayError,
    ReplayFrame,
    ReplaySession,
    run_replay,
)

SYMBOL = "US.NVDA"
SESSION_OPEN = datetime(2026, 11, 16, 14, 30, tzinfo=UTC)
SESSION_CLOSE = datetime(2026, 11, 16, 21, tzinfo=UTC)


@pytest.fixture
def session() -> ReplaySession:
    path = Path(__file__).parent / "fixtures" / "fixed_watchlist_replay.json"
    return ReplaySession.model_validate_json(path.read_bytes())


async def test_replay_matches_across_runs(session: ReplaySession) -> None:
    first = await run_replay(session)
    second = await run_replay(session)
    assert first == second

    [target, stop] = first.plan_revisions
    assert (target.symbol, target.stance, target.stop_price, target.updated_at) == (
        SYMBOL,
        PlanStance.TARGET,
        140,
        datetime(2026, 11, 16, 14, 45, 6, tzinfo=UTC),
    )
    assert target.approved_weight is not None and target.approved_weight > 0
    assert target.originating_run_id is not None
    assert (stop.stance, stop.approved_weight, stop.originating_run_id, stop.updated_at) == (
        PlanStance.EXIT,
        0,
        None,
        datetime(2026, 11, 16, 20, 44, 55, tzinfo=UTC),
    )

    entry, exit_order = first.order_intents
    assert (entry.symbol, entry.side, entry.ref) == (SYMBOL, OrderSide.BUY, "plan-1:1")
    assert entry.qty > 100
    assert (exit_order.symbol, exit_order.side, exit_order.ref, exit_order.qty) == (
        SYMBOL,
        OrderSide.SELL,
        "plan-2:1",
        100,
    )
    assert [(fill.ref, fill.qty) for fill in first.fills] == [
        (entry.ref, 100),
        (exit_order.ref, 100),
    ]

    report = first.report
    assert report is not None
    assert (report.window_start, report.window_end) == (SESSION_OPEN, SESSION_CLOSE)
    assert (report.orders_placed, report.ordered_qty, report.filled_qty) == (
        2,
        entry.qty + 100,
        200,
    )
    assert report.stop_exits == 1
    assert report.start_equity == pytest.approx(session.starting_cash)
    assert report.end_equity == pytest.approx(session.starting_cash - 270)
    assert report.agent_runs == 5
    assert report.agent_credits == pytest.approx(0.2)
    [attribution] = report.symbols
    assert (attribution.symbol, attribution.bought_qty, attribution.sold_qty) == (SYMBOL, 100, 100)
    assert attribution.end_qty == 0
    assert attribution.realized_pnl == pytest.approx(-270)


async def test_bar_revision_waits_for_frame(session: ReplaySession) -> None:
    original_frame = session.frames[2]
    [original_bar] = original_frame.bars
    [original_quote] = original_frame.quotes
    corrected_at = original_frame.at + timedelta(minutes=5)
    corrected_bar = original_bar.model_copy(update={"close": 142.1, "volume": 110_000})
    later_quote = original_quote.model_copy(update={"last_price": 142.1, "ts": corrected_at})
    correction_frame = ReplayFrame(at=corrected_at, bars=(corrected_bar,), quotes=(later_quote,))
    now = session.frames[0].at
    broker = ReplayBroker(session.starting_cash, lambda: now)
    broker.apply_market_data(session.frames[0])
    assert await broker.get_bars(SYMBOL, BarInterval.M15, 10) == []
    assert await broker.get_quotes((SYMBOL,)) == list(session.frames[0].quotes)

    forming_bar = original_bar.model_copy(update={"close": 142, "volume": 90_000})
    now = original_bar.end - timedelta(seconds=1)
    broker.apply_market_data(ReplayFrame(at=now, bars=(forming_bar,)))
    assert await broker.get_bars(SYMBOL, BarInterval.M15, 10) == [forming_bar]

    now = original_bar.end
    broker.apply_market_data(ReplayFrame(at=now))
    assert await broker.get_bars(SYMBOL, BarInterval.M15, 10) == []

    now = original_frame.at
    broker.apply_market_data(original_frame)
    assert await broker.get_bars(SYMBOL, BarInterval.M15, 10) == [original_bar]
    assert await broker.get_quotes((SYMBOL,)) == [original_quote]

    now += timedelta(minutes=1)
    broker.apply_market_data(ReplayFrame(at=now))
    assert await broker.get_bars(SYMBOL, BarInterval.M15, 10) == [original_bar]
    assert await broker.get_quotes((SYMBOL,)) == []
    with pytest.raises(ReplayError, match="out of order"):
        broker.apply_market_data(correction_frame)
    day = session.session_date
    observed = await broker.get_history_bars(SYMBOL, BarInterval.M15, start=day, end=day)
    assert observed == [original_bar]

    now = corrected_at
    broker.apply_market_data(correction_frame)
    assert await broker.get_bars(SYMBOL, BarInterval.M15, 10) == [corrected_bar]
    assert await broker.get_quotes((SYMBOL,)) == [later_quote]


async def test_late_bar_drives_core(session: ReplaySession) -> None:
    start, opened, entry, *rest = session.frames
    empty_poll = ReplayFrame(at=entry.at - timedelta(seconds=1))
    delayed = session.model_copy(update={"frames": (start, opened, empty_poll, entry, *rest)})

    result = await run_replay(delayed)

    assert result.plan_revisions[0].updated_at == entry.at
    assert result.order_intents[0].side is OrderSide.BUY


async def test_overnight_marks_closing_equity(session: ReplaySession) -> None:
    start, opened, entry, fill_frame, stop_frame, review, _, close = session.frames
    [quote] = stop_frame.quotes
    [decision] = review.decisions
    [proposal] = decision.plans
    keep = proposal.model_copy(update={"stance": PlanStance.KEEP, "hold_overnight": True})
    review = review.model_copy(
        update={
            "quotes": (quote.model_copy(update={"last_price": 150, "ts": review.at}),),
            "decisions": (decision.model_copy(update={"plans": (keep,)}),),
        }
    )
    close = close.model_copy(
        update={"quotes": (quote.model_copy(update={"last_price": 150, "ts": close.at}),)}
    )

    result = await run_replay(
        session.model_copy(update={"frames": (start, opened, entry, fill_frame, review, close)})
    )

    report = result.report
    assert report is not None
    assert report.end_equity == pytest.approx(session.starting_cash + 780)
    [attribution] = report.symbols
    assert (attribution.end_qty, attribution.unrealized_pnl) == (100, pytest.approx(780))


async def test_missing_decision_fails(session: ReplaySession) -> None:
    start, opened, entry, *rest = session.frames
    missing = entry.model_copy(update={"decisions": ()})
    with pytest.raises(ReplayError, match="missing recorded decision for SYMBOL_EVAL"):
        await run_replay(session.model_copy(update={"frames": (start, opened, missing, *rest)}))


async def test_captured_timeout_skips_plans(session: ReplaySession) -> None:
    start, opened, entry, *_ = session.frames
    [proposal] = entry.decisions
    recorded = AgentRunRecord(
        lane=2,
        role="decision",
        symbols=proposal.symbols,
        prompt="",
        accepted_count=0,
        duration_s=30.0,
        timed_out=True,
        started_at=entry.at - timedelta(seconds=30),
        decision_turn=DecisionTurn(
            label=proposal.label,
            available_at=entry.at,
            outcome="timed_out",
            submissions=proposal.plans,
        ),
    )
    timed_out = ReplayDecision.from_run(recorded)
    assert timed_out.started_at == recorded.started_at
    with pytest.raises(ValidationError, match="unavailable"):
        ReplayFrame(at=entry.at - timedelta(microseconds=1), decisions=(timed_out,))
    replayed_entry = entry.model_copy(update={"decisions": (timed_out,)})
    tape = session.model_copy(update={"frames": (start, opened, replayed_entry)})

    result = await run_replay(tape)

    assert timed_out.plans == proposal.plans and timed_out.plans
    assert result.plan_revisions == result.order_intents == ()


async def test_refuses_turn_spanning_frames(session: ReplaySession) -> None:
    """The turn started before the open frame but its output is in the entry frame."""
    start, opened, entry, *rest = session.frames
    [decision] = entry.decisions
    early_start = decision.model_copy(update={"started_at": opened.at})
    spanning = entry.model_copy(update={"decisions": (early_start,)})

    with pytest.raises(ReplayError, match=r"SYMBOL_EVAL for US\.NVDA started at .* span frames"):
        await run_replay(session.model_copy(update={"frames": (start, opened, spanning, *rest)}))


def test_rejects_start_after_output() -> None:
    with pytest.raises(ValidationError, match="starts after its output is available"):
        ReplayDecision(
            label="SYMBOL_EVAL",
            symbols=(SYMBOL,),
            started_at=SESSION_OPEN + timedelta(seconds=1),
            available_at=SESSION_OPEN,
        )


async def test_unused_decision_fails(session: ReplaySession) -> None:
    start, opened, entry, *rest = session.frames
    early = opened.model_copy(update={"decisions": entry.decisions})
    with pytest.raises(ReplayError, match="unused recorded decision SYMBOL_EVAL"):
        await run_replay(session.model_copy(update={"frames": (start, early, entry, *rest)}))


async def test_mismatched_decision_fails(session: ReplaySession) -> None:
    start, opened, entry, *rest = session.frames
    [edit] = entry.decisions
    mismatch = edit.model_copy(update={"label": "PORTFOLIO_REVIEW:PRE_CLOSE"})
    failed = entry.model_copy(update={"decisions": (mismatch,)})
    with pytest.raises(ReplayError, match="core requested SYMBOL_EVAL"):
        await run_replay(session.model_copy(update={"frames": (start, opened, failed, *rest)}))


async def test_mismatched_symbols_fail(session: ReplaySession) -> None:
    start, opened, entry, *rest = session.frames
    [decision] = entry.decisions
    mismatch = decision.model_copy(update={"symbols": ("US.AAPL",)})
    failed = entry.model_copy(update={"decisions": (mismatch,)})

    with pytest.raises(ReplayError, match=r"core evaluated \[\('US.NVDA',\)\]"):
        await run_replay(session.model_copy(update={"frames": (start, opened, failed, *rest)}))


async def test_missing_fill_order_fails(session: ReplaySession) -> None:
    start, opened, entry, fill_frame, *rest = session.frames
    [fill] = fill_frame.fills
    missing_order = fill.model_copy(update={"ref": "plan-99:1"})
    failed = fill_frame.model_copy(update={"fills": (missing_order,)})
    with pytest.raises(ReplayError, match="plan-99:1"):
        await run_replay(
            session.model_copy(update={"frames": (start, opened, entry, failed, *rest)})
        )


def test_rejects_unordered_frames(session: ReplaySession) -> None:
    start, opened, *rest = session.frames
    with pytest.raises(ValidationError, match="strictly increasing"):
        ReplaySession.model_validate(
            {**session.model_dump(), "frames": (start, start, opened, *rest)}
        )


def test_requires_aware_timestamps() -> None:
    with pytest.raises(ValidationError, match="timezone"):
        ReplayFrame.model_validate({"at": "2026-11-16T14:00:00"})


def test_rejects_future_quote(session: ReplaySession) -> None:
    opening_frame = session.frames[1]
    with pytest.raises(ValidationError, match="quote needs a source time at or before"):
        ReplayFrame(at=opening_frame.at, quotes=session.frames[2].quotes)


def test_rejects_nonfinite_quote(session: ReplaySession) -> None:
    startup = session.frames[0]
    [quote] = startup.quotes
    broken = quote.model_copy(update={"last_price": float("nan")})
    with pytest.raises(ValidationError, match="quote prices must be finite"):
        ReplayFrame(at=startup.at, quotes=(broken,))


def test_rejects_untracked_market_data(session: ReplaySession) -> None:
    start, opened, entry, *rest = session.frames
    [bar] = entry.bars
    untracked = entry.model_copy(update={"bars": (bar.model_copy(update={"symbol": "US.AAPL"}),)})
    with pytest.raises(ValidationError, match=r"market data has untracked symbols: US\.AAPL"):
        ReplaySession.model_validate(
            {**session.model_dump(), "frames": (start, opened, untracked, *rest)}
        )
