"""Exercise fixed-watchlist replay with a controlled, synthetic session."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from drover.core.models import (
    AgentRunRecord,
    Bar,
    BarInterval,
    DecisionTurn,
    OrderRequest,
    OrderSide,
    OrderStatus,
    PlanStance,
    Position,
    Quote,
)
from drover.core.store import StateStore
from drover.research import replay
from drover.research.replay import (
    ReplayBroker,
    ReplayDecision,
    ReplayError,
    ReplayFill,
    ReplayFrame,
    ReplayNewsTrigger,
    ReplayPosition,
    ReplaySession,
    run_replay,
)
from drover.risk.config import DEFAULT_RISK_CONFIG, LEGACY_V1_RISK_CONFIG
from tests.research.replay_observer import observe_before_frames

SYMBOL = "US.NVDA"
SESSION_OPEN = datetime(2026, 11, 16, 14, 30, tzinfo=UTC)
SESSION_CLOSE = datetime(2026, 11, 16, 21, tzinfo=UTC)


@pytest.fixture
def session() -> ReplaySession:
    path = Path(__file__).parent / "fixtures" / "fixed_watchlist_replay.json"
    return ReplaySession.model_validate_json(path.read_bytes())


@pytest.fixture
def stored_runs(monkeypatch: pytest.MonkeyPatch) -> list[AgentRunRecord]:
    """The agent runs, oldest first, that the replay's store held when it closed."""
    runs: list[AgentRunRecord] = []

    class RecordingStore(StateStore):
        def close(self) -> None:
            runs.extend(reversed(self.agent_runs(limit=-1)))
            super().close()

    monkeypatch.setattr(replay, "StateStore", RecordingStore)
    return runs


def _revalidated(session: ReplaySession, frames: tuple[ReplayFrame, ...]) -> ReplaySession:
    return ReplaySession.model_validate({**session.model_dump(), "frames": frames})


def _spanning(session: ReplaySession) -> tuple[ReplaySession, ReplayFrame, ReplayFrame]:
    """The entry turn starts at the entry frame, sees a quote frame, and delivers after it."""
    start, opened, entry, *rest = session.frames
    [quote] = entry.quotes
    [decision] = entry.decisions
    between_at = entry.at + timedelta(seconds=2)
    between = ReplayFrame(at=between_at, quotes=(quote.model_copy(update={"ts": between_at}),))
    output = ReplayFrame(
        at=entry.at + timedelta(seconds=4),
        decisions=(decision.model_copy(update={"started_at": entry.at}),),
    )
    started = entry.model_copy(update={"decisions": ()})
    frames = (start, opened, started, between, output, *rest)
    return _revalidated(session, frames), started, output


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
    day = session.session_date

    async def history() -> list[Bar]:
        return await broker.get_history_bars(SYMBOL, BarInterval.M15, start=day, end=day)

    assert await broker.get_bars(SYMBOL, BarInterval.M15, 10) == []
    assert await history() == []
    assert await broker.get_quotes((SYMBOL,)) == list(session.frames[0].quotes)

    forming_bar = original_bar.model_copy(update={"close": 142, "volume": 90_000})
    now = original_bar.end - timedelta(seconds=1)
    broker.apply_market_data(ReplayFrame(at=now, bars=(forming_bar,)))
    assert await broker.get_bars(SYMBOL, BarInterval.M15, 10) == [forming_bar]
    assert await history() == []  # History never serves forming bars.

    now = original_bar.end
    assert await broker.get_bars(SYMBOL, BarInterval.M15, 10) == []
    assert await history() == []

    now = original_frame.at - timedelta(microseconds=1)
    assert now > original_bar.end
    broker.apply_market_data(ReplayFrame(at=now))
    with pytest.raises(ReplayError, match="out of order"):
        broker.apply_market_data(original_frame)
    assert await broker.get_bars(SYMBOL, BarInterval.M15, 10) == []
    assert await history() == []

    now = original_frame.at
    broker.apply_market_data(original_frame)
    assert await broker.get_bars(SYMBOL, BarInterval.M15, 10) == [original_bar]
    assert await history() == [original_bar]
    assert await broker.get_quotes((SYMBOL,)) == [original_quote]

    now += timedelta(minutes=1)
    broker.apply_market_data(ReplayFrame(at=now))
    assert await broker.get_bars(SYMBOL, BarInterval.M15, 10) == [original_bar]
    assert await broker.get_quotes((SYMBOL,)) == []
    with pytest.raises(ReplayError, match="out of order"):
        broker.apply_market_data(correction_frame)
    assert await history() == [original_bar]

    now = corrected_at
    broker.apply_market_data(correction_frame)
    assert await broker.get_bars(SYMBOL, BarInterval.M15, 10) == [corrected_bar]
    assert await history() == [corrected_bar]
    assert await broker.get_quotes((SYMBOL,)) == [later_quote]

    # A close actually received at its end is eligible for history immediately.
    now = original_bar.end + timedelta(minutes=15)
    on_time_close = original_bar.model_copy(update={"end": now})
    broker.apply_market_data(ReplayFrame(at=now, bars=(on_time_close,)))
    assert await history() == [corrected_bar, on_time_close]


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
    # Without the entry turn the core never places the order the next frame's fill names.
    with pytest.raises(ReplayError, match="no earlier order with ref plan-1:1"):
        await run_replay(session.model_copy(update={"frames": (start, opened, missing, *rest)}))


async def test_captured_timeout_skips_plans(session: ReplaySession) -> None:
    start, opened, entry, *_ = session.frames
    [proposal] = entry.decisions
    output_at = entry.at + timedelta(seconds=30)
    recorded = AgentRunRecord(
        lane=2,
        role="decision",
        symbols=proposal.symbols,
        prompt="",
        accepted_count=0,
        duration_s=30.0,
        timed_out=True,
        started_at=entry.at,
        decision_turn=DecisionTurn(
            label=proposal.label,
            available_at=output_at,
            outcome="timed_out",
            submissions=proposal.plans,
        ),
    )
    timed_out = ReplayDecision.from_run(recorded)
    assert timed_out.started_at == recorded.started_at
    with pytest.raises(ValidationError, match="unavailable"):
        ReplayFrame(at=output_at - timedelta(microseconds=1), decisions=(timed_out,))
    started = entry.model_copy(update={"decisions": ()})
    output = ReplayFrame(at=output_at, decisions=(timed_out,))
    tape = _revalidated(session, (start, opened, started, output))

    result = await run_replay(tape)

    assert timed_out.plans == proposal.plans and timed_out.plans
    assert result.plan_revisions == result.order_intents == ()


async def test_turn_spans_frames(
    session: ReplaySession, stored_runs: list[AgentRunRecord], monkeypatch: pytest.MonkeyPatch
) -> None:
    spanning, started, output = _spanning(session)
    snapshots = observe_before_frames(
        monkeypatch, (output.at,), lambda store: (store.plan(SYMBOL), store.orders())
    )

    result = await run_replay(spanning)

    assert snapshots[output.at] == (None, [])
    entry_run = stored_runs[0]
    assert entry_run.decision_turn is not None
    assert (entry_run.started_at, entry_run.decision_turn.available_at) == (started.at, output.at)
    assert result.plan_revisions[0].updated_at == output.at
    assert result.order_intents[0].side is OrderSide.BUY


async def test_order_waits_for_output(session: ReplaySession) -> None:
    """Fills apply before the frame's delivery, so the entry order cannot exist yet."""
    spanning, _, output = _spanning(session)
    [fill] = next(frame for frame in spanning.frames if frame.fills).fills
    frames = tuple(
        frame.model_copy(update={"fills": (fill,)}) if frame.at == output.at else frame
        for frame in spanning.frames
    )

    with pytest.raises(ReplayError, match=f"no earlier order with ref {fill.ref} for the fill"):
        await run_replay(_revalidated(session, frames))


async def test_spanning_replay_repeats(session: ReplaySession) -> None:
    spanning, *_ = _spanning(session)

    first = await run_replay(spanning)
    second = await run_replay(spanning)

    assert first.model_dump_json() == second.model_dump_json()


async def test_stop_supersedes_inflight_turn(
    session: ReplaySession, stored_runs: list[AgentRunRecord]
) -> None:
    """Lane 0 exits at the stop while the fill's turn runs; its TARGET then arrives late."""
    start, opened, entry, fill_frame, stop_frame, *_ = session.frames
    [target] = entry.decisions[0].plans
    [fill_decision] = fill_frame.decisions
    [stop_quote] = stop_frame.quotes
    crossed_at = fill_frame.at + timedelta(seconds=5)
    crossed = ReplayFrame(at=crossed_at, quotes=(stop_quote.model_copy(update={"ts": crossed_at}),))
    late = fill_decision.model_copy(update={"started_at": fill_frame.at, "plans": (target,)})
    output = ReplayFrame(at=crossed_at + timedelta(seconds=5), decisions=(late,))
    frames = (
        start,
        opened,
        entry,
        fill_frame.model_copy(update={"decisions": ()}),
        crossed,
        output,
    )

    result = await run_replay(_revalidated(session, frames))

    assert [(intent.side, intent.ref) for intent in result.order_intents] == [
        (OrderSide.BUY, "plan-1:1"),
        (OrderSide.SELL, "plan-2:1"),
    ]
    stop_exit = result.plan_revisions[-1]
    assert (stop_exit.stance, stop_exit.originating_run_id) == (PlanStance.EXIT, None)
    superseded = stored_runs[-1]
    assert (superseded.started_at, superseded.accepted_count) == (fill_frame.at, 0)
    assert f"{SYMBOL}: superseded by Lane 0 update during agent run" in superseded.rejected_errors


async def test_start_without_work_fails(session: ReplaySession) -> None:
    start, opened, entry, *rest = session.frames
    idle = ReplayFrame(at=opened.at + timedelta(minutes=1))
    [decision] = entry.decisions
    early = decision.model_copy(update={"started_at": idle.at})
    frames = (start, opened, idle, entry.model_copy(update={"decisions": (early,)}), *rest)

    with pytest.raises(
        ReplayError, match=r"SYMBOL_EVAL for US\.NVDA at .*: the core had no work for the"
    ):
        await run_replay(_revalidated(session, frames))


def _unframed_start(frames: tuple[ReplayFrame, ...]) -> tuple[ReplayFrame, ...]:
    start, opened, entry, *rest = frames
    [decision] = entry.decisions
    early = decision.model_copy(update={"started_at": entry.at - timedelta(seconds=1)})
    return (start, opened, entry.model_copy(update={"decisions": (early,)}), *rest)


def _overlapping_turns(frames: tuple[ReplayFrame, ...]) -> tuple[ReplayFrame, ...]:
    """The fill's turn starts at the open, before the entry turn delivers."""
    start, opened, entry, fill_frame, *rest = frames
    [decision] = fill_frame.decisions
    overlapping = decision.model_copy(update={"started_at": opened.at})
    return (
        start,
        opened,
        entry,
        fill_frame.model_copy(update={"decisions": (overlapping,)}),
        *rest,
    )


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_unframed_start, r"SYMBOL_EVAL for US\.NVDA starts at .*, which has no frame"),
        (_overlapping_turns, "recorded turns must not overlap"),
    ],
)
def test_rejects_unreplayable_turns(
    session: ReplaySession,
    edit: Callable[[tuple[ReplayFrame, ...]], tuple[ReplayFrame, ...]],
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        _revalidated(session, edit(session.frames))


def test_rejects_start_after_output() -> None:
    with pytest.raises(ValidationError, match="starts after its output is available"):
        ReplayDecision(
            label="SYMBOL_EVAL",
            symbols=(SYMBOL,),
            started_at=SESSION_OPEN + timedelta(seconds=1),
            available_at=SESSION_OPEN,
        )
    with pytest.raises(
        ValidationError, match=r"interrupted decision .* cannot have an available_at"
    ):
        ReplayDecision(
            label="SYMBOL_EVAL",
            symbols=(SYMBOL,),
            started_at=SESSION_OPEN,
            available_at=SESSION_OPEN,
            outcome="interrupted",
        )


def test_migrates_legacy_timed_out_field() -> None:
    legacy = ReplayDecision.model_validate(
        {"label": "SYMBOL_EVAL", "symbols": [SYMBOL], "timed_out": True}
    )
    assert legacy.outcome == "timed_out"
    assert "timed_out" not in legacy.model_dump()
    with pytest.raises(ValidationError, match="timed_out disagrees with outcome"):
        ReplayDecision.model_validate(
            {
                "label": "SYMBOL_EVAL",
                "symbols": [SYMBOL],
                "timed_out": True,
                "outcome": "returned",
            }
        )


@pytest.mark.parametrize(
    ("outcome", "available_at", "completed", "message"),
    [
        ("returned", SESSION_OPEN, False, "did not finish processing its proposals"),
        ("failed", SESSION_OPEN, False, "did not finish processing its proposals"),
    ],
)
def test_from_run_rejects_incomplete(
    outcome: Literal["returned", "timed_out", "failed", "interrupted"],
    available_at: datetime | None,
    completed: bool,
    message: str,
) -> None:
    record = AgentRunRecord(
        run_id=7,
        lane=2,
        role="decision",
        symbols=(SYMBOL,),
        prompt="",
        accepted_count=0,
        duration_s=1.0,
        started_at=SESSION_OPEN,
        completed=completed,
        decision_turn=DecisionTurn(
            label="SYMBOL_EVAL",
            available_at=available_at,
            outcome=outcome,
        ),
    )
    with pytest.raises(ReplayError, match=message):
        ReplayDecision.from_run(record)


async def test_replays_failed_turn_and_backoff(
    session: ReplaySession, stored_runs: list[AgentRunRecord]
) -> None:
    start, opened, entry, *_ = session.frames
    [proposal] = entry.decisions
    failed = ReplayDecision(
        label=proposal.label,
        symbols=proposal.symbols,
        started_at=entry.at,
        available_at=entry.at,
        outcome="failed",
    )
    failed_frame = entry.model_copy(update={"decisions": (failed,)})
    in_backoff = ReplayFrame(at=entry.at + timedelta(seconds=3))
    retry_at = entry.at + timedelta(seconds=5)
    retry = ReplayFrame(
        at=retry_at,
        decisions=(proposal.model_copy(update={"started_at": retry_at, "available_at": retry_at}),),
    )

    result = await run_replay(
        _revalidated(session, (start, opened, failed_frame, in_backoff, retry))
    )

    assert len(stored_runs) == 2
    assert (stored_runs[0].completed, stored_runs[0].accepted_count) == (True, 0)
    assert stored_runs[0].decision_turn is not None
    assert stored_runs[0].decision_turn.outcome == "failed"
    assert (stored_runs[1].started_at, stored_runs[1].accepted_count) == (retry_at, 1)
    assert result.plan_revisions[0].updated_at == retry_at
    assert result.order_intents[0].side is OrderSide.BUY


async def test_replays_interrupted_turn_and_retry(
    session: ReplaySession, stored_runs: list[AgentRunRecord]
) -> None:
    start, opened, entry, *_ = session.frames
    [proposal] = entry.decisions
    interrupted = ReplayDecision(
        label=proposal.label,
        symbols=proposal.symbols,
        plans=proposal.plans,
        started_at=entry.at,
        outcome="interrupted",
    )
    started = entry.model_copy(update={"decisions": ()})
    ended = ReplayFrame(at=entry.at + timedelta(seconds=2), decisions=(interrupted,))
    resumed_at = entry.at + timedelta(seconds=4)
    resumed = ReplayFrame(
        at=resumed_at,
        decisions=(
            proposal.model_copy(update={"started_at": resumed_at, "available_at": resumed_at}),
        ),
    )

    result = await run_replay(_revalidated(session, (start, opened, started, ended, resumed)))

    assert len(stored_runs) == 2
    first_turn = stored_runs[0].decision_turn
    assert first_turn is not None
    assert (
        stored_runs[0].completed,
        stored_runs[0].accepted_count,
        first_turn.outcome,
        first_turn.available_at,
        first_turn.submissions,
    ) == (False, 0, "interrupted", None, proposal.plans)
    assert (stored_runs[1].started_at, stored_runs[1].accepted_count) == (resumed_at, 1)
    assert result.plan_revisions[0].updated_at == resumed_at
    assert result.order_intents[0].side is OrderSide.BUY


async def test_replays_failed_pre_close_review(
    session: ReplaySession, stored_runs: list[AgentRunRecord]
) -> None:
    start, opened, entry, filled, _, pre_close, *_ = session.frames
    failed_review = ReplayDecision(
        label="PORTFOLIO_REVIEW:PRE_CLOSE",
        symbols=(SYMBOL,),
        started_at=pre_close.at,
        available_at=pre_close.at,
        outcome="failed",
    )
    [entry_quote] = entry.quotes
    pre_close_frame = pre_close.model_copy(
        update={
            "quotes": (entry_quote.model_copy(update={"ts": pre_close.at}),),
            "decisions": (failed_review,),
        }
    )

    result = await run_replay(
        _revalidated(session, (start, opened, entry, filled, pre_close_frame))
    )

    review_run = stored_runs[-1]
    assert review_run.lane == 1 and review_run.completed is True
    assert review_run.decision_turn is not None
    assert review_run.decision_turn.outcome == "failed"
    assert result.plan_revisions[-1].stance is PlanStance.EXIT
    assert result.order_intents[-1].side is OrderSide.SELL
    assert result.order_intents[-1].qty == 100


async def test_unused_decision_fails(session: ReplaySession) -> None:
    start, opened, entry, *rest = session.frames
    early = opened.model_copy(update={"decisions": entry.decisions})
    with pytest.raises(ReplayError, match="unused recorded decision SYMBOL_EVAL"):
        await run_replay(session.model_copy(update={"frames": (start, early, entry, *rest)}))


async def test_unused_cancel_rejection_fails(session: ReplaySession) -> None:
    """A recorded rejection the core never cancels for is a fixture error."""
    rejected = session.model_copy(update={"rejected_cancels": ("plan-99:1",)})
    with pytest.raises(ReplayError, match="unused recorded cancel rejection for plan-99:1"):
        await run_replay(rejected)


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


async def test_fill_and_order_status_wait_for_receipt(
    session: ReplaySession, monkeypatch: pytest.MonkeyPatch
) -> None:
    start, opened, entry, fill_frame, *_ = session.frames
    [recorded_fill] = fill_frame.fills
    check_at = fill_frame.at + timedelta(microseconds=1)
    tape = _revalidated(session, (start, opened, entry, fill_frame, ReplayFrame(at=check_at)))
    snapshots = observe_before_frames(
        monkeypatch, (fill_frame.at, check_at), lambda store: (store.orders(), store.fills())
    )

    result = await run_replay(tape)

    ([working], before_fills) = snapshots[fill_frame.at]
    assert working.ref == recorded_fill.ref
    assert (working.status, working.filled_qty) == (OrderStatus.SUBMITTED, 0)
    assert before_fills == []

    ([partial], [fill]) = snapshots[check_at]
    assert partial.order_id == working.order_id == fill.order_id
    assert (partial.status, partial.filled_qty) == (OrderStatus.PARTIALLY_FILLED, recorded_fill.qty)
    assert (fill.ref, fill.qty, fill.price, fill.ts) == (
        recorded_fill.ref,
        recorded_fill.qty,
        recorded_fill.price,
        fill_frame.at,
    )
    assert result.fills == (fill,)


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


def test_pre_open_quote_source_limit(session: ReplaySession) -> None:
    startup = session.frames[0]
    [quote] = startup.quotes
    at_open = quote.model_copy(update={"ts": SESSION_OPEN})

    frame = ReplayFrame(at=startup.at, quotes=(at_open,))
    assert frame.quotes[0].ts == SESSION_OPEN

    with pytest.raises(ValidationError, match="quote needs a source time at or before"):
        ReplayFrame(
            at=startup.at,
            quotes=(quote.model_copy(update={"ts": SESSION_OPEN + timedelta(seconds=1)}),),
        )
    with pytest.raises(ValidationError, match="timezone-aware"):
        ReplayFrame(
            at=startup.at, quotes=(quote.model_copy(update={"ts": quote.ts.replace(tzinfo=None)}),)
        )

    # Post-open and non-trading days still enforce source_time <= received_at.
    post_open = SESSION_OPEN + timedelta(minutes=1)
    weekend = datetime(2026, 11, 21, 14, 0, tzinfo=UTC)  # 09:00 ET on Saturday
    for at in (post_open, weekend):
        assert ReplayFrame(at=at, quotes=(quote.model_copy(update={"ts": at}),)).at == at
        with pytest.raises(ValidationError, match="quote needs a source time at or before"):
            ReplayFrame(at=at, quotes=(quote.model_copy(update={"ts": at + timedelta(seconds=1)}),))


async def test_pre_open_quote_waits_for_receipt(session: ReplaySession) -> None:
    """A pre-open quote stamped at the open is still never served before its receipt."""
    startup = session.frames[0]
    [quote] = startup.quotes
    earlier_at = SESSION_OPEN - timedelta(minutes=10)
    pre_open_at = SESSION_OPEN - timedelta(minutes=5)
    pre_open_quote = quote.model_copy(update={"ts": SESSION_OPEN, "last_price": 141.5})
    receipt = ReplayFrame(at=pre_open_at, quotes=(pre_open_quote,))

    clock = earlier_at
    broker = ReplayBroker(session.starting_cash, lambda: clock)
    broker.apply_market_data(ReplayFrame(at=earlier_at, quotes=(quote,)))
    assert await broker.get_quotes([SYMBOL]) == [quote]

    clock = pre_open_at - timedelta(microseconds=1)
    with pytest.raises(ReplayError, match="out of order"):
        broker.apply_market_data(receipt)
    assert await broker.get_quotes([SYMBOL]) == []

    clock = pre_open_at
    assert await broker.get_quotes([SYMBOL]) == []
    broker.apply_market_data(receipt)
    assert await broker.get_quotes([SYMBOL]) == [pre_open_quote]


def test_rejects_nonfinite_quote(session: ReplaySession) -> None:
    startup = session.frames[0]
    [quote] = startup.quotes
    broken = quote.model_copy(update={"last_price": float("nan")})
    with pytest.raises(ValidationError, match="quote prices must be finite"):
        ReplayFrame(at=startup.at, quotes=(broken,))


_HELD = {"symbol": SYMBOL, "qty": 100, "avg_cost": 141.0}


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"risk_config": {"kill_switch_path": "data/KILL"}}, "cannot set kill_switch_path"),
        ({"starting_positions": [{**_HELD, "qty": 0}]}, "must have a non-zero quantity"),
        ({"starting_positions": [_HELD, _HELD]}, "starting position symbols must be unique"),
        (
            {"starting_positions": [{**_HELD, "symbol": "US.AAPL"}]},
            r"startup frame is missing quotes for US\.AAPL",
        ),
        ({"initial_state_sha256": "abc"}, "String should match pattern"),
        ({"rejected_cancels": ("plan-1:1", "plan-1:1")}, "rejected cancel refs must be unique"),
        ({"rejected_cancels": ("",)}, "rejected cancel refs must be non-empty"),
    ],
)
def test_rejects_invalid_start(
    session: ReplaySession, update: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ReplaySession.model_validate({**session.model_dump(), **update})


async def test_starting_position_marks_equity(session: ReplaySession) -> None:
    """A carried-in position is reported at its cost and marked from the latest quote."""
    startup = session.frames[0]
    [quote] = startup.quotes
    held = ReplayPosition(symbol=SYMBOL, qty=100, avg_cost=130.0)
    broker = ReplayBroker(session.starting_cash, lambda: startup.at, positions=(held,))
    broker.apply_market_data(startup)

    [position] = await broker.get_positions()
    cash = await broker.get_cash()

    assert (position.qty, position.avg_cost) == (100, 130.0)
    assert position.market_value == pytest.approx(100 * quote.last_price)
    assert cash.total_assets == pytest.approx(session.starting_cash + 100 * quote.last_price)


async def test_closed_position_zero_row(session: ReplaySession) -> None:
    """A closed position stays as moomoo's zero row until a later fill reopens it."""
    startup = session.frames[0]
    [quote] = startup.quotes
    held = ReplayPosition(symbol=SYMBOL, qty=100, avg_cost=130.0)
    broker = ReplayBroker(session.starting_cash, lambda: startup.at, positions=(held,))
    broker.apply_market_data(startup)

    async def trade(side: OrderSide, ref: str) -> list[Position]:
        price = quote.last_price
        await broker.place_limit_order(
            OrderRequest(symbol=SYMBOL, side=side, qty=100, limit_price=price, ref=ref)
        )
        await broker.apply_fill(ReplayFill(ref=ref, qty=100, price=price), since=startup.at)
        return await broker.get_positions()

    flat = Position(symbol=SYMBOL, qty=0, avg_cost=0.0, market_value=0.0)
    assert await trade(OrderSide.SELL, "exit") == [flat]
    [reopened] = await trade(OrderSide.BUY, "reentry")
    assert (reopened.qty, reopened.avg_cost) == (100, quote.last_price)


def _news(at: datetime, symbol: str = SYMBOL) -> ReplayNewsTrigger:
    return ReplayNewsTrigger(symbol=symbol, ts=at, details={"count": 1, "headline": "Order win"})


@pytest.mark.parametrize(
    ("frame_index", "news", "message"),
    [
        (0, _news(SESSION_OPEN - timedelta(hours=1)), "the startup frame can only contain"),
        (1, _news(SESSION_OPEN + timedelta(seconds=1)), r"US\.NVDA news trigger at .* is after"),
        (1, _news(SESSION_OPEN, "US.AAPL"), r"market data has untracked symbols: US\.AAPL"),
    ],
)
def test_rejects_misplaced_news(
    session: ReplaySession, frame_index: int, news: ReplayNewsTrigger, message: str
) -> None:
    frames = list(session.frames)
    frames[frame_index] = frames[frame_index].model_copy(update={"news": (news,)})
    with pytest.raises(ValidationError, match=message):
        _revalidated(session, tuple(frames))


_STARTUP_AT = datetime(2026, 11, 16, 14, tzinfo=UTC)


@pytest.mark.parametrize(
    ("update", "frame_index", "message"),
    [
        ({"tick_at": _STARTUP_AT}, 0, "the startup frame cannot carry a tick start"),
        ({"tick_at": SESSION_OPEN}, 1, "has neither quotes nor bars, so it has no tick start"),
        (
            {"tick_at": SESSION_OPEN + timedelta(minutes=16)},
            2,
            "tick start .* is after the frame's receipt",
        ),
        # The previous frame has no quotes, so the tick must start after the startup's.
        (
            {"tick_at": _STARTUP_AT},
            2,
            "not after the previous tick's last receipt at 2026-11-16T14:00",
        ),
        (
            {"tick_at": SESSION_CLOSE - timedelta(minutes=16), "restart": True, "decisions": ()},
            4,
            "the restart or screen frame at .* cannot carry a tick start",
        ),
    ],
)
def test_rejects_misplaced_tick_start(
    session: ReplaySession, update: dict[str, object], frame_index: int, message: str
) -> None:
    frames = list(session.frames)
    frames[frame_index] = frames[frame_index].model_copy(update=update)
    with pytest.raises(ValidationError, match=message):
        _revalidated(session, tuple(frames))


_INSIDE = {"tick_open": True}
# A revision of the entry frame's bar, which a bar tick would deliver after it.
_REVISED_BAR = Bar(
    symbol=SYMBOL,
    interval=BarInterval.M15,
    end=SESSION_OPEN + timedelta(minutes=15),
    open=141,
    high=142.3,
    low=141,
    close=142.3,
    volume=100_000,
)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({3: {**_INSIDE, "restart": True}}, "inside a bar tick cannot be a restart"),
        (
            {3: {**_INSIDE, "tick_at": SESSION_OPEN + timedelta(minutes=15)}},
            "inside a bar tick cannot carry a tick start",
        ),
        ({2: _INSIDE}, "inside a bar tick can only carry quotes a screen primed"),
        ({0: {**_INSIDE, "quotes": ()}}, "the startup frame cannot be inside a bar tick"),
        # The next frame has quotes but no bars.
        ({3: _INSIDE}, "bar tick open at .* must be closed by the next frame, but the frame at"),
        ({7: _INSIDE}, "bar tick open at .* has no later frame to close it"),
        (
            {1: _INSIDE, 2: {"tick_at": SESSION_OPEN}},
            "bar tick received at .* starts at .*, not before its frame at",
        ),
        # The bars-only fill frame ends a bar tick, so the next tick starts after it.
        (
            {
                3: {"bars": (_REVISED_BAR,)},
                4: {"tick_at": _REVISED_BAR.end + timedelta(seconds=10)},
            },
            "not after the previous tick's last receipt at 2026-11-16T14:45:11",
        ),
    ],
)
def test_rejects_misplaced_bar_tick(
    session: ReplaySession, updates: dict[int, dict[str, object]], message: str
) -> None:
    frames = list(session.frames)
    for index, update in updates.items():
        frames[index] = frames[index].model_copy(update=update)
    with pytest.raises(ValidationError, match=message):
        _revalidated(session, tuple(frames))


def test_rejects_untracked_market_data(session: ReplaySession) -> None:
    start, opened, entry, *rest = session.frames
    [bar] = entry.bars
    untracked = entry.model_copy(update={"bars": (bar.model_copy(update={"symbol": "US.AAPL"}),)})
    with pytest.raises(ValidationError, match=r"market data has untracked symbols: US\.AAPL"):
        ReplaySession.model_validate(
            {**session.model_dump(), "frames": (start, opened, untracked, *rest)}
        )


async def test_legacy_v1_risk_config_ignores_entry_pace() -> None:
    """Old v1 fixtures without max_new_entries_per_window keep entry pacing disabled."""
    symbols = ("US.A", "US.B", "US.C", "US.D")

    def quotes_at(at: datetime) -> list[dict[str, object]]:
        return [
            Quote(
                symbol=sym,
                last_price=100.0,
                prev_close=100.0,
                open=100.0,
                high=100.0,
                low=100.0,
                volume=10_000,
                ts=at,
            ).model_dump()
            for sym in symbols
        ]

    bar_at = datetime(2026, 11, 16, 14, 45, tzinfo=UTC)
    frame_at = datetime(2026, 11, 16, 14, 45, 6, tzinfo=UTC)
    bars = [
        Bar(
            symbol=sym,
            interval=BarInterval.M15,
            end=bar_at,
            open=100.0,
            high=101.5,
            low=100.0,
            close=101.5,
            volume=100_000,
        ).model_dump()
        for sym in symbols
    ]
    decisions = [
        {
            "label": "SYMBOL_EVAL",
            "symbols": [sym],
            "credits": 0.04,
            "plans": [
                {
                    "symbol": sym,
                    "stance": "TARGET",
                    "target_weight": 0.05,
                    "urgency": "NORMAL",
                    "stop_price": 97.0,
                    "confidence": 0.8,
                    "thesis": "Breakout.",
                    "invalidation": "Below 97.",
                    "reason": "Open.",
                }
            ],
        }
        for sym in symbols
    ]
    base_payload: dict[str, object] = {
        "version": 1,
        "session_date": "2026-11-16",
        "watchlist": list(symbols),
        "frames": [
            {
                "at": "2026-11-16T14:00:00Z",
                "quotes": quotes_at(datetime(2026, 11, 16, 14, 0, tzinfo=UTC)),
            },
            {"at": "2026-11-16T14:30:00Z"},
            {
                "at": "2026-11-16T14:45:06Z",
                "quotes": quotes_at(frame_at),
                "bars": bars,
                "decisions": decisions,
            },
            {"at": "2026-11-16T21:00:00Z"},
        ],
    }

    omitted = ReplaySession.model_validate(base_payload)
    assert omitted.risk_config is None
    assert len((await run_replay(omitted)).plan_revisions) == 4

    pre_pace = ReplaySession.model_validate(
        {**base_payload, "risk_config": {"max_symbol_weight": 0.15}}
    )
    assert pre_pace.risk_config == LEGACY_V1_RISK_CONFIG
    assert pre_pace.risk_config is not None
    assert (
        pre_pace.risk_config.max_extended_day_gain_pct,
        pre_pace.risk_config.max_extended_intraday_gain_pct,
        pre_pace.risk_config.reentry_cooldown_minutes,
        pre_pace.risk_config.min_overnight_profit_pct,
        pre_pace.risk_config.min_stop_tighten_profit_pct,
    ) == (None, None, None, None, None)
    assert len((await run_replay(pre_pace)).plan_revisions) == 4

    paced = ReplaySession.model_validate(
        {**base_payload, "risk_config": DEFAULT_RISK_CONFIG.model_dump()}
    )
    assert len((await run_replay(paced)).plan_revisions) == 3

    small_cap_legacy = ReplaySession.model_validate(
        {**base_payload, "risk_config": {"max_symbol_weight": 0.02}}
    )
    assert small_cap_legacy.risk_config is not None
    assert small_cap_legacy.risk_config.max_symbol_weight == 0.02

    legacy_trigger = ReplaySession.model_validate(
        {**base_payload, "trigger_config": {"cooldown_s": 45.0}}
    )
    assert legacy_trigger.trigger_config is not None
    assert legacy_trigger.trigger_config.flat_bar_close_cooldown_s == 0.0
    assert legacy_trigger.trigger_config.flat_news_cooldown_s == 0.0
