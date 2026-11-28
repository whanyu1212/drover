"""Export and replay discovery-mode sessions, restarts, news, tick starts and early ends."""

import json
import sqlite3
import subprocess
import sys
from collections.abc import Awaitable, Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from qoder_agent_sdk import SdkMcpTool

from drover.agent.runtime import AgentRole, AgentRun
from drover.broker.fake import FakeBroker
from drover.core.ingestion import IngestionConfig, Ingestor
from drover.core.market_calendar import NEW_YORK
from drover.core.models import (
    AgentRunRecord,
    Bar,
    BarInterval,
    Fill,
    PendingTrigger,
    Quote,
    SessionActivity,
    SymbolPlan,
    TriggerType,
    WatchlistRevision,
)
from drover.core.scheduler import DecisionRunner, DroverCore
from drover.core.store import StateStore
from drover.core.triggers import DEFAULT_TRIGGER_CONFIG, LEGACY_V1_TRIGGER_CONFIG
from drover.research import replay
from drover.research.export import export_database
from drover.research.replay import ReplayError, ReplayFrame, ReplayResult, ReplaySession, run_replay
from drover.risk.config import DEFAULT_RISK_CONFIG
from tests.core.discovery_session import (
    ADDED,
    ENTRY_AT,
    FILL_AT,
    PICK,
    PRIMED_BAR_CLOSE,
    RESTART_AT,
    SCREEN_AT,
    SHORTLIST_DURATION,
    ScreenOutcome,
    record_closed_drop,
    record_discovery_session,
)
from tests.core.fixed_session import (
    BREAK_AT,
    FIRST_BAR_CLOSE,
    HEADLINE,
    PRE_CLOSE,
    REBREAK_AT,
    SESSION_CLOSE,
    SESSION_OPEN,
    STARTING_CASH,
    SYMBOL,
    Clock,
    decision,
    paper_account,
    record_rebreak,
    record_session,
)
from tests.research.replay_observer import observe_before_frames

SESSION_DATE = SESSION_OPEN.date()
NEXT_DAY = timedelta(days=1)  # 17 Nov 2026 is a Tuesday.
SCREEN_OUTPUT = SCREEN_AT + SHORTLIST_DURATION
REPLAY_CLI = Path(__file__).parents[2] / "scripts" / "replay_session.py"
NEWS_AT = SESSION_OPEN + timedelta(hours=1)


MOVER = "US.AAPL"  # Sorts before SYMBOL, so a bar poll requests its bars first.


@dataclass(frozen=True)
class RunView:
    """What the replay's store held when the core recorded a Decision run."""

    symbols: tuple[str, ...]
    pending: list[PendingTrigger]
    mover_bars: list[Bar]


@dataclass
class ReplayedStore:
    """What the replay's store held when it closed, and at each Decision run."""

    watchlists: list[WatchlistRevision] = field(default_factory=list[WatchlistRevision])
    plans: list[SymbolPlan] = field(default_factory=list[SymbolPlan])
    runs: list[AgentRunRecord] = field(default_factory=list[AgentRunRecord])
    pending: list[PendingTrigger] = field(default_factory=list[PendingTrigger])
    added_bars: list[Bar] = field(default_factory=list[Bar])
    price_breaks: list[datetime] = field(default_factory=list[datetime])
    bar_triggers: list[tuple[TriggerType, datetime]] = field(
        default_factory=list[tuple[TriggerType, datetime]]
    )
    run_views: list[RunView] = field(default_factory=list[RunView])


def _price_breaks(store: StateStore) -> list[datetime]:
    return [trigger.ts for trigger, _ in store.trigger_history(TriggerType.PRICE_BREAK)]


def _bar_triggers(store: StateStore) -> list[tuple[TriggerType, datetime]]:
    return [
        (trigger.type, trigger.ts)
        for trigger_type in (TriggerType.BAR_CLOSE, TriggerType.VOL_SPIKE)
        for trigger, _ in store.trigger_history(trigger_type)
    ]


@pytest.fixture
def replayed(monkeypatch: pytest.MonkeyPatch) -> ReplayedStore:
    captured = ReplayedStore()

    class RecordingStore(StateStore):
        def record_agent_run(
            self, record: AgentRunRecord, *, consumed_trigger_ids: Sequence[int] = ()
        ) -> int:
            captured.run_views.append(
                RunView(
                    record.symbols,
                    self.pending_triggers(),
                    self.bars(MOVER, BarInterval.M15, 10),
                )
            )
            return super().record_agent_run(record, consumed_trigger_ids=consumed_trigger_ids)

        def close(self) -> None:
            captured.watchlists = self.watchlist_history()
            captured.plans = self.plans()
            captured.runs = list(reversed(self.agent_runs(limit=-1)))
            captured.pending = self.pending_triggers()
            captured.added_bars = self.bars(ADDED, BarInterval.M15, 10)
            captured.price_breaks = _price_breaks(self)
            captured.bar_triggers = _bar_triggers(self)
            super().close()

    monkeypatch.setattr(replay, "StateStore", RecordingStore)
    return captured


@dataclass(frozen=True)
class Recording:
    """A recorded session date, and the pre-session database it starts from, if any."""

    path: Path
    session_date: date
    pre_session: Path | None = None

    def export(self) -> ReplaySession:
        return export_database(self.path, self.session_date, initial_state=self.pre_session)

    async def replay(self, session: ReplaySession) -> ReplayResult:
        return await run_replay(session, initial_state=self.pre_session)

    def read[T](self, query: Callable[[StateStore], T]) -> T:
        with closing(StateStore(self.path, read_only=True)) as store:
            return query(store)

    def activity(self) -> SessionActivity:
        shift = self.session_date - SESSION_DATE
        return self.read(
            lambda store: store.session_activity(
                SESSION_OPEN + shift - timedelta(hours=1),
                SESSION_CLOSE + shift + timedelta(microseconds=1),
            )
        )


async def _record_discovery(tmp_path: Path, screen: ScreenOutcome = "replace") -> Recording:
    path = tmp_path / f"discovery-{screen}.db"
    await record_discovery_session(path, screen=screen)
    return Recording(path, SESSION_DATE)


@pytest.fixture
async def discovery(tmp_path: Path) -> Recording:
    return await _record_discovery(tmp_path)


@pytest.fixture
async def carried_discovery(tmp_path: Path) -> Recording:
    """Day one holds US.NVDA overnight; day two screens in discovery mode and restarts."""
    path = tmp_path / "paper.db"
    account = paper_account()
    await record_session(path, account=account, scenario="hold_overnight")
    pre_session = tmp_path / "pre-session.db"
    with closing(sqlite3.connect(path)) as db, closing(sqlite3.connect(pre_session)) as copy:
        db.backup(copy)
    await record_discovery_session(path, account=account, days_later=1, restart=True)
    return Recording(path, SESSION_DATE + NEXT_DAY, pre_session)


def _assert_reproduces(result: ReplayResult, recorded: SessionActivity) -> None:
    assert [intent.ref for intent in result.order_intents] == [
        order.ref for order in recorded.orders
    ]
    assert result.plan_revisions == recorded.plan_revisions


def _restamped(fills: Sequence[Fill], broker_at: datetime, seen_at: datetime) -> tuple[Fill, ...]:
    """The fills, with those the broker made at `broker_at` stamped when first seen.

    The broker fake stamps a fill when replay applies it, at the frame that first saw it.
    """
    assert any(fill.ts == broker_at for fill in fills)
    return tuple(
        fill.model_copy(update={"ts": seen_at}) if fill.ts == broker_at else fill for fill in fills
    )


def _trigger_lines(run: AgentRunRecord) -> list[str]:
    return [line for line in run.prompt.splitlines() if line.startswith("Triggers")]


def _screen_frame(session: ReplaySession) -> ReplayFrame:
    [frame] = [frame for frame in session.frames if frame.screens]
    return frame


def _restart_frame(session: ReplaySession) -> ReplayFrame:
    [frame] = [frame for frame in session.frames if frame.restart]
    return frame


async def test_screen_replaces_watchlist(discovery: Recording, replayed: ReplayedStore) -> None:
    """The core enters the symbol the screen added and drops the seed symbol's plan."""
    session = discovery.export()
    result = await discovery.replay(session)

    recorded = discovery.activity()
    assert (session.discovery, session.watchlist) == (True, (SYMBOL,))
    _assert_reproduces(result, recorded)
    assert [(intent.symbol, intent.ref) for intent in result.order_intents] == [
        (ADDED, "plan-2:1"),
        (ADDED, "plan-3:1"),
    ]
    assert result.fills == recorded.fills
    assert [(revision.source, revision.symbols) for revision in replayed.watchlists] == [
        ("startup", (SYMBOL,)),
        ("screen", (ADDED,)),
    ]
    assert result.plan_revisions[0].symbol == SYMBOL
    assert [plan.symbol for plan in replayed.plans] == [ADDED]
    assert discovery.read(lambda store: [plan.symbol for plan in store.plans()]) == [ADDED]
    recorded_report = discovery.read(lambda store: store.session_report(SESSION_DATE))
    assert recorded_report is not None and result.report is not None
    assert (result.report.agent_runs, result.report.agent_credits) == (
        recorded_report.agent_runs,
        pytest.approx(recorded_report.agent_credits),
    )


async def test_screen_results_wait_for_output(
    discovery: Recording, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = discovery.export()
    output = _screen_frame(session)
    [screen] = output.screens
    check_at = output.at + timedelta(microseconds=1)
    frames = (
        *[frame for frame in session.frames if frame.at <= output.at],
        ReplayFrame(at=check_at),
    )
    tape = ReplaySession.model_validate({**session.model_dump(), "frames": frames})

    def screen_state(store: StateStore) -> tuple[tuple[str, ...], list[Bar]]:
        # The seed universe is recorded in history, but has no committed shortlist rows yet.
        return store.watchlist_history()[-1].symbols, store.bars(ADDED, BarInterval.M15, 10)

    snapshots = observe_before_frames(monkeypatch, (output.at, check_at), screen_state)

    await discovery.replay(tape)

    assert screen.started_at < output.at
    assert snapshots[output.at] == ((SYMBOL,), [])
    assert screen.primed_bars
    symbols, bars = snapshots[check_at]
    assert symbols == (ADDED,)
    assert bars == sorted(screen.primed_bars, key=lambda bar: bar.end)


async def test_primed_bars_fire_nothing(discovery: Recording, replayed: ReplayedStore) -> None:
    """The screen's backfill reaches the store directly, never the core as bar closes."""
    session = discovery.export()
    frame = _screen_frame(session)
    [screen] = frame.screens

    await discovery.replay(session)

    assert (frame.at, {quote.symbol for quote in frame.quotes}, frame.bars) == (
        SCREEN_OUTPUT,
        {ADDED},
        (),
    )
    assert [bar.end for bar in screen.primed_bars] == [FIRST_BAR_CLOSE, PRIMED_BAR_CLOSE]
    recorded_runs = discovery.read(lambda store: list(reversed(store.agent_runs(limit=-1))))
    assert [(run.role, run.symbols, run.started_at) for run in replayed.runs] == [
        (run.role, run.symbols, run.started_at) for run in recorded_runs
    ]
    # A primed bar delivered as a close would add its trigger to the entry turn's prompt.
    assert [_trigger_lines(run) for run in replayed.runs] == [
        _trigger_lines(run) for run in recorded_runs
    ]
    assert replayed.pending == []


def test_primed_quotes_take_no_tick(discovery: Recording) -> None:
    """A tick in flight while the screen primes its quotes keeps its start for its own receipt."""
    tick_at = SCREEN_OUTPUT - timedelta(seconds=1)
    with closing(StateStore(discovery.path)) as store:
        store.add_trigger(
            PendingTrigger(type=TriggerType.PRICE_BREAK, symbol=SYMBOL, ts=tick_at, details={})
        )

    session = discovery.export()

    screen_frame = _screen_frame(session)
    tick_frame = next(frame for frame in session.frames if frame.at > screen_frame.at)
    assert (screen_frame.tick_at, tick_frame.tick_at) == (None, tick_at)
    assert tick_frame.quotes


async def test_empty_screen_keeps_watchlist(tmp_path: Path, replayed: ReplayedStore) -> None:
    recording = await _record_discovery(tmp_path, screen="keep")

    session = recording.export()
    result = await recording.replay(session)

    frame = _screen_frame(session)
    assert (frame.at, frame.screens[0].entries) == (SCREEN_OUTPUT, None)
    _assert_reproduces(result, recording.activity())
    assert {intent.symbol for intent in result.order_intents} == {SYMBOL}
    assert [(revision.source, revision.symbols) for revision in replayed.watchlists] == [
        ("startup", (SYMBOL,))
    ]
    assert [run.role for run in replayed.runs].count("shortlist") == 1


async def test_closed_dropped_symbol_ignored(tmp_path: Path) -> None:
    """A dropped symbol whose position closed earlier that day is not polled or evaluated."""
    path = tmp_path / "closed-drop.db"
    await record_closed_drop(path)
    recording = Recording(path, SESSION_DATE)

    result = await recording.replay(recording.export())

    recorded = recording.activity()
    _assert_reproduces(result, recorded)
    assert [intent.ref for intent in result.order_intents] == ["plan-1:1", "plan-2:1"]
    assert result.fills == recorded.fills
    assert not any(
        revision.symbol == SYMBOL and revision.updated_at > SCREEN_OUTPUT
        for revision in result.plan_revisions
    )
    assert any(
        revision.symbol == PICK and revision.updated_at > SCREEN_OUTPUT
        for revision in result.plan_revisions
    )


async def test_restart_rebuilds_fill(tmp_path: Path) -> None:
    """The entry fills while the core is down; the restarted core places only the exit."""
    path = tmp_path / "paper.db"
    await record_session(path, restart=True)
    recording = Recording(path, SESSION_DATE)

    session = recording.export()
    result = await recording.replay(session)

    fill_at = FIRST_BAR_CLOSE + timedelta(seconds=11)
    restart = _restart_frame(session)
    assert restart.at == fill_at + timedelta(seconds=5)
    assert [(fill.ref, fill.qty) for fill in restart.fills] == [("plan-1:1", 100)]
    recorded = recording.activity()
    _assert_reproduces(result, recorded)
    assert [intent.ref for intent in result.order_intents] == ["plan-1:1", "plan-2:1"]
    assert result.fills == _restamped(recorded.fills, fill_at, restart.at)


async def test_carried_discovery_restart(
    carried_discovery: Recording, replayed: ReplayedStore
) -> None:
    """A carried-in position, a screen and a restart replay from the pre-session database."""
    session = carried_discovery.export()
    result = await carried_discovery.replay(session)

    [held] = session.starting_positions
    assert (held.symbol, session.discovery) == (SYMBOL, True)
    assert _screen_frame(session).screens[0].symbols == (SYMBOL, ADDED)
    restart = _restart_frame(session)
    assert restart.at == RESTART_AT + NEXT_DAY
    recorded = carried_discovery.activity()
    _assert_reproduces(result, recorded)
    assert {intent.symbol for intent in result.order_intents} == {SYMBOL, ADDED}
    assert result.fills == _restamped(recorded.fills, FILL_AT + NEXT_DAY, restart.at)
    assert [
        revision.source
        for revision in replayed.watchlists
        if revision.updated_at >= SESSION_OPEN + NEXT_DAY
    ] == ["startup", "screen", "startup"]


async def test_restart_keeps_primed_bars(
    carried_discovery: Recording, replayed: ReplayedStore
) -> None:
    """The restart's rebuild reads the primed revision of a bar the broker already served."""
    session = carried_discovery.export()
    [screen] = _screen_frame(session).screens
    primed = screen.primed_bars[0].model_copy(update={"end": SESSION_OPEN + NEXT_DAY})
    earlier = primed.model_copy(update={"close": primed.close - 0.05})
    session = _edit_frame(
        session,
        session.frames[0].at,
        lambda frame: frame.model_copy(update={"bars": (*frame.bars, earlier)}),
    )
    reprimed = screen.model_copy(update={"primed_bars": (primed, *screen.primed_bars)})
    session = _edit_frame(
        session,
        SCREEN_OUTPUT + NEXT_DAY,
        lambda frame: frame.model_copy(update={"screens": (reprimed,)}),
    )
    session = ReplaySession.model_validate(session.model_dump())

    await carried_discovery.replay(session)

    assert replayed.added_bars[0] == primed


async def test_restart_replay_repeats(carried_discovery: Recording) -> None:
    session = carried_discovery.export()

    first = await carried_discovery.replay(session)
    second = await carried_discovery.replay(session)

    assert first.model_dump_json() == second.model_dump_json()


@pytest.fixture
async def news(tmp_path: Path) -> Recording:
    """A fixed-watchlist session in which a headline starts a Decision turn mid-session."""
    path = tmp_path / "news.db"
    await record_session(path, news_at=NEWS_AT)
    return Recording(path, SESSION_DATE)


def _news_lines(run: AgentRunRecord) -> list[str]:
    return [line for line in run.prompt.splitlines() if HEADLINE.title in line]


async def test_news_starts_turn(news: Recording, replayed: ReplayedStore) -> None:
    """Replay enqueues the recorded trigger, so the core runs the turn the headline started."""
    session = news.export()
    result = await news.replay(session)

    [frame] = [frame for frame in session.frames if frame.news]
    [trigger] = frame.news
    [decision] = frame.decisions
    assert (frame.at, trigger.ts, decision.started_at) == (NEWS_AT, NEWS_AT, NEWS_AT)
    assert trigger.details == {"count": 1, "headline": HEADLINE.title, "source": HEADLINE.source}
    _assert_reproduces(result, news.activity())
    assert result.fills == news.activity().fills
    recorded_runs = news.read(lambda store: list(reversed(store.agent_runs(limit=-1))))
    assert [_trigger_lines(run) for run in replayed.runs] == [
        _trigger_lines(run) for run in recorded_runs
    ]
    [news_run] = [run for run in replayed.runs if _news_lines(run)]
    [recorded_news_run] = [run for run in recorded_runs if _news_lines(run)]
    assert news_run.started_at == NEWS_AT
    assert _news_lines(news_run) == _news_lines(recorded_news_run)
    assert _trigger_lines(news_run) == ["Triggers (1): NEWS@Mon 16 Nov 10:30 ET {'count': 1}"]
    assert replayed.pending == []


async def test_news_waits_for_delivery_frame(
    news: Recording, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = news.export()
    [delivery] = [frame for frame in session.frames if frame.news]
    [recorded_trigger] = delivery.news
    check_at = delivery.at + timedelta(microseconds=1)
    frames = (
        *[frame for frame in session.frames if frame.at <= delivery.at],
        ReplayFrame(at=check_at),
    )
    tape = ReplaySession.model_validate({**session.model_dump(), "frames": frames})

    def news_state(
        store: StateStore,
    ) -> tuple[list[tuple[PendingTrigger, int | None]], list[AgentRunRecord]]:
        return store.trigger_history(TriggerType.NEWS), store.agent_runs(limit=-1)

    snapshots = observe_before_frames(monkeypatch, (delivery.at, check_at), news_state)

    await news.replay(tape)

    before_history, before_runs = snapshots[delivery.at]
    assert before_history == []  # No NEWS in the mailbox, pending or already consumed.
    assert before_runs and not any(_news_lines(run) for run in before_runs)

    [(trigger, consumer_id)], after_runs = snapshots[check_at]
    [consumer] = [run for run in after_runs if _news_lines(run)]
    assert (trigger.symbol, trigger.ts, trigger.details) == (
        recorded_trigger.symbol,
        recorded_trigger.ts,
        recorded_trigger.details,
    )
    assert consumer_id is not None and consumer_id == consumer.run_id
    assert consumer.started_at == delivery.at


async def test_missing_news_fails(news: Recording) -> None:
    session = _edit_frame(
        news.export(), NEWS_AT, lambda frame: frame.model_copy(update={"news": ()})
    )

    with pytest.raises(
        ReplayError, match=r"unused recorded decision SYMBOL_EVAL for US\.NVDA at .*: the core had"
    ):
        await news.replay(session)


async def test_window_ends_early(tmp_path: Path) -> None:
    """The turn that starts at the entry delivers after the window, so it is dropped."""
    path = tmp_path / "paper.db"
    await record_session(path, turn_duration=timedelta(seconds=3))
    exported = tmp_path / "window.json"
    entry_at = FIRST_BAR_CLOSE + timedelta(seconds=6)

    subprocess.run(
        [
            sys.executable,
            str(REPLAY_CLI),
            "export",
            str(path),
            SESSION_DATE.isoformat(),
            "--until",
            "09:45:07",
            "--output",
            str(exported),
        ],
        capture_output=True,
        check=True,
        timeout=60,
    )
    session = ReplaySession.model_validate_json(exported.read_bytes())
    result = await run_replay(session)

    whole = export_database(path, SESSION_DATE)
    assert any(
        decision.started_at == entry_at for frame in whole.frames for decision in frame.decisions
    )
    assert session.frames[-1].at == entry_at
    assert session.frames == tuple(
        frame for frame in whole.frames if frame.at <= entry_at + timedelta(seconds=1)
    )
    assert not any(frame.decisions for frame in session.frames)
    assert (result.report, result.order_intents) == (None, ())


@pytest.fixture
async def rebreak(tmp_path: Path) -> Recording:
    path = tmp_path / "rebreak.db"
    await record_rebreak(path)
    return Recording(path, SESSION_DATE)


async def test_tick_starts_keep_cooldown(rebreak: Recording, replayed: ReplayedStore) -> None:
    """The second break fires 0.01 s past the default cooldown by tick start, as it did live."""
    session = rebreak.export()
    result = await rebreak.replay(session)

    recorded_breaks = rebreak.read(_price_breaks)
    assert recorded_breaks == [BREAK_AT, REBREAK_AT]
    assert [(frame.tick_at, frame.at) for frame in session.frames if frame.tick_at] == [
        (BREAK_AT, BREAK_AT + timedelta(seconds=2)),
        (REBREAK_AT, REBREAK_AT + timedelta(seconds=0.3)),
    ]
    assert replayed.price_breaks == recorded_breaks
    _assert_reproduces(result, rebreak.activity())
    recorded_runs = rebreak.read(lambda store: list(reversed(store.agent_runs(limit=-1))))
    assert [(run.started_at, _trigger_lines(run)) for run in replayed.runs] == [
        (run.started_at, _trigger_lines(run)) for run in recorded_runs
    ]


async def test_frame_inside_tick(rebreak: Recording, replayed: ReplayedStore) -> None:
    """A frame between a tick's start and its receipt, like a turn's start, delays no poll."""
    session = rebreak.export()
    inside = ReplayFrame(at=REBREAK_AT + timedelta(seconds=0.1))
    frames = tuple(sorted((*session.frames, inside), key=lambda frame: frame.at))
    session = ReplaySession.model_validate(
        session.model_copy(update={"frames": frames}).model_dump()
    )

    await rebreak.replay(session)

    assert replayed.price_breaks == [BREAK_AT, REBREAK_AT]


async def test_receipts_delay_rebreak(rebreak: Recording, replayed: ReplayedStore) -> None:
    """By receipt time the second break is inside the cooldown, so it fires a frame late."""
    session = rebreak.export()
    first, second = [frame for frame in session.frames if frame.tick_at is not None]
    following = session.frames[session.frames.index(second) + 1]
    stripped = tuple(frame.model_copy(update={"tick_at": None}) for frame in session.frames)

    await rebreak.replay(session.model_copy(update={"frames": stripped}))

    assert replayed.price_breaks == [first.at, following.at]


async def test_legacy_v1_fixture_without_trigger_config_replays(
    tmp_path: Path, replayed: ReplayedStore
) -> None:
    """Fixtures recorded before trigger_config existed still replay under v1 trigger defaults."""
    path = tmp_path / "legacy-rebreak.db"
    legacy_rebreak_at = BREAK_AT + timedelta(seconds=45.01)
    await record_rebreak(
        path,
        trigger_config=LEGACY_V1_TRIGGER_CONFIG,
        bar_close=141.5,
        rearm_price=141.5,
        rebreak_at=legacy_rebreak_at,
    )
    exported = export_database(path, SESSION_DATE, trigger_config=LEGACY_V1_TRIGGER_CONFIG)
    payload = json.loads(exported.model_dump_json())
    payload.pop("trigger_config")
    legacy_session = ReplaySession.model_validate(payload)
    assert legacy_session.trigger_config is None

    await run_replay(legacy_session)
    assert replayed.price_breaks == [BREAK_AT, legacy_rebreak_at]

    with pytest.raises(ReplayError):
        await run_replay(
            legacy_session.model_copy(update={"trigger_config": DEFAULT_TRIGGER_CONFIG})
        )


BAR_TICK_AT = FIRST_BAR_CLOSE + timedelta(seconds=6)
BAR_REQUEST = timedelta(seconds=2)
MID_POLL_AT = BAR_TICK_AT + BAR_REQUEST + timedelta(seconds=1)
POLL_END = MID_POLL_AT + BAR_REQUEST


class SlowBars(FakeBroker):
    """A broker whose intraday bar requests each take `BAR_REQUEST` while `slow` is set.

    One second into the request for SYMBOL's bars, `mid_poll` runs once, as the agent worker
    runs beside a live bar poll.
    """

    def __init__(self, clock: Clock) -> None:
        super().__init__(cash=STARTING_CASH, clock=clock)
        self._slow_clock = clock
        self.slow = False
        self.mid_poll: Callable[[], Awaitable[None]] | None = None

    async def get_bars(self, symbol: str, interval: BarInterval, count: int) -> list[Bar]:
        if self.slow and interval is BarInterval.M15:
            if symbol == SYMBOL and self.mid_poll is not None:
                mid_poll, self.mid_poll = self.mid_poll, None
                self._slow_clock.now += timedelta(seconds=1)
                await mid_poll()
            self._slow_clock.now += BAR_REQUEST
        return await super().get_bars(symbol, interval, count)


def _bar(symbol: str, end: datetime, *, close: float = 141, volume: int = 1_000) -> Bar:
    return Bar(
        symbol=symbol,
        interval=BarInterval.M15,
        end=end,
        open=141,
        high=max(141, close),
        low=141,
        close=close,
        volume=volume,
    )


async def _no_plans(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
    return AgentRun(num_turns=1, credits=0.04)


def _two_symbol_core(
    store: StateStore, broker: FakeBroker, clock: Clock, runner: DecisionRunner
) -> DroverCore:
    """A fixed-watchlist core trading MOVER and SYMBOL.

    Quotes are polled at most every ten seconds, so those polled shortly before a bar tick
    are not due again during it.
    """
    return DroverCore.build(
        store=store,
        broker=broker,
        ingestor=Ingestor(
            broker,
            store,
            (MOVER, SYMBOL),
            IngestionConfig(quote_every_s=10, account_every_s=0, daily_backfill_bars=0),
            clock=clock,
            regime_symbols=(),
        ),
        decision_runner=runner,
        risk_config=DEFAULT_RISK_CONFIG,
        clock=clock,
        enable_discovery=False,
    )


def _quote_both(broker: FakeBroker, at: datetime) -> None:
    for symbol in (MOVER, SYMBOL):
        broker.set_quote(
            Quote(
                symbol=symbol,
                last_price=141,
                prev_close=141,
                open=141,
                high=141,
                low=141,
                volume=100_000,
                ts=at,
            )
        )


async def record_mid_poll_turn(path: Path) -> None:
    """Record a bar tick whose poll a `NEWS` turn for SYMBOL starts in, after MOVER's bars.

    MOVER's first bar spikes in volume. Live, its triggers are written once the poll ends,
    stamped with the tick's start, so the turn that starts mid-poll sees only the news, and
    MOVER's turn follows the poll.
    """
    clock = Clock(SESSION_OPEN - timedelta(minutes=30))
    broker = SlowBars(clock)
    previous_day = FIRST_BAR_CLOSE - timedelta(days=3)  # Friday 13 Nov 2026
    baseline = [_bar(MOVER, previous_day + timedelta(minutes=15 * n)) for n in range(6)]
    broker.set_bars(MOVER, BarInterval.M15, baseline)
    store = StateStore(path)
    core = _two_symbol_core(store, broker, clock, _no_plans)

    async def start_turn() -> None:
        store.add_trigger(
            PendingTrigger(type=TriggerType.NEWS, symbol=SYMBOL, ts=clock.now, details={})
        )
        assert await core.scheduler.step_once()

    def publish_bars() -> None:
        spike = _bar(MOVER, FIRST_BAR_CLOSE, close=143, volume=10_000)
        broker.set_bars(MOVER, BarInterval.M15, [*baseline, spike])
        broker.set_bars(SYMBOL, BarInterval.M15, [_bar(SYMBOL, FIRST_BAR_CLOSE)])
        broker.slow = True
        broker.mid_poll = start_turn

    try:
        _quote_both(broker, clock.now)
        await core.startup()
        for at, broker_event in (
            (SESSION_OPEN, lambda: _quote_both(broker, clock.now)),
            (FIRST_BAR_CLOSE + timedelta(seconds=2), lambda: _quote_both(broker, clock.now)),
            (BAR_TICK_AT, publish_bars),
            (POLL_END + timedelta(seconds=30), lambda: _quote_both(broker, clock.now)),
        ):
            clock.now = at
            broker_event()
            await core.step()
            broker.slow = False
    finally:
        store.close()


PRE_CLOSE_TICK_AT = PRE_CLOSE + timedelta(seconds=6)
REVIEW_AT = PRE_CLOSE_TICK_AT + BAR_REQUEST + timedelta(seconds=1)


async def record_mid_poll_review(path: Path) -> None:
    """Record the pre-close review starting during the 15:45 bar poll.

    SYMBOL's first bar leaves an entry order open, which the review covers. The last quotes
    before the poll arrive just before 15:45, and the session loop, which live keeps running
    while ingestion polls bars, enqueues the review mid-poll, where the agent worker starts it.
    """
    clock = Clock(SESSION_OPEN - timedelta(minutes=30))
    broker = SlowBars(clock)
    store = StateStore(path)
    core = _two_symbol_core(store, broker, clock, decision)

    async def open_pre_close() -> None:
        # What `DroverCore`'s session loop writes once the pre-close window has opened.
        store.enqueue_session_trigger(
            "portfolio_review_pre_close",
            PendingTrigger(
                type=TriggerType.PORTFOLIO_REVIEW, ts=clock.now, details={"phase": "pre_close"}
            ),
            since_utc=datetime.combine(SESSION_DATE, time(), tzinfo=NEW_YORK),
        )
        assert await core.scheduler.step_once()

    def publish_first_bars() -> None:
        _quote_both(broker, clock.now)
        broker.set_bars(MOVER, BarInterval.M15, [_bar(MOVER, FIRST_BAR_CLOSE)])
        broker.set_bars(SYMBOL, BarInterval.M15, [_bar(SYMBOL, FIRST_BAR_CLOSE, close=142.2)])

    def publish_pre_close_bars() -> None:
        for symbol in (MOVER, SYMBOL):
            broker.set_bars(symbol, BarInterval.M15, [_bar(symbol, PRE_CLOSE)])
        broker.slow = True
        broker.mid_poll = open_pre_close

    try:
        _quote_both(broker, clock.now)
        await core.startup()
        for at, broker_event in (
            (SESSION_OPEN, lambda: _quote_both(broker, clock.now)),
            (FIRST_BAR_CLOSE + timedelta(seconds=6), publish_first_bars),
            (PRE_CLOSE - timedelta(seconds=2), lambda: _quote_both(broker, clock.now)),
            (PRE_CLOSE_TICK_AT, publish_pre_close_bars),
            (REVIEW_AT + timedelta(seconds=30), lambda: _quote_both(broker, clock.now)),
        ):
            clock.now = at
            broker_event()
            await core.step()
            broker.slow = False
    finally:
        store.close()


@pytest.fixture
async def mid_poll(tmp_path: Path) -> Recording:
    path = tmp_path / "mid-poll.db"
    await record_mid_poll_turn(path)
    return Recording(path, SESSION_DATE)


async def test_turn_starts_mid_poll(mid_poll: Recording, replayed: ReplayedStore) -> None:
    """The turn started mid-poll evaluates the news, not MOVER's later bar triggers."""
    session = mid_poll.export()
    result = await mid_poll.replay(session)

    recorded_runs = mid_poll.read(lambda store: list(reversed(store.agent_runs(limit=-1))))
    assert [(run.started_at, run.symbols) for run in recorded_runs] == [
        (MID_POLL_AT, (SYMBOL,)),
        (POLL_END, (MOVER,)),
    ]
    assert [(run.started_at, run.symbols, _trigger_lines(run)) for run in replayed.runs] == [
        (run.started_at, run.symbols, _trigger_lines(run)) for run in recorded_runs
    ]
    assert replayed.bar_triggers == mid_poll.read(_bar_triggers)
    _assert_reproduces(result, mid_poll.activity())


async def test_bar_tick_reports_once(mid_poll: Recording, replayed: ReplayedStore) -> None:
    """Inside the tick the bars are stored but fire nothing; its last receipt fires them."""
    session = mid_poll.export()
    await mid_poll.replay(session)

    first_receipt = BAR_TICK_AT + BAR_REQUEST
    assert [(frame.at, frame.tick_open, frame.tick_at) for frame in session.frames[-4:]] == [
        (first_receipt, True, None),
        (MID_POLL_AT, True, None),
        (POLL_END, False, BAR_TICK_AT),
        (POLL_END + timedelta(seconds=30), False, None),
    ]
    mid_poll_view, after_poll_view = replayed.run_views
    assert mid_poll_view.symbols == (SYMBOL,)
    assert mid_poll_view.mover_bars[-1].end == FIRST_BAR_CLOSE
    assert [(trigger.type, trigger.symbol) for trigger in mid_poll_view.pending] == [
        (TriggerType.NEWS, SYMBOL)
    ]
    assert after_poll_view.symbols == (MOVER,)
    assert sorted(replayed.bar_triggers) == [
        (TriggerType.BAR_CLOSE, BAR_TICK_AT),
        (TriggerType.VOL_SPIKE, BAR_TICK_AT),
    ]


async def test_review_starts_mid_poll(tmp_path: Path, replayed: ReplayedStore) -> None:
    """The session still advances inside a bar tick, so the pre-close review starts there."""
    path = tmp_path / "mid-poll-review.db"
    await record_mid_poll_review(path)
    recording = Recording(path, SESSION_DATE)

    session = recording.export()
    result = await recording.replay(session)

    [review_frame] = [frame for frame in session.frames if frame.at == REVIEW_AT]
    assert review_frame.tick_open
    assert not any(frame.quotes for frame in session.frames if PRE_CLOSE <= frame.at < REVIEW_AT)
    recorded_runs = recording.read(lambda store: list(reversed(store.agent_runs(limit=-1))))
    review = recorded_runs[-1]
    assert (review.started_at, review.symbols, review.lane) == (REVIEW_AT, (SYMBOL,), 1)
    assert [(run.started_at, run.symbols, run.lane) for run in replayed.runs] == [
        (run.started_at, run.symbols, run.lane) for run in recorded_runs
    ]
    _assert_reproduces(result, recording.activity())


def _edit_frame(
    session: ReplaySession, at: datetime, edit: Callable[[ReplayFrame], ReplayFrame]
) -> ReplaySession:
    frames = tuple(edit(frame) if frame.at == at else frame for frame in session.frames)
    return session.model_copy(update={"frames": frames})


def _move_screen(session: ReplaySession, to: datetime, **update: object) -> ReplaySession:
    [screen] = _screen_frame(session).screens
    moved = screen.model_copy(update=update)
    session = _edit_frame(
        session, SCREEN_OUTPUT, lambda frame: frame.model_copy(update={"screens": ()})
    )
    return _edit_frame(
        session, to, lambda frame: frame.model_copy(update={"screens": (*frame.screens, moved)})
    )


def _unframed_screen(session: ReplaySession) -> ReplaySession:
    return _move_screen(session, SCREEN_OUTPUT, started_at=SCREEN_AT - timedelta(seconds=1))


def _screen_over_turn(session: ReplaySession) -> ReplaySession:
    """The screen delivers with the fill, after the entry turn starts."""
    return _move_screen(session, FILL_AT)


def _screen_across_restart(session: ReplaySession) -> ReplaySession:
    return _edit_frame(session, SCREEN_AT, lambda frame: frame.model_copy(update={"restart": True}))


def _restart_with_decision(session: ReplaySession) -> ReplaySession:
    return _edit_frame(session, ENTRY_AT, lambda frame: frame.model_copy(update={"restart": True}))


def _untracked_quote(session: ReplaySession) -> ReplaySession:
    [quote] = _screen_frame(session).quotes
    other = quote.model_copy(update={"symbol": "US.MSFT"})
    return _edit_frame(
        session, SCREEN_OUTPUT, lambda frame: frame.model_copy(update={"quotes": (quote, other)})
    )


def _tick_on_screen(session: ReplaySession) -> ReplaySession:
    return _edit_frame(
        session, SCREEN_OUTPUT, lambda frame: frame.model_copy(update={"tick_at": frame.at})
    )


def _fixed_watchlist(session: ReplaySession) -> ReplaySession:
    return session.model_copy(update={"discovery": False})


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_unframed_screen, r"post_open screen starts at .*, which has no frame"),
        (_screen_over_turn, "recorded turns must not overlap"),
        (_screen_across_restart, r"post_open screen runs from .* across the restart at"),
        (_restart_with_decision, r"restart frame at .* cannot carry agent output"),
        (_untracked_quote, r"market data has untracked symbols: US\.MSFT"),
        (_tick_on_screen, r"restart or screen frame at .* cannot carry a tick start"),
        (_fixed_watchlist, "only a discovery-mode session can replay screens"),
    ],
)
def test_rejects_unreplayable_screens(
    discovery: Recording, edit: Callable[[ReplaySession], ReplaySession], message: str
) -> None:
    edited = edit(discovery.export())
    with pytest.raises(ValidationError, match=message):
        ReplaySession.model_validate(edited.model_dump())


def _early_screen(session: ReplaySession) -> ReplaySession:
    """The screen starts at the first bar close, before the post-open window enqueues it."""
    return _move_screen(session, SCREEN_OUTPUT, started_at=FIRST_BAR_CLOSE + timedelta(seconds=6))


def _unrecorded_screen(session: ReplaySession) -> ReplaySession:
    return _edit_frame(
        session, SCREEN_OUTPUT, lambda frame: frame.model_copy(update={"screens": ()})
    )


@pytest.mark.parametrize(
    ("screen", "edit", "message"),
    [
        ("replace", _early_screen, "unused recorded post_open screen at .*: the core had no work"),
        (
            "keep",
            _unrecorded_screen,
            "core requested a post_open screen, but decision SYMBOL_EVAL for US.NVDA is recorded",
        ),
    ],
)
async def test_screen_mismatch_fails(
    tmp_path: Path,
    screen: ScreenOutcome,
    edit: Callable[[ReplaySession], ReplaySession],
    message: str,
) -> None:
    recording = await _record_discovery(tmp_path, screen)
    edited = ReplaySession.model_validate(edit(recording.export()).model_dump())

    with pytest.raises(ReplayError, match=message):
        await recording.replay(edited)
