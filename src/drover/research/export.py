"""Export one recorded session from a state database as a replay input.

Every record enters the frame at its own receipt or availability time, never a broker time.
A Decision turn or screen enters the frame of its output, and its start time gets a frame
too, empty if nothing else arrived then, where replay starts it. The one exception delays
records: everything a core received while starting, up to its first quotes, enters that
startup's frame at the time of those quotes. The first startup's frame also takes the latest
revision of each bar an earlier session left in the store, and each later startup on the
date becomes a restart frame. A recorded `NEWS` trigger enters the start frame of the run
that consumed it, or else the first frame at or after it. A quote frame whose tick fired a
`PRICE_BREAK` or `STOP_EXIT` also keeps that tick's start, which the trigger carries. A bar
tick, which stores each symbol's bars at their own receipt, marks the frames from its start
up to its last bar receipt as inside it, and that receipt keeps the start that its
`BAR_CLOSE` and `VOL_SPIKE` triggers carry. An order whose cancel the broker rejected
enters `rejected_cancels`, which the replay broker honours; a cancel with an unknown outcome
is refused. Whatever replay cannot model is refused with a `ReplayError` rather than
approximated.

A session after the database's first one starts from the pre-session database, the copy of
the store taken before the session's startup. The export names it by digest and checks that
it holds exactly the trading records the recorded database held before that startup.
"""

import sqlite3
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Literal

from drover.core.ingestion import DEFAULT_REGIME_SYMBOLS
from drover.core.market_calendar import NEW_YORK
from drover.core.models import (
    AccountObservation,
    AgentRunRecord,
    Bar,
    BarInterval,
    OrderEvent,
    OrderStatus,
    PendingTrigger,
    Position,
    Quote,
    ReceivedBar,
    ReceivedQuote,
    ScreenRecord,
    SymbolPlan,
    TriggerType,
    WatchlistRevision,
)
from drover.core.store import StateStore
from drover.core.triggers import DEFAULT_TRIGGER_CONFIG, TriggerConfig
from drover.research.replay import (
    BAR_TICK_INTERVAL,
    ReplayDecision,
    ReplayError,
    ReplayFill,
    ReplayFrame,
    ReplayNewsTrigger,
    ReplayPosition,
    ReplayScreen,
    ReplaySession,
    file_sha256,
    quote_source_limit,
)
from drover.risk.config import DEFAULT_RISK_CONFIG, RiskConfig

# Account history arrived in v9 and structured Decision turns in v10.
MIN_SCHEMA_VERSION = 10
_OPEN_STATUSES = (OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED)
_SHORTLIST_ROLE = "shortlist"
# The triggers a tick stamps with its start; other types carry broker, bar or poll times.
_TICK_TRIGGERS = (TriggerType.PRICE_BREAK, TriggerType.STOP_EXIT)
# The triggers a tick stamps with its start once its bar poll has ended.
_BAR_TICK_TRIGGERS = (TriggerType.BAR_CLOSE, TriggerType.VOL_SPIKE)

# A record that changes trading state: the time it was written, and what identifies it.
# A record's time and its whole content as JSON, so two records match only when every field does.
type _TradingRecord = tuple[datetime, str]
type _BarKey = tuple[str, BarInterval, datetime]


@dataclass
class _FrameRecords:
    quotes: dict[str, Quote] = field(default_factory=dict[str, Quote])
    bars: dict[_BarKey, ReceivedBar] = field(default_factory=dict[_BarKey, ReceivedBar])
    fills: list[ReplayFill] = field(default_factory=list[ReplayFill])
    decisions: list[ReplayDecision] = field(default_factory=list[ReplayDecision])
    screens: list[ReplayScreen] = field(default_factory=list[ReplayScreen])
    news: list[ReplayNewsTrigger] = field(default_factory=list[ReplayNewsTrigger])
    restart: bool = False
    tick_at: datetime | None = None
    tick_open: bool = False


@dataclass(frozen=True)
class _DecisionRun:
    """One exported Decision run in chronological order, for placing pending `NEWS` triggers."""

    run_id: int
    lane: int
    symbols: tuple[str, ...]
    started_at: datetime
    start_at: datetime
    outcome: Literal["returned", "timed_out", "failed", "interrupted"]


@dataclass(frozen=True)
class _Startup:
    """One core startup: the watchlist revision it wrote, and its first quotes, which end it."""

    revision: WatchlistRevision
    first_at: datetime

    @property
    def started_at(self) -> datetime:
        return self.revision.updated_at


@dataclass(frozen=True)
class _Screen:
    """A recorded screen as replay delivers it, with the window of the bars it primed."""

    event: ReplayScreen
    output_at: datetime
    commit_at: datetime | None
    added: frozenset[str]

    def primed(self, revision: ReceivedBar) -> bool:
        """Whether the screen backfilled this bar revision for a symbol it added."""
        return (
            self.commit_at is not None
            and revision.bar.symbol in self.added
            and self.commit_at <= revision.received_at <= self.output_at
        )


def export_database(
    path: Path,
    session_date: date,
    *,
    initial_state: Path | None = None,
    risk_config: RiskConfig | None = None,
    trigger_config: TriggerConfig | None = None,
    until: time | None = None,
) -> ReplaySession:
    """Open a state database read-only and export one New York session date.

    A file without a `-wal` beside it is read as a standalone copy, which is how a copied
    database opens at all. Copy a database that is still being written together with its
    `-wal` and `-shm` files, or the copy can miss the latest records. See `export_session`
    for `initial_state`, `risk_config`, `trigger_config` and `until`.

    Raises:
        ReplayError: a file cannot be read, or the session cannot be exported.
    """
    standalone = not path.with_name(f"{path.name}-wal").exists()
    try:
        with closing(StateStore(path, read_only=True, immutable=standalone)) as store:
            return export_session(
                store,
                session_date,
                initial_state=initial_state,
                risk_config=risk_config,
                trigger_config=trigger_config,
                until=until,
            )
    except sqlite3.Error as err:
        raise ReplayError(f"cannot read state database {path}: {err}") from err


def export_session(
    store: StateStore,
    session_date: date,
    *,
    initial_state: Path | None = None,
    risk_config: RiskConfig | None = None,
    trigger_config: TriggerConfig | None = None,
    until: time | None = None,
) -> ReplaySession:
    """Build the replay input for the session the core started on `session_date`.

    Args:
        store: the recorded database.
        session_date: the New York session date.
        initial_state: the pre-session database, a standalone copy of the store taken before
            the session's startup. Required when earlier sessions left plans in the store or
            the session starts with open positions.
        risk_config: the config the session ran, which the fixture keeps without its
            `kill_switch_path`. Without one, replay runs the default config.
        trigger_config: the trigger detector thresholds the session ran, written in full so
            later default changes preserve replay behavior. Defaults to `DEFAULT_TRIGGER_CONFIG`.
        until: the New York time the window ends at. Frames after it are dropped, and so are
            the turns and screens whose output arrives after it. Turns, screens, fills and
            restarts after it are not checked, so a session that stops being reproducible
            later can still be exported up to that point.

    Raises:
        ReplayError: the recording is incomplete, holds something replay cannot model, or
            does not match `initial_state` or `risk_config`.
        pydantic.ValidationError: the assembled session breaks a replay input rule.
    """
    if store.schema_version < MIN_SCHEMA_VERSION:
        raise ReplayError(
            f"state database is schema v{store.schema_version}; exporting needs "
            f"v{MIN_SCHEMA_VERSION} or later for account history and Decision turns"
        )
    day_start = datetime.combine(session_date, time(), tzinfo=NEW_YORK)
    day_end = datetime.combine(session_date + timedelta(days=1), time(), tzinfo=NEW_YORK)
    # Exclusive, like `day_end`, so a frame received at `until` itself is kept.
    window_end = (
        day_end
        if until is None
        else datetime.combine(session_date, until, tzinfo=NEW_YORK) + timedelta(microseconds=1)
    )
    revisions = _session_watchlists(store, session_date, day_start, window_end)
    started_at = revisions[0].updated_at
    if initial_state is None:
        initial_sha256 = None
        _refuse_earlier_plans(store, started_at)
    else:
        initial_sha256 = _check_initial_state(initial_state, store, started_at)
    if risk_config is not None:
        _check_config_hash(store, risk_config, started_at, day_end)

    # Every quote of the date: a startup or screen in the window can end after it.
    quotes = [
        received
        for received in store.quote_history()
        if started_at <= received.received_at < day_end
    ]
    startups = _startups(
        [revision for revision in revisions if revision.source != "screen"], quotes
    )
    first_at = startups[0].first_at
    if window_end <= first_at:
        raise ReplayError(
            f"the window ends before the startup's first quotes at {first_at.isoformat()}"
        )
    start = _starting_account(store, started_at, first_at)
    held = _carried_positions(start, has_initial_state=initial_state is not None)
    screens = _session_screens(store, quotes, started_at, window_end, day_end)
    kept_screens = [screen for screen in screens if screen.output_at < window_end]
    frames: defaultdict[datetime, _FrameRecords] = defaultdict(_FrameRecords)

    _add_quotes(frames, quotes, window_end)
    _add_tick_starts(frames, store, startups, screens, window_end)
    watchlists = [
        *(startup.revision.symbols for startup in startups if startup.first_at < window_end),
        *(screen.event.symbols for screen in kept_screens),
    ]
    tracked = dict.fromkeys(
        (
            *(symbol for symbols in watchlists for symbol in symbols),
            *(position.symbol for position in held),
            # A frozenset: sorted so two exports order a frame's bars alike.
            *sorted(DEFAULT_REGIME_SYMBOLS),
        )
    )
    _add_bars(frames, store, tracked, startups, screens, window_end)

    for seen_at, fill in _session_fills(store, started_at, window_end):
        frames[_frame_at(startups, seen_at)].fills.append(fill)

    decision_runs = _add_turns(frames, store, startups, kept_screens, started_at, window_end)
    for startup in startups[1:]:
        frames[startup.first_at].restart = True
    _add_news(
        frames, store.trigger_history(TriggerType.NEWS), decision_runs, started_at, window_end
    )
    _add_bar_ticks(frames, store, startups, screens, started_at, window_end)

    return ReplaySession(
        version=1,
        session_date=session_date,
        watchlist=revisions[0].symbols,
        discovery=revisions[0].source == "startup",
        starting_cash=start.cash.cash,
        starting_positions=tuple(
            ReplayPosition(symbol=position.symbol, qty=position.qty, avg_cost=position.avg_cost)
            for position in held
        ),
        initial_state_sha256=initial_sha256,
        risk_config=(
            DEFAULT_RISK_CONFIG
            if risk_config is None
            else risk_config.model_copy(update={"kill_switch_path": None})
        ),
        trigger_config=trigger_config or DEFAULT_TRIGGER_CONFIG,
        rejected_cancels=_rejected_cancels(
            store,
            sorted({received.received_at for received in quotes}),
            started_at,
            window_end,
            day_end,
        ),
        frames=tuple(
            _replay_frame(at, records) for at, records in sorted(frames.items()) if at < window_end
        ),
    )


def _add_quotes(
    frames: Mapping[datetime, _FrameRecords],
    quotes: Sequence[ReceivedQuote],
    window_end: datetime,
) -> None:
    """Add each quote to the frame of its receipt, refusing one stamped past the source limit."""
    for received in quotes:
        if received.received_at >= window_end:
            continue
        quote = received.quote
        limit = quote_source_limit(received.received_at)
        if quote.ts > limit:
            if limit == received.received_at:
                raise ReplayError(
                    f"{quote.symbol} quote has source time {quote.ts.isoformat()}, later than its "
                    f"receipt at {received.received_at.isoformat()}"
                )
            raise ReplayError(
                f"{quote.symbol} quote has source time {quote.ts.isoformat()}, later than the "
                f"session open at {limit.isoformat()} "
                f"(received at {received.received_at.isoformat()})"
            )
        frames[received.received_at].quotes[quote.symbol] = quote


def _add_tick_starts(
    frames: Mapping[datetime, _FrameRecords],
    store: StateStore,
    startups: Sequence[_Startup],
    screens: Sequence[_Screen],
    window_end: datetime,
) -> None:
    """Give each tick's quote frame the start time that its recorded triggers carry.

    The trigger detector and Lane 0 stamp a `PRICE_BREAK` or `STOP_EXIT` with the start of
    the tick that found it, which precedes the receipt of the quotes that tick polled: the
    first tick receipt after the trigger. A startup's first quotes come from its rebuild, so
    that receipt is not a tick's.

    Raises:
        ReplayError: the triggers before one receipt carry different tick starts.
    """
    tick_starts = _trigger_times(store, _TICK_TRIGGERS)
    startup_receipts = {startup.first_at for startup in startups}
    receipts = _tick_quote_receipts(frames, screens, window_end)
    for previous, receipt in pairwise(receipts):
        if receipt in startup_receipts:
            continue
        starts = tick_starts[
            bisect_right(tick_starts, previous) : bisect_right(tick_starts, receipt)
        ]
        if len(starts) > 1:
            raise ReplayError(
                f"the quotes received at {receipt.isoformat()} follow triggers stamped with "
                f"different tick starts: {', '.join(start.isoformat() for start in starts)}"
            )
        if starts:
            frames[receipt].tick_at = starts[0]


def _add_bar_ticks(
    frames: Mapping[datetime, _FrameRecords],
    store: StateStore,
    startups: Sequence[_Startup],
    screens: Sequence[_Screen],
    started_at: datetime,
    window_end: datetime,
) -> None:
    """Mark the frames inside each bar tick, and give its last bar receipt the tick's start.

    A tick polls each symbol's bars in turn and stores them at their own receipt, but reports
    the bars that closed only once the poll ends, and the trigger detector stamps their
    `BAR_CLOSE` and `VOL_SPIKE` triggers with the tick's start. Intraday bar receipts with no
    tick quote receipt between them are one tick's. Every frame after the tick's start, or
    from its first bar receipt when no trigger names the start, up to its last bar receipt is
    inside it, so replay polls and reports nothing there, only advancing the session, and a
    turn starting mid-poll sees none of the tick's triggers. A startup's bars come from its
    rebuild, so they belong to no tick.

    Raises:
        ReplayError: the triggers around one bar tick carry different starts, or a start
            showing that the tick also polled quotes or that its bar poll failed part-way.
    """
    tick_starts = _trigger_times(store, _BAR_TICK_TRIGGERS)
    quote_receipts = _tick_quote_receipts(frames, screens, window_end)
    excluded = {*quote_receipts, *(startup.first_at for startup in startups)}
    times = sorted(at for at in frames if at < window_end)
    # Bar receipts keyed by how many tick quote receipts precede them, which names their tick.
    ticks: defaultdict[int, list[datetime]] = defaultdict(list)
    for at in times:
        if at not in excluded and any(
            interval is BAR_TICK_INTERVAL for _, interval, _ in frames[at].bars
        ):
            ticks[bisect_right(quote_receipts, at)].append(at)
    for index, receipts in ticks.items():
        assert index > 0  # The startup's first quotes precede every bar receipt.
        first, last = receipts[0], receipts[-1]
        previous = quote_receipts[index - 1]
        before_previous = quote_receipts[index - 2] if index > 1 else started_at
        following = quote_receipts[index] if index < len(quote_receipts) else window_end
        # Starts from the receipt before `previous` on count, so that one at or before
        # `previous`, which shows the tick also polled those quotes, is refused.
        starts = tick_starts[
            bisect_right(tick_starts, before_previous) : bisect_left(tick_starts, following)
        ]
        tick = f"the bar tick received from {first.isoformat()} to {last.isoformat()}"
        if len(starts) > 1:
            raise ReplayError(
                f"{tick} follows triggers stamped with different tick starts: "
                f"{', '.join(start.isoformat() for start in starts)}"
            )
        if not starts:
            opened = bisect_left(times, first)
        else:
            [start] = starts
            if start <= previous:
                raise ReplayError(
                    f"{tick} started at {start.isoformat()}, before the quotes received at "
                    f"{previous.isoformat()}; replay cannot reproduce a tick that polled quotes "
                    "and bars together"
                )
            if start >= first:
                raise ReplayError(
                    f"{tick} has triggers stamped at {start.isoformat()}, not before its first "
                    "bar receipt, so its bar poll failed part-way; replay cannot reproduce that"
                )
            frames[last].tick_at = start
            opened = bisect_right(times, start)
        for at in times[opened : bisect_left(times, last)]:
            frames[at].tick_open = True


def _trigger_times(store: StateStore, trigger_types: Iterable[TriggerType]) -> list[datetime]:
    """The distinct times, sorted, that the recorded triggers of these types carry."""
    return sorted(
        {
            trigger.ts
            for trigger_type in trigger_types
            for trigger, _ in store.trigger_history(trigger_type)
        }
    )


def _tick_quote_receipts(
    frames: Mapping[datetime, _FrameRecords], screens: Sequence[_Screen], window_end: datetime
) -> list[datetime]:
    """The window's quote receipts, sorted, except those of the quotes a screen primed.

    A screen primes quotes for the symbols it added from the scheduler's side, at any point
    of a tick, so that receipt is not a tick's.
    """
    primed = {screen.output_at for screen in screens if screen.added}
    return sorted(
        at
        for at, records in frames.items()
        if records.quotes and at < window_end and at not in primed
    )


def _add_turns(
    frames: defaultdict[datetime, _FrameRecords],
    store: StateStore,
    startups: Sequence[_Startup],
    screens: Sequence[_Screen],
    started_at: datetime,
    window_end: datetime,
) -> list[_DecisionRun]:
    """Add each Decision turn and screen delivered in the window to the frame of its output.

    Replay starts each at the frame of its start, which may carry no records. Returns the
    exported Decision runs in chronological order.
    """
    decision_runs: list[_DecisionRun] = []
    # LIMIT -1 reads every run; the store returns them newest first.
    for run in reversed(store.agent_runs(limit=-1)):
        if run.role == _SHORTLIST_ROLE or not started_at <= run.started_at < window_end:
            continue
        turn = run.decision_turn
        ended_at = (
            turn.available_at
            if turn is not None and turn.available_at is not None
            else run.started_at + timedelta(seconds=run.duration_s)
        )
        # Checked before the turn itself, so an unexportable run after the window is not refused.
        if _frame_at(startups, ended_at) >= window_end:
            continue
        decision = ReplayDecision.from_run(run)
        output_at = _frame_at(startups, ended_at)
        frames[output_at].decisions.append(decision)
        start_at = _frame_at(startups, run.started_at)
        frames.setdefault(start_at, _FrameRecords())
        assert run.run_id is not None  # The store numbers every run it returns.
        decision_runs.append(
            _DecisionRun(
                run_id=run.run_id,
                lane=run.lane,
                symbols=run.symbols,
                started_at=run.started_at,
                start_at=start_at,
                outcome=decision.outcome,
            )
        )
    for screen in screens:
        frames[screen.output_at].screens.append(screen.event)
        frames.setdefault(_frame_at(startups, screen.event.started_at), _FrameRecords())
    return decision_runs


def _add_news(
    frames: Mapping[datetime, _FrameRecords],
    triggers: Sequence[tuple[PendingTrigger, int | None]],
    decision_runs: Sequence[_DecisionRun],
    started_at: datetime,
    window_end: datetime,
) -> None:
    """Add each `NEWS` trigger recorded in the window to the frame replay enqueues it at.

    A trigger a Decision run consumed enters the start frame of the earliest exported failed or
    interrupted Lane 2 run on that symbol that already saw it, or else the consuming run's start
    frame (dropped with the run). One the core retired, or that is still pending, enters the first
    frame at or after it.
    """
    # Enqueueing at a frame after the poll is safe: the scheduler ranks symbols by tier, then
    # oldest trigger, and news only raises its symbol's rank, so a pick made while it was
    # pending is the same pick without it.
    times = sorted(at for at in frames if at < window_end)
    for trigger, run_id in triggers:
        if not started_at <= trigger.ts < window_end:
            continue
        if run_id:
            matched = next(
                (
                    run
                    for run in decision_runs
                    if run.run_id == run_id
                    or (
                        run.run_id < run_id
                        and run.lane == 2
                        and trigger.symbol in run.symbols
                        and run.started_at >= trigger.ts
                        and run.outcome in ("failed", "interrupted")
                    )
                ),
                None,
            )
            at = matched.start_at if matched is not None else None
        else:
            index = bisect_left(times, trigger.ts)
            at = times[index] if index < len(times) else None
        if at is not None:
            frames[at].news.append(ReplayNewsTrigger.from_trigger(trigger))


def _replay_frame(at: datetime, records: _FrameRecords) -> ReplayFrame:
    return ReplayFrame(
        at=at,
        tick_at=records.tick_at,
        tick_open=records.tick_open,
        quotes=tuple(records.quotes.values()),
        bars=tuple(
            _replayed_bar(revision, at, "startup frame") for revision in records.bars.values()
        ),
        fills=tuple(records.fills),
        decisions=tuple(records.decisions),
        screens=tuple(records.screens),
        news=tuple(records.news),
        restart=records.restart,
    )


def _replayed_bar(revision: ReceivedBar, at: datetime, frame: str) -> Bar:
    """The bar, refused if the frame at `at` would turn its forming revision into a closed bar."""
    bar = revision.bar
    if revision.closed != (bar.end <= at):
        raise ReplayError(
            f"{bar.symbol} {bar.interval.value} bar ending {bar.end.isoformat()} was still "
            f"forming when last received at {revision.received_at.isoformat()}, but the "
            f"{frame} at {at.isoformat()} would replay it as closed"
        )
    return bar


def _session_watchlists(
    store: StateStore, session_date: date, day_start: datetime, window_end: datetime
) -> list[WatchlistRevision]:
    """The window's watchlist revisions, oldest first, from the date's first core startup.

    Raises:
        ReplayError: no core started on the date, or a screen committed before it did, or the
            core started in both watchlist modes, or a restart traded a seed watchlist that
            replay would not give it.
    """
    revisions = [
        revision
        for revision in store.watchlist_history()
        if day_start <= revision.updated_at < window_end
    ]
    startups = [revision for revision in revisions if revision.source != "screen"]
    if not startups:
        raise ReplayError(
            f"no core startup was recorded on {session_date} New York time; a core that was "
            "already running at midnight is not supported"
        )
    if revisions[0].source == "screen":
        raise ReplayError(
            f"a screen committed at {revisions[0].updated_at.isoformat()}, before the first "
            f"core startup on {session_date}; a core that was already running at midnight is "
            "not supported"
        )
    first, *restarts = startups
    for restart in restarts:
        at = restart.updated_at.isoformat()
        if restart.source != first.source:
            raise ReplayError(
                f"the core restarted at {at} with a {restart.source} watchlist after a "
                f"{first.source} startup; replay runs a session in one watchlist mode"
            )
        # Without stored entries a restarting core trades its seed, which replay takes from
        # the first startup.
        if not restart.entries and restart.symbols != first.symbols:
            raise ReplayError(
                f"the core restarted at {at} with watchlist {', '.join(restart.symbols)}, but "
                f"replay restarts it with the startup watchlist {', '.join(first.symbols)}"
            )
    return revisions


def _startups(
    revisions: Sequence[WatchlistRevision], quotes: Sequence[ReceivedQuote]
) -> tuple[_Startup, ...]:
    """Each core startup with its first quotes, received before the next startup."""
    receipts = sorted({received.received_at for received in quotes})
    startups: list[_Startup] = []
    following = [*(revision.updated_at for revision in revisions[1:]), None]
    for revision, next_at in zip(revisions, following, strict=True):
        first_at = next((at for at in receipts if at >= revision.updated_at), None)
        if first_at is None or (next_at is not None and first_at >= next_at):
            raise ReplayError(
                f"no quotes were received after the startup at {revision.updated_at.isoformat()}"
                + ("" if next_at is None else f" and before the next at {next_at.isoformat()}")
            )
        startups.append(_Startup(revision, first_at))
    return tuple(startups)


def _frame_at(startups: Sequence[_Startup], available_at: datetime) -> datetime:
    """The frame a record enters: the startup's first quotes, for one received while starting."""
    started = [startup for startup in startups if startup.started_at <= available_at]
    startup = started[-1] if started else startups[0]
    return max(available_at, startup.first_at)


def _add_bars(
    frames: Mapping[datetime, _FrameRecords],
    store: StateStore,
    symbols: Iterable[str],
    startups: Sequence[_Startup],
    screens: Sequence[_Screen],
    window_end: datetime,
) -> None:
    """Add each bar revision to its frame, except those a screen primed.

    The starting core also read the bars an earlier session left in the store, so the startup
    frame takes the latest revision of every bar received up to the first quotes; a restart
    frame takes those received while that core started.
    """
    for symbol in symbols:
        for interval in BarInterval:
            for revision in store.bar_history(symbol, interval):
                if revision.received_at >= window_end or any(
                    screen.primed(revision) for screen in screens
                ):
                    continue
                at = _frame_at(startups, revision.received_at)
                frames[at].bars[(symbol, interval, revision.bar.end)] = revision


def _session_screens(
    store: StateStore,
    quotes: Sequence[ReceivedQuote],
    started_at: datetime,
    window_end: datetime,
    day_end: datetime,
) -> list[_Screen]:
    """Each screen started in the window, with its shortlist run and committed watchlist.

    Raises:
        ReplayError: a screen has no single shortlist run, which happens when it was cut short,
            or a shortlist run follows no screen.
    """
    records = [record for record in store.screen_history() if started_at <= record.at < day_end]
    runs = [
        run
        for run in reversed(store.agent_runs(limit=-1))
        if run.role == _SHORTLIST_ROLE and started_at <= run.started_at < day_end
    ]
    first_screen_at = min(records[0].at if records else day_end, window_end)
    if orphan := next((run for run in runs if run.started_at < first_screen_at), None):
        raise ReplayError(
            f"shortlist run {orphan.run_id} at {orphan.started_at.isoformat()} follows no "
            "recorded screen"
        )
    history = store.watchlist_history()
    receipts: defaultdict[datetime, set[str]] = defaultdict(set)
    for received in quotes:
        receipts[received.received_at].add(received.quote.symbol)
    screens: list[_Screen] = []
    for record, following in pairwise([*records, None]):
        assert record is not None  # Only the padding after the last screen is None.
        if record.at >= window_end:
            break
        next_screen_at = day_end if following is None else following.at
        shortlist = [run for run in runs if record.at <= run.started_at < next_screen_at]
        if len(shortlist) != 1:
            raise ReplayError(
                f"screen {record.screen_id} at {record.at.isoformat()} has {len(shortlist)} "
                "shortlist runs before the next screen; replay needs the one run of a screen "
                "that finished"
            )
        screens.append(_screen(store, record, shortlist[0], history, receipts, next_screen_at))
    return screens


def _screen(
    store: StateStore,
    record: ScreenRecord,
    run: AgentRunRecord,
    history: Sequence[WatchlistRevision],
    receipts: Mapping[datetime, Collection[str]],
    next_screen_at: datetime,
) -> _Screen:
    """The screen, delivered when it primed its added symbols' quotes, or when it committed
    without adding any, or when its shortlist run ended without a commit.

    Raises:
        ReplayError: the screen added symbols but recorded no quotes for them.
    """
    commit = next(
        (rev for rev in history if rev.source == "screen" and rev.screen_id == record.screen_id),
        None,
    )
    if commit is None:
        output_at = run.started_at + timedelta(seconds=run.duration_s)
        return _Screen(
            event=ReplayScreen(
                started_at=record.at,
                phase=record.phase,
                bootstrap=record.bootstrap,
                credits=run.credits or 0.0,
            ),
            output_at=output_at,
            commit_at=None,
            added=frozenset(),
        )
    # The screen compares with the stored watchlist, which only a screen writes.
    prior = next(
        (
            rev.symbols
            for rev in reversed(history)
            if rev.source == "screen" and rev.revision_id < commit.revision_id
        ),
        (),
    )
    added = [symbol for symbol in commit.symbols if symbol not in prior]
    output_at = commit.updated_at
    if added:
        output_at = _prime_receipt(record, commit, added, receipts, next_screen_at)
    primed = _primed_bars(store, added, commit.updated_at, output_at)
    return _Screen(
        event=ReplayScreen(
            started_at=record.at,
            phase=record.phase,
            bootstrap=record.bootstrap,
            entries=commit.entries,
            primed_bars=primed,
            credits=run.credits or 0.0,
        ),
        output_at=output_at,
        commit_at=commit.updated_at,
        added=frozenset(added),
    )


def _prime_receipt(
    record: ScreenRecord,
    commit: WatchlistRevision,
    added: Sequence[str],
    receipts: Mapping[datetime, Collection[str]],
    next_screen_at: datetime,
) -> datetime:
    """When the screen received the quotes it primed for the symbols it added.

    A tick also polls the regime benchmarks and the rest of the watchlist, so the first
    receipt after the commit of quotes for added symbols alone is the screen's own prime.

    Raises:
        ReplayError: no such receipt came before the next screen.
    """
    prime_at = next(
        (
            at
            for at in sorted(receipts)
            if commit.updated_at <= at < next_screen_at and set(receipts[at]) <= set(added)
        ),
        None,
    )
    if prime_at is None:
        raise ReplayError(
            f"screen {record.screen_id} at {record.at.isoformat()} added {', '.join(added)}, "
            "but no quotes for them alone were received after its commit at "
            f"{commit.updated_at.isoformat()}"
        )
    return prime_at


def _primed_bars(
    store: StateStore, added: Sequence[str], commit_at: datetime, output_at: datetime
) -> tuple[Bar, ...]:
    """The latest revision of each bar received for an added symbol while the screen primed."""
    primed: dict[_BarKey, ReceivedBar] = {}
    for symbol in added:
        for interval in BarInterval:
            for revision in store.bar_history(symbol, interval):
                if commit_at <= revision.received_at <= output_at:
                    primed[(symbol, interval, revision.bar.end)] = revision
    return tuple(
        _replayed_bar(revision, output_at, "screen output") for revision in primed.values()
    )


def _starting_account(
    store: StateStore, started_at: datetime, first_at: datetime
) -> AccountObservation:
    """The last account observation of the startup, up to the first quotes."""
    observations = [
        observation
        for observation in store.account_history(as_of=first_at)
        if observation.received_at >= started_at
    ]
    if not observations:
        raise ReplayError(
            f"no account history between the startup at {started_at.isoformat()} and the first "
            f"quotes at {first_at.isoformat()}"
        )
    return observations[-1]


def _carried_positions(
    start: AccountObservation, *, has_initial_state: bool
) -> tuple[Position, ...]:
    """The open positions at the start, which replay can only seed from a pre-session state."""
    # Moomoo keeps reporting a closed position, with zero quantity, for the rest of the day.
    held = tuple(position for position in start.positions if position.qty != 0)
    if held and not has_initial_state:
        raise ReplayError(
            f"the session starts with open positions in "
            f"{', '.join(position.symbol for position in held)}; replaying a carried-in "
            "position needs the pre-session database"
        )
    return held


def _refuse_earlier_plans(store: StateStore, started_at: datetime) -> None:
    """Refuse a session that replay's empty store would number plans differently for."""
    earlier = store.plan_history(limit=1, as_of=started_at - timedelta(microseconds=1))
    if earlier:
        [plan] = earlier
        raise ReplayError(
            f"plan revision {plan.plan_id} at {plan.updated_at.isoformat()} precedes the "
            f"startup at {started_at.isoformat()}, so plans replayed on an empty store would "
            "not match the recorded order references; export this session with its "
            "pre-session database"
        )


def _check_config_hash(
    store: StateStore, config: RiskConfig, started_at: datetime, day_end: datetime
) -> None:
    """Refuse a config whose hash none of the session's plan revisions carry."""
    recorded = {
        plan.config_hash for plan in store.session_activity(started_at, day_end).plan_revisions
    }
    if recorded and config.config_hash() not in recorded:
        raise ReplayError(
            f"risk config hash {config.config_hash()} matches none of the session's plan "
            f"revisions, which carry {', '.join(sorted(recorded))}"
        )


def _check_initial_state(path: Path, store: StateStore, started_at: datetime) -> str:
    """The pre-session database's SHA-256, once it is shown to be the session's start.

    It must hold exactly the trading records the recorded database holds before the
    startup. Startup watchlist revisions, quotes, bars and account observations are not
    compared: a short startup between the backup and the session writes those without
    changing trading state.

    Raises:
        ReplayError: the file cannot be read, or holds a different trading state.
    """
    if path.with_name(f"{path.name}-wal").exists():
        raise ReplayError(
            f"pre-session database {path} has a -wal file beside it; pass a standalone copy, "
            "such as the backup taken before the session started"
        )
    digest = file_sha256(path)
    try:
        with closing(StateStore(path, read_only=True, immutable=True)) as initial:
            if initial.schema_version < MIN_SCHEMA_VERSION:
                raise ReplayError(
                    f"pre-session database {path} is schema v{initial.schema_version}; "
                    f"exporting needs v{MIN_SCHEMA_VERSION} or later"
                )
            before = _trading_records(initial)
            _check_active_plans(path, initial)
    except sqlite3.Error as err:
        raise ReplayError(f"cannot read pre-session database {path}: {err}") from err
    recorded = _trading_records(store)
    for kind, records in before.items():
        if late := [at for at, _ in records if at >= started_at]:
            raise ReplayError(
                f"pre-session database {path} holds a {kind} at {min(late).isoformat()}, at or "
                f"after the session's startup at {started_at.isoformat()}; it was taken after "
                "the session started"
            )
        expected = {record for record in recorded[kind] if record[0] < started_at}
        times = {at for at, _ in records}
        missing = [at for at, _ in expected - records]
        if changed := [at for at in missing if at in times]:
            raise ReplayError(
                f"pre-session database {path} holds a {kind} at {min(changed).isoformat()} "
                "whose content differs from the recorded database; it is not a copy of this "
                "database"
            )
        if missing:
            raise ReplayError(
                f"pre-session database {path} is missing the {kind} at "
                f"{min(missing).isoformat()} that the recorded database holds before the "
                f"startup at {started_at.isoformat()}; it was taken before the session's start"
            )
        if extra := [at for at, _ in records - expected]:
            raise ReplayError(
                f"pre-session database {path} holds a {kind} at {min(extra).isoformat()} that "
                "the recorded database does not; it is not a copy of this database"
            )
    return digest


def _check_active_plans(path: Path, initial: StateStore) -> None:
    """Refuse a pre-session database whose active plans are not its latest plan revisions.

    Replay reads the active plans, while the comparison with the recorded database covers the
    plan revisions, so the two must agree.
    """
    latest: dict[str, SymbolPlan] = {}
    for revision in initial.plan_history(limit=-1):  # newest first
        latest.setdefault(revision.symbol, revision)
    for plan in initial.plans():
        if latest.get(plan.symbol) != plan:
            raise ReplayError(
                f"pre-session database {path} has an active plan for {plan.symbol} that is not "
                "its latest recorded plan revision"
            )


def _trading_records(store: StateStore) -> dict[str, set[_TradingRecord]]:
    """Every record of each kind that changes trading state, by kind."""
    return {
        "plan revision": {
            (plan.updated_at, plan.model_dump_json()) for plan in store.plan_history(limit=-1)
        },
        "order event": {(event.seen_at, event.model_dump_json()) for event in store.order_events()},
        "fill": {(fill.ts, fill.model_dump_json()) for fill in store.fills()},
        "agent run": {
            (run.started_at, run.model_dump_json()) for run in store.agent_runs(limit=-1)
        },
        # Core startups write "fixed" and "startup" revisions; only a screen changes what trades.
        "watchlist revision": {
            (revision.updated_at, revision.model_dump_json())
            for revision in store.watchlist_history()
            if revision.source == "screen"
        },
    }


def _first_events(events: Sequence[OrderEvent], started_at: datetime) -> dict[str, OrderEvent]:
    """Each order's first event, refusing orders that were still open before the startup."""
    first_seen: dict[str, OrderEvent] = {}
    carried: set[str] = set()
    for event in events:
        first_seen.setdefault(event.order_id, event)
        if event.seen_at >= started_at:
            continue
        if event.status in _OPEN_STATUSES:
            carried.add(event.order_id)
        else:
            carried.discard(event.order_id)
    if carried:
        raise ReplayError(
            f"orders {', '.join(sorted(carried))} were open before the startup at "
            f"{started_at.isoformat()}; orders carried into a session are not supported"
        )
    return first_seen


def _session_fills(
    store: StateStore, started_at: datetime, day_end: datetime
) -> list[tuple[datetime, ReplayFill]]:
    """Each recorded fill with the time its order event was first seen, in event order."""
    events = store.order_events()
    first_seen = _first_events(events, started_at)

    recorded = store.fills_by_cumulative_qty()
    fills: list[tuple[datetime, ReplayFill]] = []
    filled: defaultdict[str, int] = defaultdict(int)
    for event in events:
        increase = event.filled_qty - filled[event.order_id]
        filled[event.order_id] = event.filled_qty
        if not started_at <= event.seen_at < day_end:
            continue
        first = first_seen[event.order_id]
        if first.seen_at < started_at or first.source != "submitted":
            raise ReplayError(
                f"order {event.order_id} was first seen through a broker sync at "
                f"{first.seen_at.isoformat()}, not placed by this session's core"
            )
        if event.status is OrderStatus.UNKNOWN:
            raise ReplayError(
                f"order {event.order_id} has unmapped broker status code {event.status_code} "
                f"at {event.seen_at.isoformat()}"
            )
        if increase <= 0:
            continue
        fill = recorded.get((event.order_id, event.filled_qty))
        if fill is None or fill.qty != increase:
            raise ReplayError(
                f"order {event.order_id} reached {event.filled_qty} filled at "
                f"{event.seen_at.isoformat()} without a matching recorded fill of {increase}"
            )
        fills.append((event.seen_at, ReplayFill(ref=fill.ref, qty=fill.qty, price=fill.price)))
    return fills


def _rejected_cancels(
    store: StateStore,
    receipts: Sequence[datetime],
    started_at: datetime,
    window_end: datetime,
    day_end: datetime,
) -> tuple[str, ...]:
    """The refs of orders whose cancel the broker rejected in the window, sorted.

    The replay broker rejects every cancel of a ref here, which only matches a recording
    where every cancel of that order failed. A cancel whose outcome was unknown, or an
    order cancelled both ways, cannot be modelled that way.

    A cancel made during a tick carries the tick's start, so a cancel belongs to the window
    only when the next of the sorted quote `receipts` is inside it. A cancel made while
    applying a Decision turn is stamped after its output frame, so this only matters at the
    cut. Cancels after the window are not checked; without a cut, every cancel of the date is.

    Raises:
        ReplayError: a cancel's outcome was unknown, a rejected cancel names no ref, or a
            ref saw both a rejected and an accepted cancel.
    """
    rejected: set[str] = set()
    cancelled: set[str] = set()
    for event in store.session_activity(started_at, day_end).events:
        tick = bisect_left(receipts, event.at)
        next_receipt = receipts[tick] if tick < len(receipts) else day_end
        if next_receipt >= window_end and window_end < day_end:
            continue
        if event.kind == "CANCELLED":
            if event.ref is not None:
                cancelled.add(event.ref)
        elif event.kind == "CANCEL_FAILED":
            if event.ref is None:
                raise ReplayError(
                    f"a cancel failed at {event.at.isoformat()} names no order ref; "
                    "replay cannot model it"
                )
            if event.detail != "broker rejected cancellation":
                raise ReplayError(
                    f"cancel of {event.ref} at {event.at.isoformat()} ended "
                    f"'{event.detail}'; replay cannot know that outcome"
                )
            rejected.add(event.ref)
    if both := rejected & cancelled:
        raise ReplayError(
            f"cancel of {', '.join(sorted(both))} was both rejected and accepted in the "
            "window; a per-order answer cannot model that"
        )
    return tuple(sorted(rejected))
