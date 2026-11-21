"""Export one recorded fixed-watchlist session from a state database as a replay input.

Every record enters the frame at its own receipt or availability time, never a broker time.
A Decision turn enters the frame of its output, and its start time gets a frame too, empty
if nothing else arrived then, where replay starts the turn. The one exception delays
records: everything the core received while starting, up to its first quotes, enters the
startup frame at the time of those quotes, with the latest revision of each bar an earlier
session left in the store. Whatever replay cannot model is refused with a `ReplayError`
rather than approximated.

A session after the database's first one starts from the pre-session database, the copy of
the store taken before the session's startup. The export names it by digest and checks that
it holds exactly the trading records the recorded database held before that startup.
"""

import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path

from drover.core.ingestion import DEFAULT_REGIME_SYMBOLS
from drover.core.market_calendar import NEW_YORK
from drover.core.models import (
    AccountObservation,
    Bar,
    BarInterval,
    OrderEvent,
    OrderStatus,
    Position,
    Quote,
    ReceivedBar,
    SymbolPlan,
)
from drover.core.store import StateStore
from drover.research.replay import (
    ReplayDecision,
    ReplayError,
    ReplayFill,
    ReplayFrame,
    ReplayPosition,
    ReplaySession,
    file_sha256,
)
from drover.risk.config import RiskConfig

# Account history arrived in v9 and structured Decision turns in v10.
MIN_SCHEMA_VERSION = 10
_OPEN_STATUSES = (OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED)

# A record that changes trading state: the time it was written, and what identifies it.
# A record's time and its whole content as JSON, so two records match only when every field does.
type _TradingRecord = tuple[datetime, str]


@dataclass
class _FrameRecords:
    quotes: dict[str, Quote] = field(default_factory=dict[str, Quote])
    bars: dict[tuple[str, BarInterval, datetime], Bar] = field(
        default_factory=dict[tuple[str, BarInterval, datetime], Bar]
    )
    fills: list[ReplayFill] = field(default_factory=list[ReplayFill])
    decisions: list[ReplayDecision] = field(default_factory=list[ReplayDecision])


def export_database(
    path: Path,
    session_date: date,
    *,
    initial_state: Path | None = None,
    risk_config: RiskConfig | None = None,
) -> ReplaySession:
    """Open a state database read-only and export one New York session date.

    A file without a `-wal` beside it is read as a standalone copy, which is how a copied
    database opens at all. Copy a database that is still being written together with its
    `-wal` and `-shm` files, or the copy can miss the latest records. See `export_session`
    for `initial_state` and `risk_config`.

    Raises:
        ReplayError: a file cannot be read, or the session cannot be exported.
    """
    standalone = not path.with_name(f"{path.name}-wal").exists()
    try:
        with closing(StateStore(path, read_only=True, immutable=standalone)) as store:
            return export_session(
                store, session_date, initial_state=initial_state, risk_config=risk_config
            )
    except sqlite3.Error as err:
        raise ReplayError(f"cannot read state database {path}: {err}") from err


def export_session(
    store: StateStore,
    session_date: date,
    *,
    initial_state: Path | None = None,
    risk_config: RiskConfig | None = None,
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
    watchlist, started_at = _startup(store, session_date, day_start, day_end)
    if initial_state is None:
        initial_sha256 = None
        _refuse_earlier_plans(store, started_at)
    else:
        initial_sha256 = _check_initial_state(initial_state, store, started_at)
    if risk_config is not None:
        _check_config_hash(store, risk_config, started_at, day_end)

    def in_session(at: datetime) -> bool:
        return started_at <= at < day_end

    quotes = [received for received in store.quote_history() if in_session(received.received_at)]
    if not quotes:
        raise ReplayError(f"no quotes were received after the startup at {started_at.isoformat()}")
    first_at = min(received.received_at for received in quotes)
    start = _starting_account(store, started_at, first_at)
    held = _carried_positions(start, has_initial_state=initial_state is not None)
    frames: defaultdict[datetime, _FrameRecords] = defaultdict(_FrameRecords)

    def frame_at(available_at: datetime) -> datetime:
        return max(available_at, first_at)

    for received in quotes:
        quote = received.quote
        if quote.ts > received.received_at:
            raise ReplayError(
                f"{quote.symbol} quote has source time {quote.ts.isoformat()}, later than its "
                f"receipt at {received.received_at.isoformat()}"
            )
        frames[received.received_at].quotes[quote.symbol] = quote

    # The starting core also read the bars an earlier session left in the store, so the startup
    # frame takes the latest revision of every bar received up to the first quotes.
    startup_bars: dict[tuple[str, BarInterval, datetime], ReceivedBar] = {}
    tracked = (*watchlist, *(position.symbol for position in held), *DEFAULT_REGIME_SYMBOLS)
    for symbol in dict.fromkeys(tracked):
        for interval in BarInterval:
            for revision in store.bar_history(symbol, interval):
                key = (symbol, interval, revision.bar.end)
                if revision.received_at <= first_at:
                    startup_bars[key] = revision
                elif revision.received_at < day_end:
                    frames[revision.received_at].bars[key] = revision.bar
    frames[first_at].bars = {
        key: _startup_bar(revision, first_at) for key, revision in startup_bars.items()
    }

    for seen_at, fill in _session_fills(store, started_at, day_end):
        frames[frame_at(seen_at)].fills.append(fill)

    # LIMIT -1 reads every run; the store returns them newest first.
    for run in reversed(store.agent_runs(limit=-1)):
        if not in_session(run.started_at):
            continue
        decision = ReplayDecision.from_run(run)
        assert decision.available_at is not None  # Only interrupted turns have none.
        frames[frame_at(decision.available_at)].decisions.append(decision)
        # Replay starts the turn at the frame of its start, which may carry no records.
        frames.setdefault(frame_at(run.started_at), _FrameRecords())

    replay_frames = tuple(
        ReplayFrame(
            at=at,
            quotes=tuple(records.quotes.values()),
            bars=tuple(records.bars.values()),
            fills=tuple(records.fills),
            decisions=tuple(records.decisions),
        )
        for at, records in sorted(frames.items())
    )
    return ReplaySession(
        version=1,
        session_date=session_date,
        watchlist=watchlist,
        starting_cash=start.cash.cash,
        starting_positions=tuple(
            ReplayPosition(symbol=position.symbol, qty=position.qty, avg_cost=position.avg_cost)
            for position in held
        ),
        initial_state_sha256=initial_sha256,
        risk_config=(
            None
            if risk_config is None
            else risk_config.model_copy(update={"kill_switch_path": None})
        ),
        frames=replay_frames,
    )


def _startup_bar(revision: ReceivedBar, first_at: datetime) -> Bar:
    """The bar, refused if the startup frame would turn its forming revision into a closed bar."""
    bar = revision.bar
    if revision.closed != (bar.end <= first_at):
        raise ReplayError(
            f"{bar.symbol} {bar.interval.value} bar ending {bar.end.isoformat()} was still "
            f"forming when last received at {revision.received_at.isoformat()}, but the "
            f"startup frame at {first_at.isoformat()} would replay it as closed"
        )
    return bar


def _startup(
    store: StateStore, session_date: date, day_start: datetime, day_end: datetime
) -> tuple[tuple[str, ...], datetime]:
    """The fixed watchlist and the time of the single core startup on the session date."""
    revisions = [
        revision
        for revision in store.watchlist_history()
        if day_start <= revision.updated_at < day_end
    ]
    if not revisions:
        raise ReplayError(
            f"no core startup was recorded on {session_date} New York time; a core that was "
            "already running at midnight is not supported"
        )
    for revision in revisions:
        if revision.source != "fixed":
            raise ReplayError(
                f"watchlist revision {revision.revision_id} at {revision.updated_at.isoformat()} "
                f"has source {revision.source}; only fixed-watchlist sessions can be exported"
            )
    if len(revisions) > 1:
        raise ReplayError(
            f"the core started {len(revisions)} times on {session_date}; a session with a "
            "restart is not supported"
        )
    [startup] = revisions
    return startup.symbols, startup.updated_at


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
