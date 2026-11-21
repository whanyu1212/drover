"""Export recorded sessions from a state database and replay them."""

import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from drover.core.models import (
    AgentRunRecord,
    Bar,
    BarInterval,
    CashBalance,
    DecisionTurn,
    Order,
    OrderSide,
    OrderStatus,
    Position,
    Quote,
)
from drover.core.store import StateStore
from drover.research.export import export_database
from drover.research.replay import ReplayError, ReplayFrame, ReplaySession, run_replay
from tests.core.fixed_session import (
    SESSION_CLOSE,
    SESSION_OPEN,
    STARTING_CASH,
    SYMBOL,
    record_session,
)

SESSION_DATE = SESSION_OPEN.date()
STARTED = SESSION_OPEN - timedelta(minutes=30)
REPLAY_CLI = Path(__file__).parents[2] / "scripts" / "replay_session.py"


def _quote(at: datetime, *, ts: datetime | None = None) -> Quote:
    return Quote(
        symbol=SYMBOL,
        last_price=141,
        prev_close=141,
        open=141,
        high=141,
        low=141,
        volume=100_000,
        ts=ts or at,
    )


def _publish_account(
    store: StateStore,
    at: datetime,
    *,
    orders: tuple[Order, ...] = (),
    positions: tuple[Position, ...] = (),
) -> None:
    cash = CashBalance(
        cash=STARTING_CASH, buying_power=STARTING_CASH, total_assets=STARTING_CASH, market_value=0
    )
    store.publish_account(orders, positions, cash, at=at)


def _record_startup(
    store: StateStore,
    *,
    fixed: bool = True,
    account: bool = True,
    positions: tuple[Position, ...] = (),
    quotes_at: datetime = STARTED,
) -> None:
    """Write what a starting core records, then the quotes of one later poll."""
    store.record_startup_watchlist((SYMBOL,), at=STARTED, fixed=fixed)
    if account:
        _publish_account(store, STARTED, positions=positions)
    store.upsert_quotes([_quote(quotes_at)], received_at=quotes_at)
    store.upsert_quotes([_quote(SESSION_OPEN)], received_at=SESSION_OPEN)


def _record_turn(
    store: StateStore,
    *,
    started_at: datetime,
    available_at: datetime | None,
    outcome: Literal["returned", "timed_out", "failed", "interrupted"] = "returned",
) -> None:
    store.record_agent_run(
        AgentRunRecord(
            lane=2,
            role="decision",
            symbols=(SYMBOL,),
            prompt="",
            accepted_count=0,
            duration_s=0.0,
            started_at=started_at,
            decision_turn=DecisionTurn(
                label="SYMBOL_EVAL", available_at=available_at, outcome=outcome
            ),
        )
    )


def _order(
    at: datetime,
    status: OrderStatus = OrderStatus.SUBMITTED,
    *,
    filled_qty: int = 0,
    avg_fill_price: float | None = None,
    updated_at: datetime | None = None,
) -> Order:
    return Order(
        order_id="order-1",
        symbol=SYMBOL,
        side=OrderSide.BUY,
        qty=100,
        limit_price=141,
        status=status,
        status_code=99 if status is OrderStatus.UNKNOWN else 1,
        filled_qty=filled_qty,
        avg_fill_price=avg_fill_price,
        ref="plan-1:1",
        created_at=at,
        updated_at=updated_at or at,
    )


def _bar(end: datetime, *, close: float = 141) -> Bar:
    return Bar(
        symbol=SYMBOL,
        interval=BarInterval.M15,
        end=end,
        open=141,
        high=max(141, close),
        low=min(141, close),
        close=close,
        volume=1_000,
    )


def _export_recording(tmp_path: Path, record: Callable[[StateStore], None]) -> ReplaySession:
    """Export a hand-written recording."""
    path = tmp_path / "recording.db"
    with closing(StateStore(path)) as store:
        record(store)
    return export_database(path, SESSION_DATE)


async def test_export_replays_recorded_session(tmp_path: Path) -> None:
    path = tmp_path / "paper.db"
    await record_session(path)

    session = export_database(path, SESSION_DATE)
    result = await run_replay(session)

    with closing(StateStore(path, read_only=True)) as store:
        recorded = store.session_activity(STARTED, SESSION_CLOSE + timedelta(microseconds=1))
    assert (session.watchlist, session.starting_cash) == ((SYMBOL,), STARTING_CASH)
    assert (session.frames[0].at, session.frames[-1].at) == (STARTED, SESSION_CLOSE)
    decisions = [(frame.at, decision) for frame in session.frames for decision in frame.decisions]
    assert len(decisions) == 5
    assert all(decision.started_at == at == decision.available_at for at, decision in decisions)
    assert len(recorded.plan_revisions) == 2
    assert result.plan_revisions == recorded.plan_revisions
    assert [
        (order.symbol, order.side, order.qty, order.limit_price, order.ref)
        for order in recorded.orders
    ] == [
        (intent.symbol, intent.side, intent.qty, intent.limit_price, intent.ref)
        for intent in result.order_intents
    ]
    assert len(result.fills) == 2
    assert result.fills == recorded.fills


async def test_cli_export_replay_is_byte_identical(tmp_path: Path) -> None:
    """A copied database file, with no WAL beside it, exports and replays to the same bytes."""
    path = tmp_path / "paper.db"
    await record_session(path)
    (tmp_path / "copy").mkdir()
    copy = Path(shutil.copy(path, tmp_path / "copy" / "paper.db"))

    def run(*args: str) -> bytes:
        completed = subprocess.run(
            [sys.executable, str(REPLAY_CLI), *args], capture_output=True, check=True, timeout=60
        )
        return completed.stdout

    outputs: list[tuple[bytes, bytes]] = []
    for database in (path, copy):
        exported = database.with_suffix(".json")
        run("export", str(database), SESSION_DATE.isoformat(), "--output", str(exported))
        outputs.append((exported.read_bytes(), run("replay", str(exported))))

    [(first_export, first_replay), second] = outputs
    assert (first_export, first_replay) == second
    assert b'"started_at"' in first_export
    assert b'"order_intents"' in first_replay


def test_rejects_quote_from_after_receipt(tmp_path: Path) -> None:
    def record(store: StateStore) -> None:
        _record_startup(store)
        late_source = _quote(SESSION_OPEN, ts=SESSION_OPEN + timedelta(seconds=1))
        store.upsert_quotes([late_source], received_at=SESSION_OPEN)

    with pytest.raises(ReplayError, match=f"{SYMBOL} quote has source time .* later than its"):
        _export_recording(tmp_path, record)


async def test_exported_decision_cannot_move_earlier(tmp_path: Path) -> None:
    """The export keeps each turn's availability, so an earlier frame refuses it."""
    path = tmp_path / "paper.db"
    await record_session(path, until=SESSION_OPEN + timedelta(minutes=16))
    *_, opened, entry = export_database(path, SESSION_DATE).frames
    [decision] = entry.decisions

    with pytest.raises(ValidationError, match="unavailable"):
        ReplayFrame(at=opened.at, quotes=opened.quotes, decisions=(decision,))


def test_turn_within_one_interval_exports(tmp_path: Path) -> None:
    started_at = SESSION_OPEN + timedelta(seconds=15)
    available_at = SESSION_OPEN + timedelta(seconds=20)

    def record(store: StateStore) -> None:
        _record_startup(store)
        _record_turn(store, started_at=started_at, available_at=available_at)

    frame = _export_recording(tmp_path, record).frames[-1]

    [decision] = frame.decisions
    assert (frame.at, decision.started_at, decision.available_at) == (
        available_at,
        started_at,
        available_at,
    )


def test_spanning_turn_exports(tmp_path: Path) -> None:
    """Quotes arrive between the turn's start and its output."""
    started_at = SESSION_OPEN + timedelta(seconds=5)
    between = SESSION_OPEN + timedelta(seconds=10)
    available_at = SESSION_OPEN + timedelta(seconds=20)

    def record(store: StateStore) -> None:
        _record_startup(store)
        store.upsert_quotes([_quote(between)], received_at=between)
        _record_turn(store, started_at=started_at, available_at=available_at)

    *_, start, quoted, output = _export_recording(tmp_path, record).frames

    assert start == ReplayFrame(at=started_at)
    assert (quoted.at, quoted.quotes) == (between, (_quote(between),))
    [decision] = output.decisions
    assert (output.at, decision.started_at) == (available_at, started_at)


async def test_spanning_session_replays(tmp_path: Path) -> None:
    """Each recorded turn delivers three seconds after the frame it starts at."""
    path = tmp_path / "paper.db"
    await record_session(path, turn_duration=timedelta(seconds=3))

    session = export_database(path, SESSION_DATE)
    result = await run_replay(session)

    with closing(StateStore(path, read_only=True)) as store:
        recorded = store.session_activity(STARTED, SESSION_CLOSE + timedelta(microseconds=1))
    frame_times = {frame.at for frame in session.frames}
    decisions = [(frame.at, decision) for frame in session.frames for decision in frame.decisions]
    assert len(decisions) == 5
    for at, decision in decisions:
        assert decision.started_at is not None
        assert decision.started_at in frame_times
        assert at - decision.started_at == timedelta(seconds=3)
    assert len(recorded.plan_revisions) == 2
    assert result.plan_revisions == recorded.plan_revisions
    assert result.fills == recorded.fills


def test_startup_frame_keeps_earlier_bars(tmp_path: Path) -> None:
    """A bar stored by an earlier session is not received again unless it changed."""
    previous_day = STARTED - timedelta(days=3)  # 16 Nov 2026 is a Monday.
    unchanged = _bar(previous_day)
    last_end = previous_day + timedelta(minutes=15)
    closed_at_startup = _bar(last_end, close=142)

    def record(store: StateStore) -> None:
        store.upsert_bars([unchanged, _bar(last_end)], previous_day + timedelta(minutes=1))
        _record_startup(store)
        store.upsert_bars([unchanged, closed_at_startup], STARTED)

    startup, opened = _export_recording(tmp_path, record).frames

    assert startup.bars == (unchanged, closed_at_startup)
    assert opened.bars == ()


def test_fills_follow_receipt_order(tmp_path: Path) -> None:
    """The broker stamps the second partial fill earlier than the first."""
    first_seen = SESSION_OPEN + timedelta(seconds=5)
    second_seen = SESSION_OPEN + timedelta(seconds=10)
    partial = OrderStatus.PARTIALLY_FILLED

    def record(store: StateStore) -> None:
        _record_startup(store)
        store.record_submitted_order(_order(SESSION_OPEN), seen_at=SESSION_OPEN)
        for seen_at, filled_qty, average, broker_time in (
            (first_seen, 4, 141.0, second_seen),
            (second_seen, 10, 140.4, first_seen),
        ):
            update = _order(
                SESSION_OPEN,
                partial,
                filled_qty=filled_qty,
                avg_fill_price=average,
                updated_at=broker_time,
            )
            _publish_account(store, seen_at, orders=(update,))

    *_, first, second = _export_recording(tmp_path, record).frames

    assert [
        (frame.at, [(fill.qty, fill.price) for fill in frame.fills]) for frame in (first, second)
    ] == [
        (first_seen, [(4, 141.0)]),
        (second_seen, [(6, 140.0)]),
    ]


def _open_position(store: StateStore) -> None:
    held = Position(symbol=SYMBOL, qty=100, avg_cost=141, market_value=14_100)
    _record_startup(store, positions=(held,))


def _failed_turn(store: StateStore) -> None:
    _record_startup(store)
    at = SESSION_OPEN + timedelta(seconds=5)
    _record_turn(store, started_at=at, available_at=at, outcome="failed")


def _interrupted_turn(store: StateStore) -> None:
    _record_startup(store)
    _record_turn(
        store,
        started_at=SESSION_OPEN + timedelta(seconds=5),
        available_at=None,
        outcome="interrupted",
    )


def _account_only_after_first_quotes(store: StateStore) -> None:
    _record_startup(store, account=False)
    _publish_account(store, STARTED + timedelta(seconds=1))


def _started_the_day_before(store: StateStore) -> None:
    previous_day = STARTED - timedelta(days=3)  # 16 Nov 2026 is a Monday.
    store.record_startup_watchlist((SYMBOL,), at=previous_day, fixed=True)
    store.upsert_quotes([_quote(SESSION_OPEN)], received_at=SESSION_OPEN)


def _discovery_startup(store: StateStore) -> None:
    _record_startup(store, fixed=False)


def _restart(store: StateStore) -> None:
    _record_startup(store)
    store.record_startup_watchlist((SYMBOL,), at=SESSION_OPEN, fixed=True)


def _carried_order(store: StateStore) -> None:
    previous_day = STARTED - timedelta(days=3)
    _publish_account(store, previous_day, orders=(_order(previous_day),))
    _record_startup(store)


def _order_first_seen_by_sync(store: StateStore) -> None:
    _record_startup(store)
    _publish_account(store, SESSION_OPEN, orders=(_order(SESSION_OPEN),))


def _unmapped_order_status(store: StateStore) -> None:
    _record_startup(store)
    store.record_submitted_order(_order(SESSION_OPEN), seen_at=SESSION_OPEN)
    later = SESSION_OPEN + timedelta(seconds=5)
    _publish_account(store, later, orders=(_order(SESSION_OPEN, OrderStatus.UNKNOWN),))


def _bar_closing_during_startup(store: StateStore) -> None:
    forming = _bar(STARTED + timedelta(seconds=30))
    _record_startup(store, quotes_at=STARTED + timedelta(minutes=1))
    store.upsert_bars([forming], STARTED)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (_open_position, f"starts with open positions in {SYMBOL}"),
        (_failed_turn, "run 1 failed before applying its proposals"),
        (_interrupted_turn, "run 1 interrupted before applying its proposals"),
        (_account_only_after_first_quotes, "no account history between the startup"),
        (_started_the_day_before, "no core startup was recorded on 2026-11-16"),
        (_discovery_startup, "only fixed-watchlist sessions can be exported"),
        (_restart, "the core started 2 times on 2026-11-16"),
        (_carried_order, "orders order-1 were open before the startup"),
        (_order_first_seen_by_sync, "order order-1 was first seen through a broker sync"),
        (_unmapped_order_status, "order order-1 has unmapped broker status code 99"),
        (_bar_closing_during_startup, "would replay it as closed"),
    ],
)
def test_unsupported_recording_is_refused(
    tmp_path: Path, record: Callable[[StateStore], None], message: str
) -> None:
    with pytest.raises(ReplayError, match=message):
        _export_recording(tmp_path, record)


def test_refuses_older_schema(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    with closing(StateStore(path)) as store:
        _record_startup(store)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA user_version = 9")

    with pytest.raises(ReplayError, match=r"schema v9; exporting needs v10 or later"):
        export_database(path, SESSION_DATE)


def test_missing_database_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(ReplayError, match="cannot read state database"):
        export_database(tmp_path / "absent.db", SESSION_DATE)
