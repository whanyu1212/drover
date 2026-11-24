"""Export recorded sessions from a state database and replay them."""

import asyncio
import json
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Awaitable, Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import ValidationError
from qoder_agent_sdk import SdkMcpTool

from drover.agent.runtime import AgentRole, AgentRun
from drover.broker.fake import FakeBroker
from drover.core.market_calendar import NEW_YORK
from drover.core.models import (
    AgentRunRecord,
    Bar,
    BarInterval,
    CashBalance,
    DecisionTurn,
    ExecutionEvent,
    Order,
    OrderSide,
    OrderStatus,
    PendingTrigger,
    Position,
    Quote,
    SessionActivity,
    TriggerType,
)
from drover.core.store import StateStore
from drover.core.triggers import DEFAULT_TRIGGER_CONFIG, LEGACY_V1_TRIGGER_CONFIG
from drover.research.export import export_database
from drover.research.replay import (
    ReplayError,
    ReplayFrame,
    ReplaySession,
    file_sha256,
    run_replay,
)
from drover.risk.config import DEFAULT_RISK_CONFIG, LEGACY_V1_RISK_CONFIG, RiskConfig
from tests.core.fixed_session import (
    FIRST_BAR_CLOSE,
    SESSION_CLOSE,
    SESSION_OPEN,
    STARTING_CASH,
    SYMBOL,
    Clock,
    Scenario,
    fixed_core,
    paper_account,
    publish_first_bar,
    record_rejected_cancel,
    record_session,
    set_price,
)
from tests.core.fixed_session import (
    decision as run_decision,
)

SESSION_DATE = SESSION_OPEN.date()
STARTED = SESSION_OPEN - timedelta(minutes=30)
REPLAY_CLI = Path(__file__).parents[2] / "scripts" / "replay_session.py"
NEXT_DAY = timedelta(days=1)  # 17 Nov 2026 is a Tuesday.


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
    account: bool = True,
    positions: tuple[Position, ...] = (),
    quotes_at: datetime = STARTED,
) -> None:
    """Write what a starting core records, then the quotes of one later poll."""
    store.record_startup_watchlist((SYMBOL,), at=STARTED, fixed=True)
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
    completed: bool = True,
    consumed_trigger_ids: Sequence[int] = (),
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
            completed=completed,
            decision_turn=DecisionTurn(
                label="SYMBOL_EVAL", available_at=available_at, outcome=outcome
            ),
        ),
        consumed_trigger_ids=consumed_trigger_ids,
    )


def _record_news(store: StateStore, at: datetime, *, symbol: str | None = SYMBOL) -> int:
    trigger = store.add_trigger(
        PendingTrigger(
            type=TriggerType.NEWS,
            symbol=symbol,
            ts=at,
            details={"count": 1, "headline": "Order win", "source": "Wire"},
        )
    )
    assert trigger.trigger_id is not None
    return trigger.trigger_id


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


@dataclass(frozen=True)
class TwoDays:
    """Two sessions recorded on one database, and its backup from between them."""

    recorded: Path
    pre_session: Path


def _backup(source: Path, target: Path) -> Path:
    """Copy a database the way the runbook's `.backup` does."""
    with closing(sqlite3.connect(source)) as db, closing(sqlite3.connect(target)) as copy:
        db.backup(copy)
    return target


async def _record_two_days(
    tmp_path: Path, first: Scenario = "stop_exit", second: Scenario = "stop_exit"
) -> TwoDays:
    path = tmp_path / "paper.db"
    account = paper_account()
    await record_session(path, account=account, scenario=first)
    pre_session = _backup(path, tmp_path / "pre-session.db")
    await record_session(path, account=account, days_later=1, scenario=second)
    return TwoDays(path, pre_session)


@pytest.fixture
async def two_days(tmp_path: Path) -> TwoDays:
    return await _record_two_days(tmp_path)


def _second_day_activity(path: Path) -> SessionActivity:
    with closing(StateStore(path, read_only=True)) as store:
        return store.session_activity(
            STARTED + NEXT_DAY, SESSION_CLOSE + NEXT_DAY + timedelta(microseconds=1)
        )


def _export_second_day(days: TwoDays, initial_state: Path | None = None) -> ReplaySession:
    return export_database(
        days.recorded, SESSION_DATE + NEXT_DAY, initial_state=initial_state or days.pre_session
    )


async def test_second_day_replays(two_days: TwoDays) -> None:
    """Day two's plan IDs continue from day one's, and the replay numbers them the same."""
    session = _export_second_day(two_days)
    result = await run_replay(session, initial_state=two_days.pre_session)

    recorded = _second_day_activity(two_days.recorded)
    assert session.initial_state_sha256 == file_sha256(two_days.pre_session)
    assert [order.ref for order in recorded.orders] == ["plan-3:1", "plan-4:1"]
    assert [intent.ref for intent in result.order_intents] == [
        order.ref for order in recorded.orders
    ]
    assert result.plan_revisions == recorded.plan_revisions
    assert result.fills == recorded.fills
    assert result.report is not None


async def test_second_day_without_pre_session(two_days: TwoDays) -> None:
    with pytest.raises(
        ReplayError, match=r"plan revision 2 at .* precedes the startup .* pre-session database"
    ):
        export_database(two_days.recorded, SESSION_DATE + NEXT_DAY)


async def test_carried_position_exits_at_stop(tmp_path: Path) -> None:
    """Day one holds its entry overnight; day two's stop sells the carried quantity."""
    days = await _record_two_days(tmp_path, "hold_overnight", "carried_stop")

    session = _export_second_day(days)
    result = await run_replay(session, initial_state=days.pre_session)

    recorded = _second_day_activity(days.recorded)
    [held] = session.starting_positions
    assert (held.symbol, held.avg_cost) == (SYMBOL, 142.20)
    assert held.qty > 100
    [exit_order] = result.order_intents
    assert (exit_order.side, exit_order.qty) == (OrderSide.SELL, held.qty)
    assert [(fill.ref, fill.qty) for fill in result.fills] == [(exit_order.ref, held.qty)]
    assert result.fills == recorded.fills
    assert result.plan_revisions == recorded.plan_revisions


async def _taken_after_startup(days: TwoDays, tmp_path: Path) -> Path:
    return _backup(days.recorded, tmp_path / "late.db")


async def _taken_mid_first_day(_: TwoDays, tmp_path: Path) -> Path:
    """A recording of day one up to its entry: the same records, without the stop exit."""
    path = tmp_path / "early.db"
    await record_session(path, until=SESSION_OPEN + timedelta(minutes=16))
    return _backup(path, tmp_path / "early-backup.db")


def _edited_copy(days: TwoDays, path: Path, *statements: str) -> Path:
    """A copy of the pre-session database with the same record keys and edited contents."""
    _backup(days.pre_session, path)
    with closing(sqlite3.connect(path)) as db:
        # Leave no -wal beside the copy, which the exporter would refuse first.
        db.execute("PRAGMA journal_mode = DELETE")
        for statement in statements:
            db.execute(statement)
        db.commit()
    return path


async def _changed_plan_contents(days: TwoDays, tmp_path: Path) -> Path:
    return _edited_copy(
        days,
        tmp_path / "other-plans.db",
        "UPDATE plan_history SET stop_price = stop_price - 1",
        "UPDATE symbol_plans SET stop_price = stop_price - 1",
    )


async def _changed_active_plan(days: TwoDays, tmp_path: Path) -> Path:
    return _edited_copy(
        days, tmp_path / "other-active.db", "UPDATE symbol_plans SET thesis = 'another thesis'"
    )


async def _beside_wal(days: TwoDays, _: Path) -> Path:
    days.pre_session.with_name(f"{days.pre_session.name}-wal").touch()
    return days.pre_session


@pytest.mark.parametrize(
    ("pre_session", "message"),
    [
        (_beside_wal, "has a -wal file beside it"),
        (_taken_after_startup, "holds a plan revision at .* it was taken after the session"),
        (_taken_mid_first_day, "missing the plan revision at .* taken before the session"),
        (_changed_plan_contents, "holds a plan revision at .* whose content differs"),
        (_changed_active_plan, "active plan for .* not its latest recorded plan revision"),
    ],
)
async def test_wrong_pre_session_refused(
    two_days: TwoDays,
    tmp_path: Path,
    pre_session: Callable[[TwoDays, Path], Awaitable[Path]],
    message: str,
) -> None:
    initial_state = await pre_session(two_days, tmp_path)
    with pytest.raises(ReplayError, match=message):
        _export_second_day(two_days, initial_state)


type _ReplayInput = tuple[ReplaySession, Path | None]


def _other_file(days: TwoDays, session: ReplaySession) -> _ReplayInput:
    return session, days.recorded


def _no_file(_: TwoDays, session: ReplaySession) -> _ReplayInput:
    return session, None


def _unexpected_file(days: TwoDays, session: ReplaySession) -> _ReplayInput:
    return session.model_copy(update={"initial_state_sha256": None}), days.pre_session


@pytest.mark.parametrize(
    ("replay_input", "message"),
    [
        (_other_file, r"has SHA-256 [0-9a-f]{12}, but the fixture expects [0-9a-f]{12}"),
        (_no_file, "starts from a pre-session database .* but none was given"),
        (_unexpected_file, "starts from an empty store, but pre-session database"),
    ],
)
async def test_initial_state_mismatch_fails(
    two_days: TwoDays,
    replay_input: Callable[[TwoDays, ReplaySession], _ReplayInput],
    message: str,
) -> None:
    session, initial_state = replay_input(two_days, _export_second_day(two_days))
    with pytest.raises(ReplayError, match=message):
        await run_replay(session, initial_state=initial_state)


async def test_second_day_replay_repeats(two_days: TwoDays) -> None:
    """Replaying leaves the pre-session database as it was."""
    session = _export_second_day(two_days)
    digest = file_sha256(two_days.pre_session)

    first = await run_replay(session, initial_state=two_days.pre_session)
    second = await run_replay(session, initial_state=two_days.pre_session)

    assert first.model_dump_json() == second.model_dump_json()
    assert file_sha256(two_days.pre_session) == digest


async def test_session_config_replays(tmp_path: Path) -> None:
    """The session's config reaches the replayed plans; its kill switch path does not."""
    config = RiskConfig(max_daily_credits=200)
    path = tmp_path / "paper.db"
    await record_session(path, risk_config=config)

    with_kill_switch = config.model_copy(update={"kill_switch_path": tmp_path / "KILL"})
    session = export_database(path, SESSION_DATE, risk_config=with_kill_switch)
    result = await run_replay(session)

    assert session.risk_config == config
    assert config.config_hash() != DEFAULT_RISK_CONFIG.config_hash()
    assert {plan.config_hash for plan in result.plan_revisions} == {config.config_hash()}
    # The CLI drops defaults from the fixture; the config must still be written in full.
    written = json.loads(session.model_dump_json(exclude_defaults=True))["risk_config"]
    assert written["max_symbol_weight"] == config.max_symbol_weight
    assert "kill_switch_path" not in written
    assert (
        ReplaySession.model_validate_json(session.model_dump_json(exclude_defaults=True)) == session
    )


async def test_trigger_config_serialized_in_full(tmp_path: Path) -> None:
    """Export writes trigger_config in full so later default changes never shift replays."""
    path = tmp_path / "paper.db"
    await record_session(path)

    default_session = export_database(path, SESSION_DATE)
    assert default_session.trigger_config == DEFAULT_TRIGGER_CONFIG
    written = json.loads(default_session.model_dump_json(exclude_defaults=True))["trigger_config"]
    assert written == DEFAULT_TRIGGER_CONFIG.model_dump(mode="json")
    assert (
        ReplaySession.model_validate_json(default_session.model_dump_json(exclude_defaults=True))
        == default_session
    )

    legacy_session = export_database(path, SESSION_DATE, trigger_config=LEGACY_V1_TRIGGER_CONFIG)
    assert legacy_session.trigger_config == LEGACY_V1_TRIGGER_CONFIG


async def test_risk_config_serialized_with_entry_pace_on_export(tmp_path: Path) -> None:
    """Export freezes DEFAULT_RISK_CONFIG in full, including max_new_entries_per_window."""
    path = tmp_path / "paper.db"
    await record_session(path)

    exported = export_database(path, SESSION_DATE)
    assert exported.risk_config == DEFAULT_RISK_CONFIG
    written = json.loads(exported.model_dump_json(exclude_defaults=True))["risk_config"]
    assert written["max_new_entries_per_window"] == DEFAULT_RISK_CONFIG.max_new_entries_per_window
    assert written["entry_pace_window_minutes"] == DEFAULT_RISK_CONFIG.entry_pace_window_minutes

    assert LEGACY_V1_RISK_CONFIG.max_new_entries_per_window is None


async def test_mismatched_config_refused(tmp_path: Path) -> None:
    path = tmp_path / "paper.db"
    await record_session(path)
    config = RiskConfig(max_daily_credits=200)

    with pytest.raises(
        ReplayError,
        match=f"hash {config.config_hash()} matches none .* {DEFAULT_RISK_CONFIG.config_hash()}",
    ):
        export_database(path, SESSION_DATE, risk_config=config)


async def test_cli_replays_second_day(two_days: TwoDays, tmp_path: Path) -> None:
    config = tmp_path / "session.json"
    config.write_text('{"kill_switch_path": "data/KILL"}')
    exported = tmp_path / "second-day.json"

    def run(*args: str) -> bytes:
        completed = subprocess.run(
            [sys.executable, str(REPLAY_CLI), *args], capture_output=True, check=True, timeout=60
        )
        return completed.stdout

    run(
        "export",
        str(two_days.recorded),
        (SESSION_DATE + NEXT_DAY).isoformat(),
        "--initial-db",
        str(two_days.pre_session),
        "--config",
        str(config),
        "--output",
        str(exported),
    )
    replayed = run("replay", str(exported), "--initial-db", str(two_days.pre_session))

    session = ReplaySession.model_validate_json(exported.read_bytes())
    assert session.risk_config == RiskConfig()
    assert b'"ref": "plan-3:1"' in replayed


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


async def test_rejected_cancel_replays(tmp_path: Path) -> None:
    """A cancel the live broker rejected replays as rejected; the hidden fill still lands."""
    path = tmp_path / "paper.db"
    await record_rejected_cancel(path)

    session = export_database(path, SESSION_DATE)
    assert session.rejected_cancels == ("plan-1:1",)
    result = await run_replay(session)

    with closing(StateStore(path, read_only=True)) as store:
        recorded = store.session_activity(STARTED, SESSION_CLOSE + timedelta(microseconds=1))
    failed = [event for event in recorded.events if event.kind == "CANCEL_FAILED"]
    assert failed
    assert {(event.ref, event.detail) for event in failed} == {
        ("plan-1:1", "broker rejected cancellation")
    }
    assert [
        (order.symbol, order.side, order.qty, order.limit_price, order.ref)
        for order in recorded.orders
    ] == [
        (intent.symbol, intent.side, intent.qty, intent.limit_price, intent.ref)
        for intent in result.order_intents
    ]
    assert result.plan_revisions == recorded.plan_revisions
    assert result.fills == recorded.fills

    stripped = session.model_copy(update={"rejected_cancels": ()})
    with pytest.raises(ReplayError, match="cannot apply fill"):
        await run_replay(stripped)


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


def test_rejects_pre_open_quote_past_open(tmp_path: Path) -> None:
    def record(store: StateStore) -> None:
        _record_startup(store)
        pre_open = SESSION_OPEN - timedelta(minutes=5)
        past_open = _quote(pre_open, ts=SESSION_OPEN + timedelta(seconds=1))
        store.upsert_quotes([past_open], received_at=pre_open)

    with pytest.raises(
        ReplayError, match=f"{SYMBOL} quote has source time .* later than the session open"
    ):
        _export_recording(tmp_path, record)


async def test_exports_pre_open_quote_at_open(tmp_path: Path) -> None:
    """A recorded pre-open poll stamped at the open exports and replays to the recording."""
    path = tmp_path / "paper.db"
    pre_open = SESSION_OPEN - timedelta(minutes=5)
    entry_at = FIRST_BAR_CLOSE + timedelta(seconds=6)
    fill_at = entry_at + timedelta(seconds=5)
    clock = Clock(STARTED)
    broker = FakeBroker(cash=STARTING_CASH, clock=clock)
    set_price(broker, STARTED, 141.0)
    with closing(StateStore(path)) as store:
        core = fixed_core(store, broker, clock, run_decision)
        await core.startup()
        for at in (pre_open, SESSION_OPEN, entry_at, fill_at):
            clock.now = at
            if at in (pre_open, SESSION_OPEN):
                set_price(broker, SESSION_OPEN, 141.5)
            elif at == entry_at:
                publish_first_bar(broker, entry_at)
            elif at == fill_at:
                [order] = store.orders(open_only=True)
                broker.fill(order.order_id, 100, 142.20)
            await core.step()
        recorded = store.session_activity(STARTED, fill_at + timedelta(microseconds=1))

    exported = export_database(path, SESSION_DATE)
    pre_open_frame = next(frame for frame in exported.frames if frame.at == pre_open)
    assert [quote.ts for quote in pre_open_frame.quotes] == [SESSION_OPEN]

    result = await run_replay(exported)
    assert result.plan_revisions == recorded.plan_revisions
    assert result.fills == recorded.fills
    assert [
        (order.symbol, order.side, order.qty, order.limit_price, order.ref)
        for order in recorded.orders
    ] == [
        (intent.symbol, intent.side, intent.qty, intent.limit_price, intent.ref)
        for intent in result.order_intents
    ]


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


_NEWS_AT = SESSION_OPEN + timedelta(seconds=2)
_AFTER_NEWS = SESSION_OPEN + timedelta(seconds=5)
_TURN_START = SESSION_OPEN + timedelta(seconds=10)


@pytest.mark.parametrize(
    ("consumer", "until", "expected_at"),
    [
        ("run", None, _TURN_START),
        ("core", None, _AFTER_NEWS),
        ("nobody", None, _AFTER_NEWS),
        ("run", _TURN_START, None),
    ],
)
def test_news_trigger_placement(
    tmp_path: Path,
    consumer: Literal["run", "core", "nobody"],
    until: datetime | None,
    expected_at: datetime | None,
) -> None:
    """A consuming run's start frame takes its news; otherwise the next frame does.

    A window that ends before the consuming run's output drops the run and its news.
    """
    path = tmp_path / "recording.db"
    with closing(StateStore(path)) as store:
        _record_startup(store)
        trigger_id = _record_news(store, _NEWS_AT)
        for at in (_AFTER_NEWS, _TURN_START):
            store.upsert_quotes([_quote(at)], received_at=at)
        if consumer == "core":
            store.consume_triggers([trigger_id])
        _record_turn(
            store,
            started_at=_TURN_START,
            available_at=_TURN_START + timedelta(seconds=2),
            consumed_trigger_ids=(trigger_id,) if consumer == "run" else (),
        )

    session = export_database(
        path, SESSION_DATE, until=None if until is None else until.astimezone(NEW_YORK).time()
    )

    placed = [(frame.at, news) for frame in session.frames for news in frame.news]
    if expected_at is None:
        assert session.frames[-1].at == _TURN_START
        assert placed == []
        return
    [(at, news)] = placed
    assert (at, news.symbol, news.ts) == (expected_at, SYMBOL, _NEWS_AT)
    assert news.details == {"count": 1, "headline": "Order win", "source": "Wire"}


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


_TICK_AT = SESSION_OPEN + timedelta(seconds=4)
_RECEIPT = SESSION_OPEN + timedelta(seconds=5)


def _record_trigger(store: StateStore, trigger_type: TriggerType, at: datetime) -> None:
    store.add_trigger(PendingTrigger(type=trigger_type, symbol=SYMBOL, ts=at, details={}))


@pytest.mark.parametrize(
    ("trigger_type", "tick_at"),
    [
        (TriggerType.PRICE_BREAK, _TICK_AT),
        (TriggerType.STOP_EXIT, _TICK_AT),
        (TriggerType.FILL, None),
        (TriggerType.BAR_CLOSE, None),
        (TriggerType.NEWS, None),
    ],
)
def test_tick_start_from_triggers(
    tmp_path: Path, trigger_type: TriggerType, tick_at: datetime | None
) -> None:
    """Only the triggers a tick stamps with its start anchor the next quote receipt."""

    def record(store: StateStore) -> None:
        _record_startup(store)
        _record_trigger(store, trigger_type, _TICK_AT)
        store.upsert_quotes([_quote(_RECEIPT)], received_at=_RECEIPT)

    *_, opened, received = _export_recording(tmp_path, record).frames

    assert (opened.at, opened.tick_at) == (SESSION_OPEN, None)
    assert (received.at, received.tick_at) == (_RECEIPT, tick_at)


def test_restart_takes_no_tick_start(tmp_path: Path) -> None:
    """A restart's first quotes come from its rebuild, not from a tick."""

    def record(store: StateStore) -> None:
        _record_startup(store)
        store.record_startup_watchlist(
            (SYMBOL,), at=SESSION_OPEN + timedelta(seconds=1), fixed=True
        )
        _record_trigger(store, TriggerType.PRICE_BREAK, _TICK_AT)
        store.upsert_quotes([_quote(_RECEIPT)], received_at=_RECEIPT)

    restart = _export_recording(tmp_path, record).frames[-1]

    assert (restart.at, restart.restart, restart.tick_at) == (_RECEIPT, True, None)


_FIRST_BARS = SESSION_OPEN + timedelta(seconds=6)
_LAST_BARS = SESSION_OPEN + timedelta(seconds=8)
_AFTER_TICK = SESSION_OPEN + timedelta(seconds=10)


def _record_bar_tick(store: StateStore, stamps: Sequence[tuple[TriggerType, datetime]]) -> None:
    """Record a bar tick's two bar receipts between quote receipts, and the given triggers.

    A turn starts at 14:30:05 and delivers at 14:30:07, between the bar receipts.
    """
    _record_startup(store)
    for trigger_type, at in stamps:
        _record_trigger(store, trigger_type, at)
    _record_turn(
        store,
        started_at=SESSION_OPEN + timedelta(seconds=5),
        available_at=SESSION_OPEN + timedelta(seconds=7),
    )
    bar = _bar(SESSION_OPEN)
    store.upsert_bars([bar], _FIRST_BARS)
    store.upsert_bars([bar.model_copy(update={"symbol": "US.SPY"})], _LAST_BARS)
    store.upsert_quotes([_quote(_AFTER_TICK)], received_at=_AFTER_TICK)


@pytest.mark.parametrize(
    ("stamps", "inside", "tick_at"),
    [
        (
            ((TriggerType.BAR_CLOSE, _TICK_AT), (TriggerType.VOL_SPIKE, _TICK_AT)),
            (True, True, True),
            _TICK_AT,
        ),
        # Without a stamp the tick is known to have started only by its first bar receipt.
        ((), (False, True, True), None),
    ],
)
def test_bar_tick_frames(
    tmp_path: Path,
    stamps: Sequence[tuple[TriggerType, datetime]],
    inside: tuple[bool, ...],
    tick_at: datetime | None,
) -> None:
    """Frames inside the tick, a turn's among them, are marked; its last receipt is not."""
    session = _export_recording(tmp_path, partial(_record_bar_tick, stamps=stamps))

    *_, opened, started, first, output, last, after = session.frames
    assert [frame.at for frame in (opened, first, last, after)] == [
        SESSION_OPEN,
        _FIRST_BARS,
        _LAST_BARS,
        _AFTER_TICK,
    ]
    [decision] = output.decisions
    assert decision.started_at == started.at == SESSION_OPEN + timedelta(seconds=5)
    assert tuple(frame.tick_open for frame in (started, first, output)) == inside
    assert [(frame.tick_open, frame.tick_at) for frame in (opened, last, after)] == [
        (False, None),
        (False, tick_at),
        (False, None),
    ]


def _disagreeing_tick_starts(store: StateStore) -> None:
    _record_startup(store)
    _record_trigger(store, TriggerType.PRICE_BREAK, _TICK_AT - timedelta(seconds=1))
    _record_trigger(store, TriggerType.STOP_EXIT, _TICK_AT)
    store.upsert_quotes([_quote(_RECEIPT)], received_at=_RECEIPT)


def _open_position(store: StateStore) -> None:
    held = Position(symbol=SYMBOL, qty=100, avg_cost=141, market_value=14_100)
    _record_startup(store, positions=(held,))


def _incomplete_turn(store: StateStore) -> None:
    _record_startup(store)
    at = SESSION_OPEN + timedelta(seconds=5)
    _record_turn(store, started_at=at, available_at=at, outcome="returned", completed=False)


def _account_only_after_first_quotes(store: StateStore) -> None:
    _record_startup(store, account=False)
    _publish_account(store, STARTED + timedelta(seconds=1))


def _started_the_day_before(store: StateStore) -> None:
    previous_day = STARTED - timedelta(days=3)  # 16 Nov 2026 is a Monday.
    store.record_startup_watchlist((SYMBOL,), at=previous_day, fixed=True)
    store.upsert_quotes([_quote(SESSION_OPEN)], received_at=SESSION_OPEN)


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


def _news_without_symbol(store: StateStore) -> None:
    _record_startup(store)
    _record_news(store, SESSION_OPEN, symbol=None)


def _bar_closing_during_startup(store: StateStore) -> None:
    forming = _bar(STARTED + timedelta(seconds=30))
    _record_startup(store, quotes_at=STARTED + timedelta(minutes=1))
    store.upsert_bars([forming], STARTED)


def _cancel_event(store: StateStore, kind: str, detail: str, ref: str, at: datetime) -> None:
    store.record_execution_event(
        ExecutionEvent(kind=kind, symbol=SYMBOL, detail=detail, order_id="order-1", ref=ref, at=at)
    )


def _record_tick_receipt(store: StateStore, at: datetime) -> None:
    """Record the quotes of the tick whose start stamped the cancels before `at`."""
    store.upsert_quotes([_quote(at)], received_at=at)


def _unknown_cancel(store: StateStore) -> None:
    _record_startup(store)
    _cancel_event(
        store,
        "CANCEL_FAILED",
        "cancel outcome unknown; awaiting broker sync",
        "plan-1:1",
        SESSION_OPEN,
    )


def _cancel_both_ways(store: StateStore) -> None:
    _record_startup(store)
    _cancel_event(store, "CANCEL_FAILED", "broker rejected cancellation", "plan-1:1", SESSION_OPEN)
    _cancel_event(
        store,
        "CANCELLED",
        "superseded plan revision",
        "plan-1:1",
        SESSION_OPEN + timedelta(seconds=5),
    )
    _record_tick_receipt(store, SESSION_OPEN + timedelta(seconds=10))


def test_rejected_cancels_export_sorted(tmp_path: Path) -> None:
    """Rejected cancels export sorted and unique; an accepted cancel alone exports none."""

    def record(store: StateStore) -> None:
        _record_startup(store)
        _cancel_event(store, "CANCELLED", "superseded plan revision", "plan-2:1", SESSION_OPEN)
        for seconds, ref in (
            (1, "plan-9:1"),
            (2, "plan-1:1"),
            (3, "plan-9:1"),
        ):
            _cancel_event(
                store,
                "CANCEL_FAILED",
                "broker rejected cancellation",
                ref,
                SESSION_OPEN + timedelta(seconds=seconds),
            )
        _record_tick_receipt(store, SESSION_OPEN + timedelta(seconds=10))

    assert _export_recording(tmp_path, record).rejected_cancels == ("plan-1:1", "plan-9:1")


@pytest.mark.parametrize(
    ("until_minutes", "expected"),
    [(1, ()), (2, ("plan-1:1",)), (None, ("plan-1:1",))],
)
def test_rejection_follows_tick_receipt(
    tmp_path: Path, until_minutes: int | None, expected: tuple[str, ...]
) -> None:
    """A cancel belongs to the tick whose quotes arrive next, not to its own stamp.

    The cancel is stamped with its tick's start, exactly at the 09:31 cut, but the tick's
    quotes arrive two seconds later, so a window ending at 09:31 leaves the tick out.
    Without a cut, a cancel after the date's last receipt is still kept.
    """
    cut = SESSION_OPEN + timedelta(minutes=1)
    path = tmp_path / "recording.db"
    with closing(StateStore(path)) as store:
        _record_startup(store)
        _cancel_event(store, "CANCEL_FAILED", "broker rejected cancellation", "plan-1:1", cut)
        if until_minutes is not None:
            _record_tick_receipt(store, cut + timedelta(seconds=2))

    until = (
        None
        if until_minutes is None
        else (SESSION_OPEN + timedelta(minutes=until_minutes)).astimezone(NEW_YORK).time()
    )
    assert export_database(path, SESSION_DATE, until=until).rejected_cancels == expected


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (_open_position, f"starts with open positions in {SYMBOL}"),
        (_incomplete_turn, "run 1 did not finish processing its proposals"),
        (_account_only_after_first_quotes, "no account history between the startup"),
        (_started_the_day_before, "no core startup was recorded on 2026-11-16"),
        (_carried_order, "orders order-1 were open before the startup"),
        (_order_first_seen_by_sync, "order order-1 was first seen through a broker sync"),
        (_unmapped_order_status, "order order-1 has unmapped broker status code 99"),
        (_bar_closing_during_startup, "would replay it as closed"),
        (_news_without_symbol, "NEWS trigger 1 at .* has no symbol"),
        (
            _disagreeing_tick_starts,
            r"quotes received at 2026-11-16T14:30:05\+00:00 follow triggers stamped with "
            r"different tick starts: 2026-11-16T14:30:03\+00:00, 2026-11-16T14:30:04\+00:00",
        ),
        (_unknown_cancel, r"cancel of plan-1:1 at .* cannot know that outcome"),
        (_cancel_both_ways, "both rejected and accepted"),
        (
            partial(
                _record_bar_tick,
                stamps=(
                    (TriggerType.BAR_CLOSE, _TICK_AT - timedelta(seconds=1)),
                    (TriggerType.VOL_SPIKE, _TICK_AT),
                ),
            ),
            r"bar tick received from 2026-11-16T14:30:06\+00:00 to 2026-11-16T14:30:08\+00:00 "
            r"follows triggers stamped with different tick starts: 2026-11-16T14:30:03\+00:00, "
            r"2026-11-16T14:30:04\+00:00",
        ),
        (
            partial(
                _record_bar_tick,
                stamps=((TriggerType.BAR_CLOSE, SESSION_OPEN - timedelta(seconds=1)),),
            ),
            r"started at 2026-11-16T14:29:59\+00:00, before the quotes received at "
            r"2026-11-16T14:30:00\+00:00; replay cannot reproduce a tick that polled quotes",
        ),
        (
            partial(
                _record_bar_tick,
                stamps=((TriggerType.VOL_SPIKE, _FIRST_BARS + timedelta(seconds=1)),),
            ),
            r"stamped at 2026-11-16T14:30:07\+00:00, not before its first bar receipt, so its "
            "bar poll failed part-way",
        ),
    ],
)
def test_unsupported_recording_is_refused(
    tmp_path: Path, record: Callable[[StateStore], None], message: str
) -> None:
    with pytest.raises(ReplayError, match=message):
        _export_recording(tmp_path, record)


def test_window_drops_later_failure(tmp_path: Path) -> None:
    """An incomplete turn after the window leaves no output inside it to refuse."""
    path = tmp_path / "recording.db"
    with closing(StateStore(path)) as store:
        _record_startup(store)
        _record_turn(
            store,
            started_at=SESSION_OPEN,
            available_at=SESSION_OPEN + timedelta(seconds=5),
            outcome="returned",
            completed=False,
        )
        store.upsert_quotes(
            [_quote(SESSION_OPEN + timedelta(seconds=5))],
            received_at=SESSION_OPEN + timedelta(seconds=5),
        )

    session = export_database(path, SESSION_DATE, until=SESSION_OPEN.astimezone(NEW_YORK).time())

    assert session.frames[-1].at == SESSION_OPEN
    assert not any(frame.decisions for frame in session.frames)
    with pytest.raises(ReplayError, match="run 1 did not finish processing its proposals"):
        export_database(path, SESSION_DATE)


async def test_exports_failed_turn_and_retry(tmp_path: Path) -> None:
    """A failed Decision turn exports, keeps its triggers pending, and replays to the retry."""
    path = tmp_path / "paper.db"
    entry_at = FIRST_BAR_CLOSE + timedelta(seconds=6)
    backoff_at = entry_at + timedelta(seconds=3)
    retry_at = entry_at + timedelta(seconds=5)
    fill_at = entry_at + timedelta(seconds=10)
    clock = Clock(STARTED)
    broker = FakeBroker(cash=STARTING_CASH, clock=clock)
    set_price(broker, STARTED, 141.0)
    attempts = 0

    async def fail_once(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient runner failure")
        return await run_decision(role, prompt, tools)

    with closing(StateStore(path)) as store:
        core = fixed_core(store, broker, clock, fail_once)
        await core.startup()
        for at in (SESSION_OPEN, entry_at, backoff_at, retry_at, fill_at):
            clock.now = at
            if at == entry_at:
                publish_first_bar(broker, entry_at)
            elif at == fill_at:
                [order] = store.orders(open_only=True)
                broker.fill(order.order_id, 100, 142.20)
            await core.step()
        recorded = store.session_activity(STARTED, fill_at + timedelta(microseconds=1))

    exported = export_database(path, SESSION_DATE)
    outcomes = [d.outcome for frame in exported.frames for d in frame.decisions]
    assert outcomes == ["failed", "returned", "returned"]

    result = await run_replay(exported)
    assert result.plan_revisions == recorded.plan_revisions
    assert result.fills == recorded.fills
    assert [
        (order.symbol, order.side, order.qty, order.limit_price, order.ref)
        for order in recorded.orders
    ] == [
        (intent.symbol, intent.side, intent.qty, intent.limit_price, intent.ref)
        for intent in result.order_intents
    ]


async def test_exports_interrupted_turn_and_restart(tmp_path: Path) -> None:
    """An interrupted Decision turn exports, leaves triggers pending, and replays past restart."""
    path = tmp_path / "paper.db"
    entry_at = FIRST_BAR_CLOSE + timedelta(seconds=6)
    restarted_at = entry_at + timedelta(seconds=4)
    retry_at = entry_at + timedelta(seconds=6)
    fill_at = entry_at + timedelta(seconds=11)
    clock = Clock(STARTED)
    broker = FakeBroker(cash=STARTING_CASH, clock=clock)
    set_price(broker, STARTED, 141.0)

    async def interrupt_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        clock.now += timedelta(seconds=2)
        raise asyncio.CancelledError("session interrupted")

    with closing(StateStore(path)) as store:
        core = fixed_core(store, broker, clock, interrupt_runner)
        await core.startup()
        clock.now = SESSION_OPEN
        await core.step()
        clock.now = entry_at
        publish_first_bar(broker, entry_at)
        with pytest.raises(asyncio.CancelledError):
            await core.step()

        clock.now = restarted_at
        restarted = fixed_core(store, broker, clock, run_decision)
        await restarted.startup()
        for at in (retry_at, fill_at):
            clock.now = at
            if at == fill_at:
                [order] = store.orders(open_only=True)
                broker.fill(order.order_id, 100, 142.20)
            await restarted.step()
        recorded = store.session_activity(STARTED, fill_at + timedelta(microseconds=1))

    exported = export_database(path, SESSION_DATE)
    decisions = [d for frame in exported.frames for d in frame.decisions]
    assert [(d.outcome, d.available_at) for d in decisions] == [
        ("interrupted", None),
        ("returned", retry_at),
        ("returned", fill_at),
    ]

    result = await run_replay(exported)
    assert result.plan_revisions == recorded.plan_revisions
    assert result.fills == recorded.fills
    assert [
        (order.symbol, order.side, order.qty, order.limit_price, order.ref)
        for order in recorded.orders
    ] == [
        (intent.symbol, intent.side, intent.qty, intent.limit_price, intent.ref)
        for intent in result.order_intents
    ]


async def test_news_failed_turn_and_until(tmp_path: Path) -> None:
    """A NEWS-triggered failed turn keeps its NEWS trigger even when `--until` drops the retry."""
    path = tmp_path / "paper.db"
    news_at = SESSION_OPEN + timedelta(seconds=2)
    fail_at = SESSION_OPEN + timedelta(seconds=5)
    retry_at = SESSION_OPEN + timedelta(seconds=10)
    clock = Clock(STARTED)
    broker = FakeBroker(cash=STARTING_CASH, clock=clock)
    set_price(broker, STARTED, 141.0)
    attempts = 0

    async def fail_first(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient news turn failure")
        return await run_decision(role, prompt, tools)

    with closing(StateStore(path)) as store:
        core = fixed_core(store, broker, clock, fail_first)
        await core.startup()
        clock.now = SESSION_OPEN
        await core.step()
        clock.now = news_at
        _record_news(store, news_at)
        for at in (fail_at, retry_at):
            clock.now = at
            await core.step()
        recorded = store.session_activity(STARTED, retry_at + timedelta(microseconds=1))

    exported = export_database(path, SESSION_DATE)
    assert [(frame.at, len(frame.news)) for frame in exported.frames if frame.news] == [
        (fail_at, 1)
    ]
    result = await run_replay(exported)
    assert result.plan_revisions == recorded.plan_revisions

    cut = export_database(
        path, SESSION_DATE, until=(retry_at - timedelta(seconds=1)).astimezone(NEW_YORK).time()
    )
    assert [(frame.at, len(frame.news)) for frame in cut.frames if frame.news] == [(fail_at, 1)]
    assert [(d.outcome, frame.at) for frame in cut.frames for d in frame.decisions] == [
        ("failed", fail_at)
    ]
    cut_result = await run_replay(cut)
    assert cut_result.plan_revisions == ()


def test_until_drops_mid_interrupted_turn(tmp_path: Path) -> None:
    """A window ending before an interrupted turn's end drops it; full export keeps it."""
    path = tmp_path / "recording.db"
    started_at = SESSION_OPEN + timedelta(seconds=5)
    ended_at = started_at + timedelta(seconds=4)
    with closing(StateStore(path)) as store:
        _record_startup(store)
        store.record_agent_run(
            AgentRunRecord(
                lane=2,
                role="decision",
                symbols=(SYMBOL,),
                prompt="",
                accepted_count=0,
                duration_s=4.0,
                started_at=started_at,
                completed=False,
                decision_turn=DecisionTurn(
                    label="SYMBOL_EVAL", available_at=None, outcome="interrupted"
                ),
            )
        )

    cut = export_database(
        path, SESSION_DATE, until=(started_at + timedelta(seconds=2)).astimezone(NEW_YORK).time()
    )
    assert not any(frame.decisions for frame in cut.frames)

    full = export_database(path, SESSION_DATE)
    assert [(frame.at, d.outcome) for frame in full.frames for d in frame.decisions] == [
        (ended_at, "interrupted")
    ]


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
