import asyncio
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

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
    PendingTrigger,
    PlanStance,
    PlanUpdate,
    PortfolioRiskMode,
    Position,
    Quote,
    RankedCandidate,
    RiskInputs,
    RiskStateSnapshot,
    RiskTransition,
    SessionReport,
    TriggerType,
    Urgency,
    WatchlistEntry,
)
from drover.core.store import STATE_SCHEMA_VERSION, AccountBindingError, StateStore
from drover.research.attribution import build_session_report

T0 = datetime(2026, 11, 16, 15, 0, tzinfo=UTC)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "state" / "drover.db"


@pytest.fixture
def store(db_path: Path) -> StateStore:
    return StateStore(db_path)


def _bar(end: datetime, close: float = 100.0) -> Bar:
    return Bar(
        symbol="US.AAPL",
        interval=BarInterval.M15,
        end=end,
        open=close,
        high=close + 1,
        low=close - 1,
        close=close,
        volume=1000,
    )


def _order(**overrides: Any) -> Order:
    fields: dict[str, Any] = {
        "order_id": "1",
        "symbol": "US.AAPL",
        "side": OrderSide.BUY,
        "qty": 10,
        "limit_price": 101.0,
        "status": OrderStatus.SUBMITTED,
        "status_code": 2,
        "filled_qty": 0,
        "avg_fill_price": None,
        "ref": "plan-1:1",
        "created_at": T0,
        "updated_at": T0,
    }
    fields.update(overrides)
    return Order(**fields)


def _plan_update(**overrides: Any) -> PlanUpdate:
    fields: dict[str, Any] = {
        "symbol": "US.NVDA",
        "stance": PlanStance.TARGET,
        "target_weight": 0.15,
        "urgency": Urgency.IMMEDIATE,
        "limit_band": (141.5, 143.0),
        "stop_price": 138.0,
        "take_profit_price": 152.0,
        "watch_levels": (146.5,),
        "hold_overnight": False,
        "confidence": 0.85,
        "thesis": "Opening-range breakout on 4x volume.",
        "invalidation": "Close below 140.0.",
        "reason": "Initiate 15% position.",
    }
    fields.update(overrides)
    return PlanUpdate(**fields)


def test_schema_created_once(db_path: Path) -> None:
    first = StateStore(db_path)
    first.replace_positions([Position(symbol="US.AAPL", qty=5, avg_cost=100, market_value=500)])
    first.close()

    second = StateStore(db_path)

    assert second.schema_version == STATE_SCHEMA_VERSION
    assert [p.symbol for p in second.positions()] == ["US.AAPL"]


def test_forming_bar_reported_when_closed(store: StateStore) -> None:
    end = T0 + timedelta(minutes=15)

    while_forming = store.upsert_bars([_bar(end, 100.0)], now=T0 + timedelta(minutes=10))
    at_close = store.upsert_bars([_bar(end, 100.5)], now=end)
    again = store.upsert_bars([_bar(end, 100.5)], now=end + timedelta(minutes=1))

    assert while_forming == []
    assert [b.close for b in at_close] == [100.5]
    assert again == []
    assert store.bars("US.AAPL", BarInterval.M15, 5)[0].close == 100.5


def test_bars_oldest_first_and_limited(store: StateStore) -> None:
    ends = [T0 + timedelta(minutes=15 * i) for i in range(4)]
    store.upsert_bars([_bar(end, 100 + i) for i, end in enumerate(ends)], now=ends[-1])

    bars = store.bars("US.AAPL", BarInterval.M15, 2)

    assert [b.end for b in bars] == ends[2:]
    assert bars[0].end.tzinfo is UTC


def test_positions_replaced_whole(store: StateStore) -> None:
    store.replace_positions(
        [
            Position(symbol="US.AAPL", qty=5, avg_cost=100, market_value=500),
            Position(symbol="US.SPY", qty=1, avg_cost=750, market_value=750),
        ]
    )
    store.replace_positions([Position(symbol="US.SPY", qty=2, avg_cost=751, market_value=1502)])

    assert [(p.symbol, p.qty) for p in store.positions()] == [("US.SPY", 2)]


def test_partial_then_full_fill(store: StateStore) -> None:
    store.apply_orders([_order()], synced_at=T0)

    first = store.apply_orders(
        [_order(filled_qty=4, avg_fill_price=100.0, status=OrderStatus.PARTIALLY_FILLED)],
        synced_at=T0,
    )
    second = store.apply_orders(
        [_order(filled_qty=10, avg_fill_price=100.6, status=OrderStatus.FILLED)], synced_at=T0
    )

    assert [(f.qty, f.price) for f in first] == [(4, 100.0)]
    assert [(f.qty, f.price) for f in second] == [(6, 101.0)]
    assert [f.qty for f in store.fills()] == [4, 6]


def test_fills_not_repeated_after_restart(db_path: Path) -> None:
    filled = _order(filled_qty=10, avg_fill_price=100.0, status=OrderStatus.FILLED)
    before = StateStore(db_path)
    first = before.apply_orders([filled], synced_at=T0)
    before.close()

    after = StateStore(db_path)
    repeat = after.apply_orders([filled], synced_at=T0)

    assert [f.qty for f in first] == [10]
    assert repeat == []
    assert len(after.fills()) == 1


def test_oldest_open_order_ignores_closed(store: StateStore) -> None:
    store.apply_orders(
        [
            _order(order_id="old", created_at=T0, status=OrderStatus.CANCELLED, status_code=5),
            _order(order_id="open", created_at=T0 + timedelta(hours=1)),
        ],
        synced_at=T0,
    )

    assert store.oldest_open_order_time() == T0 + timedelta(hours=1)
    assert [o.order_id for o in store.orders(open_only=True)] == ["open"]
    assert [o.order_id for o in store.orders()] == ["open", "old"]


def test_cash_and_equity_curve(store: StateStore) -> None:
    start = CashBalance(cash=1e6, buying_power=2e6, total_assets=1e6, market_value=0)
    later = CashBalance(cash=9e5, buying_power=1.8e6, total_assets=1.001e6, market_value=1.01e5)
    store.save_cash(start, T0, snapshot=True)
    store.save_cash(later, T0 + timedelta(seconds=15), snapshot=False)

    assert store.cash() == later
    assert store.equity_points() == [(T0, 1e6)]
    assert store.last_equity_time() == T0


def test_quote_round_trip_and_filter(store: StateStore) -> None:
    aapl = Quote(
        symbol="US.AAPL",
        last_price=356.27,
        prev_close=354.88,
        open=357.96,
        high=360.83,
        low=355.75,
        volume=40_027_467,
        ts=T0,
    )
    spy = aapl.model_copy(update={"symbol": "US.SPY", "last_price": 755.0})
    store.upsert_quotes([aapl, spy])

    assert store.quote("US.AAPL") == aapl
    assert store.quote("US.TSLA") is None
    assert [q.symbol for q in store.quotes(["US.SPY"])] == ["US.SPY"]
    assert [q.symbol for q in store.quotes()] == ["US.AAPL", "US.SPY"]
    assert store.quotes([]) == []


_DROP_V6_COLUMNS = (
    "ALTER TABLE plan_history DROP COLUMN originating_run_id; "
    "ALTER TABLE plan_history DROP COLUMN adjustments_json; "
    "ALTER TABLE symbol_plans DROP COLUMN originating_run_id; "
    "ALTER TABLE symbol_plans DROP COLUMN adjustments_json; "
    "ALTER TABLE orders DROP COLUMN arrival_price; "
    "ALTER TABLE equity_snapshots DROP COLUMN spy_price; "
    "ALTER TABLE equity_snapshots DROP COLUMN risk_mode; "
)
_DROP_V6_RUN_COLUMN = "ALTER TABLE agent_runs DROP COLUMN completed; "
_DROP_V7 = "DROP TABLE session_reports; "
_DROP_V8 = (
    "DROP TABLE quote_history; DROP TABLE order_events; DROP TABLE screen_history; "
    "DROP TABLE watchlist_history; DROP TABLE account_binding; "
    "DROP TABLE bar_history; "
    "ALTER TABLE agent_runs DROP COLUMN model; "
    "ALTER TABLE agent_runs DROP COLUMN system_prompt_sha256; "
    "ALTER TABLE agent_runs DROP COLUMN tools_sha256; "
    "ALTER TABLE agent_runs DROP COLUMN sdk_version; "
    "ALTER TABLE equity_snapshots DROP COLUMN account_sync_age_s; "
    "ALTER TABLE equity_snapshots DROP COLUMN spy_quote_age_s; "
    "ALTER TABLE equity_snapshots DROP COLUMN max_position_quote_age_s; "
    "ALTER TABLE equity_snapshots DROP COLUMN missing_position_quotes; "
)
_DROP_V9 = "DROP TABLE account_position_history; DROP TABLE account_history; "
_DROP_V11 = (
    "DROP TABLE risk_transitions; ALTER TABLE risk_state DROP COLUMN day_start_provisional; "
)
_DOWN_TO_V9 = _DROP_V11 + "ALTER TABLE agent_runs DROP COLUMN decision_turn_json; "


def test_upgrades_older_schema(db_path: Path) -> None:
    """A version 1 file gains later tables and keeps its data."""
    store = StateStore(db_path)
    store.replace_positions([Position(symbol="US.AAPL", qty=5, avg_cost=100, market_value=500)])
    store.close()
    raw = sqlite3.connect(db_path)
    raw.executescript(
        _DROP_V11
        + _DROP_V9
        + """
        DROP TABLE core_runtime;
        DROP TABLE lane_activity;
        DROP TABLE execution_events;
        DROP TABLE quote_receipts;
        DROP TABLE sync_state;
        DROP TABLE watchlist;
        DROP TABLE symbol_plans;
        DROP TABLE plan_history;
        DROP TABLE risk_state;
        DROP TABLE triggers;
        DROP TABLE agent_runs;
        DROP TABLE session_reports;
        DROP TABLE quote_history;
        DROP TABLE order_events;
        DROP TABLE screen_history;
        DROP TABLE watchlist_history;
        DROP TABLE account_binding;
        DROP TABLE bar_history;
        ALTER TABLE equity_snapshots DROP COLUMN account_sync_age_s;
        ALTER TABLE equity_snapshots DROP COLUMN spy_quote_age_s;
        ALTER TABLE equity_snapshots DROP COLUMN max_position_quote_age_s;
        ALTER TABLE equity_snapshots DROP COLUMN missing_position_quotes;
        ALTER TABLE orders DROP COLUMN arrival_price;
        ALTER TABLE equity_snapshots DROP COLUMN spy_price;
        ALTER TABLE equity_snapshots DROP COLUMN risk_mode;
        PRAGMA user_version = 1;
        """
    )
    raw.close()

    upgraded = StateStore(db_path)

    assert upgraded.schema_version == STATE_SCHEMA_VERSION
    assert upgraded.last_order_sync() is None
    assert upgraded.plans() == []
    assert [p.symbol for p in upgraded.positions()] == ["US.AAPL"]


def test_sync_time_saved_with_orders(store: StateStore) -> None:
    assert store.last_order_sync() is None

    store.apply_orders([], synced_at=T0)

    assert store.last_order_sync() == T0


@pytest.mark.parametrize("mode", list(PortfolioRiskMode))
def test_upgrades_halt_timestamp(db_path: Path, mode: PortfolioRiskMode) -> None:
    store = StateStore(db_path)
    store.save_risk_state(
        RiskStateSnapshot(
            mode=mode, day_start_equity=1_000_000, session_peak_equity=1_010_000, updated_at=T0
        )
    )
    store.close()
    with sqlite3.connect(db_path) as raw:
        raw.executescript(
            _DOWN_TO_V9
            + _DROP_V9
            + "DROP TABLE core_runtime; DROP TABLE lane_activity; DROP TABLE execution_events; "
            "DROP TABLE quote_receipts; ALTER TABLE risk_state DROP COLUMN halted_us; "
            + _DROP_V6_COLUMNS
            + _DROP_V6_RUN_COLUMN
            + _DROP_V7
            + _DROP_V8
            + "PRAGMA user_version = 3;"
        )

    upgraded = StateStore(db_path)
    snapshot = upgraded.risk_state()
    assert upgraded.schema_version == STATE_SCHEMA_VERSION
    assert snapshot is not None and snapshot.mode is mode
    assert snapshot.day_start_equity == 1_000_000
    assert snapshot.session_peak_equity == 1_010_000
    assert snapshot.updated_at == T0
    assert snapshot.halted_at == (T0 if mode is PortfolioRiskMode.HALTED else None)
    upgraded.close()
    reopened = StateStore(db_path)
    assert reopened.schema_version == STATE_SCHEMA_VERSION
    assert reopened.risk_state() == snapshot


def test_read_only_connection_cannot_write(db_path: Path) -> None:
    with pytest.raises(sqlite3.OperationalError):
        StateStore(db_path, read_only=True)
    assert not db_path.exists()

    writer = StateStore(db_path)
    writer.replace_positions([Position(symbol="US.AAPL", qty=5, avg_cost=100, market_value=500)])
    reader = StateStore(db_path, read_only=True)

    assert reader.read_only is True
    assert [p.symbol for p in reader.positions()] == ["US.AAPL"]
    with pytest.raises(sqlite3.OperationalError):
        reader.replace_positions([])
    reader.close()
    writer.close()


def test_plan_revisions_and_history(store: StateStore) -> None:
    v1 = store.save_plan(
        _plan_update(),
        approved_weight=0.12,
        updated_at=T0,
        config_hash="cfg-1",
    )
    v2 = store.save_plan(
        _plan_update(
            stance=PlanStance.KEEP,
            target_weight=None,
            limit_band=None,
            stop_price=143.5,
            hold_overnight=True,
            reason="Trail stop above breakout base.",
        ),
        approved_weight=None,
        updated_at=T0 + timedelta(hours=2),
        config_hash="cfg-1",
    )
    v3 = store.save_plan(
        _plan_update(
            stance=PlanStance.EXIT,
            target_weight=None,
            limit_band=None,
            stop_price=None,
            take_profit_price=None,
            reason="Pre-close flatten.",
        ),
        approved_weight=0.0,
        updated_at=T0 + timedelta(hours=4),
        config_hash="cfg-1",
    )

    assert (v1.plan_id, v2.plan_id, v3.plan_id) == (1, 2, 3)
    assert (v1.requested_weight, v1.approved_weight) == (0.15, 0.12)
    assert (v3.requested_weight, v3.approved_weight) == (0.0, 0.0)
    assert store.plan("US.NVDA") == v3
    assert [p.plan_id for p in store.plan_history("US.NVDA")] == [3, 2, 1]

    store.remove_plan("US.NVDA")
    assert store.plan("US.NVDA") is None
    assert len(store.plan_history("US.NVDA")) == 3


@pytest.mark.parametrize("bad_weight", [-0.1, 1.2])
def test_invalid_approved_weight_keeps_prior_plan(store: StateStore, bad_weight: float) -> None:
    prior = store.save_plan(_plan_update(), approved_weight=0.10, updated_at=T0)

    with pytest.raises(ValidationError):
        store.save_plan(_plan_update(), approved_weight=bad_weight, updated_at=T0)

    assert store.plan("US.NVDA") == prior
    assert store.plans() == [prior]
    assert store.plan_history("US.NVDA") == [prior]


def test_exit_rejects_positive_approved_weight(store: StateStore) -> None:
    exit_update = _plan_update(
        stance=PlanStance.EXIT,
        target_weight=None,
        limit_band=None,
        stop_price=None,
        take_profit_price=None,
    )

    with pytest.raises(ValidationError):
        store.save_plan(exit_update, approved_weight=0.2, updated_at=T0)

    assert store.plan("US.NVDA") is None
    assert store.plan_history("US.NVDA") == []


def test_watchlist_sorted_by_score(store: StateStore) -> None:
    store.replace_watchlist(
        [
            WatchlistEntry(symbol="US.AAPL", thesis="Lagging.", screen_score=0.45),
            WatchlistEntry(
                symbol="US.NVDA",
                thesis="Leader.",
                watch_levels=(142.0, 146.5),
                stop_price=138.0,
                screen_score=0.91,
            ),
        ],
        updated_at=T0,
    )

    entries = store.watchlist()

    assert [e.symbol for e in entries] == ["US.NVDA", "US.AAPL"]
    assert entries[0].watch_levels == (142.0, 146.5)
    assert entries[0].stop_price == 138.0


def test_risk_state_round_trip(store: StateStore) -> None:
    assert store.risk_state() is None
    snapshot = RiskStateSnapshot(
        mode=PortfolioRiskMode.DEFENSIVE,
        day_start_equity=1_000_000.0,
        session_peak_equity=1_012_000.0,
        updated_at=T0,
    )

    store.save_risk_state(snapshot)

    assert store.risk_state() == snapshot


def _transition(at: datetime = T0) -> RiskTransition:
    return RiskTransition(
        at=at,
        previous_mode=PortfolioRiskMode.NORMAL,
        mode=PortfolioRiskMode.DEFENSIVE,
        reason="drawdown_limit",
        equity=985,
        day_start_equity=1000,
        session_peak_equity=1010,
        broker_equity=990,
        broker_market_value=510,
        position_market_value=505,
        account_received_at=at - timedelta(seconds=15),
        cash_received_at=at - timedelta(seconds=10),
        oldest_held_quote_at=at - timedelta(seconds=5),
        missing_held_quotes=1,
    )


def _save_transition(store: StateStore, transition: RiskTransition) -> None:
    store.save_risk_state(
        RiskStateSnapshot(
            mode=transition.mode,
            day_start_equity=transition.day_start_equity,
            session_peak_equity=transition.session_peak_equity,
            day_start_provisional=transition.day_start_provisional,
            updated_at=transition.at,
        ),
        transition=transition,
    )


def test_transition_window_orders_ties(store: StateStore) -> None:
    start = T0 + timedelta(microseconds=235)
    end = start + timedelta(microseconds=2)
    first = _transition(start).model_copy(
        update={
            "previous_mode": None,
            "reason": "initial",
            "account_received_at": None,
            "cash_received_at": None,
            "oldest_held_quote_at": None,
        }
    )
    second = _transition(start)
    third = _transition(start + timedelta(microseconds=1))
    for event in (_transition(end), third, first, second, _transition(T0)):
        _save_transition(store, event)

    assert store.risk_transitions(start, end) == [first, second, third]


def test_transition_failure_preserves_state(store: StateStore, db_path: Path) -> None:
    first = _transition()
    _save_transition(store, first)
    original = store.risk_state()
    with sqlite3.connect(db_path) as raw:
        raw.execute(
            "CREATE TRIGGER fail_transition BEFORE INSERT ON risk_transitions "
            "BEGIN SELECT RAISE(ABORT, 'transition failure'); END"
        )
    failed_at = T0 + timedelta(seconds=3)
    failed = first.model_copy(update={"at": failed_at, "mode": PortfolioRiskMode.HALTED})

    with pytest.raises(sqlite3.IntegrityError, match="transition failure"):
        _save_transition(store, failed)

    assert store.risk_state() == original
    assert store.risk_transitions(T0, failed_at + timedelta(seconds=1)) == [first]


def test_upgrade_preserves_legacy_risk(db_path: Path) -> None:
    snapshot = RiskStateSnapshot(
        mode=PortfolioRiskMode.NORMAL,
        day_start_equity=1000,
        session_peak_equity=1010,
        updated_at=T0,
    )
    until = T0 + timedelta(minutes=1)
    with closing(StateStore(db_path)) as writer:
        writer.save_risk_state(snapshot)
    with sqlite3.connect(db_path) as raw:
        raw.executescript(_DROP_V11 + "PRAGMA user_version = 10;")
    with closing(StateStore(db_path, read_only=True)) as reader:
        assert reader.risk_transitions(T0, until) == []
        assert reader.risk_state() == snapshot
        assert not reader.risk_inputs().day_start_provisional
        assert reader.schema_version == 10
    with closing(StateStore(db_path)) as upgraded:
        assert upgraded.schema_version == STATE_SCHEMA_VERSION
        assert upgraded.risk_state() == snapshot
        assert upgraded.risk_transitions(T0, until) == []
        event = _transition(T0 + timedelta(seconds=2)).model_copy(
            update={"day_start_provisional": True}
        )
        _save_transition(upgraded, event)
    with closing(StateStore(db_path, read_only=True)) as reader:
        current = reader.risk_state()
        assert current is not None and current.day_start_provisional
        assert reader.risk_transitions(T0, until) == [event]


@pytest.mark.parametrize("read_only", [True, False])
def test_risk_inputs_pin_snapshot(
    store: StateStore, db_path: Path, monkeypatch: pytest.MonkeyPatch, read_only: bool
) -> None:
    assert store.risk_inputs() == RiskInputs(
        cash=None,
        positions=(),
        quotes=(),
        quote_receipts={},
        account_received_at=None,
        cash_received_at=None,
    )
    held = Position(symbol="US.AAPL", qty=2, avg_cost=100, market_value=200)
    quote = _quote(held.symbol, 101)
    cash = CashBalance(cash=800, buying_power=800, total_assets=1000, market_value=200)
    store.publish_account([], [held], cash, at=T0)
    store.upsert_quotes([quote], received_at=T0)
    later = T0 + timedelta(seconds=10)
    new_quote = _quote(held.symbol, 99, later)
    with closing(StateStore(db_path, read_only=read_only)) as reader:
        original_risk_state = reader.risk_state

        def publish_during_read() -> RiskStateSnapshot | None:
            store.publish_account([], [], _cash(1005), at=later, complete=False)
            store.upsert_quotes([new_quote], received_at=later)
            _save_transition(
                store, _transition(later).model_copy(update={"day_start_provisional": True})
            )
            return original_risk_state()

        monkeypatch.setattr(reader, "risk_state", publish_during_read)
        snapshot = reader.risk_inputs()

    assert snapshot == RiskInputs(
        cash=cash,
        positions=(held,),
        quotes=(quote,),
        quote_receipts={held.symbol: T0},
        account_received_at=T0,
        cash_received_at=T0,
    )
    assert store.risk_inputs() == RiskInputs(
        cash=_cash(1005),
        positions=(),
        quotes=(new_quote,),
        quote_receipts={held.symbol: later},
        account_received_at=T0,
        cash_received_at=later,
        day_start_provisional=True,
    )


def test_triggers_consumed_atomically_by_run(store: StateStore) -> None:
    t1 = store.add_trigger(
        PendingTrigger(
            type=TriggerType.PRICE_BREAK,
            symbol="US.NVDA",
            ts=T0,
            details={"level": 142.0},
        )
    )
    t2 = store.add_trigger(
        PendingTrigger(
            type=TriggerType.VOL_SPIKE,
            symbol="US.NVDA",
            ts=T0 + timedelta(seconds=3),
            details={"rvol": 4.1},
        )
    )
    other = store.add_trigger(
        PendingTrigger(type=TriggerType.BAR_CLOSE, symbol="US.AAPL", ts=T0 + timedelta(seconds=5))
    )
    assert t1.trigger_id is not None and t2.trigger_id is not None

    run_id = store.record_agent_run(
        AgentRunRecord(
            lane=2,
            role="decision",
            symbols=("US.NVDA",),
            prompt="snapshot",
            accepted_count=1,
            num_turns=2,
            credits=0.04,
            duration_s=7.2,
            started_at=T0 + timedelta(seconds=10),
        ),
        consumed_trigger_ids=[t1.trigger_id, t2.trigger_id],
    )

    assert run_id == 1
    assert store.pending_triggers("US.NVDA") == []
    assert [t.symbol for t in store.pending_triggers()] == [other.symbol]
    recorded = store.agent_runs()
    assert len(recorded) == 1
    assert (recorded[0].run_id, recorded[0].symbols, recorded[0].credits) == (
        1,
        ("US.NVDA",),
        0.04,
    )


def test_heartbeat_and_session_event_round_trip(store: StateStore) -> None:
    assert store.last_heartbeat() is None
    assert store.last_session_event("portfolio_review_open") is None

    store.record_heartbeat(T0)
    store.record_session_event("portfolio_review_open", T0 + timedelta(minutes=5))

    assert store.last_heartbeat() == T0
    assert store.last_session_event("portfolio_review_open") == T0 + timedelta(minutes=5)


def test_enqueue_session_trigger_is_idempotent_within_session(store: StateStore) -> None:
    day_start = T0.replace(hour=5, minute=0)
    trig = PendingTrigger(type=TriggerType.PORTFOLIO_REVIEW, ts=T0, details={"phase": "open"})

    first = store.enqueue_session_trigger("portfolio_review_open", trig, since_utc=day_start)
    second = store.enqueue_session_trigger(
        "portfolio_review_open",
        trig.model_copy(update={"ts": T0 + timedelta(minutes=5)}),
        since_utc=day_start,
    )
    next_day = store.enqueue_session_trigger(
        "portfolio_review_open",
        trig.model_copy(update={"ts": T0 + timedelta(days=1)}),
        since_utc=day_start + timedelta(days=1),
    )

    assert first is not None and first.trigger_id == 1
    assert second is None
    assert next_day is not None and next_day.trigger_id == 2
    assert len(store.pending_triggers()) == 2


async def test_concurrent_to_thread_reads_and_writes(store: StateStore) -> None:
    async def writer(idx: int) -> None:
        ts = T0 + timedelta(seconds=idx)
        await asyncio.to_thread(
            store.upsert_quotes,
            [
                Quote(
                    symbol="US.NVDA",
                    last_price=140.0 + idx,
                    prev_close=139.0,
                    open=139.5,
                    high=145.0,
                    low=138.0,
                    volume=10_000 + idx,
                    ts=ts,
                )
            ],
        )
        await asyncio.to_thread(store.record_heartbeat, ts)

    async def reader() -> None:
        for _ in range(10):
            await asyncio.to_thread(store.quotes)
            await asyncio.to_thread(store.last_heartbeat)

    await asyncio.gather(*(writer(i) for i in range(10)), reader(), reader())

    q = store.quote("US.NVDA")
    assert q is not None and 140.0 <= q.last_price <= 149.0
    assert store.last_heartbeat() is not None


@pytest.mark.parametrize(
    "trigger_target",
    ["cash", "account_position_history WHEN NEW.symbol = 'US.MSFT'"],
    ids=["current-cash", "history-position"],
)
def test_account_publish_rolls_back(store: StateStore, db_path: Path, trigger_target: str) -> None:
    initial = CashBalance(cash=500, buying_power=500, total_assets=1000, market_value=500)
    initial_position = Position(symbol="US.AAPL", qty=5, avg_cost=100, market_value=500)
    store.publish_account([], [initial_position], initial, at=T0, snapshot=True)
    failed_at = T0 + timedelta(seconds=15)
    prior_history = store.account_history(as_of=failed_at)
    with sqlite3.connect(db_path) as raw:
        raw.execute(
            f"CREATE TRIGGER fail_publication BEFORE INSERT ON {trigger_target} "
            "BEGIN SELECT RAISE(ABORT, 'test'); END"
        )
    filled = _order(status=OrderStatus.FILLED, filled_qty=10, avg_fill_price=100)
    with pytest.raises(sqlite3.IntegrityError, match="test"):
        store.publish_account(
            [filled],
            [
                Position(symbol="US.AAPL", qty=10, avg_cost=100, market_value=1000),
                Position(symbol="US.MSFT", qty=1, avg_cost=400, market_value=400),
            ],
            CashBalance(cash=0, buying_power=0, total_assets=1400, market_value=1400),
            at=failed_at,
            snapshot=True,
        )
    state = store.dashboard_state()
    assert state.cash == initial
    assert state.positions == (initial_position,)
    assert state.orders == state.fills == ()
    assert store.order_events() == []
    assert state.account_updated_at == T0
    assert store.last_order_sync() == T0
    assert len(state.equity) == 1
    [observation] = prior_history
    assert observation.positions == (initial_position,)
    assert store.account_history(as_of=failed_at) == prior_history
    with sqlite3.connect(db_path) as raw:
        assert raw.execute("SELECT COUNT(*) FROM account_position_history").fetchone() == (1,)


def test_dashboard_snapshot_consistent(
    store: StateStore, db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = CashBalance(cash=1000, buying_power=1000, total_assets=1000, market_value=0)
    after = CashBalance(cash=0, buying_power=0, total_assets=1000, market_value=1000)
    store.publish_account([], [], before, at=T0)
    reader = StateStore(db_path, read_only=True)
    original = reader.cash

    def publish_during_read() -> CashBalance | None:
        store.publish_account(
            [_order()],
            [Position(symbol="US.AAPL", qty=10, avg_cost=100, market_value=1000)],
            after,
            at=T0 + timedelta(seconds=15),
        )
        return original()

    monkeypatch.setattr(reader, "cash", publish_during_read)
    try:
        snapshot = reader.dashboard_state()
        assert snapshot.cash == before
        assert snapshot.orders == snapshot.positions == ()
        assert snapshot.account_updated_at == T0
        assert store.dashboard_state().cash == after
    finally:
        reader.close()


def test_uncertainty_requires_observed_order(store: StateStore) -> None:
    from drover.core.models import ExecutionEvent

    cash = CashBalance(cash=1000, buying_power=1000, total_assets=1000, market_value=0)
    store.record_execution_event(
        ExecutionEvent(
            kind="OUTCOME_UNKNOWN",
            symbol="US.AAPL",
            detail="awaiting sync",
            ref="plan-1:1",
            at=T0,
        )
    )
    later = T0 + timedelta(seconds=15)
    store.publish_account([], [], cash, at=later)
    assert store.dashboard_state().execution_events[0].resolved_at is None
    store.publish_account([_order()], [], cash, at=later)
    assert store.dashboard_state().execution_events[0].resolved_at == later


def test_restart_clears_active_lanes(store: StateStore) -> None:
    store.start_runtime("old", T0)
    store.record_lane_activity(2, "decision", "running", T0)
    store.record_heartbeat(T0)
    later = T0 + timedelta(minutes=5)
    store.start_runtime("new", later)
    state = store.dashboard_state()
    assert state.runtime is not None and state.runtime.instance_id == "new"
    assert state.runtime.status == "starting"
    assert state.lane_activity == ()
    assert state.heartbeat_at is None


def test_quote_receipts_are_independent(store: StateStore) -> None:
    quote = Quote(
        symbol="US.AAPL",
        last_price=100,
        prev_close=99,
        open=99,
        high=101,
        low=98,
        volume=100,
        ts=T0,
    )
    later = T0 + timedelta(minutes=5)
    store.upsert_quotes([quote], received_at=later)
    store.upsert_quotes([], received_at=later + timedelta(seconds=5))
    state = store.dashboard_state()
    assert state.quotes[0].ts == T0
    assert state.quote_receipts == {"US.AAPL": later}
    assert state.quotes_received_at == later + timedelta(seconds=5)


@pytest.mark.parametrize("limit,equity_limit", [(0, 10), (501, 10), (10, 0), (10, 5001)])
def test_dashboard_limits_rejected(store: StateStore, limit: int, equity_limit: int) -> None:
    with pytest.raises(ValueError, match="limits"):
        store.dashboard_state(limit=limit, equity_limit=equity_limit)


def test_current_state_survives_history(store: StateStore) -> None:
    from drover.core.models import ExecutionEvent

    store.record_submitted_order(_order(order_id="working"), seen_at=T0)
    store.record_execution_event(
        ExecutionEvent(
            kind="OUTCOME_UNKNOWN",
            symbol="US.AAPL",
            detail="awaiting sync",
            ref="unknown",
            at=T0,
        )
    )
    store.record_execution_event(
        ExecutionEvent(
            kind="CANCEL_FAILED",
            symbol="US.AAPL",
            detail="cancel failed",
            order_id="working",
            at=T0,
        )
    )
    for index in range(110):
        later = T0 + timedelta(seconds=index + 1)
        store.record_submitted_order(
            _order(
                order_id=f"closed-{index}",
                status=OrderStatus.CANCELLED,
                created_at=later,
            ),
            seen_at=T0,
        )
        store.record_execution_event(
            ExecutionEvent(
                kind="SKIPPED_BAND",
                symbol="US.AAPL",
                detail="outside band",
                at=later,
            )
        )
    state = store.dashboard_state()
    assert len(state.orders) == len(state.execution_events) == 100
    assert state.orders[0].order_id == "working"
    assert {event.kind for event in state.execution_events[:2]} == {
        "OUTCOME_UNKNOWN",
        "CANCEL_FAILED",
    }
    assert state.open_order_count == 1
    assert state.unresolved_execution_count == 2


def test_current_state_reports_overflow(store: StateStore) -> None:
    from drover.core.models import ExecutionEvent

    for index in range(3):
        store.record_submitted_order(_order(order_id=f"working-{index}"), seen_at=T0)
        store.record_execution_event(
            ExecutionEvent(
                kind="OUTCOME_UNKNOWN",
                symbol="US.AAPL",
                detail="awaiting sync",
                ref=f"unknown-{index}",
                at=T0,
            )
        )
    state = store.dashboard_state(limit=2)
    assert len(state.orders) == len(state.execution_events) == 2
    assert all(order.status is OrderStatus.SUBMITTED for order in state.orders)
    assert all(event.kind == "OUTCOME_UNKNOWN" for event in state.execution_events)
    assert state.open_order_count == state.unresolved_execution_count == 3


def test_consume_triggers_preserves_recorded_run_id(store: StateStore, db_path: Path) -> None:
    trig = store.add_trigger(
        PendingTrigger(type=TriggerType.SCREEN, ts=T0, details={"phase": "pre_open"})
    )
    assert trig.trigger_id is not None
    run_id = store.record_agent_run(
        AgentRunRecord(
            lane=1,
            role="shortlist",
            symbols=("US.NVDA",),
            prompt="screen",
            accepted_count=1,
            duration_s=1.0,
            started_at=T0,
        ),
        consumed_trigger_ids=[trig.trigger_id],
    )
    store.consume_triggers([trig.trigger_id])

    with sqlite3.connect(db_path) as raw:
        consumed_by = raw.execute(
            "SELECT consumed_by_run_id FROM triggers WHERE trigger_id=?", (trig.trigger_id,)
        ).fetchone()[0]
    assert consumed_by == run_id


def test_upgrades_v5_keeping_data(db_path: Path) -> None:
    """Existing plans, orders and equity survive v6; the new provenance starts empty."""
    store = StateStore(db_path)
    plan = store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.TARGET,
            target_weight=0.05,
            stop_price=95.0,
            confidence=0.7,
            thesis="t",
            invalidation="i",
            reason="r",
        ),
        approved_weight=0.05,
        updated_at=T0,
    )
    store.record_submitted_order(_order(), seen_at=T0)
    store.save_cash(
        CashBalance(cash=1e6, buying_power=1e6, total_assets=1e6, market_value=0), T0, snapshot=True
    )
    store.close()
    with sqlite3.connect(db_path) as raw:
        raw.executescript(
            _DOWN_TO_V9
            + _DROP_V9
            + _DROP_V6_COLUMNS
            + _DROP_V6_RUN_COLUMN
            + _DROP_V7
            + _DROP_V8
            + "PRAGMA user_version = 5;"
        )

    upgraded = StateStore(db_path)

    assert upgraded.schema_version == STATE_SCHEMA_VERSION
    kept = upgraded.plan("US.NVDA")
    assert kept is not None and kept.plan_id == plan.plan_id
    assert (kept.originating_run_id, kept.adjustments) == (None, ())
    [order] = upgraded.orders()
    assert (order.order_id, order.arrival_price) == ("1", None)
    [equity] = upgraded.dashboard_state().equity
    assert (equity.total_assets, equity.spy_price, equity.risk_mode) == (1e6, None, None)


def test_arrival_price_survives_broker_sync(store: StateStore) -> None:
    store.record_submitted_order(_order(arrival_price=100.0), seen_at=T0)

    store.apply_orders(
        [_order(status=OrderStatus.FILLED, filled_qty=10, avg_fill_price=101.0)], synced_at=T0
    )

    [order] = store.orders()
    assert (order.status, order.filled_qty, order.arrival_price) == (OrderStatus.FILLED, 10, 100.0)


def test_equity_snapshot_records_context(store: StateStore) -> None:
    spy = Quote(
        symbol="US.SPY",
        last_price=600.0,
        prev_close=600.0,
        open=600.0,
        high=600.0,
        low=600.0,
        volume=1,
        ts=T0,
    )
    store.upsert_quotes([spy], received_at=T0)
    store.save_risk_state(
        RiskStateSnapshot(
            mode=PortfolioRiskMode.DEFENSIVE,
            day_start_equity=1e6,
            session_peak_equity=1e6,
            updated_at=T0,
        )
    )

    store.save_cash(
        CashBalance(cash=1e6, buying_power=1e6, total_assets=1e6, market_value=0), T0, snapshot=True
    )

    [equity] = store.dashboard_state().equity
    assert (equity.spy_price, equity.risk_mode) == (600.0, PortfolioRiskMode.DEFENSIVE)


def test_plan_keeps_provenance(store: StateStore) -> None:
    saved = store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.TARGET,
            target_weight=0.2,
            stop_price=95.0,
            confidence=0.7,
            thesis="t",
            invalidation="i",
            reason="r",
        ),
        approved_weight=0.15,
        updated_at=T0,
        originating_run_id=7,
        adjustments=["clamped weight 0.200 -> 0.150 (symbol cap)"],
    )

    active = store.plan("US.NVDA")
    [revision] = store.plan_history("US.NVDA")
    expected = (7, ("clamped weight 0.200 -> 0.150 (symbol cap)",))
    assert (saved.originating_run_id, saved.adjustments) == expected
    assert active is not None and (active.originating_run_id, active.adjustments) == expected
    assert (revision.originating_run_id, revision.adjustments) == expected


def test_refuses_newer_schema(db_path: Path) -> None:
    """Older code must not write rows that no longer fit a newer schema's columns."""
    StateStore(db_path).close()
    with sqlite3.connect(db_path) as raw:
        raw.execute(f"PRAGMA user_version = {STATE_SCHEMA_VERSION + 1}")

    with pytest.raises(RuntimeError, match="newer than this code"):
        StateStore(db_path)


def test_session_activity_window(store: StateStore) -> None:
    """Only rows inside [since, until) are returned, with the window's agent spend."""
    store.record_submitted_order(
        _order(order_id="old", created_at=T0 - timedelta(days=1)), seen_at=T0
    )
    store.record_submitted_order(
        _order(order_id="new", ref="plan-1:2", arrival_price=101.0), seen_at=T0
    )
    store.apply_orders(
        [
            _order(
                order_id="new",
                ref="plan-1:2",
                status=OrderStatus.FILLED,
                filled_qty=10,
                avg_fill_price=101.5,
            )
        ],
        synced_at=T0,
    )
    until = T0 + timedelta(hours=1)
    for at, credits in ((T0 - timedelta(days=1), 9.0), (T0, 0.4), (T0, 0.35), (until, 5.0)):
        store.record_agent_run(
            AgentRunRecord(
                lane=2,
                role="decision",
                prompt="p",
                accepted_count=0,
                duration_s=1.0,
                credits=credits,
                started_at=at,
            )
        )

    activity = store.session_activity(T0 - timedelta(hours=1), until)

    assert [o.order_id for o in activity.orders] == ["new"]
    assert activity.orders[0].arrival_price == 101.0
    assert [(f.order_id, f.qty, f.price) for f in activity.fills] == [("new", 10, 101.5)]
    assert (activity.agent_runs, activity.agent_credits) == (2, pytest.approx(0.75))


def test_session_report_round_trip_replaces(store: StateStore) -> None:
    def report(credits: float) -> SessionReport:
        return SessionReport(
            session_date=T0.date(),
            window_start=T0,
            window_end=T0,
            start_equity=None,
            end_equity=None,
            net_return_pct=None,
            spy_return_pct=None,
            max_drawdown_pct=None,
            turnover=None,
            orders_placed=0,
            ordered_qty=0,
            filled_qty=0,
            fill_ratio=None,
            unfilled_orders=0,
            slippage_bps=None,
            fills_without_arrival=0,
            risk_modes=(),
            stop_exits=0,
            target_exits=0,
            gate_exits=0,
            halt_flattens=0,
            alerts={},
            agent_runs=0,
            agent_credits=credits,
            symbols=(),
        )

    store.save_session_report(report(1.0), generated_at=T0)
    store.save_session_report(report(2.0), generated_at=T0 + timedelta(minutes=5))

    saved = store.session_report(T0.date())
    assert saved is not None and saved.agent_credits == 2.0
    assert store.session_report(T0.date() - timedelta(days=1)) is None


def _quote(symbol: str, price: float, ts: datetime = T0) -> Quote:
    return Quote(
        symbol=symbol,
        last_price=price,
        prev_close=price,
        open=price,
        high=price,
        low=price,
        volume=1,
        ts=ts,
    )


def _cash(total: float = 1e6) -> CashBalance:
    return CashBalance(cash=total, buying_power=total, total_assets=total, market_value=0)


def test_upgrades_v7_keeping_data(db_path: Path) -> None:
    """A v7 file keeps its rows through v8; new columns start NULL and it starts unbound."""
    store = StateStore(db_path)
    store.upsert_bars([_bar(T0)], T0)
    store.record_submitted_order(_order(), seen_at=T0)
    store.save_cash(_cash(), T0, snapshot=True)
    store.record_agent_run(
        AgentRunRecord(
            lane=2, role="decision", prompt="p", accepted_count=0, duration_s=1.0, started_at=T0
        )
    )
    store.close()
    with sqlite3.connect(db_path) as raw:
        raw.executescript(_DOWN_TO_V9 + _DROP_V9 + _DROP_V8 + "PRAGMA user_version = 7;")

    upgraded = StateStore(db_path)

    assert upgraded.schema_version == STATE_SCHEMA_VERSION
    assert [b.end for b in upgraded.bars("US.AAPL", BarInterval.M15, 5)] == [T0]
    assert upgraded.bar_history("US.AAPL", BarInterval.M15) == []
    assert [o.order_id for o in upgraded.orders()] == ["1"]
    assert upgraded.order_events() == []
    [equity] = upgraded.dashboard_state().equity
    assert (equity.total_assets, equity.account_sync_age_s, equity.missing_position_quotes) == (
        1e6,
        None,
        None,
    )
    [run] = upgraded.agent_runs()
    assert (run.model, run.tools_sha256) == (None, None)
    upgraded.bind_account("5817449", at=T0)  # an unbound file binds to its first account


def test_upgrades_v8_without_backfill(db_path: Path) -> None:
    store = StateStore(db_path)
    held = Position(symbol="US.AAPL", qty=10, avg_cost=100, market_value=1000)
    cash = CashBalance(cash=500, buying_power=500, total_assets=1500, market_value=1000)
    order = _order(status=OrderStatus.FILLED, filled_qty=10, avg_fill_price=100)
    fills = store.publish_account([order], [held], cash, at=T0, snapshot=True)
    store.close()
    with sqlite3.connect(db_path) as raw:
        raw.executescript(_DOWN_TO_V9 + _DROP_V9 + "PRAGMA user_version = 8;")

    upgraded = StateStore(db_path)
    assert upgraded.schema_version == STATE_SCHEMA_VERSION
    assert upgraded.cash() == cash
    assert upgraded.positions() == [held]
    assert upgraded.orders() == [order]
    assert upgraded.fills() == fills
    assert upgraded.last_account_update() == upgraded.last_order_sync() == T0
    assert upgraded.equity_points() == [(T0, cash.total_assets)]
    received_at = T0 + timedelta(seconds=15)
    assert upgraded.account_history(as_of=received_at) == []

    upgraded.publish_account([order], [held], cash, at=received_at)

    assert upgraded.account_history(as_of=T0) == []
    [first] = upgraded.account_history(as_of=received_at)
    assert (first.received_at, first.complete, first.cash, first.positions) == (
        received_at,
        True,
        cash,
        (held,),
    )


def test_upgrades_v9_preserving_agent_runs(db_path: Path) -> None:
    store = StateStore(db_path)
    legacy = AgentRunRecord(
        lane=2,
        role="decision",
        symbols=("US.AAPL",),
        prompt="Review AAPL.",
        accepted_count=1,
        duration_s=1.0,
        started_at=T0,
        model="qwen3-max",
        system_prompt_sha256="a" * 64,
        tools_sha256="b" * 64,
        sdk_version="1.2.3",
    )
    legacy_id = store.record_agent_run(legacy)
    store.close()
    with sqlite3.connect(db_path) as raw:
        raw.executescript(_DOWN_TO_V9 + "PRAGMA user_version = 9;")
        reader = StateStore(db_path, read_only=True)
        try:
            assert reader.agent_runs() == [legacy.model_copy(update={"run_id": legacy_id})]
            assert reader.schema_version == 9
        finally:
            reader.close()

    upgraded = StateStore(db_path)
    assert upgraded.schema_version == STATE_SCHEMA_VERSION
    [preserved] = upgraded.agent_runs()
    assert preserved.decision_turn is None
    assert preserved == legacy.model_copy(update={"run_id": legacy_id})

    update = PlanUpdate(
        symbol="US.AAPL",
        stance=PlanStance.KEEP,
        confidence=0.8,
        thesis="Support holds.",
        invalidation="Below 95.",
        reason="Keep.",
        watch_levels=(95.0, 110.0),
    )
    turn = DecisionTurn(
        label="SYMBOL_EVAL",
        available_at=T0 + timedelta(seconds=1, microseconds=235),
        outcome="returned",
        submissions=(update,),
    )
    new_run = legacy.model_copy(update={"decision_turn": turn})
    new_id = upgraded.record_agent_run(new_run)
    upgraded.close()

    reopened = StateStore(db_path)
    assert reopened.agent_runs() == [new_run.model_copy(update={"run_id": new_id}), preserved]
    reopened.close()


def test_upgrade_records_refetched_bars(db_path: Path) -> None:
    """A bar cached before v8 enters history on its first receipt after the upgrade."""
    end = T0 + timedelta(minutes=15)
    store = StateStore(db_path)
    store.upsert_bars([_bar(end)], end)
    store.close()
    with sqlite3.connect(db_path) as raw:
        raw.executescript(_DOWN_TO_V9 + _DROP_V9 + _DROP_V8 + "PRAGMA user_version = 7;")
    upgraded = StateStore(db_path)
    refetched_at = end + timedelta(hours=1)

    upgraded.upsert_bars([_bar(end)], refetched_at)
    upgraded.upsert_bars([_bar(end)], refetched_at + timedelta(minutes=1))  # unchanged

    history = upgraded.bar_history("US.AAPL", BarInterval.M15)
    assert [(h.bar.end, h.closed, h.received_at) for h in history] == [(end, True, refetched_at)]


def test_account_binding_refuses_other_account(db_path: Path) -> None:
    store = StateStore(db_path)
    store.bind_account("5817449", at=T0)
    store.close()

    reopened = StateStore(db_path)
    reopened.bind_account("5817449", at=T0 + timedelta(days=1))
    with pytest.raises(AccountBindingError, match="belongs to account") as refused:
        reopened.bind_account("5829921", at=T0 + timedelta(days=1))
    reopened.close()

    assert "5817449" not in str(refused.value) and "5829921" not in str(refused.value)
    assert b"5817449" not in db_path.read_bytes()


def test_quote_history_keeps_every_receipt(store: StateStore) -> None:
    """Two writers receiving the same symbol at the same instant both keep their row."""
    later = T0 + timedelta(seconds=5)
    store.upsert_quotes([_quote("US.AAPL", 100.0), _quote("US.SPY", 600.0)], received_at=T0)
    store.upsert_quotes([_quote("US.AAPL", 100.5)], received_at=T0)
    store.upsert_quotes([_quote("US.AAPL", 101.0, later)], received_at=later)
    store.upsert_quotes([_quote("US.AAPL", 99.0)])  # no receipt time: current state only

    history = store.quote_history("US.AAPL")

    assert [(h.quote.last_price, h.received_at) for h in history] == [
        (100.0, T0),
        (100.5, T0),
        (101.0, later),
    ]
    assert history[-1].quote.ts == later
    assert len(store.quote_history()) == 4


def test_bar_history_keeps_each_version(store: StateStore) -> None:
    """Each new or revised version of a bar is kept with its receipt; repeats add nothing."""
    end = T0 + timedelta(minutes=15)
    forming_at, closed_at, revised_at = T0, end + timedelta(seconds=5), end + timedelta(minutes=15)
    store.upsert_bars([_bar(end, close=100.0)], forming_at)
    store.upsert_bars([_bar(end, close=100.2)], closed_at)
    store.upsert_bars([_bar(end, close=100.2)], closed_at + timedelta(minutes=1))  # unchanged
    store.upsert_bars([_bar(end, close=100.4)], revised_at)

    history = store.bar_history("US.AAPL", BarInterval.M15)

    assert [(h.bar.close, h.closed, h.received_at) for h in history] == [
        (100.0, False, forming_at),
        (100.2, True, closed_at),
        (100.4, True, revised_at),
    ]
    assert store.bars("US.AAPL", BarInterval.M15, 1)[0].close == 100.4


def test_order_events_record_each_change(store: StateStore) -> None:
    """A new state is logged when status or filled quantity changes, each on its own."""
    later = T0 + timedelta(seconds=15)

    def partial(qty: int) -> Order:
        return _order(
            status=OrderStatus.PARTIALLY_FILLED,
            filled_qty=qty,
            avg_fill_price=101.0,
            updated_at=later,
        )

    store.record_submitted_order(_order(), seen_at=T0)
    store.apply_orders([_order()], synced_at=T0 + timedelta(seconds=1))  # unchanged
    store.apply_orders([partial(4)], synced_at=later)
    store.apply_orders([partial(4)], synced_at=later + timedelta(seconds=15))  # unchanged
    store.apply_orders([partial(7)], synced_at=later + timedelta(seconds=30))  # quantity only
    cancelled = _order(
        status=OrderStatus.CANCELLED, filled_qty=7, avg_fill_price=101.0, updated_at=later
    )
    store.apply_orders([cancelled], synced_at=later + timedelta(seconds=45))  # status only

    events = store.order_events("1")

    assert [(e.source, e.status, e.filled_qty, e.seen_at) for e in events] == [
        ("submitted", OrderStatus.SUBMITTED, 0, T0),
        ("sync", OrderStatus.PARTIALLY_FILLED, 4, later),
        ("sync", OrderStatus.PARTIALLY_FILLED, 7, later + timedelta(seconds=30)),
        ("sync", OrderStatus.CANCELLED, 7, later + timedelta(seconds=45)),
    ]


def test_order_event_on_unmapped_code_change(store: StateStore) -> None:
    """Two broker codes Drover has not mapped both read UNKNOWN; the change still counts."""
    store.apply_orders([_order(status=OrderStatus.UNKNOWN, status_code=90)], synced_at=T0)
    store.apply_orders([_order(status=OrderStatus.UNKNOWN, status_code=91)], synced_at=T0)

    assert [e.status_code for e in store.order_events()] == [90, 91]


def test_order_seen_by_sync_first_has_no_submitted_event(store: StateStore) -> None:
    """A sync that beat the placement record already logged the order's first state."""
    store.apply_orders([_order()], synced_at=T0)
    store.record_submitted_order(_order(), seen_at=T0)

    assert [e.source for e in store.order_events()] == ["sync"]


def test_account_history_orders_receipts(store: StateStore, db_path: Path) -> None:
    apple = Position(symbol="US.AAPL", qty=5, avg_cost=100, market_value=500)
    microsoft = Position(symbol="US.MSFT", qty=2, avg_cost=400, market_value=800)
    first_cash = CashBalance(cash=200, buying_power=200, total_assets=1500, market_value=1300)
    partial_cash = CashBalance(cash=700, buying_power=700, total_assets=1500, market_value=800)
    earlier = T0 - timedelta(microseconds=1)
    later = T0 + timedelta(microseconds=1)
    store.publish_account([], [microsoft, apple], first_cash, at=T0)
    store.publish_account([], [microsoft], partial_cash, at=T0, complete=False)
    store.publish_account([], [], _cash(), at=earlier)
    store.publish_account([], [], _cash(1500), at=later)

    reader = StateStore(db_path, read_only=True)
    try:
        assert reader.account_history(as_of=earlier - timedelta(microseconds=1)) == []
        preceding, first, partial = reader.account_history(as_of=T0)
        assert (preceding.received_at, preceding.positions) == (earlier, ())
        assert first.observation_id < partial.observation_id
        assert (first.received_at, first.complete, first.cash, first.positions) == (
            T0,
            True,
            first_cash,
            (apple, microsoft),
        )
        assert (partial.received_at, partial.complete, partial.cash, partial.positions) == (
            T0,
            False,
            partial_cash,
            (microsoft,),
        )
        *through_cutoff, flat = reader.account_history(as_of=later)
        assert through_cutoff == [preceding, first, partial]
        assert (flat.received_at, flat.complete, flat.cash, flat.positions) == (
            later,
            True,
            _cash(1500),
            (),
        )
    finally:
        reader.close()


def test_account_cutoff_preserves_microseconds(store: StateStore) -> None:
    received = datetime(2039, 1, 2, microsecond=3, tzinfo=UTC)
    store.publish_account([], [], _cash(), at=received)

    assert store.account_history(as_of=received - timedelta(microseconds=1)) == []
    [observation] = store.account_history(as_of=received)
    assert observation.received_at == received


@pytest.mark.parametrize(("complete", "sync_age"), [(True, 0.0), (False, 30.0)])
def test_equity_snapshot_data_quality(store: StateStore, complete: bool, sync_age: float) -> None:
    """Ages are from receipt; a partial refresh does not count as an account sync."""
    store.publish_account([], [], _cash(), at=T0)
    store.upsert_quotes([_quote("US.SPY", 600.0), _quote("US.AAPL", 100.0)], received_at=T0)
    held = [
        Position(symbol="US.AAPL", qty=5, avg_cost=100, market_value=500),
        Position(symbol="US.MSFT", qty=2, avg_cost=400, market_value=800),
    ]
    at = T0 + timedelta(seconds=30)

    store.publish_account([], held, _cash(), at=at, snapshot=True, complete=complete)

    equity = store.dashboard_state().equity[0]
    assert equity.at == at
    assert (
        equity.account_sync_age_s,
        equity.spy_quote_age_s,
        equity.max_position_quote_age_s,
        equity.missing_position_quotes,
    ) == (sync_age, 30.0, 30.0, 1)


def test_snapshot_age_floors_at_zero(store: StateStore) -> None:
    """Data received after a snapshot's logical time counts as fresh, not negative."""
    store.publish_account([], [], _cash(), at=T0 + timedelta(seconds=3))

    store.save_cash(_cash(), T0, snapshot=True)

    [equity] = [e for e in store.dashboard_state().equity if e.at == T0]
    assert equity.account_sync_age_s == 0.0


def test_screen_and_watchlist_history(store: StateStore) -> None:
    candidate = RankedCandidate(
        symbol="US.NVDA",
        last_price=140.0,
        move_pct=2.0,
        change_20d_pct=5.0,
        rvol=1.5,
        range_pct=3.0,
        avg_turnover_20d=1e9,
        market_cap=3e12,
        screen_score=0.9,
        seed_watch_levels=(145.0,),
        seed_stop_price=135.0,
    )
    entry = WatchlistEntry(symbol="US.NVDA", thesis="Breakout.", screen_score=0.9)
    store.record_startup_watchlist({"US.MSFT", "US.AAPL"}, at=T0, fixed=True)

    screen_id = store.record_screen(
        phase="pre_open", bootstrap=True, at=T0, universe_count=800, candidates=[candidate]
    )
    store.replace_watchlist([entry], updated_at=T0 + timedelta(minutes=1), screen_id=screen_id)

    [screen] = store.screen_history()
    assert (screen.screen_id, screen.phase, screen.bootstrap, screen.universe_count) == (
        screen_id,
        "pre_open",
        True,
        800,
    )
    assert screen.candidates == (candidate,)
    fixed, screened = store.watchlist_history()
    assert (fixed.source, fixed.symbols, fixed.entries, fixed.screen_id) == (
        "fixed",
        ("US.AAPL", "US.MSFT"),
        (),
        None,
    )
    assert (screened.source, screened.screen_id, screened.entries) == (
        "screen",
        screen_id,
        (entry,),
    )
    assert screened.updated_at == T0 + timedelta(minutes=1)


def test_agent_identity_round_trip(store: StateStore) -> None:
    store.record_agent_run(
        AgentRunRecord(
            lane=1,
            role="decision",
            prompt="p",
            accepted_count=0,
            duration_s=1.0,
            started_at=T0,
            model="qwen3-max",
            system_prompt_sha256="a" * 64,
            tools_sha256="b" * 64,
            sdk_version="1.0.17",
        )
    )

    [run] = store.agent_runs()
    assert (run.model, run.system_prompt_sha256, run.tools_sha256, run.sdk_version) == (
        "qwen3-max",
        "a" * 64,
        "b" * 64,
        "1.0.17",
    )


def test_reconciles_cancelled_sell_partial_fill(store: StateStore) -> None:
    """Recover a sell fill when moomoo shrinks a cancelled order's qty without cum_qty."""
    nke_buy = _order(
        order_id="10",
        symbol="US.NKE",
        side=OrderSide.BUY,
        qty=107,
        limit_price=36.92,
        status=OrderStatus.FILLED,
        status_code=4,
        filled_qty=107,
        avg_fill_price=36.919,
        ref="plan-1:1",
    )
    store.upsert_quotes([_quote("US.NKE", 36.71)], received_at=T0)
    store.publish_account(
        [nke_buy],
        [Position(symbol="US.NKE", qty=107, avg_cost=36.919, market_value=3927.97)],
        _cash(),
        at=T0,
    )

    sell_submitted = _order(
        order_id="20",
        symbol="US.NKE",
        side=OrderSide.SELL,
        qty=107,
        limit_price=36.65,
        status=OrderStatus.SUBMITTED,
        status_code=2,
        filled_qty=0,
        avg_fill_price=None,
        arrival_price=36.71,
        ref="plan-2:1",
        created_at=T0 + timedelta(minutes=1),
        updated_at=T0 + timedelta(minutes=1),
    )
    store.record_submitted_order(sell_submitted, seen_at=T0 + timedelta(minutes=1))

    # Moomoo reports the cancelled remainder (qty=27, cum_qty=0) after 80 shares filled.
    cancelled_remainder = sell_submitted.model_copy(
        update={
            "qty": 27,
            "status": OrderStatus.CANCELLED,
            "status_code": 5,
            "filled_qty": 0,
            "avg_fill_price": None,
            "arrival_price": None,
            "updated_at": T0 + timedelta(minutes=2),
        }
    )
    sync1_fills = store.publish_account(
        [nke_buy, cancelled_remainder],
        [Position(symbol="US.NKE", qty=27, avg_cost=36.919, market_value=991.17)],
        _cash(),
        at=T0 + timedelta(minutes=2),
    )
    assert [(f.order_id, f.qty, f.price) for f in sync1_fills] == [("20", 80, 36.65)]

    # Subsequent syncs repeating the shrunken cancel must not overwrite the reconciled fill.
    sync2_fills = store.publish_account(
        [nke_buy, cancelled_remainder],
        [Position(symbol="US.NKE", qty=27, avg_cost=36.919, market_value=991.17)],
        _cash(),
        at=T0 + timedelta(minutes=3),
    )
    assert sync2_fills == []
    reconciled_order = next(o for o in store.orders() if o.order_id == "20")
    assert (reconciled_order.qty, reconciled_order.filled_qty, reconciled_order.avg_fill_price) == (
        107,
        80,
        36.65,
    )

    replacement_fill = _order(
        order_id="21",
        symbol="US.NKE",
        side=OrderSide.SELL,
        qty=27,
        limit_price=36.65,
        status=OrderStatus.FILLED,
        status_code=4,
        filled_qty=27,
        avg_fill_price=36.71,
        ref="plan-2:2",
        created_at=T0 + timedelta(minutes=3),
        updated_at=T0 + timedelta(minutes=4),
    )
    store.publish_account(
        [nke_buy, cancelled_remainder, replacement_fill], [], _cash(), at=T0 + timedelta(minutes=4)
    )
    activity = store.session_activity(T0 - timedelta(hours=1), T0 + timedelta(hours=1))
    report = build_session_report(
        activity,
        positions=[],
        quotes={"US.NKE": _quote("US.NKE", 36.71)},
        session_date=T0.date(),
        window_start=T0,
        window_end=T0 + timedelta(hours=1),
    )
    [nke_attr] = [s for s in report.symbols if s.symbol == "US.NKE"]
    assert (nke_attr.start_qty, nke_attr.bought_qty, nke_attr.sold_qty) == (0, 107, 107)
    assert nke_attr.realized_pnl is not None


def test_reconciles_cancelled_buy_partial_fill(store: StateStore) -> None:
    """Recover a buy fill when moomoo shrinks a cancelled order's qty without cum_qty."""
    store.publish_account([], [], _cash(), at=T0)
    buy_submitted = _order(
        order_id="30",
        symbol="US.AAPL",
        side=OrderSide.BUY,
        qty=50,
        limit_price=100.5,
        arrival_price=100.2,
        created_at=T0 + timedelta(minutes=1),
        updated_at=T0 + timedelta(minutes=1),
    )
    store.record_submitted_order(buy_submitted, seen_at=T0 + timedelta(minutes=1))

    cancelled_remainder = buy_submitted.model_copy(
        update={
            "qty": 20,
            "status": OrderStatus.CANCELLED,
            "status_code": 5,
            "arrival_price": None,
            "updated_at": T0 + timedelta(minutes=2),
        }
    )
    fills = store.publish_account(
        [cancelled_remainder],
        [Position(symbol="US.AAPL", qty=30, avg_cost=100.2, market_value=3006.0)],
        _cash(),
        at=T0 + timedelta(minutes=2),
    )
    assert [(f.order_id, f.side, f.qty, f.price) for f in fills] == [
        ("30", OrderSide.BUY, 30, 100.5)
    ]
    [stored] = store.orders()
    assert (stored.qty, stored.filled_qty, stored.avg_fill_price) == (50, 30, 100.5)


def test_skips_reconciliation_when_ambiguous(store: StateStore) -> None:
    """Two cancelled orders matching the same unexplained delta must not fabricate a fill."""
    store.publish_account(
        [],
        [Position(symbol="US.AAPL", qty=20, avg_cost=100.0, market_value=2000.0)],
        _cash(),
        at=T0,
    )
    o1 = _order(order_id="40", side=OrderSide.SELL, qty=10, ref="plan-1:1")
    o2 = _order(order_id="41", side=OrderSide.SELL, qty=10, ref="plan-2:1")
    store.record_submitted_order(o1, seen_at=T0)
    store.record_submitted_order(o2, seen_at=T0)

    c1 = o1.model_copy(update={"qty": 5, "status": OrderStatus.CANCELLED, "status_code": 5})
    c2 = o2.model_copy(update={"qty": 5, "status": OrderStatus.CANCELLED, "status_code": 5})
    fills = store.publish_account(
        [c1, c2],
        [Position(symbol="US.AAPL", qty=15, avg_cost=100.0, market_value=1500.0)],
        _cash(),
        at=T0 + timedelta(minutes=1),
    )
    assert fills == []
    assert store.fills() == []


def test_skips_reconciliation_on_initial_sync(store: StateStore) -> None:
    """The initial account sync on a fresh store must never fabricate synthetic fills."""
    prior_order = _order(order_id="50", side=OrderSide.BUY, qty=10, ref="plan-1:1")
    store.record_submitted_order(prior_order, seen_at=T0)
    cancelled = prior_order.model_copy(
        update={"qty": 4, "status": OrderStatus.CANCELLED, "status_code": 5}
    )

    fills = store.publish_account(
        [cancelled],
        [Position(symbol="US.AAPL", qty=6, avg_cost=100.0, market_value=600.0)],
        _cash(),
        at=T0 + timedelta(minutes=1),
    )
    assert fills == []
    assert store.fills() == []


@pytest.mark.parametrize("reported_cum_qty", [0, 30])
def test_reconciles_cancelled_order_after_prior_partial_fill(
    store: StateStore, reported_cum_qty: int
) -> None:
    """Recover incremental fill when an already-partially-filled order shrinks on cancel."""
    store.publish_account(
        [],
        [Position(symbol="US.NKE", qty=107, avg_cost=36.92, market_value=3950.44)],
        _cash(),
        at=T0,
    )
    submitted = _order(
        order_id="60",
        symbol="US.NKE",
        side=OrderSide.SELL,
        qty=107,
        limit_price=36.65,
        arrival_price=36.75,
        ref="plan-3:1",
        created_at=T0 + timedelta(minutes=1),
        updated_at=T0 + timedelta(minutes=1),
    )
    store.record_submitted_order(submitted, seen_at=T0 + timedelta(minutes=1))

    partial_30 = submitted.model_copy(
        update={
            "status": OrderStatus.PARTIALLY_FILLED,
            "status_code": 3,
            "filled_qty": 30,
            "avg_fill_price": 36.70,
            "updated_at": T0 + timedelta(minutes=2),
        }
    )
    first_fills = store.publish_account(
        [partial_30],
        [Position(symbol="US.NKE", qty=77, avg_cost=36.92, market_value=2842.84)],
        _cash(),
        at=T0 + timedelta(minutes=2),
    )
    assert [(f.qty, f.price) for f in first_fills] == [(30, 36.70)]

    # 50 more fill, then cancel shrinks qty to 27 (either wiping cum_qty=0 or keeping cum_qty=30).
    cancelled = submitted.model_copy(
        update={
            "qty": 27,
            "status": OrderStatus.CANCELLED,
            "status_code": 5,
            "filled_qty": reported_cum_qty,
            "avg_fill_price": 36.70 if reported_cum_qty else None,
            "arrival_price": None,
            "updated_at": T0 + timedelta(minutes=3),
        }
    )
    second_fills = store.publish_account(
        [cancelled],
        [Position(symbol="US.NKE", qty=27, avg_cost=36.92, market_value=996.84)],
        _cash(),
        at=T0 + timedelta(minutes=3),
    )
    assert [(f.order_id, f.qty, f.price) for f in second_fills] == [("60", 50, 36.65)]
    [stored] = store.orders()
    assert (stored.qty, stored.filled_qty) == (107, 80)
    assert stored.avg_fill_price == round((36.70 * 30 + 36.65 * 50) / 80, 4)
    assert [(f.qty, f.price) for f in store.fills()] == [(30, 36.70), (50, 36.65)]

    # Repeating the shrunken cancel must stay idempotent.
    assert (
        store.publish_account(
            [cancelled],
            [Position(symbol="US.NKE", qty=27, avg_cost=36.92, market_value=996.84)],
            _cash(),
            at=T0 + timedelta(minutes=4),
        )
        == []
    )
    [stored_after] = store.orders()
    assert (stored_after.qty, stored_after.filled_qty) == (107, 80)


@pytest.mark.parametrize(
    ("side", "limit_price", "start_qty", "end_qty"),
    [
        (OrderSide.BUY, 99.9, 0, 10),
        (OrderSide.SELL, 100.1, 20, 10),
    ],
)
def test_reconciled_passive_order_price_stays_within_limit(
    store: StateStore,
    side: OrderSide,
    limit_price: float,
    start_qty: int,
    end_qty: int,
) -> None:
    """Reconciled passive-order fills must respect the order's limit rather than arrival_price."""
    initial_positions = (
        [Position(symbol="US.AAPL", qty=start_qty, avg_cost=100.0, market_value=start_qty * 100.0)]
        if start_qty > 0
        else []
    )
    store.publish_account([], initial_positions, _cash(), at=T0)
    submitted = _order(
        order_id="70",
        symbol="US.AAPL",
        side=side,
        qty=20,
        limit_price=limit_price,
        arrival_price=100.0,
        created_at=T0 + timedelta(minutes=1),
        updated_at=T0 + timedelta(minutes=1),
    )
    store.record_submitted_order(submitted, seen_at=T0 + timedelta(minutes=1))

    cancelled = submitted.model_copy(
        update={
            "qty": 10,
            "status": OrderStatus.CANCELLED,
            "status_code": 5,
            "arrival_price": None,
            "updated_at": T0 + timedelta(minutes=2),
        }
    )
    [fill] = store.publish_account(
        [cancelled],
        [Position(symbol="US.AAPL", qty=end_qty, avg_cost=100.0, market_value=end_qty * 100.0)],
        _cash(),
        at=T0 + timedelta(minutes=2),
    )
    if side is OrderSide.BUY:
        assert fill.price <= limit_price
    else:
        assert fill.price >= limit_price
