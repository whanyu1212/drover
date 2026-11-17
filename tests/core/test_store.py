import asyncio
import sqlite3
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
    Order,
    OrderSide,
    OrderStatus,
    PendingTrigger,
    PlanStance,
    PlanUpdate,
    PortfolioRiskMode,
    Position,
    Quote,
    RiskStateSnapshot,
    TriggerType,
    Urgency,
    WatchlistEntry,
)
from drover.core.store import StateStore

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

    assert second.schema_version == 4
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


def test_upgrades_older_schema(db_path: Path) -> None:
    """A version 1 file gains later tables and keeps its data."""
    store = StateStore(db_path)
    store.replace_positions([Position(symbol="US.AAPL", qty=5, avg_cost=100, market_value=500)])
    store.close()
    raw = sqlite3.connect(db_path)
    raw.executescript(
        """
        DROP TABLE sync_state;
        DROP TABLE watchlist;
        DROP TABLE symbol_plans;
        DROP TABLE plan_history;
        DROP TABLE risk_state;
        DROP TABLE triggers;
        DROP TABLE agent_runs;
        PRAGMA user_version = 1;
        """
    )
    raw.close()

    upgraded = StateStore(db_path)

    assert upgraded.schema_version == 4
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
        raw.executescript("ALTER TABLE risk_state DROP COLUMN halted_us; PRAGMA user_version = 3;")

    upgraded = StateStore(db_path)
    snapshot = upgraded.risk_state()
    assert upgraded.schema_version == 4
    assert snapshot is not None and snapshot.mode is mode
    assert snapshot.day_start_equity == 1_000_000
    assert snapshot.session_peak_equity == 1_010_000
    assert snapshot.updated_at == T0
    assert snapshot.halted_at == (T0 if mode is PortfolioRiskMode.HALTED else None)
    upgraded.close()
    reopened = StateStore(db_path)
    assert reopened.schema_version == 4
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
