"""Public telemetry must report measured state without leaking private run inputs."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from drover.core.models import (
    AgentRunRecord,
    CashBalance,
    ExecutionEvent,
    Order,
    OrderSide,
    OrderStatus,
    PortfolioRiskMode,
    Position,
    Quote,
    RiskStateSnapshot,
)
from drover.core.store import StateStore
from drover.dashboard.snapshot import read_snapshot

NOW = datetime(2026, 11, 17, 15, 0, tzinfo=UTC)


@pytest.fixture
def database(tmp_path: Path) -> Path:
    path = tmp_path / "core.db"
    store = StateStore(path)
    store.start_runtime("core-one", NOW)
    store.runtime_status("running", NOW)
    store.record_heartbeat(NOW)
    store.publish_account(
        [],
        [Position(symbol="US.AAPL", qty=10, avg_cost=90, market_value=1000)],
        CashBalance(cash=9000, buying_power=9000, total_assets=10000, market_value=1000),
        at=NOW,
        snapshot=True,
    )
    store.upsert_quotes(
        [
            Quote(
                symbol="US.AAPL",
                last_price=100,
                prev_close=98,
                open=99,
                high=101,
                low=98,
                volume=1000,
                ts=NOW,
            )
        ],
        received_at=NOW,
    )
    store.save_risk_state(
        RiskStateSnapshot(
            mode=PortfolioRiskMode.NORMAL,
            day_start_equity=9900,
            session_peak_equity=10100,
            updated_at=NOW,
        )
    )
    store.close()
    return path


def test_projects_measured_values(database: Path) -> None:
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert snap.health.status == "live"
    assert snap.nlv == 10000
    assert snap.day_pnl == 100
    assert snap.gross_exposure_pct == 10
    assert snap.plans[0].qty == 10
    assert snap.plans[0].stop is None
    assert snap.plans[0].approved_weight is None
    assert snap.plans[0].pl == 100
    assert snap.series1d is not None
    assert snap.series1d.points[0].exp == 10
    assert snap.series1d.points[0].spy_ret is None
    assert snap.series1d.benchmark_available is False
    assert "series1d" in snap.model_dump(by_alias=True)


@pytest.mark.parametrize("seconds", [151, -10])
def test_rejects_stale_or_future(database: Path, seconds: int) -> None:
    snap = read_snapshot(database, at=NOW + timedelta(seconds=seconds), stream_id="one", sequence=1)
    assert snap.health.status == "stale"
    assert "Core heartbeat unavailable or stale" in snap.health.reasons
    assert snap.nlv == 10000


def test_missing_database_stays_missing(tmp_path: Path) -> None:
    path = tmp_path / "absent.db"
    snap = read_snapshot(path, at=NOW, stream_id="one", sequence=1)
    assert snap.health.status == "unavailable"
    assert snap.nlv is None and snap.mode is None
    assert snap.plans == () and snap.series1d is None
    assert not path.exists()


def test_empty_database_has_no_demo(tmp_path: Path) -> None:
    path = tmp_path / "empty.db"
    StateStore(path).close()
    snap = read_snapshot(path, at=NOW, stream_id="one", sequence=1)
    assert snap.health.status == "unavailable"
    assert snap.nlv is None and snap.series5d is None
    assert snap.orders == () and snap.executions == ()


def test_schema_mismatch_does_not_migrate(database: Path) -> None:
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA user_version=999")
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert snap.health.status == "unavailable"
    with sqlite3.connect(database) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 999


def test_private_run_inputs_excluded(database: Path) -> None:
    store = StateStore(database)
    store.record_agent_run(
        AgentRunRecord(
            lane=2,
            role="decision",
            symbols=("US.AAPL",),
            prompt="private-prompt-secret",
            tool_calls_json=json.dumps([{"args": "private-token"}]),
            accepted_count=1,
            rejected_errors=("private-error-token",),
            duration_s=2,
            started_at=NOW,
        )
    )
    store.close()
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    body = snap.model_dump_json(by_alias=True)
    assert "private-" not in body
    assert snap.executions[0].n2 == "1 accepted submissions"
    assert snap.executions[0].mcp == ()


def test_unknown_order_resolves_when_observed(database: Path) -> None:
    store = StateStore(database)
    store.record_execution_event(
        ExecutionEvent(
            kind="OUTCOME_UNKNOWN",
            symbol="US.AAPL",
            detail="Order outcome unknown; awaiting reconciliation",
            ref="plan-1:1",
            at=NOW,
        )
    )
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert len(snap.issues) == 1
    order = Order(
        order_id="order-1",
        symbol="US.AAPL",
        side=OrderSide.BUY,
        qty=10,
        limit_price=100,
        status=OrderStatus.SUBMITTED,
        status_code=2,
        filled_qty=0,
        avg_fill_price=None,
        ref="plan-1:1",
        created_at=NOW,
        updated_at=NOW,
    )
    store.publish_account(
        [order],
        [],
        CashBalance(cash=10000, buying_power=10000, total_assets=10000, market_value=0),
        at=NOW + timedelta(seconds=1),
    )
    store.close()
    snap = read_snapshot(database, at=NOW + timedelta(seconds=1), stream_id="one", sequence=2)
    assert snap.issues == ()
    assert snap.orders[0].id == "order-1"
    assert "reconciled" in snap.logs[0].msg


def test_previous_day_baseline_unavailable(database: Path) -> None:
    snap = read_snapshot(database, at=NOW + timedelta(days=1), stream_id="one", sequence=1)
    assert snap.day_pnl is None and snap.day_pnl_pct is None
    assert snap.series1d is None
    assert snap.series5d is not None


def test_stale_benchmark_degrades_health(database: Path) -> None:
    store = StateStore(database)
    store.upsert_quotes(
        [
            Quote(
                symbol="US.SPY",
                last_price=600,
                prev_close=590,
                open=595,
                high=601,
                low=590,
                volume=100,
                ts=NOW - timedelta(minutes=10),
            )
        ],
        received_at=NOW - timedelta(minutes=10),
    )
    # A newer partial poll must not make the old benchmark fresh.
    store.upsert_quotes([], received_at=NOW)
    store.close()
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert snap.health.status == "stale"
    assert "One or more displayed symbols lack recent quote receipts" in snap.health.reasons


def test_unresolved_overflow_is_visible(database: Path) -> None:
    store = StateStore(database)
    for i in range(105):
        store.record_execution_event(
            ExecutionEvent(
                kind="OUTCOME_UNKNOWN",
                symbol="US.AAPL",
                detail="Awaiting reconciliation",
                ref=f"plan-{i}:1",
                at=NOW,
            )
        )
    store.close()
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert len(snap.issues) == 101
    assert "5 additional unresolved issues" in snap.issues[-1].message


def test_failed_run_is_not_completed(database: Path) -> None:
    store = StateStore(database)
    store.record_agent_run(
        AgentRunRecord(
            lane=2,
            role="decision",
            prompt="",
            accepted_count=0,
            rejected_errors=("decision runner error: credential detail",),
            duration_s=1,
            started_at=NOW,
        )
    )
    store.close()
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert snap.executions[0].pill_text == "Recorded"
    assert snap.executions[0].n3 == "1 recorded errors"
    assert "credential detail" not in snap.model_dump_json()


def test_confirmed_fills_reach_log(database: Path) -> None:
    store = StateStore(database)
    store.apply_orders(
        [
            Order(
                order_id="filled",
                symbol="US.AAPL",
                side=OrderSide.BUY,
                qty=2,
                limit_price=100,
                status=OrderStatus.FILLED,
                status_code=3,
                filled_qty=2,
                avg_fill_price=99,
                ref="plan-1:1",
                created_at=NOW,
                updated_at=NOW,
            )
        ],
        synced_at=NOW,
    )
    store.close()
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert snap.orders == ()
    assert snap.logs[0].msg == "US.AAPL FILL BUY 2 @ 99 · order filled"
