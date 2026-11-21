"""Public telemetry must report measured state without leaking private run inputs."""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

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
    WatchlistEntry,
)
from drover.core.store import StateStore
from drover.dashboard.app import DashboardConfig, SnapshotPublisher, create_app
from drover.dashboard.models import TerminalSnapshot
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
    assert snap.buy_status.status == "clear"
    assert snap.buy_status.blocked_symbols == ()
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
    assert snap.buy_status.status == "unavailable"
    assert "heartbeat" in snap.buy_status.reason
    assert "Core heartbeat unavailable or stale" in snap.health.reasons
    assert snap.nlv == 10000


def test_missing_database_stays_missing(tmp_path: Path) -> None:
    path = tmp_path / "absent.db"
    snap = read_snapshot(path, at=NOW, stream_id="one", sequence=1)
    assert snap.health.status == "unavailable"
    assert snap.buy_status.status == "unavailable"
    assert snap.nlv is None and snap.mode is None
    assert snap.plans == () and snap.series1d is None
    assert not path.exists()


def test_empty_database_has_no_demo(tmp_path: Path) -> None:
    path = tmp_path / "empty.db"
    StateStore(path).close()
    snap = read_snapshot(path, at=NOW, stream_id="one", sequence=1)
    assert snap.health.status == "unavailable"
    assert snap.buy_status.status == "unavailable"
    assert snap.nlv is None and snap.series5d is None
    assert snap.orders == () and snap.executions == ()


def test_schema_mismatch_does_not_migrate(database: Path) -> None:
    with sqlite3.connect(database) as connection:
        connection.execute("PRAGMA user_version=999")
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert snap.health.status == "unavailable"
    assert snap.buy_status.status == "unavailable"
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
    assert snap.buy_status.status == "clear"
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


@pytest.mark.parametrize("mode", [PortfolioRiskMode.HALTED, PortfolioRiskMode.DEFENSIVE])
async def test_ready_with_buys_blocked(
    database: Path, monkeypatch: pytest.MonkeyPatch, mode: PortfolioRiskMode
) -> None:
    with closing(StateStore(database)) as store:
        risk = store.risk_state()
        assert risk is not None
        store.save_risk_state(risk.model_copy(update={"mode": mode}))
    monkeypatch.setattr(
        "drover.dashboard.app.SnapshotPublisher", partial(SnapshotPublisher, clock=lambda: NOW)
    )
    app = create_app(DashboardConfig(db_path=database))
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        assert (await client.get("/readyz")).status_code == 200
        snapshot = (await client.get("/api/snapshot")).json()
    assert snapshot["health"]["status"] == "live"
    assert snapshot["schemaVersion"] == 1
    assert snapshot["buyStatus"] == {
        "status": "blocked",
        "reason": f"{mode} blocks open buy orders",
        "blockedSymbols": [],
    }


@pytest.mark.parametrize(
    "market_value,provisional,reason",
    [
        (900, False, "is below"),
        (1100, False, "exceeds"),
        (1000, True, "provisional"),
    ],
)
def test_account_blocks_buys(
    database: Path, market_value: float, provisional: bool, reason: str
) -> None:
    with closing(StateStore(database)) as store:
        cash, risk = store.cash(), store.risk_state()
        assert cash and risk
        store.save_cash(cash.model_copy(update={"market_value": market_value}), NOW, snapshot=False)
        store.save_risk_state(risk.model_copy(update={"day_start_provisional": provisional}))
    snapshot = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert snapshot.health.status == "live"
    assert snapshot.buy_status.status == "blocked"
    assert reason in snapshot.buy_status.reason
    assert snapshot.buy_status.blocked_symbols == ()


def test_fixed_watchlist_quote_coverage(database: Path) -> None:
    with closing(StateStore(database)) as store:
        store.replace_watchlist(
            [WatchlistEntry(symbol="US.OLD", thesis="Prior screen", screen_score=1)],
            updated_at=NOW - timedelta(days=1),
        )
        store.record_startup_watchlist(["US.MSFT", "US.NVDA"], at=NOW, fixed=True)
        quote = store.quote("US.AAPL")
        assert quote
        store.upsert_quotes(
            [quote.model_copy(update={"symbol": "US.MSFT", "last_price": 0})], received_at=NOW
        )
    status = read_snapshot(database, at=NOW, stream_id="one", sequence=1).buy_status
    assert status.status == "partial"
    assert status.reason == "Quote checks block 2 of 3 tradable symbols"
    assert [(entry.symbol, entry.reason) for entry in status.blocked_symbols] == [
        ("US.MSFT", "no usable price for US.MSFT"),
        ("US.NVDA", "no quote received for US.NVDA"),
    ]


@pytest.mark.parametrize(
    "quote_limit,account_limit,status,reason",
    [
        (20, 20, "clear", "checks pass"),
        (19, 20, "blocked", "Quote checks block"),
        (20, 19, "blocked", "account received 20s ago (limit 19s)"),
    ],
)
def test_respects_configured_thresholds(
    database: Path, quote_limit: int, account_limit: int, status: str, reason: str
) -> None:
    snap = read_snapshot(
        database,
        at=NOW + timedelta(seconds=20),
        stream_id="one",
        sequence=1,
        account_stale_seconds=account_limit,
        quote_stale_seconds=quote_limit,
    )
    assert snap.buy_status.status == status
    assert reason in snap.buy_status.reason
    if quote_limit == 19:
        [blocked] = snap.buy_status.blocked_symbols
        assert blocked.reason == "US.AAPL quote received 20s ago (limit 19s)"


@pytest.mark.parametrize(
    "at,session,status",
    [
        (datetime(2026, 11, 26, 17, tzinfo=UTC), "closed", "blocked"),  # Thanksgiving
        (datetime(2026, 11, 27, 14, 30, tzinfo=UTC), "regular", "clear"),
        (datetime(2026, 11, 27, 17, 59, tzinfo=UTC), "regular", "clear"),
        (datetime(2026, 11, 27, 18, tzinfo=UTC), "closed", "blocked"),  # 13:00 ET early close
        (datetime(2029, 11, 27, 16, tzinfo=UTC), "unknown", "unavailable"),
    ],
)
def test_regular_session_boundaries(
    database: Path, at: datetime, session: str, status: str
) -> None:
    with closing(StateStore(database)) as store:
        store.record_heartbeat(at)
        cash, quote = store.cash(), store.quote("US.AAPL")
        assert cash and quote
        store.publish_account([], store.positions(), cash, at=at)
        store.upsert_quotes([quote], received_at=at)
    snap = read_snapshot(database, at=at, stream_id="one", sequence=1)
    assert snap.health.status == "live"
    assert snap.health.market_session == session
    assert snap.buy_status.status == status


def test_old_quotes_cannot_hide_tradables(database: Path) -> None:
    with closing(StateStore(database)) as store:
        quote = store.quote("US.AAPL")
        assert quote
        store.upsert_quotes(
            [quote.model_copy(update={"symbol": f"US.A{i:03}"}) for i in range(101)],
            received_at=NOW - timedelta(hours=1),
        )
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert snap.buy_status.status == "clear"


def test_oversized_universe_is_unavailable(database: Path) -> None:
    with closing(StateStore(database)) as store:
        store.record_startup_watchlist([f"US.A{i}" for i in range(101)], at=NOW, fixed=True)
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert snap.buy_status.status == "unavailable"
    assert "limit" in snap.buy_status.reason


@pytest.mark.parametrize(
    "absent, reason",
    [
        ("risk_state", "Risk state unavailable"),
        ("cash", "Account balance unavailable"),
        ("positions", "No tradable symbols recorded"),
    ],
)
def test_incomplete_state_is_unavailable(database: Path, absent: str, reason: str) -> None:
    # These singleton deletions simulate a partially initialized publication.
    with sqlite3.connect(database) as connection:
        if absent == "risk_state":
            connection.execute("DELETE FROM risk_state")
        elif absent == "cash":
            connection.execute("DELETE FROM cash")
        else:
            connection.execute("DELETE FROM positions")
            connection.execute("UPDATE cash SET market_value = 0")
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert snap.buy_status.status == "unavailable"
    assert snap.buy_status.reason == reason


@pytest.mark.parametrize("price, status", [(0.25, "clear"), (None, "blocked")])
def test_usable_price_required(database: Path, price: float | None, status: str) -> None:
    if price is None:
        # A receipt without its price cannot support order sizing.
        with sqlite3.connect(database) as connection:
            connection.execute("DELETE FROM quotes")
    else:
        with closing(StateStore(database)) as store:
            quote = store.quote("US.AAPL")
            assert quote is not None
            store.upsert_quotes([quote.model_copy(update={"last_price": price})], received_at=NOW)
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert snap.buy_status.status == status
    if price is None:
        [blocked] = snap.buy_status.blocked_symbols
        assert blocked.reason == "no usable price for US.AAPL"


@pytest.mark.parametrize("price, equity", [(95.05, 0.50), (95, 0), (94, -10)])
def test_buys_require_positive_equity(database: Path, price: float, equity: float) -> None:
    with closing(StateStore(database)) as store:
        cash, quote = store.cash(), store.quote("US.AAPL")
        assert cash is not None and quote is not None
        store.publish_account(
            [], store.positions(), cash.model_copy(update={"total_assets": 50}), at=NOW
        )
        store.upsert_quotes([quote.model_copy(update={"last_price": price})], received_at=NOW)
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert snap.health.status == "live"
    if equity > 0:
        assert snap.buy_status.status == "clear"
    else:
        assert snap.buy_status.status == "blocked"
        assert snap.buy_status.reason == f"non-positive portfolio equity {equity:.2f}"


def test_legacy_snapshot_defaults_unavailable(database: Path) -> None:
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    previous = snap.model_dump(mode="json", by_alias=True, exclude={"buy_status"})
    restored = TerminalSnapshot.model_validate(previous)
    assert restored.buy_status.status == "unavailable"
    assert restored.buy_status.blocked_symbols == ()
