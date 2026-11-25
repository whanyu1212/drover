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


def test_causal_agent_run_trace_and_mcp_redaction(database: Path) -> None:
    from drover.core.models import (
        Bar,
        BarInterval,
        PendingTrigger,
        PlanStance,
        PlanUpdate,
        TriggerType,
        Urgency,
    )

    t1 = NOW - timedelta(minutes=10)
    t2 = NOW - timedelta(minutes=5)
    with closing(StateStore(database)) as store:
        prior_update = PlanUpdate(
            symbol="US.AAPL",
            stance=PlanStance.KEEP,
            stop_price=92.0,
            confidence=0.7,
            thesis="Initial hold",
            invalidation="Loss of 92",
            reason="Initial",
        )
        store.save_plan(
            prior_update,
            approved_weight=None,
            updated_at=t1,
            originating_run_id=None,
        )

        tr1 = store.add_trigger(
            PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.AAPL", ts=t2)
        )
        tr2 = store.add_trigger(
            PendingTrigger(type=TriggerType.NEWS, symbol="US.AAPL", ts=t2 + timedelta(seconds=1))
        )
        assert tr1.trigger_id is not None and tr2.trigger_id is not None

        run_id = store.record_agent_run(
            AgentRunRecord(
                lane=2,
                role="decision",
                symbols=("US.AAPL",),
                prompt="secret-prompt-body",
                tool_calls_json=json.dumps(
                    [
                        {
                            "name": "mcp__drover__get_market_context",
                            "args": {"secret_arg": "do-not-leak"},
                            "denied_because": None,
                            "output": "secret-output-body",
                            "duration_ms": 3.44,
                        },
                        {
                            "name": "mcp__drover__get_news_digest",
                            "args": {"symbol": "US.AAPL"},
                            "denied_because": "secret-denial-reason",
                            "output": None,
                            "duration_ms": 1.2,
                        },
                    ]
                ),
                accepted_count=1,
                rejected_errors=("US.NVDA held 5.0m < 20m minimum hold period",),
                num_turns=2,
                credits=0.04,
                duration_s=3.5,
                started_at=t2,
                model="qoder-pro",
            ),
            consumed_trigger_ids=(tr1.trigger_id, tr2.trigger_id),
        )
        plan = store.save_plan(
            PlanUpdate(
                symbol="US.AAPL",
                stance=PlanStance.TARGET,
                target_weight=0.18,
                urgency=Urgency.IMMEDIATE,
                limit_band=(99.5, 100.5),
                stop_price=95.0,
                take_profit_price=108.0,
                confidence=0.85,
                thesis="Breakout above 100",
                invalidation="Close below 95",
                reason="Breakout",
            ),
            approved_weight=0.15,
            updated_at=t2 + timedelta(seconds=2),
            originating_run_id=run_id,
            adjustments=("clamped weight 0.180 -> 0.150 (single-name cap)",),
        )
        store.apply_orders(
            [
                Order(
                    order_id="ord-100",
                    symbol="US.AAPL",
                    side=OrderSide.BUY,
                    qty=5,
                    limit_price=100.2,
                    status=OrderStatus.FILLED,
                    status_code=3,
                    filled_qty=5,
                    avg_fill_price=100.1,
                    ref=f"plan-{plan.plan_id}:1",
                    created_at=t2 + timedelta(seconds=3),
                    updated_at=t2 + timedelta(seconds=4),
                    arrival_price=100.0,
                )
            ],
            synced_at=t2 + timedelta(seconds=4),
        )
        store.upsert_bars(
            [
                Bar(
                    symbol="US.AAPL",
                    interval=BarInterval.M15,
                    end=t1,
                    open=98.0,
                    high=99.5,
                    low=97.5,
                    close=99.0,
                    volume=100,
                ),
                Bar(
                    symbol="US.AAPL",
                    interval=BarInterval.M15,
                    end=t2,
                    open=99.0,
                    high=100.5,
                    low=98.8,
                    close=100.1,
                    volume=200,
                ),
            ],
            now=t2,
        )

    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    body = snap.model_dump_json(by_alias=True)
    for secret in (
        "secret-prompt-body",
        "do-not-leak",
        "secret-output-body",
        "secret-denial-reason",
    ):
        assert secret not in body

    run_exec = next(e for e in snap.executions if e.id == f"run-{run_id}")
    assert run_exec.lane == "L2"
    assert run_exec.sym == "AAPL"
    assert run_exec.pill_text == "VETOED"
    assert run_exec.pill_tone == "crimson"
    assert run_exec.n1 == "PRICE_BREAK + NEWS (2 coalesced)"
    assert run_exec.n2 == "TARGET 15.0% · stop $95.00"
    assert "clamped weight 0.180 -> 0.150" in run_exec.n3
    assert "VETO: min-hold period" in run_exec.n3
    assert run_exec.n4 == "BUY 5 filled @ $100.10 · +10.0 bps"
    assert run_exec.slippage_bps == pytest.approx(10.0)
    assert run_exec.thesis == "Breakout above 100"
    assert run_exec.invalidation == "Close below 95"
    assert run_exec.model == "qoder-pro"
    assert len(run_exec.plan_diffs) == 1
    diff = run_exec.plan_diffs[0]
    assert diff.prev_stance == "KEEP"
    assert diff.stance == "TARGET"
    assert diff.requested_weight == pytest.approx(18.0)
    assert diff.approved_weight == pytest.approx(15.0)
    assert diff.prev_stop == 92.0
    assert diff.stop == 95.0
    assert [(m.tool, m.src, m.ms) for m in run_exec.mcp] == [
        ("get_market_context", "SQLite Cache", 3.4),
        ("get_news_digest", "News Cache (denied)", 1.2),
    ]

    aapl = next(p for p in snap.plans if p.sym == "AAPL")
    assert aapl.stop_distance_pct == pytest.approx(-5.0)
    assert aapl.spark == (99.0, 100.1)

    assert snap.discipline.stops_covered == 1
    assert snap.discipline.held_count == 1
    assert snap.discipline.clamps_count == 1
    assert snap.discipline.vetoes_count == 1
    assert snap.discipline.guardrails_fired == 2
    assert snap.discipline.avg_slippage_bps == pytest.approx(10.0)
    assert snap.discipline.session_credits == pytest.approx(0.04)
    assert snap.discipline.session_runs == 1


def test_timeline_merges_l0_screen_and_risk_transitions(database: Path) -> None:
    from drover.core.models import (
        PlanStance,
        PlanUpdate,
        RankedCandidate,
        RiskTransition,
        Urgency,
    )

    t1 = NOW - timedelta(minutes=15)
    t2 = NOW - timedelta(minutes=10)
    t3 = NOW - timedelta(minutes=5)
    with closing(StateStore(database)) as store:
        screen_id = store.record_screen(
            phase="post_open",
            bootstrap=True,
            at=t1,
            universe_count=120,
            candidates=[
                RankedCandidate(
                    symbol="US.NVDA",
                    name="NVIDIA",
                    last_price=140.0,
                    move_pct=2.1,
                    change_20d_pct=8.4,
                    rvol=2.5,
                    range_pct=3.0,
                    avg_turnover_20d=5e9,
                    market_cap=3e12,
                    screen_score=0.91,
                    seed_watch_levels=(142.0,),
                    seed_stop_price=136.0,
                )
            ],
        )
        store.replace_watchlist(
            [
                WatchlistEntry(
                    symbol="US.NVDA",
                    thesis="RS leader",
                    watch_levels=(142.0,),
                    stop_price=136.0,
                    screen_score=0.91,
                )
            ],
            updated_at=t1 + timedelta(seconds=5),
            screen_id=screen_id,
        )
        store.save_plan(
            PlanUpdate(
                symbol="US.AAPL",
                stance=PlanStance.EXIT,
                urgency=Urgency.IMMEDIATE,
                confidence=1.0,
                thesis="Stop hit",
                invalidation="Virtual stop breached",
                reason="Lane 0 stop_loss 95.00 breached at 94.80",
            ),
            approved_weight=0.0,
            updated_at=t2,
            originating_run_id=None,
        )
        risk = store.risk_state()
        assert risk is not None
        store.save_risk_state(
            risk.model_copy(update={"mode": PortfolioRiskMode.DEFENSIVE, "updated_at": t3}),
            transition=RiskTransition(
                at=t3,
                previous_mode=PortfolioRiskMode.NORMAL,
                mode=PortfolioRiskMode.DEFENSIVE,
                reason="day_loss_limit",
                equity=9700,
                day_start_equity=9900,
                session_peak_equity=10100,
                broker_equity=9700,
                broker_market_value=900,
                position_market_value=900,
                account_received_at=t3,
                cash_received_at=t3,
                oldest_held_quote_at=t3,
                missing_held_quotes=0,
            ),
        )

    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    kinds = [e.kind for e in snap.executions]
    assert kinds == ["risk_transition", "l0_exit", "screen"]
    assert snap.executions[0].pill_text == "NORMAL → DEFENSIVE"
    assert snap.executions[1].pill_text == "STOP EXIT"
    assert snap.executions[1].lane == "L0"
    assert snap.executions[2].pill_text == "SCREEN · 1 ARMED"
    assert snap.executions[2].lane == "L1"


def test_chart_projects_spy_benchmark_alpha_and_fill_markers(database: Path) -> None:
    t1 = NOW - timedelta(minutes=20)
    t2 = NOW - timedelta(minutes=10)
    with closing(StateStore(database)) as store:
        store.upsert_quotes(
            [
                Quote(
                    symbol="US.SPY",
                    last_price=500.0,
                    prev_close=498.0,
                    open=499.0,
                    high=501.0,
                    low=498.0,
                    volume=1000,
                    ts=t1,
                )
            ],
            received_at=t1,
        )
        store.publish_account(
            [],
            [Position(symbol="US.AAPL", qty=10, avg_cost=90, market_value=1000)],
            CashBalance(cash=9000, buying_power=9000, total_assets=10000, market_value=1000),
            at=t1,
            snapshot=True,
        )
        store.upsert_quotes(
            [
                Quote(
                    symbol="US.SPY",
                    last_price=505.0,
                    prev_close=498.0,
                    open=499.0,
                    high=505.0,
                    low=498.0,
                    volume=1500,
                    ts=t2,
                )
            ],
            received_at=t2,
        )
        store.publish_account(
            [],
            [Position(symbol="US.AAPL", qty=10, avg_cost=90, market_value=1200)],
            CashBalance(cash=9000, buying_power=9000, total_assets=10200, market_value=1200),
            at=t2,
            snapshot=True,
        )
        store.apply_orders(
            [
                Order(
                    order_id="ord-chart-1",
                    symbol="US.AAPL",
                    side=OrderSide.BUY,
                    qty=2,
                    limit_price=100.0,
                    status=OrderStatus.FILLED,
                    status_code=3,
                    filled_qty=2,
                    avg_fill_price=100.0,
                    ref="plan-1:1",
                    created_at=t2,
                    updated_at=t2,
                )
            ],
            synced_at=t2,
        )
        # Clear initial snapshot without spy_price so the series has uniform SPY coverage.
        with sqlite3.connect(database) as conn:
            conn.execute("DELETE FROM equity_snapshots WHERE spy_price IS NULL")

    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert snap.series1d is not None
    assert snap.series1d.benchmark_available is True
    assert snap.series1d.points[0].spy_ret == pytest.approx(0.0)
    assert snap.series1d.points[-1].spy_ret == pytest.approx(1.0)
    assert snap.series1d.points[-1].fill is not None
    assert snap.series1d.points[-1].fill.kind == "up"
    assert snap.series1d.points[-1].fill.label == "BUY AAPL 2"
    assert snap.alpha_text == "+100 bps vs SPY"


def test_noop_agent_run_marked_noop(database: Path) -> None:
    with closing(StateStore(database)) as store:
        store.record_agent_run(
            AgentRunRecord(
                lane=2,
                role="decision",
                symbols=("US.AAPL",),
                prompt="",
                accepted_count=0,
                rejected_errors=(),
                duration_s=1.2,
                started_at=NOW,
            )
        )
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert len(snap.executions) == 1
    ex = snap.executions[0]
    assert ex.is_noop is True
    assert ex.pill_text == "NO-OP"
    assert "noop" in ex.tags


def test_interrupted_and_unlinked_accepted_runs_not_noop(database: Path) -> None:
    with closing(StateStore(database)) as store:
        interrupted_id = store.record_agent_run(
            AgentRunRecord(
                lane=2,
                role="decision",
                symbols=("US.AAPL",),
                prompt="",
                accepted_count=0,
                rejected_errors=(),
                duration_s=0.8,
                started_at=NOW - timedelta(minutes=2),
                completed=False,
            )
        )
        unlinked_id = store.record_agent_run(
            AgentRunRecord(
                lane=2,
                role="decision",
                symbols=("US.AAPL",),
                prompt="",
                accepted_count=1,
                rejected_errors=(),
                duration_s=1.5,
                started_at=NOW - timedelta(minutes=1),
                completed=True,
            )
        )
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    by_id = {e.id: e for e in snap.executions}
    interrupted = by_id[f"run-{interrupted_id}"]
    assert interrupted.is_noop is False
    assert interrupted.pill_text == "Interrupted"
    assert interrupted.pill_tone == "amber"
    assert "noop" not in interrupted.tags

    unlinked = by_id[f"run-{unlinked_id}"]
    assert unlinked.is_noop is False
    assert unlinked.pill_text == "Recorded"
    assert unlinked.n2 == "1 accepted submissions"
    assert unlinked.headline == "1 accepted submissions"


def test_keep_carried_forward_stop_not_counted_as_clamp(database: Path) -> None:
    from drover.core.models import PlanStance, PlanUpdate

    with closing(StateStore(database)) as store:
        run_id = store.record_agent_run(
            AgentRunRecord(
                lane=2,
                role="decision",
                symbols=("US.AAPL",),
                prompt="",
                accepted_count=1,
                rejected_errors=(),
                duration_s=1.4,
                started_at=NOW - timedelta(minutes=1),
            )
        )
        store.save_plan(
            PlanUpdate(
                symbol="US.AAPL",
                stance=PlanStance.KEEP,
                confidence=0.8,
                thesis="Thesis intact",
                invalidation="Close below 95",
                reason="Keep stop",
            ),
            approved_weight=None,
            updated_at=NOW - timedelta(seconds=30),
            originating_run_id=run_id,
            adjustments=("carried forward stop_price 95.0",),
        )
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    ex = next(e for e in snap.executions if e.id == f"run-{run_id}")
    assert ex.pill_text == "KEEP · 0 CHURN"
    assert ex.pill_tone == "emerald"
    assert "clamped_blocked" not in ex.tags
    assert snap.discipline.clamps_count == 0
    assert snap.discipline.guardrails_fired == 0
    assert snap.discipline.zero_churn_keeps == 1


def test_regime_sparklines_retained_with_large_tradable_universe(database: Path) -> None:
    from drover.core.models import Bar, BarInterval

    with closing(StateStore(database)) as store:
        # Insert 100 tradable symbols alphabetically before US.SPY (US.A000 .. US.A099).
        store.record_startup_watchlist([f"US.A{i:03}" for i in range(100)], at=NOW, fixed=True)
        store.upsert_quotes(
            [
                Quote(
                    symbol="US.SPY",
                    last_price=500.0,
                    prev_close=498.0,
                    open=499.0,
                    high=501.0,
                    low=498.0,
                    volume=1000,
                    ts=NOW,
                )
            ],
            received_at=NOW,
        )
        store.upsert_bars(
            [
                Bar(
                    symbol="US.SPY",
                    interval=BarInterval.M15,
                    end=NOW - timedelta(minutes=15),
                    open=498.0,
                    high=499.5,
                    low=497.5,
                    close=499.0,
                    volume=100,
                ),
                Bar(
                    symbol="US.SPY",
                    interval=BarInterval.M15,
                    end=NOW,
                    open=499.0,
                    high=500.5,
                    low=498.8,
                    close=500.0,
                    volume=120,
                ),
            ],
            now=NOW,
        )
    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    spy = next(r for r in snap.regime if r.sym == "SPY")
    assert spy.pts == (499.0, 500.0)


def test_chart_bounds_include_normalized_spy_benchmark(database: Path) -> None:
    t1 = NOW - timedelta(minutes=20)
    t2 = NOW - timedelta(minutes=10)
    with closing(StateStore(database)) as store:
        store.upsert_quotes(
            [
                Quote(
                    symbol="US.SPY",
                    last_price=500.0,
                    prev_close=500.0,
                    open=500.0,
                    high=500.0,
                    low=500.0,
                    volume=1000,
                    ts=t1,
                )
            ],
            received_at=t1,
        )
        store.publish_account(
            [],
            [Position(symbol="US.AAPL", qty=10, avg_cost=90, market_value=1000)],
            CashBalance(cash=9000, buying_power=9000, total_assets=10000, market_value=1000),
            at=t1,
            snapshot=True,
        )
        store.upsert_quotes(
            [
                Quote(
                    symbol="US.SPY",
                    last_price=510.0,
                    prev_close=500.0,
                    open=500.0,
                    high=510.0,
                    low=500.0,
                    volume=1500,
                    ts=t2,
                )
            ],
            received_at=t2,
        )
        store.publish_account(
            [],
            [Position(symbol="US.AAPL", qty=10, avg_cost=90, market_value=1000)],
            CashBalance(cash=9000, buying_power=9000, total_assets=10000, market_value=1000),
            at=t2,
            snapshot=True,
        )
        with sqlite3.connect(database) as conn:
            conn.execute("DELETE FROM equity_snapshots WHERE spy_price IS NULL")

    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    assert snap.series1d is not None
    assert snap.series1d.benchmark_available is True
    # Normalized SPY moves from $10,000 to $10,200 while portfolio stays flat at $10,000.
    assert snap.series1d.y_min < 10000
    assert snap.series1d.y_max > 10200


def test_mixed_symbol_side_fills_grouped_separately(database: Path) -> None:
    from drover.core.models import PlanStance, PlanUpdate, Urgency

    t1 = NOW - timedelta(minutes=5)
    with closing(StateStore(database)) as store:
        run_id = store.record_agent_run(
            AgentRunRecord(
                lane=1,
                role="portfolio_review",
                symbols=("US.AAPL", "US.MSFT"),
                prompt="",
                accepted_count=2,
                rejected_errors=(),
                duration_s=2.0,
                started_at=t1,
            )
        )
        p1 = store.save_plan(
            PlanUpdate(
                symbol="US.AAPL",
                stance=PlanStance.TARGET,
                target_weight=0.10,
                stop_price=95.0,
                confidence=0.8,
                thesis="Add AAPL",
                invalidation="Below 95",
                reason="Rebalance",
            ),
            approved_weight=0.10,
            updated_at=t1 + timedelta(seconds=1),
            originating_run_id=run_id,
        )
        p2 = store.save_plan(
            PlanUpdate(
                symbol="US.MSFT",
                stance=PlanStance.EXIT,
                urgency=Urgency.IMMEDIATE,
                confidence=0.9,
                thesis="Exit MSFT",
                invalidation="Target hit",
                reason="Rebalance",
            ),
            approved_weight=0.0,
            updated_at=t1 + timedelta(seconds=2),
            originating_run_id=run_id,
        )
        store.apply_orders(
            [
                Order(
                    order_id="ord-aapl",
                    symbol="US.AAPL",
                    side=OrderSide.BUY,
                    qty=10,
                    limit_price=100.0,
                    status=OrderStatus.FILLED,
                    status_code=3,
                    filled_qty=10,
                    avg_fill_price=100.0,
                    ref=f"plan-{p1.plan_id}:1",
                    created_at=t1 + timedelta(seconds=3),
                    updated_at=t1 + timedelta(seconds=4),
                    arrival_price=100.0,
                ),
                Order(
                    order_id="ord-msft",
                    symbol="US.MSFT",
                    side=OrderSide.SELL,
                    qty=20,
                    limit_price=200.0,
                    status=OrderStatus.FILLED,
                    status_code=3,
                    filled_qty=20,
                    avg_fill_price=200.0,
                    ref=f"plan-{p2.plan_id}:1",
                    created_at=t1 + timedelta(seconds=3),
                    updated_at=t1 + timedelta(seconds=5),
                    arrival_price=200.0,
                ),
            ],
            synced_at=t1 + timedelta(seconds=5),
        )

    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    ex = next(e for e in snap.executions if e.id == f"run-{run_id}")
    assert ex.pill_text == "FILLED"
    assert ex.n4 == "BUY 10 AAPL @ $100.00, SELL 20 MSFT @ $200.00 · +0.0 bps"
    assert ex.headline == ex.n4


def test_session_discipline_totals_ignore_recent_row_limits(database: Path) -> None:
    from drover.core.models import PlanStance, PlanUpdate

    t0 = NOW - timedelta(minutes=30)
    with closing(StateStore(database)) as store:
        for i in range(105):
            run_id = store.record_agent_run(
                AgentRunRecord(
                    lane=2,
                    role="decision",
                    symbols=("US.AAPL",),
                    prompt="",
                    accepted_count=1,
                    rejected_errors=("entry pace limit: 3 new entries",),
                    credits=0.01,
                    duration_s=1.0,
                    started_at=t0 + timedelta(seconds=i),
                )
            )
            plan = store.save_plan(
                PlanUpdate(
                    symbol="US.AAPL",
                    stance=PlanStance.KEEP,
                    stop_price=95.0,
                    confidence=0.8,
                    thesis="Keep",
                    invalidation="Below 95",
                    reason="Check",
                ),
                approved_weight=None,
                updated_at=t0 + timedelta(seconds=i, milliseconds=500),
                originating_run_id=run_id,
                adjustments=("tightened stop_price 94.0 -> 95.0",),
            )
            store.apply_orders(
                [
                    Order(
                        order_id=f"ord-limit-{i}",
                        symbol="US.AAPL",
                        side=OrderSide.BUY,
                        qty=1,
                        limit_price=100.0,
                        status=OrderStatus.FILLED,
                        status_code=3,
                        filled_qty=1,
                        avg_fill_price=100.1,
                        ref=f"plan-{plan.plan_id}:1",
                        created_at=t0 + timedelta(seconds=i),
                        updated_at=t0 + timedelta(seconds=i, milliseconds=700),
                        arrival_price=100.0,
                    )
                ],
                synced_at=t0 + timedelta(seconds=i, milliseconds=700),
            )

    snap = read_snapshot(database, at=NOW, stream_id="one", sequence=1)
    # Bounded timeline stays at <=100, while session totals reflect all 105 runs/plans/fills.
    assert len(snap.executions) == 100
    assert snap.discipline.session_runs == 105
    assert snap.discipline.session_credits == pytest.approx(1.05)
    assert snap.discipline.vetoes_count == 105
    assert snap.discipline.clamps_count == 105
    assert snap.discipline.guardrails_fired == 210
    assert snap.discipline.zero_churn_keeps == 105
    assert snap.discipline.avg_slippage_bps == pytest.approx(10.0)
