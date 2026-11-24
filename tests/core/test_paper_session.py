"""Offline acceptance checks for a fixed-watchlist paper session and restart."""

from datetime import timedelta
from functools import partial
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from drover.broker.base import OrderOutcomeUnknownError
from drover.broker.fake import FakeBroker
from drover.core.models import BarInterval, OrderRequest, OrderSide, OrderStatus, TriggerType
from drover.core.store import StateStore
from drover.dashboard import app as dashboard_app
from drover.dashboard.models import TerminalSnapshot
from drover.research.replay import ReplayDecision, ReplayFrame, ReplaySession, run_replay
from drover.risk.config import DEFAULT_RISK_CONFIG
from tests.core.fixed_session import (
    FIRST_BAR_CLOSE,
    PRE_CLOSE,
    SESSION_CLOSE,
    SESSION_OPEN,
    STARTING_CASH,
    SYMBOL,
    Clock,
    decision,
    fixed_core,
    publish_first_bar,
    set_price,
)


async def test_fixed_watchlist_session_reconciles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock(SESSION_OPEN - timedelta(minutes=30))
    broker = FakeBroker(cash=STARTING_CASH, clock=clock)
    set_price(broker, clock.now, 141.0)
    path = tmp_path / "paper.db"
    store = StateStore(path)
    core = fixed_core(store, broker, clock, decision)
    await core.startup()
    [startup] = store.account_history(as_of=clock.now)
    assert (startup.received_at, startup.complete, startup.cash.cash, startup.positions) == (
        clock.now,
        True,
        STARTING_CASH,
        (),
    )
    await core.step()
    assert await broker.list_orders(clock.now) == store.orders() == []
    [watchlist] = store.watchlist_history()
    assert (watchlist.source, watchlist.symbols) == ("fixed", (SYMBOL,))

    clock.now = SESSION_OPEN
    await core.step()
    clock.now = FIRST_BAR_CLOSE + timedelta(seconds=6)
    publish_first_bar(broker, clock.now)
    await core.step()

    [entry] = store.orders(open_only=True)
    assert entry.side is OrderSide.BUY
    assert entry.qty > 100

    clock.now += timedelta(seconds=5)
    broker.fill(entry.order_id, 100, 142.20)
    await core.step()
    [partial_entry] = store.orders(open_only=True)
    assert (partial_entry.order_id, partial_entry.status, partial_entry.filled_qty) == (
        entry.order_id,
        OrderStatus.PARTIALLY_FILLED,
        100,
    )
    [position] = store.positions()
    assert (position.symbol, position.qty) == (SYMBOL, 100)
    partial_entry_at = clock.now

    stop_at = PRE_CLOSE - timedelta(seconds=5)
    clock.now = stop_at
    set_price(broker, clock.now, 139.50)
    await core.step()
    [exit_order] = store.orders(open_only=True)
    assert (exit_order.side, exit_order.qty) == (OrderSide.SELL, 100)

    clock.now = PRE_CLOSE
    await core.step()
    assert store.last_session_event("portfolio_review_pre_close") == PRE_CLOSE
    [review] = [run for run in store.agent_runs() if run.lane == 1]
    assert (review.started_at, review.completed, review.accepted_count) == (PRE_CLOSE, True, 1)

    clock.now += timedelta(seconds=5)
    broker.fill(exit_order.order_id, exit_order.qty, 139.50)
    await core.step()

    clock.now = SESSION_CLOSE
    await core.step()
    assert store.last_session_event("session_close") == store.last_equity_time() == SESSION_CLOSE
    assert await broker.get_positions() == store.positions() == []
    broker_cash = await broker.get_cash()
    assert store.cash() == broker_cash
    assert broker_cash.cash == pytest.approx(STARTING_CASH - 270)
    observed_entry = store.account_history(as_of=partial_entry_at)[-1]
    assert (observed_entry.received_at, observed_entry.complete, observed_entry.positions) == (
        partial_entry_at,
        True,
        (position,),
    )
    assert any(
        observation.received_at == stop_at and not observation.complete
        for observation in store.account_history(as_of=stop_at)
    )
    observed_close = store.account_history(as_of=SESSION_CLOSE)[-1]
    assert (observed_close.received_at, observed_close.complete) == (SESSION_CLOSE, True)
    assert (observed_close.cash, observed_close.positions) == (broker_cash, ())
    assert await broker.list_orders(SESSION_OPEN) == [
        order.model_copy(update={"arrival_price": None}) for order in store.orders()
    ]
    assert [(order.status, order.filled_qty) for order in store.orders()] == [
        (OrderStatus.FILLED, 100),
        (OrderStatus.CANCELLED, 100),
    ]
    assert [(fill.order_id, fill.side, fill.qty) for fill in store.fills()] == [
        (entry.order_id, OrderSide.BUY, 100),
        (exit_order.order_id, OrderSide.SELL, 100),
    ]

    report = store.session_report(SESSION_CLOSE.date())
    assert report is not None
    assert (report.window_start, report.window_end) == (SESSION_OPEN, SESSION_CLOSE)
    assert (report.orders_placed, report.ordered_qty, report.filled_qty) == (
        2,
        entry.qty + 100,
        200,
    )
    assert report.stop_exits == 1
    assert report.agent_runs == len(store.agent_runs())
    assert report.agent_credits == pytest.approx(0.04 * report.agent_runs)
    assert (report.start_equity, report.end_equity) == pytest.approx(
        (STARTING_CASH, broker_cash.cash)
    )
    [attribution] = report.symbols
    assert (attribution.symbol, attribution.bought_qty, attribution.sold_qty) == (SYMBOL, 100, 100)
    assert attribution.realized_pnl == pytest.approx(-270)
    store.close()

    monkeypatch.setattr(
        dashboard_app, "SnapshotPublisher", partial(dashboard_app.SnapshotPublisher, clock=clock)
    )
    app = dashboard_app.create_app(dashboard_app.DashboardConfig(db_path=path))
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        response = await client.get("/api/snapshot")
    assert response.status_code == 200
    snapshot = TerminalSnapshot.model_validate_json(response.content)
    assert snapshot.session_date == SESSION_CLOSE.date().isoformat()
    assert snapshot.health.status == "live"
    assert snapshot.health.account_sync_at == SESSION_CLOSE
    assert snapshot.cash_usd == snapshot.nlv == broker_cash.cash
    assert snapshot.orders == ()
    [plan] = snapshot.plans
    assert (plan.name, plan.stance, plan.qty) == (SYMBOL, "EXIT", 0)


async def test_recorded_decision_replays(tmp_path: Path) -> None:
    started = SESSION_OPEN - timedelta(minutes=30)
    entry_at = FIRST_BAR_CLOSE + timedelta(seconds=6)
    clock = Clock(started)
    broker = FakeBroker(cash=STARTING_CASH, clock=clock)
    set_price(broker, started, 141)
    store = StateStore(tmp_path / "capture.db")
    try:
        core = fixed_core(store, broker, clock, decision)
        await core.startup()
        clock.now = SESSION_OPEN
        await core.step()
        clock.now = entry_at
        publish_first_bar(broker, entry_at)
        await core.step()
        [recorded] = store.agent_runs()
        [expected_plan] = store.plan_history()
        [expected_order] = store.orders()
        quotes = store.quote_history(SYMBOL)
        bars = store.bar_history(SYMBOL, BarInterval.M15)
    finally:
        store.close()

    captured = ReplayDecision.from_run(recorded)
    assert captured.available_at == entry_at
    session = ReplaySession(
        version=1,
        session_date=SESSION_OPEN.date(),
        watchlist=(SYMBOL,),
        risk_config=DEFAULT_RISK_CONFIG,
        frames=tuple(
            ReplayFrame(
                at=at,
                quotes=tuple(receipt.quote for receipt in quotes if receipt.received_at == at),
                bars=tuple(receipt.bar for receipt in bars if receipt.received_at == at),
                decisions=(captured,) if at == captured.available_at else (),
            )
            for at in (started, SESSION_OPEN, entry_at)
        ),
    )
    result = await run_replay(session)

    assert result.plan_revisions == (expected_plan,)
    [request] = result.order_intents
    assert (request.side, request.qty, request.limit_price, request.ref) == (
        expected_order.side,
        expected_order.qty,
        expected_order.limit_price,
        expected_order.ref,
    )


async def test_tick_leaves_agent_work(tmp_path: Path) -> None:
    """A tick detects the first bar's trigger; only a step runs the agent on it."""
    clock = Clock(SESSION_OPEN)
    broker = FakeBroker(cash=STARTING_CASH, clock=clock)
    set_price(broker, clock.now, 141)
    store = StateStore(tmp_path / "tick.db")
    try:
        core = fixed_core(store, broker, clock, decision)
        await core.startup()
        clock.now = FIRST_BAR_CLOSE + timedelta(seconds=6)
        publish_first_bar(broker, clock.now)

        await core.tick()

        quote = store.quote(SYMBOL)
        assert quote is not None and quote.ts == clock.now
        assert TriggerType.BAR_CLOSE in {trigger.type for trigger in store.pending_triggers()}
        assert store.agent_runs() == store.orders() == []

        await core.step()

        [run] = store.agent_runs()
        [entry] = store.orders(open_only=True)
        assert (run.started_at, entry.side) == (clock.now, OrderSide.BUY)
        assert store.pending_triggers() == []
    finally:
        store.close()


async def test_restart_reconciles_unacknowledged_order(tmp_path: Path) -> None:
    class LostAcknowledgementBroker(FakeBroker):
        def __init__(self, clock: Clock) -> None:
            super().__init__(cash=STARTING_CASH, clock=clock)
            self.submissions: list[OrderRequest] = []

        async def place_limit_order(self, request: OrderRequest) -> str:
            self.submissions.append(request)
            order_id = await super().place_limit_order(request)
            if len(self.submissions) == 1:
                raise OrderOutcomeUnknownError(request.ref)
            return order_id

    clock = Clock(SESSION_OPEN)
    broker = LostAcknowledgementBroker(clock)
    path = tmp_path / "restart.db"
    store = StateStore(path)
    core = fixed_core(store, broker, clock, decision)
    await core.startup()
    clock.now = FIRST_BAR_CLOSE + timedelta(seconds=6)
    publish_first_bar(broker, clock.now)
    await core.step()

    [request] = broker.submissions
    [accepted] = await broker.list_orders(SESSION_OPEN)
    assert (accepted.ref, accepted.side, accepted.status) == (
        request.ref,
        OrderSide.BUY,
        OrderStatus.SUBMITTED,
    )
    assert store.orders() == store.order_events() == []
    [unknown] = [
        event
        for event in store.dashboard_state().execution_events
        if event.kind == "OUTCOME_UNKNOWN"
    ]
    assert (unknown.symbol, unknown.ref, unknown.order_id) == (SYMBOL, request.ref, None)
    store.close()

    clock.now += timedelta(seconds=5)
    reopened = StateStore(path)
    restarted = fixed_core(reopened, broker, clock, decision)
    await restarted.startup()
    assert reopened.orders(open_only=True) == [accepted]
    [recovered] = reopened.order_events(accepted.order_id)
    assert recovered.source == "sync"

    clock.now += timedelta(seconds=5)
    set_price(broker, clock.now, 142.20)
    await restarted.step()
    assert reopened.orders(open_only=True) == [accepted]
    assert len(broker.submissions) == 1

    clock.now += timedelta(seconds=5)
    set_price(broker, clock.now, 142.20)
    broker.fill(accepted.order_id, accepted.qty, 142.20)
    await restarted.step()
    assert reopened.last_order_sync() == clock.now
    [fill] = reopened.fills()
    assert (fill.order_id, fill.ref, fill.qty) == (accepted.order_id, request.ref, accepted.qty)
    assert await broker.get_positions() == reopened.positions()
    assert reopened.cash() == await broker.get_cash()
    assert broker.submissions == [request]
    assert reopened.orders() == await broker.list_orders(SESSION_OPEN)
    assert reopened.orders(open_only=True) == []
    reopened.close()
