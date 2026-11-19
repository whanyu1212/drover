"""Offline acceptance checks for a fixed-watchlist paper session and restart."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from qoder_agent_sdk import SdkMcpTool

from drover.agent.decision import SUBMIT_PLAN
from drover.agent.runtime import AgentRole, AgentRun
from drover.broker.base import OrderOutcomeUnknownError
from drover.broker.fake import FakeBroker
from drover.core.ingestion import IngestionConfig, Ingestor
from drover.core.models import Bar, BarInterval, OrderRequest, OrderSide, OrderStatus, Quote
from drover.core.scheduler import DecisionRunner, DroverCore
from drover.core.store import StateStore
from drover.dashboard import app as dashboard_app
from drover.dashboard.models import TerminalSnapshot
from drover.research.replay import ReplayDecision, ReplayFrame, ReplaySession, run_replay

SYMBOL = "US.NVDA"
STARTING_CASH = 1_000_000.0
SESSION_OPEN = datetime(2026, 11, 16, 14, 30, tzinfo=UTC)  # 09:30 ET
FIRST_BAR_CLOSE = SESSION_OPEN + timedelta(minutes=15)
PRE_CLOSE = SESSION_OPEN + timedelta(hours=6, minutes=15)
SESSION_CLOSE = SESSION_OPEN + timedelta(hours=6, minutes=30)


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def _fixed_core(
    store: StateStore, broker: FakeBroker, clock: Clock, runner: DecisionRunner
) -> DroverCore:
    return DroverCore.build(
        store=store,
        broker=broker,
        ingestor=Ingestor(
            broker,
            store,
            (SYMBOL,),
            IngestionConfig(quote_every_s=0, account_every_s=0, daily_backfill_bars=0),
            clock=clock,
            regime_symbols=("US.SPY",),
        ),
        decision_runner=runner,
        clock=clock,
        enable_discovery=False,
    )


def _set_price(broker: FakeBroker, at: datetime, price: float) -> None:
    broker.set_quote(
        Quote(
            symbol=SYMBOL,
            last_price=price,
            prev_close=141,
            open=141,
            high=max(141, price),
            low=min(141, price),
            volume=100_000,
            ts=at,
        )
    )


def _publish_first_bar(broker: FakeBroker, at: datetime) -> None:
    _set_price(broker, at, 142.20)
    broker.set_bars(
        SYMBOL,
        BarInterval.M15,
        [
            Bar(
                symbol=SYMBOL,
                interval=BarInterval.M15,
                end=FIRST_BAR_CLOSE,
                open=141,
                high=142.20,
                low=141,
                close=142.20,
                volume=100_000,
            )
        ],
    )


async def _decision(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
    proposal: dict[str, object]
    if "BAR_CLOSE" in prompt:
        proposal = {
            "symbol": SYMBOL,
            "stance": "TARGET",
            "target_weight": 0.12,
            "urgency": "IMMEDIATE",
            "limit_band": [141.5, 143.0],
            "stop_price": 140.0,
            "confidence": 0.85,
            "thesis": "Strong opening bar.",
            "invalidation": "Below 140.",
            "reason": "Enter on opening strength.",
        }
    elif "STOP_EXIT" in prompt or "Run: PORTFOLIO_REVIEW:PRE_CLOSE" in prompt:
        proposal = {
            "symbol": SYMBOL,
            "stance": "EXIT",
            "urgency": "IMMEDIATE",
            "confidence": 1.0,
            "thesis": "The opening move failed.",
            "invalidation": "The stop has already been breached.",
            "reason": "Maintain the outstanding stop exit.",
        }
    else:
        return AgentRun(num_turns=1, credits=0.04)
    submit = next(tool for tool in tools if tool.name == SUBMIT_PLAN)
    await submit.handler(proposal)
    return AgentRun(num_turns=1, credits=0.04)


async def test_fixed_watchlist_session_reconciles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock(SESSION_OPEN - timedelta(minutes=30))
    broker = FakeBroker(cash=STARTING_CASH, clock=clock)
    _set_price(broker, clock.now, 141.0)
    path = tmp_path / "paper.db"
    store = StateStore(path)
    core = _fixed_core(store, broker, clock, _decision)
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
    _publish_first_bar(broker, clock.now)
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
    _set_price(broker, clock.now, 139.50)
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
    _set_price(broker, started, 141)
    store = StateStore(tmp_path / "capture.db")
    try:
        core = _fixed_core(store, broker, clock, _decision)
        await core.startup()
        clock.now = SESSION_OPEN
        await core.step()
        clock.now = entry_at
        _publish_first_bar(broker, entry_at)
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
    core = _fixed_core(store, broker, clock, _decision)
    await core.startup()
    clock.now = FIRST_BAR_CLOSE + timedelta(seconds=6)
    _publish_first_bar(broker, clock.now)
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
    restarted = _fixed_core(reopened, broker, clock, _decision)
    await restarted.startup()
    assert reopened.orders(open_only=True) == [accepted]
    [recovered] = reopened.order_events(accepted.order_id)
    assert recovered.source == "sync"

    clock.now += timedelta(seconds=5)
    _set_price(broker, clock.now, 142.20)
    await restarted.step()
    assert reopened.orders(open_only=True) == [accepted]
    assert len(broker.submissions) == 1

    clock.now += timedelta(seconds=5)
    _set_price(broker, clock.now, 142.20)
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
