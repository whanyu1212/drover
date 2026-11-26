import asyncio
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from drover.broker.base import (
    BrokerApiError,
    BrokerAuthError,
    BrokerTransportError,
    OrderOutcomeUnknownError,
)
from drover.broker.fake import FakeBroker
from drover.core.ingestion import Ingestor, TickUpdate
from drover.core.models import (
    CashBalance,
    Order,
    OrderRequest,
    OrderSide,
    PlanStance,
    PlanUpdate,
    PortfolioRiskMode,
    Position,
    Quote,
    TriggerType,
    Urgency,
)
from drover.core.store import StateStore
from drover.execution import ActionKind, Lane0Runner, OrderAction, OrderExecutor, parse_order_ref
from drover.risk import RiskConfig, RiskEngine

T0 = datetime(2026, 11, 16, 15, 0, tzinfo=UTC)


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def _quote(symbol: str, last: float, at: datetime = T0) -> Quote:
    return Quote(
        symbol=symbol,
        last_price=last,
        prev_close=last,
        open=last,
        high=last,
        low=last,
        volume=50_000,
        ts=at,
    )


def _target(symbol: str = "US.NVDA", weight: float = 0.10, **overrides: Any) -> PlanUpdate:
    fields: dict[str, Any] = {
        "symbol": symbol,
        "stance": PlanStance.TARGET,
        "target_weight": weight,
        "urgency": Urgency.IMMEDIATE,
        "stop_price": 96.0,
        "confidence": 0.85,
        "thesis": "Breakout.",
        "invalidation": "Below 96.",
        "reason": "Open position.",
    }
    fields.update(overrides)
    return PlanUpdate(**fields)


@pytest.fixture
def clock() -> Clock:
    return Clock(T0)


@pytest.fixture
async def env(
    tmp_path: Path, clock: Clock
) -> tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner]:
    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    return await _environment(broker, tmp_path, clock)


async def _environment(
    broker: FakeBroker, tmp_path: Path, clock: Clock
) -> tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner]:
    for sym, price in (("US.NVDA", 100.0), ("US.AAPL", 200.0)):
        broker.set_quote(_quote(sym, price, clock.now))
    store = StateStore(tmp_path / "drover.db")
    ingestor = Ingestor(broker, store, ["US.NVDA", "US.AAPL"], clock=clock, regime_symbols=())
    await ingestor.rebuild()
    cfg = RiskConfig(kill_switch_path=tmp_path / "KILL")
    risk = RiskEngine(store, cfg)
    executor = OrderExecutor(broker, store, cfg, clock=clock)
    lane0 = Lane0Runner(store, risk, executor)
    return broker, store, risk, executor, lane0


def _poller(broker: FakeBroker, store: StateStore, clock: Clock) -> Ingestor:
    """Poll quotes/account as the live loop does after time passes, keeping inputs fresh."""
    return Ingestor(broker, store, ["US.NVDA", "US.AAPL"], clock=clock, regime_symbols=())


@pytest.mark.parametrize("cancel_rejected", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
async def test_waits_for_cancel_confirmation(
    tmp_path: Path, clock: Clock, cancel_rejected: bool, reverse: bool
) -> None:
    class DelayedCancelBroker(FakeBroker):
        blocked = True

        async def cancel_order(self, order_id: str) -> None:
            if self.blocked:
                if cancel_rejected:
                    raise BrokerApiError("cancel", -5, "order still working")
                return  # The broker acknowledges cancellation before it becomes terminal.
            await super().cancel_order(order_id)

    broker = DelayedCancelBroker(clock=clock)
    _, store, risk, executor, _ = await _environment(broker, tmp_path, clock)
    risk.evaluate_plan(_target(), tradable_symbols={"US.NVDA"}, at=clock.now)
    [placed], _ = await executor.converge(at=clock.now)
    assert placed.order_id is not None
    if reverse:
        broker.fill(placed.order_id, 400, 100.0)
        risk.evaluate_plan(
            PlanUpdate(
                symbol="US.NVDA",
                stance=PlanStance.EXIT,
                urgency=Urgency.IMMEDIATE,
                confidence=1.0,
                thesis="Exit.",
                invalidation="Reversal.",
                reason="Exit.",
            ),
            tradable_symbols={"US.NVDA"},
            at=clock.now,
            bypass_min_hold=True,
        )
    clock.now += timedelta(seconds=21)
    await _poller(broker, store, clock).poll_quotes()

    blocked, _ = await executor.converge(at=clock.now)

    assert all(action.kind is not ActionKind.PLACED for action in blocked)
    assert [order.order_id for order in store.orders(open_only=True)] == [placed.order_id]
    assert len(await broker.list_orders(T0)) == 1
    if cancel_rejected:
        failed = [e for e in store.dashboard_state().execution_events if e.kind == "CANCEL_FAILED"]
        assert len(failed) == 1 and failed[0].resolved_at is None

    # The gate must also survive an executor restart while cancellation is still pending.
    executor = OrderExecutor(broker, store, risk.config, clock=clock)
    still_blocked, _ = await executor.converge(at=clock.now)
    assert all(action.kind is not ActionKind.PLACED for action in still_blocked)
    broker.blocked = False
    recovered, _ = await executor.converge(at=clock.now)
    assert [action.kind for action in recovered] == [ActionKind.CANCELLED, ActionKind.PLACED]
    if cancel_rejected:
        failed = [e for e in store.dashboard_state().execution_events if e.kind == "CANCEL_FAILED"]
        assert failed and all(event.resolved_at == clock.now for event in failed)
    [working] = store.orders(open_only=True)
    assert (working.side, working.qty) == (
        (OrderSide.SELL, 400) if reverse else (OrderSide.BUY, 1000)
    )


async def test_placement_event_stamped_at_broker_ack(tmp_path: Path, clock: Clock) -> None:
    """The submitted order event carries the acknowledgement time, not the pass's start."""

    class SlowBroker(FakeBroker):
        async def place_limit_order(self, request: OrderRequest) -> str:
            clock.now += timedelta(seconds=2)
            return await super().place_limit_order(request)

    broker = SlowBroker(cash=1_000_000.0, clock=clock)
    _, store, risk, executor, _ = await _environment(broker, tmp_path, clock)
    started = clock.now
    risk.evaluate_plan(_target(), tradable_symbols={"US.NVDA"}, at=started)

    [placed], _ = await executor.converge(at=started)

    assert placed.order_id is not None
    [event] = store.order_events(placed.order_id)
    assert (event.source, event.seen_at) == ("submitted", started + timedelta(seconds=2))


async def test_rejection_keeps_ingestion_running(tmp_path: Path, clock: Clock) -> None:
    class RejectingBroker(FakeBroker):
        async def place_limit_order(self, request: OrderRequest) -> str:
            if request.symbol == "US.AAPL":
                raise BrokerApiError("place", -5, "order rejected")
            return await super().place_limit_order(request)

    broker = RejectingBroker(clock=clock)
    _, store, risk, executor, lane0 = await _environment(broker, tmp_path, clock)
    risk.evaluate_plan(_target(), tradable_symbols={"US.NVDA"}, at=clock.now)
    [entry], _ = await executor.converge(at=clock.now)
    assert entry.order_id is not None
    broker.fill(entry.order_id, 1000, 100.0)
    ingestor = Ingestor(broker, store, ["US.AAPL", "US.NVDA"], clock=clock, regime_symbols=())
    await ingestor.poll_account()
    risk.evaluate_plan(
        _target("US.AAPL", stop_price=192.0), tradable_symbols={"US.AAPL"}, at=clock.now
    )
    stop = asyncio.Event()
    ticks = 0

    async def on_tick(update: TickUpdate) -> None:
        nonlocal ticks
        outcome = await lane0.on_tick(update)
        ticks += 1
        if ticks == 1:
            assert any(action.kind is ActionKind.REJECTED for action in outcome.order_actions)
            clock.now += timedelta(seconds=5)
            broker.set_quote(_quote("US.NVDA", 96.0, clock.now))
        else:
            assert outcome.stop_exits == ("US.NVDA",)
            stop.set()

    await asyncio.wait_for(ingestor.run(stop, on_tick=on_tick), timeout=5)

    assert ticks == 2
    rejected = [
        event for event in store.dashboard_state().execution_events if event.kind == "REJECTED"
    ]
    assert rejected and all(event.detail == "broker rejected order" for event in rejected)
    [exit_order] = store.orders(open_only=True)
    assert (exit_order.symbol, exit_order.side, exit_order.qty) == ("US.NVDA", OrderSide.SELL, 1000)


async def test_auth_failure_still_propagates(tmp_path: Path, clock: Clock) -> None:
    class ExpiredBroker(FakeBroker):
        async def place_limit_order(self, request: OrderRequest) -> str:
            raise BrokerAuthError("paper login expired")

    _, _, risk, _, lane0 = await _environment(ExpiredBroker(clock=clock), tmp_path, clock)
    risk.evaluate_plan(_target(), tradable_symbols={"US.NVDA"}, at=clock.now)

    with pytest.raises(BrokerAuthError, match="paper login expired"):
        await lane0.on_tick(TickUpdate(at=clock.now))


async def test_rehalt_replaces_exhausted_emergency(tmp_path: Path, clock: Clock) -> None:
    broker, store, risk, _, lane0 = await _environment(FakeBroker(clock=clock), tmp_path, clock)
    entry_id = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=1000, limit_price=100.0, ref="seed")
    )
    broker.fill(entry_id, 1000, 100.0)
    await Ingestor(broker, store, ["US.NVDA"], clock=clock, regime_symbols=()).poll_account()
    assert risk.config.kill_switch_path is not None
    risk.config.kill_switch_path.touch()
    await lane0.on_tick(TickUpdate(at=clock.now))
    first_emergency = store.plan("US.NVDA")
    assert first_emergency is not None
    for _ in range(4):
        clock.now += timedelta(seconds=21)
        await lane0.on_tick(TickUpdate(at=clock.now))
    assert store.orders(open_only=True)[0].ref == f"plan-{first_emergency.plan_id}:5"

    risk.config.kill_switch_path.unlink()
    risk.reset_risk_mode(at=clock.now)
    clock.now += timedelta(minutes=2)
    risk.config.kill_switch_path.touch()
    risk.update_risk_mode(at=clock.now)  # Crash after risk persistence, before scheduling exits.
    restarted = Lane0Runner(store, risk, OrderExecutor(broker, store, risk.config, clock=clock))

    await restarted.on_tick(TickUpdate(at=clock.now))

    second_emergency = store.plan("US.NVDA")
    assert second_emergency is not None and second_emergency.plan_id != first_emergency.plan_id
    [working] = store.orders(open_only=True)
    assert (working.side, working.qty, working.ref) == (
        OrderSide.SELL,
        1000,
        f"plan-{second_emergency.plan_id}:1",
    )


@pytest.mark.parametrize("urgency", list(Urgency))
@pytest.mark.parametrize("halt_persisted", [False, True])
async def test_halt_revises_existing_exit(
    tmp_path: Path, clock: Clock, urgency: Urgency, halt_persisted: bool
) -> None:
    broker, store, risk, _, lane0 = await _environment(FakeBroker(clock=clock), tmp_path, clock)
    entry_id = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=1000, limit_price=100.0, ref="seed")
    )
    broker.fill(entry_id, 1000, 100.0)
    ingestor = Ingestor(broker, store, ["US.NVDA"], clock=clock, regime_symbols=())
    await ingestor.poll_account()
    old = risk.evaluate_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.EXIT,
            urgency=urgency,
            confidence=1.0,
            thesis="Exit.",
            invalidation="Reversal.",
            reason="Exit.",
        ),
        tradable_symbols={"US.NVDA"},
        at=clock.now,
        bypass_min_hold=True,
    ).plan
    assert old is not None
    for attempt in range(1, 6):
        exit_id = await broker.place_limit_order(
            OrderRequest(
                symbol="US.NVDA",
                side=OrderSide.SELL,
                qty=1000,
                limit_price=99.85,
                ref=f"plan-{old.plan_id}:{attempt}",
            )
        )
        if attempt < 5:
            await broker.cancel_order(exit_id)
    await ingestor.poll_account()
    clock.now += timedelta(minutes=2)  # The previous attempts no longer occupy the minute cap.
    assert risk.config.kill_switch_path is not None
    risk.config.kill_switch_path.touch()
    if halt_persisted:
        risk.update_risk_mode(at=clock.now)

    outcome = await lane0.on_tick(TickUpdate(at=clock.now))

    emergency = store.plan("US.NVDA")
    assert emergency is not None and emergency.plan_id != old.plan_id
    assert emergency.stance is PlanStance.EXIT and emergency.urgency is Urgency.IMMEDIATE
    assert outcome.risk_mode is PortfolioRiskMode.HALTED
    [working] = store.orders(open_only=True)
    assert (working.side, working.qty, working.ref) == (
        OrderSide.SELL,
        1000,
        f"plan-{emergency.plan_id}:1",
    )
    clock.now += timedelta(seconds=5)
    restarted = Lane0Runner(store, risk, OrderExecutor(broker, store, risk.config, clock=clock))
    await restarted.on_tick(TickUpdate(at=clock.now))
    assert store.plan("US.NVDA") == emergency
    assert [order.order_id for order in store.orders(open_only=True)] == [working.order_id]


async def test_immediate_convergence_places_once_and_reprices_after_20s(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    broker, store, risk, executor, _ = env
    ev = risk.evaluate_plan(_target("US.NVDA", 0.10), tradable_symbols={"US.NVDA"}, at=clock.now)
    assert ev.plan is not None

    first, _ = await executor.converge(at=clock.now)
    clock.now += timedelta(seconds=5)  # before 15s account sync, before 20s reprice
    second, _ = await executor.converge(at=clock.now)
    clock.now += timedelta(seconds=16)  # 21s elapsed >= 20s -> reprices once
    await _poller(broker, store, clock).poll_quotes()
    repriced, _ = await executor.converge(at=clock.now)

    assert [a.kind for a in first] == [ActionKind.PLACED]
    assert second == []
    assert [a.kind for a in repriced] == [ActionKind.CANCELLED, ActionKind.PLACED]
    [working] = [
        o
        for o in await broker.list_orders(since=T0 - timedelta(minutes=1))
        if o.status.value == "SUBMITTED"
    ]
    assert (working.qty, working.limit_price) == (1000, 100.15)
    assert parse_order_ref(working.ref) == (ev.plan.plan_id, 2)


async def test_normal_repegs_once_and_cancels_outside_limit_band(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    broker, store, risk, executor, _ = env
    risk.evaluate_plan(
        _target("US.NVDA", 0.10, urgency=Urgency.NORMAL, limit_band=(99.5, 100.5)),
        tradable_symbols={"US.NVDA"},
        at=clock.now,
    )

    placed, _ = await executor.converge(at=clock.now)
    assert [a.kind for a in placed] == [ActionKind.PLACED]

    # After 45s while still inside limit_band, cancels attempt 1 and re-pegs attempt 2.
    clock.now += timedelta(seconds=46)
    broker.set_quote(_quote("US.NVDA", 100.20, clock.now))
    poller = _poller(broker, store, clock)
    await poller.poll_quotes()
    await poller.poll_account()
    repegged, _ = await executor.converge(at=clock.now)
    assert [a.kind for a in repegged] == [ActionKind.CANCELLED, ActionKind.PLACED]
    assert repegged[-1].ref == "plan-1:2"

    # Price runs above limit_band (101.0 > 100.5): cancels cleanly without chasing.
    clock.now += timedelta(seconds=10)
    broker.set_quote(_quote("US.NVDA", 101.0, clock.now))
    await poller.poll_quotes()
    chased, _ = await executor.converge(at=clock.now)
    assert [a.kind for a in chased] == [ActionKind.CANCELLED]
    assert store.orders(open_only=True) == []


async def test_pullback_outside_sanity_collar_waits_without_overpaying(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    _, store, risk, executor, _ = env
    risk.evaluate_plan(
        _target("US.NVDA", 0.10, urgency=Urgency.PASSIVE, limit_band=(95.0, 96.0), stop_price=92.0),
        tradable_symbols={"US.NVDA"},
        at=clock.now,
    )

    skipped, _ = await executor.converge(at=clock.now)  # last=100, 1% collar low is 99.00

    assert [a.kind for a in skipped] == [ActionKind.SKIPPED_COLLAR]
    assert store.orders(open_only=True) == []


async def test_partial_fill_reconciled_before_reversing_to_exit(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    broker, store, risk, executor, _ = env
    risk.evaluate_plan(_target("US.NVDA", 0.10), tradable_symbols={"US.NVDA"}, at=clock.now)
    [placed], _ = await executor.converge(at=clock.now)
    assert placed.order_id is not None

    # 400 of 1,000 shares fill on the broker before the next 15s account sync.
    broker.fill(placed.order_id, 400, 100.10)
    risk.evaluate_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.EXIT,
            urgency=Urgency.IMMEDIATE,
            confidence=0.9,
            thesis="Failed breakout.",
            invalidation="Reversed.",
            reason="Exit partial position immediately.",
        ),
        tradable_symbols={"US.NVDA"},
        at=clock.now,
        bypass_min_hold=True,
    )

    actions, fills = await executor.converge(at=clock.now)

    assert [f.qty for f in fills] == [400]
    assert [a.kind for a in actions] == [ActionKind.CANCELLED, ActionKind.PLACED]
    open_orders = store.orders(open_only=True)
    assert len(open_orders) == 1
    assert (open_orders[0].side, open_orders[0].qty) == (OrderSide.SELL, 400)


async def test_unknown_order_outcome_pauses_until_account_sync(
    tmp_path: Path, clock: Clock
) -> None:
    class FlakyPlaceBroker(FakeBroker):
        def __init__(self) -> None:
            super().__init__(clock=clock)
            self.fail_once = True

        async def place_limit_order(self, request: OrderRequest) -> str:
            if self.fail_once:
                self.fail_once = False
                raise OrderOutcomeUnknownError(request.ref)
            return await super().place_limit_order(request)

    broker = FlakyPlaceBroker()
    broker.set_quote(_quote("US.NVDA", 100.0, clock.now))
    store = StateStore(tmp_path / "unknown.db")
    ingestor = Ingestor(broker, store, ["US.NVDA"], clock=clock, regime_symbols=())
    await ingestor.rebuild()
    risk = RiskEngine(store)
    executor = OrderExecutor(broker, store, clock=clock)

    clock.now += timedelta(seconds=5)
    risk.evaluate_plan(_target("US.NVDA", 0.10), tradable_symbols={"US.NVDA"}, at=clock.now)
    first, _ = await executor.converge(at=clock.now)
    assert [a.kind for a in first] == [ActionKind.OUTCOME_UNKNOWN]
    unknown_event = store.dashboard_state().execution_events[0]
    assert unknown_event.kind == "OUTCOME_UNKNOWN"
    assert unknown_event.ref == first[0].ref
    assert unknown_event.resolved_at is None

    # Before poll_account runs, a second converge stays paused rather than risking a duplicate.
    clock.now += timedelta(seconds=5)
    paused, _ = await executor.converge(at=clock.now)
    assert paused == []

    # Once poll_account syncs orders, executor unfreezes and places with incremented ref plan-1:2.
    clock.now += timedelta(seconds=10)
    await ingestor.poll_quotes()
    await ingestor.poll_account()
    retried, _ = await executor.converge(at=clock.now)
    assert [a.kind for a in retried] == [ActionKind.PLACED]
    assert retried[0].ref == "plan-1:2"
    events = store.dashboard_state().execution_events
    assert events[0].kind == "OUTCOME_UNKNOWN" and events[0].resolved_at is None
    assert events[1].kind == "PLACED"


async def test_lane0_fires_virtual_stop_and_queues_stop_exit_trigger(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    broker, store, risk, _, lane0 = env
    ingestor = Ingestor(broker, store, ["US.NVDA"], clock=clock, regime_symbols=())

    risk.evaluate_plan(
        _target("US.NVDA", 0.10, stop_price=96.0), tradable_symbols={"US.NVDA"}, at=clock.now
    )
    out1 = await lane0.on_tick(TickUpdate(at=clock.now, quotes=(_quote("US.NVDA", 100.0),)))
    placed_id = out1.order_actions[0].order_id
    assert placed_id is not None
    broker.fill(placed_id, 1000, 100.0)
    fills = await ingestor.poll_account()

    # Price touches exact stop_price 96.00: Lane 0 exits immediately without waiting for LLM.
    clock.now += timedelta(seconds=5)
    crash_quote = _quote("US.NVDA", 96.00, clock.now)
    broker.set_quote(crash_quote)
    store.upsert_quotes([crash_quote])
    out2 = await lane0.on_tick(TickUpdate(at=clock.now, quotes=(crash_quote,), fills=tuple(fills)))

    assert out2.stop_exits == ("US.NVDA",)
    active = store.plan("US.NVDA")
    assert active is not None and active.stance is PlanStance.EXIT
    [exit_order] = store.orders(open_only=True)
    assert (exit_order.side, exit_order.qty, exit_order.limit_price) == (
        OrderSide.SELL,
        1000,
        95.86,
    )
    triggers = [t.type for t in store.pending_triggers("US.NVDA")]
    assert TriggerType.FILL in triggers and TriggerType.STOP_EXIT in triggers


async def test_lane0_halt_cancels_buys_and_flattens_holdings(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    broker, store, risk, executor, lane0 = env
    ingestor = Ingestor(broker, store, ["US.NVDA", "US.AAPL"], clock=clock, regime_symbols=())

    # Hold 1,000 NVDA and have an open unfilled buy on AAPL.
    risk.evaluate_plan(_target("US.NVDA", 0.10), tradable_symbols={"US.NVDA"}, at=clock.now)
    risk.evaluate_plan(
        _target("US.AAPL", 0.10, stop_price=192.0), tradable_symbols={"US.AAPL"}, at=clock.now
    )
    actions, _ = await executor.converge(at=clock.now)
    nvda_order_id = next(a.order_id for a in actions if a.symbol == "US.NVDA")
    assert nvda_order_id is not None
    broker.fill(nvda_order_id, 1000, 100.0)
    await ingestor.poll_account()

    # Trip kill switch -> Lane 0 enters HALTED, cancels open AAPL buy, and places NVDA flatten sell.
    assert risk.config.kill_switch_path is not None
    risk.config.kill_switch_path.touch()
    clock.now += timedelta(seconds=5)
    outcome = await lane0.on_tick(TickUpdate(at=clock.now, quotes=(_quote("US.NVDA", 100.0),)))

    assert outcome.risk_mode is PortfolioRiskMode.HALTED
    open_orders = store.orders(open_only=True)
    assert [(o.symbol, o.side, o.qty) for o in open_orders] == [("US.NVDA", OrderSide.SELL, 1000)]


async def test_rate_limit_prioritises_exit_ahead_of_new_buy(tmp_path: Path, clock: Clock) -> None:
    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    for sym, price in (("US.AAPL", 200.0), ("US.NVDA", 100.0)):
        broker.set_quote(_quote(sym, price, clock.now))
    buy_id = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=500, limit_price=100.0, ref="seed")
    )
    broker.fill(buy_id, 500, 100.0)

    store = StateStore(tmp_path / "rate.db")
    await Ingestor(broker, store, ["US.AAPL", "US.NVDA"], clock=clock, regime_symbols=()).rebuild()
    cfg = RiskConfig(max_orders_per_min=1, reserved_exit_orders_per_min=0)
    risk = RiskEngine(store, cfg)
    executor = OrderExecutor(broker, store, cfg, clock=clock)

    # AAPL sorts before NVDA, so without priority sorting AAPL BUY would take the 1 slot.
    risk.evaluate_plan(
        _target("US.AAPL", 0.10, stop_price=192.0),
        tradable_symbols={"US.AAPL", "US.NVDA"},
        at=clock.now,
    )
    risk.evaluate_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.EXIT,
            urgency=Urgency.IMMEDIATE,
            confidence=0.9,
            thesis="Exit.",
            invalidation="Exit.",
            reason="Exit first.",
        ),
        tradable_symbols={"US.AAPL", "US.NVDA"},
        at=clock.now,
        bypass_min_hold=True,
    )

    actions, _ = await executor.converge(at=clock.now)

    assert [(a.symbol, a.kind) for a in actions] == [
        ("US.NVDA", ActionKind.PLACED),
        ("US.AAPL", ActionKind.RATE_LIMITED),
    ]


async def test_lane0_fires_take_profit_and_passive_order_expires(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    broker, store, risk, executor, lane0 = env
    ingestor = Ingestor(broker, store, ["US.NVDA", "US.AAPL"], clock=clock, regime_symbols=())

    # Passive AAPL order inside 1% collar rests and expires after 15 minutes.
    risk.evaluate_plan(
        _target("US.AAPL", 0.10, urgency=Urgency.PASSIVE, stop_price=192.0),
        tradable_symbols={"US.AAPL"},
        at=clock.now,
    )
    aapl_placed, _ = await executor.converge(at=clock.now)
    assert [a.kind for a in aapl_placed] == [ActionKind.PLACED]
    clock.now += timedelta(minutes=16)
    await ingestor.poll_quotes()
    await ingestor.poll_account()
    expired, _ = await executor.converge(at=clock.now)
    assert [(a.kind, a.detail) for a in expired] == [
        (ActionKind.CANCELLED, "PASSIVE order expired")
    ]

    # NVDA position hits take_profit_price -> Lane 0 exits immediately.
    risk.evaluate_plan(
        _target("US.NVDA", 0.10, stop_price=96.0, take_profit_price=108.0),
        tradable_symbols={"US.NVDA"},
        at=clock.now,
    )
    nvda_placed, _ = await executor.converge(at=clock.now)
    assert nvda_placed[0].order_id is not None
    broker.fill(nvda_placed[0].order_id, 1000, 100.0)
    await ingestor.poll_account()

    clock.now += timedelta(seconds=5)
    tp_quote = _quote("US.NVDA", 108.00, clock.now)
    broker.set_quote(tp_quote)
    store.upsert_quotes([tp_quote])
    out = await lane0.on_tick(TickUpdate(at=clock.now, quotes=(tp_quote,)))

    assert out.stop_exits == ("US.NVDA",)
    assert store.pending_triggers("US.NVDA")[-1].details["kind"] == "take_profit"


async def test_lane0_gates_orders_and_stops_when_market_closed(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    broker, store, risk, executor, lane0 = env
    ingestor = Ingestor(broker, store, ["US.NVDA"], clock=clock, regime_symbols=())

    risk.evaluate_plan(
        _target("US.NVDA", 0.10, stop_price=96.0), tradable_symbols={"US.NVDA"}, at=clock.now
    )
    placed, _ = await executor.converge(at=clock.now)
    assert placed[0].order_id is not None
    broker.fill(placed[0].order_id, 1000, 100.0)
    await ingestor.poll_account()

    # Pre-open / after-hours quote drops below stop_price: must NOT place a regular-hours order.
    clock.now += timedelta(seconds=5)
    after_hours = _quote("US.NVDA", 94.0, clock.now)
    broker.set_quote(after_hours)
    store.upsert_quotes([after_hours])
    pre_open_out = await lane0.on_tick(
        TickUpdate(at=clock.now, quotes=(after_hours,)), market_open=False
    )

    assert pre_open_out.stop_exits == ()
    assert pre_open_out.order_actions == ()
    assert store.orders(open_only=True) == []
    active = store.plan("US.NVDA")
    assert active is not None and active.stance is PlanStance.TARGET

    # Even if HALTED triggers when market_open=False, emergency EXIT plan is persisted without
    # sending broker orders until the market opens.
    assert risk.config.kill_switch_path is not None
    risk.config.kill_switch_path.touch()
    clock.now += timedelta(seconds=5)
    halted_closed = await lane0.on_tick(TickUpdate(at=clock.now), market_open=False)
    assert halted_closed.risk_mode is PortfolioRiskMode.HALTED
    assert halted_closed.order_actions == ()
    halted_plan = store.plan("US.NVDA")
    assert halted_plan is not None and halted_plan.stance is PlanStance.EXIT
    assert store.orders(open_only=True) == []

    # Once regular hours open, Lane 0 converges the persisted emergency EXIT immediately.
    clock.now += timedelta(seconds=5)
    opened = await lane0.on_tick(TickUpdate(at=clock.now), market_open=True)
    assert [a.kind for a in opened.order_actions] == [ActionKind.PLACED]
    assert store.orders(open_only=True)[0].side is OrderSide.SELL


async def test_off_hours_halt_cancels_preexisting_orders_on_open_only(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off-hours HALTED cancels orphan orders on open without cancelling the halt sell."""
    broker, store, risk, _, lane0 = env
    ingestor = Ingestor(broker, store, ["US.NVDA", "US.AAPL"], clock=clock, regime_symbols=())
    cancelled_ids: list[str] = []
    orig_cancel = broker.cancel_order

    async def tracked_cancel(order_id: str) -> None:
        cancelled_ids.append(order_id)
        await orig_cancel(order_id)

    monkeypatch.setattr(broker, "cancel_order", tracked_cancel)

    nvda_buy = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=1000, limit_price=100.0, ref="seed")
    )
    broker.fill(nvda_buy, 1000, 100.0)
    orphan_buy = await broker.place_limit_order(
        OrderRequest(
            symbol="US.AAPL", side=OrderSide.BUY, qty=50, limit_price=190.0, ref="orphan:1"
        )
    )
    orphan_sell = await broker.place_limit_order(
        OrderRequest(
            symbol="US.NVDA", side=OrderSide.SELL, qty=100, limit_price=120.0, ref="manual:1"
        )
    )
    await ingestor.poll_account()

    assert risk.config.kill_switch_path is not None
    risk.config.kill_switch_path.touch()
    clock.now += timedelta(seconds=5)
    closed_out = await lane0.on_tick(TickUpdate(at=clock.now), market_open=False)
    assert closed_out.risk_mode is PortfolioRiskMode.HALTED
    assert closed_out.order_actions == ()
    assert len(store.orders(open_only=True)) == 2
    assert cancelled_ids == []

    # When regular hours open, prior_mode is already HALTED, yet orphan orders cancel (without
    # spamming cancel on the filled seed buy) and NVDA emergency SELL is placed.
    clock.now += timedelta(seconds=5)
    opened_out = await lane0.on_tick(TickUpdate(at=clock.now), market_open=True)
    assert [(a.symbol, a.kind) for a in opened_out.order_actions] == [
        ("US.AAPL", ActionKind.CANCELLED),
        ("US.NVDA", ActionKind.CANCELLED),
        ("US.NVDA", ActionKind.PLACED),
    ]
    assert cancelled_ids == [orphan_buy, orphan_sell]
    assert [(o.symbol, o.side, o.qty) for o in store.orders(open_only=True)] == [
        ("US.NVDA", OrderSide.SELL, 1000)
    ]

    # Subsequent HALTED ticks keep the active halt flatten SELL resting rather than cancelling it.
    clock.now += timedelta(seconds=5)
    next_out = await lane0.on_tick(TickUpdate(at=clock.now), market_open=True)
    assert next_out.order_actions == ()
    assert cancelled_ids == [orphan_buy, orphan_sell]
    assert [(o.symbol, o.side, o.qty) for o in store.orders(open_only=True)] == [
        ("US.NVDA", OrderSide.SELL, 1000)
    ]


async def test_partial_outage_blocks_stale_symbol(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="drover.execution.executor")
    broker, store, risk, executor, _ = env
    risk.evaluate_plan(_target("US.NVDA"), tradable_symbols={"US.NVDA"}, at=clock.now)
    risk.evaluate_plan(
        _target("US.AAPL", stop_price=192.0), tradable_symbols={"US.AAPL"}, at=clock.now
    )
    clock.now += timedelta(seconds=16)
    store.upsert_quotes([_quote("US.AAPL", 200.0, clock.now)], received_at=clock.now)

    outage, _ = await executor.converge(at=clock.now)
    await _poller(broker, store, clock).poll_quotes()
    recovered, _ = await executor.converge(at=clock.now)

    assert [(a.symbol, a.kind) for a in outage] == [("US.AAPL", ActionKind.PLACED)]
    assert [(a.symbol, a.kind) for a in recovered] == [("US.NVDA", ActionKind.PLACED)]
    # Degraded operation is flagged once on entry and once on recovery.
    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
        (
            "WARNING",
            "degraded: US.NVDA blocked (stale inputs: US.NVDA quote received 16s ago (limit 15s))",
        ),
        ("INFO", "no buys blocked by stale inputs"),
    ]


async def test_stale_account_cancels_buys(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    broker, store, risk, executor, _ = env
    risk.evaluate_plan(_target("US.NVDA"), tradable_symbols={"US.NVDA"}, at=clock.now)
    [placed], _ = await executor.converge(at=clock.now)
    poller = _poller(broker, store, clock)
    clock.now += timedelta(seconds=46)
    await poller.poll_quotes()

    stale, _ = await executor.converge(at=clock.now)
    assert [(a.kind, a.order_id) for a in stale] == [(ActionKind.CANCELLED, placed.order_id)]
    assert stale[0].detail == "stale inputs: account received 46s ago (limit 45s)"
    assert store.orders(open_only=True) == []

    # The cancel's windowed reconcile is not a full account sync, so buys stay blocked.
    still_stale, _ = await executor.converge(at=clock.now)
    assert still_stale == []

    await poller.poll_account()
    resumed, _ = await executor.converge(at=clock.now)
    assert [(a.kind, a.ref) for a in resumed] == [(ActionKind.PLACED, "plan-1:2")]


async def test_stale_cancel_keeps_attempt_budget(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    """A PASSIVE plan has one attempt; a polling gap pauses it rather than spending it."""
    broker, store, risk, executor, _ = env
    risk.evaluate_plan(
        _target("US.NVDA", urgency=Urgency.PASSIVE), tradable_symbols={"US.NVDA"}, at=clock.now
    )
    [placed], _ = await executor.converge(at=clock.now)
    clock.now += timedelta(seconds=16)
    paused, _ = await executor.converge(at=clock.now)
    poller = _poller(broker, store, clock)
    await poller.poll_quotes()
    await poller.poll_account()

    # A restarted executor reads the paused attempt back from the store.
    restarted = OrderExecutor(broker, store, risk.config, clock=clock)
    resumed, _ = await restarted.converge(at=clock.now)

    assert [(a.kind, a.order_id) for a in paused] == [(ActionKind.CANCELLED, placed.order_id)]
    assert [(a.kind, a.ref) for a in resumed] == [(ActionKind.PLACED, "plan-1:2")]


async def test_stale_pauses_are_capped(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    """A flapping feed re-places a PASSIVE entry twice, then the attempt budget applies."""
    broker, store, risk, executor, _ = env
    risk.evaluate_plan(
        _target("US.NVDA", urgency=Urgency.PASSIVE), tradable_symbols={"US.NVDA"}, at=clock.now
    )
    poller = _poller(broker, store, clock)
    refs: list[str | None] = []
    for _ in range(4):
        placed, _ = await executor.converge(at=clock.now)
        refs.extend(a.ref for a in placed if a.kind is ActionKind.PLACED)
        clock.now += timedelta(seconds=16)
        await executor.converge(at=clock.now)  # stale: cancels any resting buy
        await poller.poll_quotes()
        await poller.poll_account()

    assert refs == ["plan-1:1", "plan-1:2", "plan-1:3"]


async def test_buy_rechecked_before_submit(tmp_path: Path, clock: Clock) -> None:
    """A slow reprice cancel lets the quote expire mid-pass; the replacement buy is skipped."""

    class SlowCancelBroker(FakeBroker):
        async def cancel_order(self, order_id: str) -> None:
            clock.now += timedelta(seconds=16)
            await super().cancel_order(order_id)

    broker = SlowCancelBroker(cash=1_000_000.0, clock=clock)
    _, store, risk, executor, _ = await _environment(broker, tmp_path, clock)
    risk.evaluate_plan(_target("US.NVDA"), tradable_symbols={"US.NVDA"}, at=clock.now)
    await executor.converge(at=clock.now)
    clock.now += timedelta(seconds=21)
    poller = _poller(broker, store, clock)
    await poller.poll_quotes()
    await poller.poll_account()

    actions, _ = await executor.converge(at=clock.now)

    assert [(a.kind, a.detail) for a in actions] == [
        (ActionKind.CANCELLED, "repricing IMMEDIATE order"),
        (ActionKind.SKIPPED_STALE, "stale inputs: US.NVDA quote received 16s ago (limit 15s)"),
    ]
    assert store.orders(open_only=True) == []


async def test_freshness_uses_current_clock(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    """Lane 0 converges with its tick start time; quote ages are judged at the current time."""
    _, store, risk, executor, _ = env
    tick_start = clock.now
    risk.evaluate_plan(_target("US.NVDA"), tradable_symbols={"US.NVDA"}, at=tick_start)
    clock.now += timedelta(seconds=16)

    actions, _ = await executor.converge(at=tick_start)

    assert actions == []
    assert store.orders(open_only=True) == []


@pytest.mark.parametrize("account_issue", ["stale", "position_gap"])
async def test_degraded_account_allows_exits(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
    account_issue: str,
) -> None:
    broker, store, risk, executor, _ = env
    risk.evaluate_plan(_target("US.NVDA"), tradable_symbols={"US.NVDA"}, at=clock.now)
    [placed], _ = await executor.converge(at=clock.now)
    assert placed.order_id is not None
    broker.fill(placed.order_id, 1000, 100.0)
    await _poller(broker, store, clock).poll_account()
    if account_issue == "stale":
        clock.now += timedelta(minutes=5)
    else:
        cash = await broker.get_cash()
        store.publish_account(
            [],
            await broker.get_positions(),
            cash.model_copy(update={"market_value": cash.market_value + 30_400}),
            at=clock.now,
        )
    risk.evaluate_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.EXIT,
            urgency=Urgency.IMMEDIATE,
            confidence=1.0,
            thesis="Exit.",
            invalidation="Reversal.",
            reason="Exit.",
        ),
        tradable_symbols={"US.NVDA"},
        at=clock.now,
        bypass_min_hold=True,
    )

    [sell], _ = await executor.converge(at=clock.now)

    assert sell.kind is ActionKind.PLACED
    [order] = store.orders(open_only=True)
    assert (order.side, order.qty) == (OrderSide.SELL, 1000)


def _exit(symbol: str = "US.NVDA", urgency: Urgency = Urgency.IMMEDIATE) -> PlanUpdate:
    return PlanUpdate(
        symbol=symbol,
        stance=PlanStance.EXIT,
        urgency=urgency,
        confidence=1.0,
        thesis="Exit.",
        invalidation="Reversal.",
        reason="Exit.",
    )


async def _held_env(
    tmp_path: Path, clock: Clock, cfg: RiskConfig, broker: FakeBroker | None = None
) -> tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Ingestor]:
    """Hold 500 NVDA (seeded outside any plan) with AAPL and MSFT quoted for entries."""
    broker = broker or FakeBroker(cash=1_000_000.0, clock=clock)
    for sym, price in (("US.NVDA", 100.0), ("US.AAPL", 200.0), ("US.MSFT", 400.0)):
        broker.set_quote(_quote(sym, price, clock.now))
    seed = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=500, limit_price=100.0, ref="seed")
    )
    broker.fill(seed, 500, 100.0)
    store = StateStore(tmp_path / "held.db")
    symbols = ["US.NVDA", "US.AAPL", "US.MSFT"]
    ingestor = Ingestor(broker, store, symbols, clock=clock, regime_symbols=())
    await ingestor.rebuild()
    return (
        broker,
        store,
        RiskEngine(store, cfg),
        OrderExecutor(broker, store, cfg, clock=clock),
        ingestor,
    )


def _exit_alerts(store: StateStore) -> list[tuple[str, str, bool]]:
    return [
        (e.symbol, e.detail, e.resolved_at is None)
        for e in store.dashboard_state().execution_events
        if e.kind == "EXIT_BLOCKED"
    ]


@pytest.mark.parametrize(
    "cfg",
    [
        RiskConfig(max_orders_per_min=2, reserved_exit_orders_per_min=1),
        RiskConfig(max_orders_per_day=2, reserved_exit_orders_per_day=1),
    ],
    ids=["per-minute", "per-day"],
)
async def test_entries_leave_exit_reserve(tmp_path: Path, clock: Clock, cfg: RiskConfig) -> None:
    _, _, risk, executor, _ = await _held_env(tmp_path, clock, cfg)
    tradable = {"US.NVDA", "US.AAPL", "US.MSFT"}
    risk.evaluate_plan(
        _target("US.AAPL", stop_price=192.0), tradable_symbols=tradable, at=clock.now
    )
    risk.evaluate_plan(
        _target("US.MSFT", stop_price=390.0), tradable_symbols=tradable, at=clock.now
    )
    entries, _ = await executor.converge(at=clock.now)
    risk.evaluate_plan(_exit(), tradable_symbols=tradable, at=clock.now, bypass_min_hold=True)

    with_exit, _ = await executor.converge(at=clock.now)

    # Entries stop at the unreserved slot even though the cap has room left...
    assert [(a.symbol, a.kind) for a in entries] == [
        ("US.AAPL", ActionKind.PLACED),
        ("US.MSFT", ActionKind.RATE_LIMITED),
    ]
    # ...so a later exit still finds the reserved slot free.
    assert [(a.symbol, a.kind) for a in with_exit] == [
        ("US.NVDA", ActionKind.PLACED),
        ("US.MSFT", ActionKind.RATE_LIMITED),
    ]


async def test_blocked_exit_alerts_once(tmp_path: Path, clock: Clock) -> None:
    """An exit held back by the full cap raises one alert, cleared once the position is flat."""
    cfg = RiskConfig(max_orders_per_min=1, reserved_exit_orders_per_min=0)
    broker, store, risk, executor, ingestor = await _held_env(tmp_path, clock, cfg)
    tradable = {"US.NVDA", "US.AAPL"}
    risk.evaluate_plan(
        _target("US.AAPL", stop_price=192.0), tradable_symbols=tradable, at=clock.now
    )
    await executor.converge(at=clock.now)
    risk.evaluate_plan(_exit(), tradable_symbols=tradable, at=clock.now, bypass_min_hold=True)

    for _ in range(3):
        blocked, _ = await executor.converge(at=clock.now)
        assert [(a.symbol, a.kind) for a in blocked] == [("US.NVDA", ActionKind.RATE_LIMITED)]
        clock.now += timedelta(seconds=5)
    rate_events = [e for e in store.dashboard_state().execution_events if e.kind == "RATE_LIMITED"]
    assert len(rate_events) == 1
    assert _exit_alerts(store) == [("US.NVDA", "EXIT blocked by the order rate cap", True)]
    assert store.dashboard_state().unresolved_execution_count == 1

    clock.now += timedelta(minutes=1)
    actions, _ = await executor.converge(at=clock.now)
    [sell] = [a for a in actions if a.symbol == "US.NVDA"]
    assert sell.kind is ActionKind.PLACED and sell.order_id is not None
    broker.fill(sell.order_id, 500, 100.0)
    await ingestor.poll_account()
    await executor.converge(at=clock.now)

    assert _exit_alerts(store) == [("US.NVDA", "EXIT blocked by the order rate cap", False)]


@pytest.mark.parametrize(
    ("urgency", "step_s"),
    [(Urgency.IMMEDIATE, 21), (Urgency.NORMAL, 46), (Urgency.PASSIVE, 901)],
)
async def test_unfilled_exit_escalates_to_collar(
    tmp_path: Path, clock: Clock, urgency: Urgency, step_s: int
) -> None:
    """After five timed attempts an exit rests at the collar edge instead of stopping, and
    moves again only when the market trades through its limit."""
    broker, store, risk, executor, ingestor = await _held_env(tmp_path, clock, RiskConfig())
    risk.evaluate_plan(
        _exit(urgency=urgency), tradable_symbols={"US.NVDA"}, at=clock.now, bypass_min_hold=True
    )
    placed: list[OrderAction] = []
    for _ in range(6):
        actions, _ = await executor.converge(at=clock.now)
        placed.extend(a for a in actions if a.kind is ActionKind.PLACED)
        clock.now += timedelta(seconds=step_s)
    assert [a.ref for a in placed] == [f"plan-1:{n}" for n in range(1, 7)]
    [escalated] = store.orders(open_only=True)
    assert escalated.limit_price == 99.0  # 1% collar edge below the 100.00 last price
    alert = ("US.NVDA", "EXIT unfilled after 5 attempts; working at the sanity-collar edge")
    assert _exit_alerts(store) == [(*alert, True)]

    # It rests while the market stays above its limit, however long that takes.
    clock.now += timedelta(hours=1)
    assert (await executor.converge(at=clock.now))[0] == []

    # A partial fill, then the market trades through the limit: only the remainder is re-placed.
    broker.fill(escalated.order_id, 200, 99.0)
    await ingestor.poll_account()
    broker.set_quote(_quote("US.NVDA", 98.5, clock.now))
    await ingestor.poll_quotes()
    repriced, _ = await executor.converge(at=clock.now)

    assert [a.kind for a in repriced] == [ActionKind.CANCELLED, ActionKind.PLACED]
    assert repriced[0].detail == "escalated EXIT repriced below market"
    [working] = store.orders(open_only=True)
    assert (working.ref, working.limit_price, working.qty) == ("plan-1:7", 97.52, 300)
    assert _exit_alerts(store) == [(*alert, True)]


async def test_residual_flag_skips_flat_exits(tmp_path: Path, clock: Clock) -> None:
    broker, store, risk, executor, ingestor = await _held_env(tmp_path, clock, RiskConfig())
    tradable = {"US.NVDA", "US.AAPL"}
    for symbol in ("US.NVDA", "US.AAPL"):  # AAPL was never held
        risk.evaluate_plan(
            _exit(symbol), tradable_symbols=tradable, at=clock.now, bypass_min_hold=True
        )
    [sell], _ = await executor.converge(at=clock.now)

    assert await executor.flag_residual_exits(at=clock.now) == ["US.NVDA"]

    assert sell.order_id is not None
    broker.fill(sell.order_id, 500, 100.0)
    await ingestor.poll_account()
    assert await executor.flag_residual_exits(at=clock.now) == []
    # The close settles alerts itself, since converge does not run again until the open.
    assert _exit_alerts(store) == [
        ("US.NVDA", "EXIT unfilled at session close; position carried overnight", False)
    ]


async def test_entry_rests_after_last_attempt(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    """Unlike exits, an IMMEDIATE entry stops repricing once its two attempts are used."""
    broker, store, risk, executor, _ = env
    risk.evaluate_plan(_target("US.NVDA"), tradable_symbols={"US.NVDA"}, at=clock.now)
    poller = _poller(broker, store, clock)
    for _ in range(2):
        await executor.converge(at=clock.now)
        clock.now += timedelta(seconds=21)
        await poller.poll_quotes()
        await poller.poll_account()

    rested, _ = await executor.converge(at=clock.now)

    assert rested == []
    assert [o.ref for o in store.orders(open_only=True)] == ["plan-1:2"]


async def test_flatten_never_strands_exits(tmp_path: Path, clock: Clock) -> None:
    """With more exits than the per-minute cap, a timed reprice keeps its working order
    when no slot is free to replace it, so no held symbol is ever left without a sell."""
    symbols = ["US.AAPL", "US.AMZN", "US.META", "US.MSFT", "US.NVDA", "US.TSLA"]
    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    for sym in symbols:
        broker.set_quote(_quote(sym, 100.0, clock.now))
        seed = await broker.place_limit_order(
            OrderRequest(symbol=sym, side=OrderSide.BUY, qty=100, limit_price=100.0, ref=f"s{sym}")
        )
        broker.fill(seed, 100, 100.0)
    store = StateStore(tmp_path / "flatten.db")
    ingestor = Ingestor(broker, store, symbols, clock=clock, regime_symbols=())
    await ingestor.rebuild()
    cfg = RiskConfig(max_orders_per_min=5, reserved_exit_orders_per_min=1)  # fewer than 6 exits
    risk = RiskEngine(store, cfg)
    executor = OrderExecutor(broker, store, cfg, clock=clock)
    for sym in symbols:
        risk.evaluate_plan(
            _exit(sym), tradable_symbols=set(symbols), at=clock.now, bypass_min_hold=True
        )

    covered: set[str] = set()
    for _ in range(6):
        await executor.converge(at=clock.now)
        working = {o.symbol for o in store.orders(open_only=True) if o.side is OrderSide.SELL}
        assert covered <= working, f"exits stranded: {sorted(covered - working)}"
        covered = working
        clock.now += timedelta(seconds=21)
        await ingestor.poll_quotes()
        await ingestor.poll_account()

    assert covered == set(symbols)


async def test_exit_alerts_keep_each_reason(tmp_path: Path, clock: Clock) -> None:
    """A rate-cap alert must not hide the later escalation alert for the same symbol."""
    cfg = RiskConfig(max_orders_per_min=1, reserved_exit_orders_per_min=0)
    _, store, risk, executor, _ = await _held_env(tmp_path, clock, cfg)
    tradable = {"US.NVDA", "US.AAPL"}
    risk.evaluate_plan(
        _target("US.AAPL", stop_price=192.0), tradable_symbols=tradable, at=clock.now
    )
    await executor.converge(at=clock.now)
    risk.evaluate_plan(_exit(), tradable_symbols=tradable, at=clock.now, bypass_min_hold=True)

    refs: list[str | None] = []
    for _ in range(7):  # one rate-limited pass, then one order a minute up to the escalation
        actions, _ = await executor.converge(at=clock.now)
        refs.extend(a.ref for a in actions if a.kind is ActionKind.PLACED)
        clock.now += timedelta(seconds=61)

    assert refs == [f"plan-2:{n}" for n in range(1, 7)]
    assert sorted(_exit_alerts(store)) == [
        ("US.NVDA", "EXIT blocked by the order rate cap", True),
        ("US.NVDA", "EXIT unfilled after 5 attempts; working at the sanity-collar edge", True),
    ]


async def test_rejected_exit_backs_off(tmp_path: Path, clock: Clock) -> None:
    """A broker that keeps rejecting an exit is retried with doubling backoff, not every pass."""

    class RejectingSells(FakeBroker):
        sell_calls = 0

        async def place_limit_order(self, request: OrderRequest) -> str:
            if request.side is OrderSide.SELL:
                self.sell_calls += 1
                raise BrokerApiError("place_order", -1, "rejected")
            return await super().place_limit_order(request)

    broker = RejectingSells(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.NVDA", 100.0, clock.now))
    seed = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=500, limit_price=100.0, ref="seed")
    )
    broker.fill(seed, 500, 100.0)
    store = StateStore(tmp_path / "reject.db")
    await Ingestor(broker, store, ["US.NVDA"], clock=clock, regime_symbols=()).rebuild()
    risk = RiskEngine(store)
    executor = OrderExecutor(broker, store, clock=clock)
    risk.evaluate_plan(_exit(), tradable_symbols={"US.NVDA"}, at=clock.now, bypass_min_hold=True)

    for _ in range(42):  # 3.5 minutes of 5s passes
        await executor.converge(at=clock.now)
        clock.now += timedelta(seconds=5)

    assert broker.sell_calls == 3  # at 0s, after 1 minute, then after 2 more
    assert _exit_alerts(store) == [
        ("US.NVDA", "broker rejected the EXIT order; retrying with backoff", True)
    ]


async def test_capped_reprice_alerts(tmp_path: Path, clock: Clock) -> None:
    """A reprice held back for lack of a slot keeps the order working and raises an alert."""
    cfg = RiskConfig(max_orders_per_min=1, reserved_exit_orders_per_min=0)
    _, store, risk, executor, _ = await _held_env(tmp_path, clock, cfg)
    risk.evaluate_plan(_exit(), tradable_symbols={"US.NVDA"}, at=clock.now, bypass_min_hold=True)
    [placed], _ = await executor.converge(at=clock.now)
    clock.now += timedelta(seconds=21)

    held_back, _ = await executor.converge(at=clock.now)

    assert held_back == []
    assert [o.order_id for o in store.orders(open_only=True)] == [placed.order_id]
    assert _exit_alerts(store) == [("US.NVDA", "EXIT blocked by the order rate cap", True)]


async def test_rate_limit_episodes_restart(tmp_path: Path, clock: Clock) -> None:
    """A symbol that stops being rate-limited starts a new episode next time it is limited."""
    cfg = RiskConfig(max_orders_per_min=1, reserved_exit_orders_per_min=0)
    _, store, risk, executor, _ = await _held_env(tmp_path, clock, cfg)
    tradable = {"US.AAPL", "US.MSFT"}
    risk.evaluate_plan(
        _target("US.AAPL", stop_price=192.0, urgency=Urgency.PASSIVE),
        tradable_symbols=tradable,
        at=clock.now,
    )
    msft = _target("US.MSFT", stop_price=390.0)
    keep = PlanUpdate(
        symbol="US.MSFT",
        stance=PlanStance.KEEP,
        confidence=0.5,
        thesis="Wait.",
        invalidation="None.",
        reason="Hold off.",
    )
    for update in (msft, msft, keep, msft):
        risk.evaluate_plan(update, tradable_symbols=tradable, at=clock.now)
        await executor.converge(at=clock.now)
        clock.now += timedelta(seconds=5)

    limited = [
        e.symbol for e in store.dashboard_state().execution_events if e.kind == "RATE_LIMITED"
    ]
    assert limited == ["US.MSFT", "US.MSFT"]


async def test_flatten_rotates_reprices(tmp_path: Path, clock: Clock) -> None:
    """Scarce order slots go to the oldest working exits, so no symbol falls behind."""
    symbols = ["US.AAPL", "US.AMZN", "US.META", "US.MSFT", "US.NVDA", "US.TSLA", "US.UBER"]
    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    for sym in symbols:
        broker.set_quote(_quote(sym, 100.0, clock.now))
        seed = await broker.place_limit_order(
            OrderRequest(symbol=sym, side=OrderSide.BUY, qty=100, limit_price=100.0, ref=f"s{sym}")
        )
        broker.fill(seed, 100, 100.0)
    store = StateStore(tmp_path / "rotate.db")
    await Ingestor(broker, store, symbols, clock=clock, regime_symbols=()).rebuild()
    cfg = RiskConfig(max_orders_per_min=5, reserved_exit_orders_per_min=1)  # fewer than 7 exits
    risk = RiskEngine(store, cfg)
    executor = OrderExecutor(broker, store, cfg, clock=clock)
    for sym in symbols:
        risk.evaluate_plan(
            _exit(sym), tradable_symbols=set(symbols), at=clock.now, bypass_min_hold=True
        )

    for _ in range(40):  # 200s of 5s passes
        await executor.converge(at=clock.now)
        attempts = [_order_attempt_of(o.ref) for o in store.orders(open_only=True)]
        if len(attempts) == len(symbols):
            assert max(attempts) - min(attempts) <= 1, sorted(attempts)
        clock.now += timedelta(seconds=5)


def _order_attempt_of(ref: str) -> int:
    parsed = parse_order_ref(ref)
    assert parsed is not None
    return parsed[1]


async def test_exit_outside_collar_alerts(tmp_path: Path, clock: Clock) -> None:
    broker, store, risk, executor, ingestor = await _held_env(tmp_path, clock, RiskConfig())
    broker.set_quote(_quote("US.NVDA", 0.105, clock.now))
    await ingestor.poll_quotes()
    risk.evaluate_plan(_exit(), tradable_symbols={"US.NVDA"}, at=clock.now, bypass_min_hold=True)

    [skipped], _ = await executor.converge(at=clock.now)

    assert skipped.kind is ActionKind.SKIPPED_COLLAR
    assert _exit_alerts(store) == [("US.NVDA", "EXIT price falls outside the sanity collar", True)]


class _QuoteFeed(FakeBroker):
    """A fake broker whose quote feed can go down and which records each quote request."""

    def __init__(self, clock: Clock) -> None:
        super().__init__(cash=1_000_000.0, clock=clock)
        self.quotes_down = False
        self.quote_calls: list[list[str]] = []

    async def get_quotes(self, symbols: Sequence[str]) -> list[Quote]:
        self.quote_calls.append(list(symbols))
        if self.quotes_down:
            raise BrokerTransportError("quote_stock_quote timed out")
        return await super().get_quotes(symbols)


def _alerts(store: StateStore, kind: str) -> list[tuple[str, str, bool]]:
    return [
        (e.symbol, e.detail, e.resolved_at is None)
        for e in store.dashboard_state().execution_events
        if e.kind == kind
    ]


async def test_stale_exit_priced_from_fresh_quote(tmp_path: Path, clock: Clock) -> None:
    """A sell is never priced from a stale stored quote; one is fetched on demand first."""
    broker = _QuoteFeed(clock)
    _, store, risk, executor, _ = await _held_env(tmp_path, clock, RiskConfig(), broker)
    clock.now += timedelta(seconds=16)  # stored quotes (100.00) are now stale
    broker.set_quote(_quote("US.NVDA", 90.0, clock.now))  # the market has moved meanwhile
    risk.evaluate_plan(_exit(), tradable_symbols={"US.NVDA"}, at=clock.now, bypass_min_hold=True)
    broker.quote_calls.clear()

    [sell], _ = await executor.converge(at=clock.now)

    assert broker.quote_calls == [["US.NVDA"]]
    [order] = store.orders(open_only=True)
    assert order.limit_price is not None and 89.0 < order.limit_price < 90.0
    assert sell.kind is ActionKind.PLACED


async def test_stale_sells_fetched_in_one_call(tmp_path: Path, clock: Clock) -> None:
    broker = _QuoteFeed(clock)
    symbols = ["US.AAPL", "US.MSFT", "US.NVDA"]
    for sym in symbols:
        broker.set_quote(_quote(sym, 100.0, clock.now))
        seed = await broker.place_limit_order(
            OrderRequest(symbol=sym, side=OrderSide.BUY, qty=100, limit_price=100.0, ref=f"s{sym}")
        )
        broker.fill(seed, 100, 100.0)
    store = StateStore(tmp_path / "batch.db")
    await Ingestor(broker, store, symbols, clock=clock, regime_symbols=()).rebuild()
    risk = RiskEngine(store)
    executor = OrderExecutor(broker, store, clock=clock)
    for sym in symbols:
        risk.evaluate_plan(
            _exit(sym), tradable_symbols=set(symbols), at=clock.now, bypass_min_hold=True
        )
    clock.now += timedelta(seconds=16)
    broker.quote_calls.clear()

    actions, _ = await executor.converge(at=clock.now)

    assert broker.quote_calls == [symbols]
    assert [a.kind for a in actions] == [ActionKind.PLACED] * 3


async def test_unpriceable_exit_holds_and_alerts(tmp_path: Path, clock: Clock) -> None:
    """With no fresh quote to be had, a working exit keeps resting and nothing new is sent."""
    broker = _QuoteFeed(clock)
    _, store, risk, executor, _ = await _held_env(tmp_path, clock, RiskConfig(), broker)
    risk.evaluate_plan(_exit(), tradable_symbols={"US.NVDA"}, at=clock.now, bypass_min_hold=True)
    [placed], _ = await executor.converge(at=clock.now)
    broker.quotes_down = True
    clock.now += timedelta(seconds=21)  # due a reprice, but the quote is now 21s old

    for _ in range(3):
        held, _ = await executor.converge(at=clock.now)
        assert held == []
        clock.now += timedelta(seconds=5)

    assert [o.order_id for o in store.orders(open_only=True)] == [placed.order_id]
    assert _alerts(store, "EXIT_BLOCKED") == [
        ("US.NVDA", "EXIT held: no fresh quote to price it", True)
    ]

    broker.quotes_down = False
    resumed, _ = await executor.converge(at=clock.now)
    assert [a.kind for a in resumed] == [ActionKind.CANCELLED, ActionKind.PLACED]


async def test_exit_without_quote_alerts(tmp_path: Path, clock: Clock) -> None:
    """An exit on a symbol with no quote at all used to do nothing silently."""
    broker = _QuoteFeed(clock)
    seed = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=500, limit_price=100.0, ref="seed")
    )
    broker.fill(seed, 500, 100.0)
    store = StateStore(tmp_path / "noquote.db")
    await Ingestor(broker, store, ["US.NVDA"], clock=clock, regime_symbols=()).rebuild()
    risk = RiskEngine(store)
    executor = OrderExecutor(broker, store, clock=clock)
    risk.evaluate_plan(_exit(), tradable_symbols={"US.NVDA"}, at=clock.now, bypass_min_hold=True)

    nothing, _ = await executor.converge(at=clock.now)

    assert nothing == []
    assert _alerts(store, "EXIT_BLOCKED") == [
        ("US.NVDA", "EXIT held: no fresh quote to price it", True)
    ]
    broker.set_quote(_quote("US.NVDA", 100.0, clock.now))
    [sell], _ = await executor.converge(at=clock.now)
    assert sell.kind is ActionKind.PLACED


async def test_stale_trim_skips_quietly(tmp_path: Path, clock: Clock) -> None:
    broker = _QuoteFeed(clock)
    _, store, risk, executor, _ = await _held_env(tmp_path, clock, RiskConfig(), broker)
    risk.evaluate_plan(
        _target("US.NVDA", 0.02), tradable_symbols={"US.NVDA"}, at=clock.now, bypass_min_hold=True
    )
    broker.quotes_down = True
    clock.now += timedelta(seconds=16)

    actions, _ = await executor.converge(at=clock.now)

    assert actions == []
    assert store.orders(open_only=True) == []
    assert store.dashboard_state().unresolved_execution_count == 0


def _keep_with_stop(stop: float) -> PlanUpdate:
    return PlanUpdate(
        symbol="US.NVDA",
        stance=PlanStance.KEEP,
        stop_price=stop,
        confidence=0.7,
        thesis="Hold.",
        invalidation=f"Below {stop}.",
        reason="Keep with stop.",
    )


async def test_frozen_stop_caught_by_fetch(tmp_path: Path, clock: Clock) -> None:
    """A breach the stale stored quote hides is found by fetching a fresh one."""
    broker = _QuoteFeed(clock)
    _, store, risk, executor, _ = await _held_env(tmp_path, clock, RiskConfig(), broker)
    risk.evaluate_plan(_keep_with_stop(96.0), tradable_symbols={"US.NVDA"}, at=clock.now)
    lane0 = Lane0Runner(store, risk, executor)
    clock.now += timedelta(seconds=16)  # stored quote (100.00) is stale
    broker.set_quote(_quote("US.NVDA", 95.0, clock.now))

    outcome = await lane0.on_tick(TickUpdate(at=clock.now))

    assert outcome.stop_exits == ("US.NVDA",)
    plan = store.plan("US.NVDA")
    assert plan is not None and plan.stance is PlanStance.EXIT


async def test_frozen_stop_alerts_until_fresh(tmp_path: Path, clock: Clock) -> None:
    broker = _QuoteFeed(clock)
    _, store, risk, executor, ingestor = await _held_env(tmp_path, clock, RiskConfig(), broker)
    risk.evaluate_plan(_keep_with_stop(96.0), tradable_symbols={"US.NVDA"}, at=clock.now)
    lane0 = Lane0Runner(store, risk, executor)
    broker.quotes_down = True
    clock.now += timedelta(seconds=16)

    for _ in range(3):
        await lane0.on_tick(TickUpdate(at=clock.now))
        clock.now += timedelta(seconds=5)

    unchecked = ("US.NVDA", "stop/target not checked: no fresh quote")
    assert _alerts(store, "STOP_UNPROTECTED") == [(*unchecked, True)]
    assert store.dashboard_state().unresolved_execution_count == 1

    broker.quotes_down = False
    await ingestor.poll_quotes()
    await lane0.on_tick(TickUpdate(at=clock.now))
    assert _alerts(store, "STOP_UNPROTECTED") == [(*unchecked, False)]


async def test_sell_rechecked_before_submit(tmp_path: Path, clock: Clock) -> None:
    """A slow reprice cancel lets the quote expire mid-pass; the replacement sell is held."""

    class SlowCancel(_QuoteFeed):
        async def cancel_order(self, order_id: str) -> None:
            clock.now += timedelta(seconds=16)
            await super().cancel_order(order_id)

    broker = SlowCancel(clock)
    _, store, risk, executor, ingestor = await _held_env(tmp_path, clock, RiskConfig(), broker)
    risk.evaluate_plan(_exit(), tradable_symbols={"US.NVDA"}, at=clock.now, bypass_min_hold=True)
    await executor.converge(at=clock.now)
    clock.now += timedelta(seconds=21)
    await ingestor.poll_quotes()

    actions, _ = await executor.converge(at=clock.now)

    assert [a.kind for a in actions] == [ActionKind.CANCELLED, ActionKind.SKIPPED_STALE]
    assert _alerts(store, "EXIT_BLOCKED") == [
        ("US.NVDA", "EXIT held: no fresh quote to price it", True)
    ]


@pytest.mark.parametrize(
    ("weight", "side", "qty"),
    [(0.10, OrderSide.BUY, 500), (0.02, OrderSide.SELL, 300)],
)
async def test_target_resizes_held_position(
    tmp_path: Path, clock: Clock, weight: float, side: OrderSide, qty: int
) -> None:
    """Holding 500 at 100 (5% of 1M), a new target trades only the difference."""
    _, store, risk, executor, _ = await _held_env(tmp_path, clock, RiskConfig())
    risk.evaluate_plan(
        _target("US.NVDA", weight), tradable_symbols={"US.NVDA"}, at=clock.now, bypass_min_hold=True
    )

    await executor.converge(at=clock.now)

    [order] = store.orders(open_only=True)
    assert (order.side, order.qty) == (side, qty)


async def test_stale_trim_fetches_quote(tmp_path: Path, clock: Clock) -> None:
    broker = _QuoteFeed(clock)
    _, store, risk, executor, _ = await _held_env(tmp_path, clock, RiskConfig(), broker)
    risk.evaluate_plan(
        _target("US.NVDA", 0.02), tradable_symbols={"US.NVDA"}, at=clock.now, bypass_min_hold=True
    )
    clock.now += timedelta(seconds=16)
    broker.quote_calls.clear()

    await executor.converge(at=clock.now)

    assert broker.quote_calls == [["US.NVDA"]]
    [order] = store.orders(open_only=True)
    assert (order.side, order.qty) == (OrderSide.SELL, 300)


async def test_reprice_uses_quote_after_cancel(tmp_path: Path, clock: Clock) -> None:
    """A quote that lands during a slow cancel is the one the replacement is priced from."""

    class PollDuringCancel(_QuoteFeed):
        store: StateStore

        async def cancel_order(self, order_id: str) -> None:
            clock.now += timedelta(seconds=16)
            moved = _quote("US.NVDA", 90.0, clock.now)
            self.set_quote(moved)
            self.store.upsert_quotes([moved], received_at=clock.now)
            await super().cancel_order(order_id)

    broker = PollDuringCancel(clock)
    _, store, risk, executor, ingestor = await _held_env(tmp_path, clock, RiskConfig(), broker)
    broker.store = store
    risk.evaluate_plan(_exit(), tradable_symbols={"US.NVDA"}, at=clock.now, bypass_min_hold=True)
    await executor.converge(at=clock.now)
    clock.now += timedelta(seconds=21)
    await ingestor.poll_quotes()

    actions, _ = await executor.converge(at=clock.now)

    assert [a.kind for a in actions] == [ActionKind.CANCELLED, ActionKind.PLACED]
    [order] = store.orders(open_only=True)
    assert order.limit_price is not None and order.limit_price < 90.0


async def test_held_sell_cancels_opposing_buy(tmp_path: Path, clock: Clock) -> None:
    """When the plan now needs a sell it cannot price, a leftover buy is still cancelled."""
    broker = _QuoteFeed(clock)
    _, store, risk, executor, _ = await _environment(broker, tmp_path, clock)
    poller = _poller(broker, store, clock)
    risk.evaluate_plan(_target("US.NVDA", 0.10), tradable_symbols={"US.NVDA"}, at=clock.now)
    [buy], _ = await executor.converge(at=clock.now)
    assert buy.order_id is not None
    broker.fill(buy.order_id, 990, 100.0)
    broker.set_quote(_quote("US.NVDA", 101.5, clock.now))
    await poller.poll_account()
    await poller.poll_quotes()  # the target is now 985 shares, below the 990 held
    broker.quotes_down = True
    clock.now += timedelta(seconds=16)

    actions, _ = await executor.converge(at=clock.now)

    assert [(a.kind, a.detail) for a in actions] == [(ActionKind.CANCELLED, "opposing side")]
    assert store.orders(open_only=True) == []


@pytest.mark.parametrize("via_halt", [False, True])
async def test_outage_keeps_superseded_sell(tmp_path: Path, clock: Clock, via_halt: bool) -> None:
    """A new exit revision (agent re-issue or HALTED flatten) cannot be priced in an outage,
    so the older working sell keeps resting instead of leaving the position uncovered."""
    broker = _QuoteFeed(clock)
    _, store, risk, executor, _ = await _held_env(tmp_path, clock, RiskConfig(), broker)
    risk.evaluate_plan(
        _exit(urgency=Urgency.NORMAL),
        tradable_symbols={"US.NVDA"},
        at=clock.now,
        bypass_min_hold=True,
    )
    [placed], _ = await executor.converge(at=clock.now)
    broker.quotes_down = True
    clock.now += timedelta(seconds=16)

    if via_halt:
        risk.update_risk_mode(at=clock.now, force_halt=True)
        await Lane0Runner(store, risk, executor).on_tick(TickUpdate(at=clock.now))
    else:
        risk.evaluate_plan(
            _exit(urgency=Urgency.IMMEDIATE),
            tradable_symbols={"US.NVDA"},
            at=clock.now,
            bypass_min_hold=True,
        )
        await executor.converge(at=clock.now)

    assert [o.order_id for o in store.orders(open_only=True)] == [placed.order_id]
    # The older sell still rests, but the exit it was meant to become is blocked: say so.
    assert _alerts(store, "EXIT_BLOCKED") == [
        ("US.NVDA", "EXIT held: no fresh quote to price it", True)
    ]


async def test_zero_price_is_no_quote(tmp_path: Path, clock: Clock) -> None:
    """A fresh receipt with a zero price neither prices an exit nor trips a stop."""
    broker = _QuoteFeed(clock)
    _, store, risk, executor, ingestor = await _held_env(tmp_path, clock, RiskConfig(), broker)
    risk.evaluate_plan(_keep_with_stop(96.0), tradable_symbols={"US.NVDA"}, at=clock.now)
    broker.set_quote(_quote("US.NVDA", 0.0, clock.now))
    await ingestor.poll_quotes()

    outcome = await Lane0Runner(store, risk, executor).on_tick(TickUpdate(at=clock.now))

    assert outcome.stop_exits == ()
    assert _alerts(store, "STOP_UNPROTECTED") == [
        ("US.NVDA", "stop/target not checked: no fresh quote", True)
    ]
    risk.evaluate_plan(_exit(), tradable_symbols={"US.NVDA"}, at=clock.now, bypass_min_hold=True)
    assert (await executor.converge(at=clock.now))[0] == []
    assert _alerts(store, "EXIT_BLOCKED") == [
        ("US.NVDA", "EXIT held: no fresh quote to price it", True)
    ]


async def test_stale_level_not_judged(tmp_path: Path, clock: Clock) -> None:
    """A stale stored quote below the stop does not fire it; the stop is flagged instead."""
    broker = _QuoteFeed(clock)
    _, store, risk, executor, _ = await _held_env(tmp_path, clock, RiskConfig(), broker)
    risk.evaluate_plan(_keep_with_stop(96.0), tradable_symbols={"US.NVDA"}, at=clock.now)
    store.upsert_quotes([_quote("US.NVDA", 95.0, clock.now)], received_at=clock.now)
    broker.quotes_down = True
    clock.now += timedelta(seconds=16)

    outcome = await Lane0Runner(store, risk, executor).on_tick(TickUpdate(at=clock.now))

    assert outcome.stop_exits == ()
    plan = store.plan("US.NVDA")
    assert plan is not None and plan.stance is PlanStance.KEEP
    assert len(_alerts(store, "STOP_UNPROTECTED")) == 1


@pytest.mark.parametrize("settle", ["market_closed", "halted_flat"])
async def test_stop_alert_settles_off_hours(tmp_path: Path, clock: Clock, settle: str) -> None:
    """Stop alerts still clear when Lane 0 is not checking stops (closed market or HALTED)."""
    broker = _QuoteFeed(clock)
    _, store, risk, executor, ingestor = await _held_env(tmp_path, clock, RiskConfig(), broker)
    risk.evaluate_plan(_keep_with_stop(96.0), tradable_symbols={"US.NVDA"}, at=clock.now)
    lane0 = Lane0Runner(store, risk, executor)
    broker.quotes_down = True
    clock.now += timedelta(seconds=16)
    await lane0.on_tick(TickUpdate(at=clock.now))
    assert len(_alerts(store, "STOP_UNPROTECTED")) == 1
    broker.quotes_down = False

    if settle == "market_closed":
        await ingestor.poll_quotes()
        await lane0.on_tick(TickUpdate(at=clock.now), market_open=False)
    else:
        risk.update_risk_mode(at=clock.now, force_halt=True)
        await lane0.on_tick(TickUpdate(at=clock.now))  # halt flatten replaces the KEEP plan

    assert [open_ for _, _, open_ in _alerts(store, "STOP_UNPROTECTED")] == [False]


async def test_refresh_rechecks_every_symbol(tmp_path: Path, clock: Clock) -> None:
    """A quote that was fresh before a slow fetch for another symbol can expire during it."""

    class SlowFetch(_QuoteFeed):
        async def get_quotes(self, symbols: Sequence[str]) -> list[Quote]:
            clock.now += timedelta(seconds=2)
            return await super().get_quotes(symbols)

    broker = SlowFetch(clock)
    _, store, _, executor, _ = await _held_env(tmp_path, clock, RiskConfig(), broker)
    clock.now += timedelta(seconds=14)  # every stored quote is 14s old, just inside 15s
    store.upsert_quotes(
        [_quote("US.AAPL", 200.0, clock.now)], received_at=clock.now - timedelta(seconds=20)
    )
    broker.quotes_down = True
    broker.quote_calls.clear()

    stale = await executor.refresh_quotes(["US.NVDA", "US.AAPL"])

    # Only AAPL was stale and fetched, but NVDA aged to 16s while that fetch ran.
    assert broker.quote_calls == [["US.AAPL"]]
    assert sorted(stale) == ["US.AAPL", "US.NVDA"]


async def test_order_records_arrival_price(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    """Each order keeps the price it was priced from, the reference for its slippage."""
    _, store, risk, executor, _ = env
    risk.evaluate_plan(_target("US.NVDA"), tradable_symbols={"US.NVDA"}, at=clock.now)

    await executor.converge(at=clock.now)

    [order] = store.orders(open_only=True)
    assert (order.arrival_price, order.limit_price) == (100.0, 100.15)


async def test_unknown_outcome_order_gets_arrival_price(tmp_path: Path, clock: Clock) -> None:
    """An order placed in transit (outcome unknown) gets its arrival price once a sync shows it."""

    class PlacedInTransit(FakeBroker):
        fail_once = True

        async def place_limit_order(self, request: OrderRequest) -> str:
            order_id = await super().place_limit_order(request)
            if self.fail_once:
                self.fail_once = False
                raise OrderOutcomeUnknownError(request.ref)
            return order_id

    broker = PlacedInTransit(cash=1_000_000.0, clock=clock)
    _, store, risk, executor, _ = await _environment(broker, tmp_path, clock)
    risk.evaluate_plan(_target("US.NVDA"), tradable_symbols={"US.NVDA"}, at=clock.now)
    [unknown], _ = await executor.converge(at=clock.now)
    assert unknown.kind is ActionKind.OUTCOME_UNKNOWN
    clock.now += timedelta(seconds=10)
    await _poller(broker, store, clock).poll_account()

    await executor.converge(at=clock.now)

    [order] = store.orders(open_only=True)
    assert (order.ref, order.arrival_price) == ("plan-1:1", 100.0)


async def test_arrival_backfill_waits_for_order(tmp_path: Path, clock: Clock) -> None:
    """If the first sync after an unknown outcome does not show the order yet, its arrival
    price is kept and filled in by a later sync that does."""

    class SlowToList(FakeBroker):
        fail_once = True
        hide_orders = True

        async def place_limit_order(self, request: OrderRequest) -> str:
            order_id = await super().place_limit_order(request)
            if self.fail_once:
                self.fail_once = False
                raise OrderOutcomeUnknownError(request.ref)
            return order_id

        async def list_orders(self, since: datetime) -> list[Order]:
            return [] if self.hide_orders else await super().list_orders(since)

    broker = SlowToList(cash=1_000_000.0, clock=clock)
    _, store, risk, executor, _ = await _environment(broker, tmp_path, clock)
    poller = _poller(broker, store, clock)
    risk.evaluate_plan(_target("US.NVDA"), tradable_symbols={"US.NVDA"}, at=clock.now)
    [unknown], _ = await executor.converge(at=clock.now)
    assert unknown.kind is ActionKind.OUTCOME_UNKNOWN
    clock.now += timedelta(seconds=10)
    await poller.poll_account()  # the order is not listed yet
    await executor.converge(at=clock.now)

    broker.hide_orders = False
    clock.now += timedelta(seconds=10)
    await poller.poll_quotes()
    await poller.poll_account()
    await executor.converge(at=clock.now)

    [order] = [o for o in store.orders() if o.ref == "plan-1:1"]
    assert order.arrival_price == 100.0


async def test_lagging_positions_pause_buys(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    broker, store, risk, executor, _ = env
    risk.update_risk_mode(at=clock.now)
    risk.evaluate_plan(_target(weight=0.0304), tradable_symbols={"US.NVDA"}, at=clock.now)
    [placed], _ = await executor.converge(at=clock.now)
    assert placed.order_id is not None
    broker.fill(placed.order_id, 304, 100)

    clock.now += timedelta(seconds=1)
    orders = await broker.list_orders(clock.now - timedelta(minutes=1))
    store.publish_account(orders, [], await broker.get_cash(), at=clock.now)
    state, _ = risk.update_risk_mode(at=clock.now)
    assert state.mode is PortfolioRiskMode.NORMAL

    actions, _ = await executor.converge(at=clock.now, risk_mode=state.mode)
    assert not actions
    decision = risk.evaluate_plan(
        _target("US.AAPL", stop_price=196.0), tradable_symbols={"US.AAPL"}, at=clock.now
    )
    assert decision.rejection_reason is not None
    assert "broker market value exceeds reported positions" in decision.rejection_reason

    await _poller(broker, store, clock).poll_account()
    actions, _ = await executor.converge(at=clock.now, risk_mode=state.mode)
    assert not actions
    assert len(await broker.list_orders(clock.now - timedelta(minutes=1))) == 1

    decision = risk.evaluate_plan(
        _target("US.AAPL", stop_price=196.0), tradable_symbols={"US.AAPL"}, at=clock.now
    )
    assert decision.plan is not None
    [new_buy], _ = await executor.converge(at=clock.now, risk_mode=state.mode)
    assert new_buy.kind is ActionKind.PLACED and new_buy.symbol == "US.AAPL"


async def test_buys_wait_for_rebased_risk(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    _, store, risk, executor, _ = env
    aapl = _target("US.AAPL", stop_price=196)
    assert risk.evaluate_plan(aapl, tradable_symbols={"US.AAPL"}, at=clock.now).plan is not None
    cash = CashBalance(
        cash=900_000, buying_power=900_000, total_assets=960_000, market_value=60_000
    )
    lagged = Position(symbol="US.NVDA", qty=1_000, avg_cost=100, market_value=59_000)
    quote = _quote("US.NVDA", 60, clock.now).model_copy(update={"prev_close": 100})
    store.upsert_quotes([quote], received_at=clock.now)
    store.publish_account([], [lagged], cash, at=clock.now)
    state, _ = risk.update_risk_mode(at=clock.now)
    assert state.mode is PortfolioRiskMode.NORMAL and state.day_start_provisional

    # Account publication and the Lane 0 risk step happen separately.
    store.publish_account(
        [], [lagged.model_copy(update={"market_value": 60_000})], cash, at=clock.now
    )
    actions, _ = await executor.converge(at=clock.now, risk_mode=state.mode)
    assert not actions
    decision = risk.evaluate_plan(aapl, tradable_symbols={"US.AAPL"}, at=clock.now)
    assert decision.rejection_reason is not None
    assert "daily risk baseline is still provisional" in decision.rejection_reason
    final, _ = risk.update_risk_mode(at=clock.now)
    assert final.mode is PortfolioRiskMode.HALTED


async def test_skipped_band_records_once_per_episode(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    """Consecutive SKIPPED_BAND passes emit one event per episode until the price or plan resets."""
    broker, store, risk, executor, _ = env
    risk.update_risk_mode(at=clock.now)
    risk.evaluate_plan(
        _target(limit_band=(99.0, 101.0)), tradable_symbols={"US.NVDA"}, at=clock.now
    )

    broker.set_quote(_quote("US.NVDA", 102.0, clock.now))
    await _poller(broker, store, clock).poll_quotes()
    for _ in range(3):
        actions, _ = await executor.converge(at=clock.now)
        assert [(a.symbol, a.kind) for a in actions] == [("US.NVDA", ActionKind.SKIPPED_BAND)]
        clock.now += timedelta(seconds=5)
    events = [e for e in store.dashboard_state().execution_events if e.kind == "SKIPPED_BAND"]
    assert len(events) == 1

    # Price re-enters the band (or a new plan_id takes over), then leaves again -> second episode.
    broker.set_quote(_quote("US.NVDA", 100.5, clock.now))
    await _poller(broker, store, clock).poll_quotes()
    placed, _ = await executor.converge(at=clock.now)
    assert [(a.symbol, a.kind) for a in placed] == [("US.NVDA", ActionKind.PLACED)]
    await executor.cancel_all_open(at=clock.now)
    clock.now += timedelta(seconds=5)

    broker.set_quote(_quote("US.NVDA", 102.0, clock.now))
    await _poller(broker, store, clock).poll_quotes()
    risk.evaluate_plan(
        _target(limit_band=(99.0, 101.0)), tradable_symbols={"US.NVDA"}, at=clock.now
    )
    actions, _ = await executor.converge(at=clock.now)
    assert [(a.symbol, a.kind) for a in actions] == [("US.NVDA", ActionKind.SKIPPED_BAND)]
    events = [e for e in store.dashboard_state().execution_events if e.kind == "SKIPPED_BAND"]
    assert len(events) == 2
