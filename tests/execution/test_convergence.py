from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from drover.broker.base import OrderOutcomeUnknownError
from drover.broker.fake import FakeBroker
from drover.core.ingestion import Ingestor, TickUpdate
from drover.core.models import (
    OrderRequest,
    OrderSide,
    PlanStance,
    PlanUpdate,
    PortfolioRiskMode,
    Quote,
    TriggerType,
    Urgency,
)
from drover.core.store import StateStore
from drover.execution import ActionKind, Lane0Runner, OrderExecutor, parse_order_ref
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
    for sym, price in (("US.NVDA", 100.0), ("US.AAPL", 200.0)):
        broker.set_quote(_quote(sym, price, clock.now))
    store = StateStore(tmp_path / "drover.db")
    ingestor = Ingestor(broker, store, ["US.NVDA", "US.AAPL"], clock=clock, regime_symbols=())
    await ingestor.rebuild()
    cfg = RiskConfig(kill_switch_path=tmp_path / "KILL")
    risk = RiskEngine(store, cfg)
    executor = OrderExecutor(broker, store, cfg)
    lane0 = Lane0Runner(store, risk, executor)
    return broker, store, risk, executor, lane0


async def test_immediate_convergence_places_once_and_reprices_after_20s(
    env: tuple[FakeBroker, StateStore, RiskEngine, OrderExecutor, Lane0Runner],
    clock: Clock,
) -> None:
    broker, _store, risk, executor, _ = env
    ev = risk.evaluate_plan(_target("US.NVDA", 0.10), tradable_symbols={"US.NVDA"}, at=clock.now)
    assert ev.plan is not None

    first, _ = await executor.converge(at=clock.now)
    clock.now += timedelta(seconds=5)  # before 15s account sync, before 20s reprice
    second, _ = await executor.converge(at=clock.now)
    clock.now += timedelta(seconds=16)  # 21s elapsed >= 20s -> reprices once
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
    store.upsert_quotes([_quote("US.NVDA", 100.20, clock.now)])
    repegged, _ = await executor.converge(at=clock.now)
    assert [a.kind for a in repegged] == [ActionKind.CANCELLED, ActionKind.PLACED]
    assert repegged[-1].ref == "plan-1:2"

    # Price runs above limit_band (101.0 > 100.5): cancels cleanly without chasing.
    clock.now += timedelta(seconds=10)
    broker.set_quote(_quote("US.NVDA", 101.0, clock.now))
    store.upsert_quotes([_quote("US.NVDA", 101.0, clock.now)])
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
    executor = OrderExecutor(broker, store)

    clock.now += timedelta(seconds=5)
    risk.evaluate_plan(_target("US.NVDA", 0.10), tradable_symbols={"US.NVDA"}, at=clock.now)
    first, _ = await executor.converge(at=clock.now)
    assert [a.kind for a in first] == [ActionKind.OUTCOME_UNKNOWN]

    # Before poll_account runs, a second converge stays paused rather than risking a duplicate.
    clock.now += timedelta(seconds=5)
    paused, _ = await executor.converge(at=clock.now)
    assert paused == []

    # Once poll_account syncs orders, executor unfreezes and places with incremented ref plan-1:2.
    clock.now += timedelta(seconds=10)
    await ingestor.poll_account()
    retried, _ = await executor.converge(at=clock.now)
    assert [a.kind for a in retried] == [ActionKind.PLACED]
    assert retried[0].ref == "plan-1:2"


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
    cfg = RiskConfig(max_orders_per_min=1)
    risk = RiskEngine(store, cfg)
    executor = OrderExecutor(broker, store, cfg)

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
    expired, _ = await executor.converge(at=clock.now)
    assert [a.kind for a in expired] == [ActionKind.CANCELLED]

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
