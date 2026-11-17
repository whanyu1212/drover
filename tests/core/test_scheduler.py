import asyncio
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from qoder_agent_sdk import SdkMcpTool

from drover.agent.decision import SUBMIT_PLAN
from drover.agent.runtime import AgentRole, AgentRun, ToolCall, drover_tool
from drover.broker.base import BrokerApiError, BrokerAuthError, BrokerTransportError
from drover.broker.fake import FakeBroker
from drover.core.ingestion import IngestionConfig, Ingestor, TickUpdate
from drover.core.models import (
    Bar,
    BarInterval,
    CashBalance,
    OrderRequest,
    OrderSide,
    PendingTrigger,
    PlanStance,
    PlanUpdate,
    PortfolioRiskMode,
    Quote,
    TriggerType,
    WatchlistEntry,
)
from drover.core.scheduler import (
    DroverCore,
    ThreeLaneScheduler,
    is_intraday_entry_window,
    is_regular_session,
    is_trading_day,
    qoder_decision_runner,
)
from drover.core.store import StateStore
from drover.core.triggers import DEFAULT_TRIGGER_CONFIG, TriggerConfig, TriggerDetector
from drover.execution.executor import OrderExecutor
from drover.execution.reflex import Lane0Runner
from drover.risk.config import DEFAULT_RISK_CONFIG, RiskConfig
from drover.risk.engine import RiskEngine

# Mon 16 Nov 2026 10:12:00 ET = 15:12:00 UTC (inside regular US session).
T_OPEN_1012 = datetime(2026, 11, 16, 15, 12, tzinfo=UTC)
# Mon 16 Nov 2026 09:00:00 ET = 14:00:00 UTC (pre-open).
T_PREOPEN = datetime(2026, 11, 16, 14, 0, tzinfo=UTC)


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def _quote(symbol: str, price: float, at: datetime) -> Quote:
    return Quote(
        symbol=symbol,
        last_price=price,
        prev_close=price,
        open=price,
        high=price,
        low=price,
        volume=100_000,
        ts=at,
    )


async def _submit(tools: Sequence[SdkMcpTool[Any]], payload: dict[str, Any]) -> dict[str, Any]:
    tool = next(t for t in tools if t.name == SUBMIT_PLAN)
    return await tool.handler(payload)


def _make_core(
    tmp_path: Path,
    clock: Clock,
    decision_runner: Callable[[AgentRole, str, Sequence[SdkMcpTool[Any]]], Awaitable[AgentRun]],
    *,
    watchlist: Sequence[str] = ("US.NVDA",),
    regime: Sequence[str] = ("US.SPY",),
    risk_config: RiskConfig = DEFAULT_RISK_CONFIG,
    screen_handler: Any = None,
    on_heartbeat: Any = None,
) -> tuple[FakeBroker, StateStore, DroverCore]:
    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    for sym in watchlist:
        broker.set_quote(_quote(sym, 141.0, clock.now))
    store = StateStore(tmp_path / "drover.db")
    ingestor = Ingestor(
        broker,
        store,
        watchlist,
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0, bar_delay_s=5.0),
        clock=clock,
        regime_symbols=regime,
    )
    core = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=ingestor,
        decision_runner=decision_runner,
        risk_config=risk_config,
        trigger_config=TriggerConfig(cooldown_s=45.0),
        clock=clock,
        screen_handler=screen_handler,
        on_heartbeat=on_heartbeat,
    )
    return broker, store, core


def test_us_session_calendar_boundaries() -> None:
    # Saturday, Sunday and Thanksgiving 2026 are not trading days.
    assert is_trading_day(datetime(2026, 11, 14, 16, 0, tzinfo=UTC)) is False
    assert is_trading_day(datetime(2026, 11, 15, 16, 0, tzinfo=UTC)) is False
    assert is_trading_day(datetime(2026, 11, 26, 16, 0, tzinfo=UTC)) is False
    # 09:29 ET closed, 09:30 ET open, 15:44 ET entry open, 15:45 ET entry closed, 16:00 ET closed.
    assert is_regular_session(datetime(2026, 11, 16, 14, 29, tzinfo=UTC)) is False
    assert is_regular_session(datetime(2026, 11, 16, 14, 30, tzinfo=UTC)) is True
    assert is_intraday_entry_window(datetime(2026, 11, 16, 20, 44, tzinfo=UTC)) is True
    assert is_intraday_entry_window(datetime(2026, 11, 16, 20, 45, tzinfo=UTC)) is False
    assert is_regular_session(datetime(2026, 11, 16, 21, 0, tzinfo=UTC)) is False


async def test_coalescing_burst_and_mid_turn_trigger_preservation(tmp_path: Path) -> None:
    clock = Clock(T_OPEN_1012)
    prompts_seen: list[str] = []

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        prompts_seen.append(prompt)
        if len(prompts_seen) == 1:
            # While the first run is executing, a brand new NEWS trigger lands in SQLite.
            store.add_trigger(
                PendingTrigger(
                    type=TriggerType.NEWS,
                    symbol="US.NVDA",
                    ts=clock.now + timedelta(seconds=2),
                    details={"headline": "Mid-turn news"},
                )
            )
        await _submit(
            tools,
            {
                "symbol": "US.NVDA",
                "stance": "KEEP",
                "confidence": 0.7,
                "thesis": "Watching breakout.",
                "invalidation": "Below 138.",
                "reason": "Evaluated burst.",
            },
        )
        return AgentRun(
            tool_calls=[ToolCall(drover_tool(SUBMIT_PLAN), {"symbol": "US.NVDA"}, None)],
            num_turns=1,
            credits=0.03,
            duration_s=1.2,
        )

    _broker, store, core = _make_core(tmp_path, clock, runner)
    await core.startup()
    store.add_trigger(
        PendingTrigger(
            type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now, details={"level": 142.0}
        )
    )
    store.add_trigger(
        PendingTrigger(
            type=TriggerType.VOL_SPIKE, symbol="US.NVDA", ts=clock.now + timedelta(seconds=1)
        )
    )
    store.add_trigger(
        PendingTrigger(
            type=TriggerType.BAR_CLOSE, symbol="US.NVDA", ts=clock.now + timedelta(seconds=2)
        )
    )

    assert await core.scheduler.step_once() is True
    assert "Triggers (3):" in prompts_seen[0]
    assert "PRICE_BREAK" in prompts_seen[0]
    assert "VOL_SPIKE" in prompts_seen[0]
    assert "BAR_CLOSE" in prompts_seen[0]

    # The mid-turn NEWS trigger must remain unconsumed for a subsequent evaluation after cooldown.
    remaining = store.pending_triggers("US.NVDA")
    assert [t.type for t in remaining] == [TriggerType.NEWS]
    ready_in = core.scheduler.next_ready_in(clock.now)
    assert ready_in is not None and 40.0 < ready_in <= 45.0
    assert await core.scheduler.step_once() is False  # blocked by 45s cooldown

    clock.now += timedelta(seconds=46)
    assert await core.scheduler.step_once() is True
    assert "NEWS" in prompts_seen[1]
    assert store.pending_triggers("US.NVDA") == []
    assert len(store.agent_runs()) == 2


async def test_priority_lane1_then_urgent_then_routine_and_timeout_fail_closed(
    tmp_path: Path,
) -> None:
    clock = Clock(T_OPEN_1012)
    order_of_runs: list[tuple[int, str]] = []

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        sym = (
            "US.AAPL"
            if "=== US.AAPL ===" in prompt and "=== US.NVDA ===" not in prompt
            else "US.NVDA"
        )
        order_of_runs.append((1 if role.max_turns == 12 else 2, prompt.splitlines()[0]))
        if sym == "US.AAPL" and "STOP_EXIT" in prompt:
            # Simulate a timeout leaving zero accepted updates -> fail closed, keep prior plan!
            return AgentRun(timed_out=True, duration_s=30.0)
        await _submit(
            tools,
            {
                "symbol": sym,
                "stance": "KEEP",
                "confidence": 0.6,
                "thesis": "Keep.",
                "invalidation": "None.",
                "reason": "Reviewed.",
            },
        )
        return AgentRun(num_turns=1, credits=0.02, duration_s=0.5)

    _broker, store, core = _make_core(tmp_path, clock, runner, watchlist=("US.NVDA", "US.AAPL"))
    await core.startup()
    prior_aapl = store.save_plan(
        PlanUpdate(
            symbol="US.AAPL",
            stance=PlanStance.KEEP,
            stop_price=195.0,
            confidence=0.8,
            thesis="Original AAPL thesis.",
            invalidation="Below 195.",
            reason="Initial.",
        ),
        approved_weight=None,
        updated_at=clock.now,
    )
    store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.TARGET,
            target_weight=0.10,
            stop_price=135.0,
            confidence=0.8,
            thesis="Original NVDA thesis.",
            invalidation="Below 135.",
            reason="Initial.",
        ),
        approved_weight=0.10,
        updated_at=clock.now,
    )

    # Enqueue routine BAR_CLOSE first, then urgent STOP_EXIT, then Lane 1 RISK_REVIEW.
    store.add_trigger(
        PendingTrigger(
            type=TriggerType.BAR_CLOSE,
            symbol="US.NVDA",
            ts=clock.now - timedelta(seconds=10),
        )
    )
    store.add_trigger(
        PendingTrigger(
            type=TriggerType.STOP_EXIT,
            symbol="US.AAPL",
            ts=clock.now - timedelta(seconds=5),
        )
    )
    store.add_trigger(PendingTrigger(type=TriggerType.RISK_REVIEW, ts=clock.now))

    assert await core.scheduler.step_once() is True
    assert await core.scheduler.step_once() is True
    assert await core.scheduler.step_once() is True

    assert order_of_runs[0][0] == 1 and "RISK_REVIEW" in order_of_runs[0][1]
    assert order_of_runs[1][0] == 2
    assert order_of_runs[2][0] == 2

    # Timed-out AAPL run logged error and left prior_aapl untouched.
    assert store.plan("US.AAPL") == prior_aapl
    runs = store.agent_runs()
    timed_out_run = next(r for r in runs if r.symbols == ("US.AAPL",))
    assert timed_out_run.timed_out is True
    assert "agent run timed out" in timed_out_run.rejected_errors


async def test_closed_loop_walkthrough_entry_fill_keep_stop_exit(tmp_path: Path) -> None:
    clock = Clock(T_OPEN_1012)
    step_stage = 0

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        nonlocal step_stage
        step_stage += 1
        if "PRICE_BREAK" in prompt and "=== US.NVDA ===" in prompt:
            await _submit(
                tools,
                {
                    "symbol": "US.NVDA",
                    "stance": "TARGET",
                    "target_weight": 0.12,
                    "urgency": "IMMEDIATE",
                    "limit_band": [141.5, 143.0],
                    "stop_price": 138.8,
                    "watch_levels": [146.5],
                    "confidence": 0.85,
                    "thesis": "Cleared 142 resistance.",
                    "invalidation": "Drop below 138.8.",
                    "reason": "Open 12% position on breakout.",
                },
            )
        elif "FILL" in prompt:
            await _submit(
                tools,
                {
                    "symbol": "US.NVDA",
                    "stance": "KEEP",
                    "stop_price": 140.0,
                    "watch_levels": [146.5],
                    "hold_overnight": True,
                    "confidence": 0.9,
                    "thesis": "Filled breakout; trail stop to 140.",
                    "invalidation": "Drop below 140.",
                    "reason": "Raise stop after fill without trading.",
                },
            )
        elif "STOP_EXIT" in prompt:
            await _submit(
                tools,
                {
                    "symbol": "US.NVDA",
                    "stance": "EXIT",
                    "urgency": "IMMEDIATE",
                    "confidence": 1.0,
                    "thesis": "Stopped out at 140.",
                    "invalidation": "Already exited.",
                    "reason": "Acknowledge Lane 0 stop exit.",
                },
            )
        return AgentRun(num_turns=1, credits=0.04, duration_s=0.8)

    broker, store, core = _make_core(tmp_path, clock, runner)
    store.replace_watchlist(
        [
            WatchlistEntry(
                symbol="US.NVDA",
                thesis="Watch 142 breakout.",
                watch_levels=(142.0,),
                stop_price=138.8,
                screen_score=0.92,
            )
        ],
        updated_at=clock.now,
    )
    await core.startup()
    # Mark session open review already done so step_once focuses on intraday triggers.
    store.record_session_event("portfolio_review_open", clock.now)

    # 1. Tick crosses 142.0 -> PRICE_BREAK -> TARGET 12% -> OrderExecutor places 843-share buy.
    clock.now += timedelta(seconds=5)
    broker.set_quote(_quote("US.NVDA", 142.20, clock.now))
    await core.step()

    [buy_order] = store.orders(open_only=True)
    assert buy_order.side is OrderSide.BUY and buy_order.qty == 843

    # 2. Broker fills buy order -> next step emits FILL trigger -> agent submits KEEP stop=140.0
    #    and bypasses routine 45s cooldown!
    clock.now += timedelta(seconds=5)
    broker.fill(buy_order.order_id, 843, 142.20)
    await core.step()

    plan_after_fill = store.plan("US.NVDA")
    assert plan_after_fill is not None
    assert (plan_after_fill.stance, plan_after_fill.stop_price, plan_after_fill.hold_overnight) == (
        PlanStance.KEEP,
        140.0,
        True,
    )
    assert store.orders(open_only=True) == []

    # 3. Flash drop to 139.50 -> Lane 0 immediately places SELL 843 & queues STOP_EXIT.
    clock.now += timedelta(seconds=5)
    broker.set_quote(_quote("US.NVDA", 139.50, clock.now))
    await core.step()

    [sell_order] = store.orders(open_only=True)
    assert (sell_order.side, sell_order.qty) == (OrderSide.SELL, 843)
    assert step_stage == 3


async def test_defensive_triggers_risk_review_and_bypasses_min_hold(tmp_path: Path) -> None:
    clock = Clock(T_OPEN_1012)

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        if "RISK_REVIEW" in prompt:
            await _submit(
                tools,
                {
                    "symbol": "US.NVDA",
                    "stance": "EXIT",
                    "urgency": "IMMEDIATE",
                    "confidence": 0.9,
                    "thesis": "Trim weakest holding in DEFENSIVE mode.",
                    "invalidation": "Risk review.",
                    "reason": "Free cash during drawdown.",
                },
            )
        return AgentRun(num_turns=1, credits=0.05, duration_s=1.0)

    broker, store, core = _make_core(tmp_path, clock, runner)
    broker.set_quote(_quote("US.NVDA", 100.0, clock.now))
    buy_id = await broker.place_limit_order(
        # Opened 5 minutes ago (< 20m min hold).
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=1000, limit_price=100.0, ref="seed")
    )
    broker.fill(buy_id, 1000, 100.0)
    await core.startup()
    store.record_session_event("portfolio_review_open", clock.now)

    # With 1,000 shares * -$24 = -$24,000 = -2.4% -> enters DEFENSIVE (-2% <= -2.4% < -3.5%).
    clock.now += timedelta(minutes=5)
    broker.set_quote(_quote("US.NVDA", 76.0, clock.now))
    await core.step()

    risk_state = store.risk_state()
    assert risk_state is not None and risk_state.mode is PortfolioRiskMode.DEFENSIVE
    plan = store.plan("US.NVDA")
    assert plan is not None and plan.stance is PlanStance.EXIT
    [sell_order] = store.orders(open_only=True)
    assert (sell_order.side, sell_order.qty) == (OrderSide.SELL, 1000)


async def test_pre_close_overnight_gate_session_close_and_preopen_gating(tmp_path: Path) -> None:
    clock = Clock(T_PREOPEN)
    heartbeats: list[datetime] = []
    screen_phases: list[str] = []

    async def on_hb(at: datetime) -> None:
        heartbeats.append(at)

    async def on_screen(trigger: PendingTrigger) -> None:
        screen_phases.append(str(trigger.details.get("phase")))
        if trigger.details.get("phase") == "post_open":
            raise RuntimeError("transient screener failure")

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        # Deliberately approve NVDA overnight, but omit AAPL so 15:45 ET gate forces EXIT on AAPL.
        if "=== US.NVDA ===" in prompt:
            await _submit(
                tools,
                {
                    "symbol": "US.NVDA",
                    "stance": "KEEP",
                    "stop_price": 135.0,
                    "hold_overnight": True,
                    "confidence": 0.8,
                    "thesis": "Strong leader.",
                    "invalidation": "Below 135.",
                    "reason": "Hold NVDA overnight.",
                },
            )
        return AgentRun(num_turns=1, credits=0.04, duration_s=0.6)

    broker, store, core = _make_core(
        tmp_path,
        clock,
        runner,
        watchlist=("US.NVDA", "US.AAPL"),
        screen_handler=on_screen,
        on_heartbeat=on_hb,
    )
    # Pre-seed holdings in NVDA and AAPL.
    b1 = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=140.0, ref="s1")
    )
    b2 = await broker.place_limit_order(
        OrderRequest(symbol="US.AAPL", side=OrderSide.BUY, qty=100, limit_price=200.0, ref="s2")
    )
    broker.fill(b1, 100, 140.0)
    broker.fill(b2, 100, 200.0)
    broker.set_quote(_quote("US.AAPL", 200.0, clock.now))
    await core.startup()

    # 1. Pre-open (09:00 ET): SCREEN runs once; no orders placed while market closed.
    await core.step()
    assert screen_phases == ["pre_open"]
    assert store.orders(open_only=True) == []
    assert len(heartbeats) == 1

    # Repeating pre-open does not fire duplicate SCREEN.
    clock.now += timedelta(minutes=2)
    await core.step()
    assert screen_phases == ["pre_open"]
    assert len(heartbeats) == 2

    # 2. 10:10 ET post-open SCREEN fails cleanly without breaking watchlist or loop.
    clock.now = datetime(2026, 11, 16, 15, 10, tzinfo=UTC)
    store.record_session_event("portfolio_review_open", clock.now)
    await core.step()
    assert screen_phases == ["pre_open", "post_open"]

    # 3. 15:46 ET pre-close PORTFOLIO_REVIEW + overnight gate:
    #    NVDA stays KEEP (hold_overnight=True + stop 135), AAPL gets forced EXIT + SELL order!
    clock.now = datetime(2026, 11, 16, 20, 46, tzinfo=UTC)
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    broker.set_quote(_quote("US.AAPL", 200.0, clock.now))
    await core.step()

    nvda_plan = store.plan("US.NVDA")
    aapl_plan = store.plan("US.AAPL")
    assert nvda_plan is not None and nvda_plan.hold_overnight is True
    assert aapl_plan is not None and aapl_plan.stance is PlanStance.EXIT
    open_orders = store.orders(open_only=True)
    assert [(o.symbol, o.side, o.qty) for o in open_orders] == [("US.AAPL", OrderSide.SELL, 100)]

    # 4. 16:01 ET session_close cancels remaining working orders and saves EOD equity snapshot.
    clock.now = datetime(2026, 11, 16, 21, 1, tzinfo=UTC)
    await core.step()
    assert store.orders(open_only=True) == []
    assert store.last_equity_time() == clock.now
    assert store.last_session_event("session_close") == clock.now


async def test_concurrent_lane0_stop_wins_over_slow_inflight_llm(tmp_path: Path) -> None:
    clock = Clock(T_OPEN_1012)
    llm_started = asyncio.Event()
    allow_llm_finish = asyncio.Event()
    calls = 0

    async def slow_then_fast_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        nonlocal calls
        calls += 1
        if calls == 1:
            llm_started.set()
            await allow_llm_finish.wait()
            # Slow LLM tries to keep TARGET 15% using its stale pre-crash snapshot!
            await _submit(
                tools,
                {
                    "symbol": "US.NVDA",
                    "stance": "TARGET",
                    "target_weight": 0.15,
                    "urgency": "IMMEDIATE",
                    "stop_price": 135.0,
                    "confidence": 0.9,
                    "thesis": "Stale bullish add.",
                    "invalidation": "Below 135.",
                    "reason": "Stale run.",
                },
            )
            return AgentRun(num_turns=1, credits=0.05, duration_s=5.0)
        # Second run reacts to STOP_EXIT that fired while first run was in flight.
        await _submit(
            tools,
            {
                "symbol": "US.NVDA",
                "stance": "EXIT",
                "urgency": "IMMEDIATE",
                "confidence": 1.0,
                "thesis": "Confirmed Lane 0 stop exit.",
                "invalidation": "Flat.",
                "reason": "Post-stop cleanup.",
            },
        )
        return AgentRun(num_turns=1, credits=0.02, duration_s=0.3)

    broker, store, core = _make_core(tmp_path, clock, slow_then_fast_runner)
    buy_id = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=500, limit_price=141.0, ref="seed")
    )
    broker.fill(buy_id, 500, 141.0)
    await core.startup()
    store.record_session_event("portfolio_review_open", clock.now)
    store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.KEEP,
            stop_price=138.0,
            watch_levels=(142.0,),
            confidence=0.8,
            thesis="Initial.",
            invalidation="Below 138.",
            reason="Initial.",
        ),
        approved_weight=None,
        updated_at=clock.now,
    )

    stop = asyncio.Event()
    run_task = asyncio.create_task(core.run(stop))
    try:
        # Trigger slow Lane 2 evaluation on NVDA.
        store.add_trigger(
            PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now)
        )
        await asyncio.wait_for(llm_started.wait(), timeout=2.0)

        # While Lane 2 LLM is paused mid-flight, NVDA drops below 138.0 -> Lane 0 exits immediately!
        clock.now += timedelta(seconds=5)
        broker.set_quote(_quote("US.NVDA", 137.0, clock.now))
        for _ in range(40):
            if any(o.side is OrderSide.SELL for o in store.orders(open_only=True)):
                break
            await asyncio.sleep(0.02)
        assert [(o.symbol, o.side, o.qty) for o in store.orders(open_only=True)] == [
            ("US.NVDA", OrderSide.SELL, 500)
        ]

        # Now let the stale LLM call return -> stale TARGET must be rejected, EXIT survives!
        allow_llm_finish.set()
        for _ in range(40):
            if calls >= 2 and store.pending_triggers("US.NVDA") == []:
                break
            await asyncio.sleep(0.02)

        assert calls >= 2
        plan = store.plan("US.NVDA")
        assert plan is not None and plan.stance is PlanStance.EXIT
        assert [(o.symbol, o.side, o.qty) for o in store.orders(open_only=True)] == [
            ("US.NVDA", OrderSide.SELL, 500)
        ]
        runs = store.agent_runs()
        stale_run = runs[-1]
        assert any("superseded by Lane 0" in err for err in stale_run.rejected_errors)
    finally:
        stop.set()
        await asyncio.wait_for(run_task, timeout=2.0)


async def test_core_run_persists_halt_on_auth_error(tmp_path: Path) -> None:
    clock = Clock(T_OPEN_1012)

    async def noop_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        return AgentRun()

    broker, store, core = _make_core(tmp_path, clock, noop_runner)
    await core.startup()

    async def fail_quotes(symbols: Sequence[str]) -> list[Quote]:
        raise BrokerAuthError("oauth token revoked")

    broker.get_quotes = fail_quotes  # type: ignore[method-assign]
    stop = asyncio.Event()
    with pytest.raises(BrokerAuthError, match="oauth token revoked"):
        await asyncio.wait_for(core.run(stop), timeout=2.0)

    state = store.risk_state()
    assert state is not None and state.mode is PortfolioRiskMode.HALTED


async def test_retires_off_watchlist_and_drops_preclose_flat_routine_without_llm(
    tmp_path: Path,
) -> None:
    clock = Clock(datetime(2026, 11, 16, 20, 46, tzinfo=UTC))  # 15:46 ET (pre-close)
    llm_calls = 0

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        nonlocal llm_calls
        llm_calls += 1
        return AgentRun()

    _, store, core = _make_core(tmp_path, clock, runner, watchlist=("US.NVDA",))
    await core.startup()
    store.save_plan(
        PlanUpdate(
            symbol="US.AMD",
            stance=PlanStance.KEEP,
            stop_price=150.0,
            confidence=0.7,
            thesis="Old watchlist pick.",
            invalidation="Below 150.",
            reason="Initial.",
        ),
        approved_weight=None,
        updated_at=clock.now,
    )
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.AMD", ts=clock.now))
    store.add_trigger(PendingTrigger(type=TriggerType.BAR_CLOSE, symbol="US.NVDA", ts=clock.now))

    assert await core.scheduler.step_once() is True
    assert await core.scheduler.step_once() is True
    assert await core.scheduler.step_once() is False
    assert llm_calls == 0
    assert store.plan("US.AMD") is None
    assert store.pending_triggers() == []
    assert store.agent_runs() == []


async def test_qoder_decision_runner_delegates_to_run_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_run_agent(
        role: AgentRole,
        prompt: str,
        *,
        drover_tools: Sequence[SdkMcpTool[Any]],
        qoder_token: str,
    ) -> AgentRun:
        captured.update(
            {"role": role, "prompt": prompt, "tools": drover_tools, "token": qoder_token}
        )
        return AgentRun(num_turns=1, credits=0.01)

    from drover.core import scheduler

    monkeypatch.setattr(scheduler, "run_agent", fake_run_agent)
    runner = qoder_decision_runner("pat-secret")
    role = AgentRole(name="decision", system_prompt="sys", allowed_tools=frozenset())
    run = await runner(role, "hello", ())

    assert (run.num_turns, captured["prompt"], captured["token"]) == (1, "hello", "pat-secret")


async def test_transient_broker_error_contained_in_tick_and_converge(tmp_path: Path) -> None:
    clock = Clock(T_OPEN_1012)
    stop = asyncio.Event()

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        await _submit(
            tools,
            {
                "symbol": "US.NVDA",
                "stance": "TARGET",
                "target_weight": 0.10,
                "urgency": "IMMEDIATE",
                "stop_price": 135.0,
                "confidence": 0.8,
                "thesis": "Breakout.",
                "invalidation": "Below 135.",
                "reason": "Open position.",
            },
        )
        return AgentRun(num_turns=1, credits=0.02)

    broker, store, core = _make_core(tmp_path, clock, runner)
    await core.startup()
    store.record_session_event("portfolio_review_open", clock.now)

    fail_place_once = True
    orig_place = broker.place_limit_order

    async def flaky_place(request: OrderRequest) -> str:
        nonlocal fail_place_once
        if fail_place_once:
            fail_place_once = False
            raise BrokerTransportError("transient submit error")
        return await orig_place(request)

    broker.place_limit_order = flaky_place  # type: ignore[method-assign]

    run_task = asyncio.create_task(core.run(stop))
    try:
        store.add_trigger(
            PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now)
        )
        for _ in range(40):
            if store.orders(open_only=True):
                break
            await asyncio.sleep(0.02)
        assert len(store.orders(open_only=True)) == 1
    finally:
        stop.set()
        await asyncio.wait_for(run_task, timeout=2.0)


async def test_partial_omission_in_portfolio_review_logged_while_applying_submitted(
    tmp_path: Path,
) -> None:
    clock = Clock(T_OPEN_1012)

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        # Submit only for US.NVDA and omit US.AAPL.
        await _submit(
            tools,
            {
                "symbol": "US.NVDA",
                "stance": "KEEP",
                "stop_price": 136.0,
                "confidence": 0.8,
                "thesis": "Updated NVDA.",
                "invalidation": "Below 136.",
                "reason": "Tighten stop.",
            },
        )
        return AgentRun(num_turns=1, credits=0.03)

    broker, store, core = _make_core(tmp_path, clock, runner, watchlist=("US.NVDA", "US.AAPL"))
    b1 = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=140.0, ref="s1")
    )
    b2 = await broker.place_limit_order(
        OrderRequest(symbol="US.AAPL", side=OrderSide.BUY, qty=100, limit_price=200.0, ref="s2")
    )
    broker.fill(b1, 100, 140.0)
    broker.fill(b2, 100, 200.0)
    broker.set_quote(_quote("US.AAPL", 200.0, clock.now))
    await core.startup()

    store.add_trigger(PendingTrigger(type=TriggerType.PORTFOLIO_REVIEW, ts=clock.now))
    assert await core.scheduler.step_once() is True

    nvda_plan = store.plan("US.NVDA")
    assert nvda_plan is not None and nvda_plan.stop_price == 136.0
    runs = store.agent_runs()
    assert runs[0].accepted_count == 1
    assert "no submit_plan call for US.AAPL" in runs[0].rejected_errors


async def test_continuous_preclose_gate_cancels_targets_and_flattens_late_fill(
    tmp_path: Path,
) -> None:
    clock = Clock(datetime(2026, 11, 16, 20, 46, tzinfo=UTC))  # 15:46 ET

    async def noop_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        return AgentRun()

    broker, store, core = _make_core(tmp_path, clock, noop_runner, watchlist=("US.NVDA", "US.AAPL"))
    await core.startup()
    # Suppose 15:45 review already ran earlier, and now a non-overnight TARGET on AAPL and a
    # late unapproved holding on NVDA appear at 15:50 ET.
    store.record_session_event("portfolio_review_pre_close", clock.now)
    store.save_plan(
        PlanUpdate(
            symbol="US.AAPL",
            stance=PlanStance.TARGET,
            target_weight=0.10,
            stop_price=195.0,
            hold_overnight=False,
            confidence=0.8,
            thesis="Intraday target.",
            invalidation="Below 195.",
            reason="Target.",
        ),
        approved_weight=0.10,
        updated_at=clock.now,
    )
    buy_id = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=141.0, ref="late")
    )
    broker.fill(buy_id, 100, 141.0)

    clock.now = datetime(2026, 11, 16, 20, 50, tzinfo=UTC)  # 15:50 ET
    await core.step()

    aapl_plan = store.plan("US.AAPL")
    nvda_plan = store.plan("US.NVDA")
    assert aapl_plan is not None and aapl_plan.stance is PlanStance.EXIT
    assert nvda_plan is not None and nvda_plan.stance is PlanStance.EXIT
    assert [(o.symbol, o.side, o.qty) for o in store.orders(open_only=True)] == [
        ("US.NVDA", OrderSide.SELL, 100)
    ]


async def test_lane1_orders_exits_and_trims_before_adds_and_rejects_late_non_overnight(
    tmp_path: Path,
) -> None:
    clock = Clock(T_OPEN_1012)

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        if "PORTFOLIO_REVIEW" in prompt:
            # Submit add FIRST (would fail gross cap=0.25 unless EXIT+trim apply first!).
            await _submit(
                tools,
                {
                    "symbol": "US.META",
                    "stance": "TARGET",
                    "target_weight": 0.15,
                    "urgency": "IMMEDIATE",
                    "stop_price": 480.0,
                    "confidence": 0.85,
                    "thesis": "Add leader.",
                    "invalidation": "Below 480.",
                    "reason": "Reallocate freed cash.",
                },
            )
            await _submit(
                tools,
                {
                    "symbol": "US.NVDA",
                    "stance": "KEEP",
                    "stop_price": 135.0,
                    "confidence": 0.8,
                    "thesis": "Keep NVDA.",
                    "invalidation": "Below 135.",
                    "reason": "Keep core.",
                },
            )
            await _submit(
                tools,
                {
                    "symbol": "US.AAPL",
                    "stance": "TARGET",
                    "target_weight": 0.05,
                    "urgency": "NORMAL",
                    "stop_price": 195.0,
                    "confidence": 0.7,
                    "thesis": "Trim AAPL in half.",
                    "invalidation": "Below 195.",
                    "reason": "Trim AAPL.",
                },
            )
            await _submit(
                tools,
                {
                    "symbol": "US.MSFT",
                    "stance": "EXIT",
                    "urgency": "IMMEDIATE",
                    "confidence": 0.9,
                    "thesis": "Exit MSFT.",
                    "invalidation": "Weak.",
                    "reason": "Free capital.",
                },
            )
        else:
            # Lane 2 pre-close non-overnight TARGET gets rejected cleanly.
            await _submit(
                tools,
                {
                    "symbol": "US.NVDA",
                    "stance": "TARGET",
                    "target_weight": 0.12,
                    "urgency": "NORMAL",
                    "stop_price": 135.0,
                    "hold_overnight": False,
                    "confidence": 0.8,
                    "thesis": "Late add.",
                    "invalidation": "Below 135.",
                    "reason": "Add.",
                },
            )
        return AgentRun(num_turns=1, credits=0.04)

    broker, store, core = _make_core(
        tmp_path,
        clock,
        runner,
        watchlist=("US.NVDA", "US.AAPL", "US.MSFT", "US.META"),
        risk_config=RiskConfig(max_symbol_weight=0.15, max_gross_exposure=0.30),
    )
    for sym, price in (
        ("US.NVDA", 100.0),
        ("US.AAPL", 200.0),
        ("US.MSFT", 400.0),
        ("US.META", 500.0),
    ):
        broker.set_quote(_quote(sym, price, clock.now))
    # Seed 5% NVDA (50k) and 10% AAPL (100k), plus pending 10% MSFT and 5% META (total 30% = cap).
    for sym, qty, price, ref in (
        ("US.NVDA", 500, 100.0, "s1"),
        ("US.AAPL", 500, 200.0, "s2"),
    ):
        oid = await broker.place_limit_order(
            OrderRequest(symbol=sym, side=OrderSide.BUY, qty=qty, limit_price=price, ref=ref)
        )
        broker.fill(oid, qty, price)
    await core.startup()
    store.save_plan(
        PlanUpdate(
            symbol="US.MSFT",
            stance=PlanStance.TARGET,
            target_weight=0.10,
            stop_price=385.0,
            confidence=0.7,
            thesis="Pending MSFT.",
            invalidation="Below 385.",
            reason="Seed.",
        ),
        approved_weight=0.10,
        updated_at=clock.now - timedelta(minutes=25),
    )
    # Mark META active with 0 shares so Lane 1 includes META alongside held/active symbols.
    store.save_plan(
        PlanUpdate(
            symbol="US.META",
            stance=PlanStance.TARGET,
            target_weight=0.05,
            stop_price=480.0,
            confidence=0.7,
            thesis="Seed META.",
            invalidation="Below 480.",
            reason="Seed.",
        ),
        approved_weight=0.05,
        updated_at=clock.now - timedelta(minutes=25),
    )
    clock.now += timedelta(minutes=25)
    store.add_trigger(PendingTrigger(type=TriggerType.PORTFOLIO_REVIEW, ts=clock.now))
    assert await core.scheduler.step_once() is True

    meta_plan = store.plan("US.META")
    msft_plan = store.plan("US.MSFT")
    aapl_plan = store.plan("US.AAPL")
    assert msft_plan is not None and msft_plan.stance is PlanStance.EXIT
    assert aapl_plan is not None and aapl_plan.approved_weight == pytest.approx(0.05)
    assert meta_plan is not None and meta_plan.approved_weight == pytest.approx(0.15)

    # Pre-close Lane 2 non-overnight TARGET is rejected.
    clock.now = datetime(2026, 11, 16, 20, 46, tzinfo=UTC)
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))
    assert await core.scheduler.step_once() is True
    assert any(
        "requires hold_overnight=True" in err for err in store.agent_runs()[0].rejected_errors
    )


async def test_lane1_apply_order_sequence_via_plan_ids(tmp_path: Path) -> None:
    # Verify EXIT -> KEEP -> trim TARGET -> equal/add/flat TARGET evaluation order on Lane 1.
    clock = Clock(T_OPEN_1012)

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        # Submit adds/equal first, then trim, then KEEP, then EXIT.
        for payload in (
            {
                "symbol": "US.TSLA",
                "stance": "TARGET",
                "target_weight": 0.03,
                "stop_price": 240.0,
                "confidence": 0.8,
                "thesis": "Flat add.",
                "invalidation": "Below 240.",
                "reason": "Add TSLA.",
            },
            {
                "symbol": "US.AMZN",
                "stance": "TARGET",
                "target_weight": 0.10,  # equal to current 10% -> no-trade rejected (bucket 3)
                "stop_price": 190.0,
                "confidence": 0.8,
                "thesis": "Equal weight.",
                "invalidation": "Below 190.",
                "reason": "Reassert AMZN.",
            },
            {
                "symbol": "US.AAPL",
                "stance": "TARGET",
                "target_weight": 0.05,  # trim from 10% (bucket 2)
                "stop_price": 195.0,
                "confidence": 0.8,
                "thesis": "Trim.",
                "invalidation": "Below 195.",
                "reason": "Trim AAPL.",
            },
            {
                "symbol": "US.NVDA",
                "stance": "KEEP",  # bucket 1
                "stop_price": 95.0,
                "confidence": 0.8,
                "thesis": "Keep.",
                "invalidation": "Below 95.",
                "reason": "Keep NVDA.",
            },
            {
                "symbol": "US.MSFT",
                "stance": "EXIT",  # bucket 0
                "confidence": 0.9,
                "thesis": "Exit.",
                "invalidation": "Weak.",
                "reason": "Exit MSFT.",
            },
        ):
            await _submit(tools, payload)
        return AgentRun(num_turns=1, credits=0.04)

    broker, store, core = _make_core(
        tmp_path,
        clock,
        runner,
        watchlist=("US.NVDA", "US.AAPL", "US.AMZN", "US.MSFT", "US.TSLA"),
        risk_config=RiskConfig(
            max_symbol_weight=0.15, max_gross_exposure=0.40, no_trade_band_weight=0.01
        ),
    )
    for sym, price in (
        ("US.NVDA", 100.0),
        ("US.AAPL", 200.0),
        ("US.AMZN", 200.0),
        ("US.MSFT", 400.0),
        ("US.TSLA", 250.0),
    ):
        broker.set_quote(_quote(sym, price, clock.now))
    for sym, qty, price, ref in (
        ("US.NVDA", 500, 100.0, "b1"),
        ("US.AAPL", 500, 200.0, "b2"),
        ("US.AMZN", 500, 200.0, "b3"),
    ):
        oid = await broker.place_limit_order(
            OrderRequest(symbol=sym, side=OrderSide.BUY, qty=qty, limit_price=price, ref=ref)
        )
        broker.fill(oid, qty, price)
    await core.startup()
    store.save_plan(
        PlanUpdate(
            symbol="US.MSFT",
            stance=PlanStance.TARGET,
            target_weight=0.10,
            stop_price=385.0,
            confidence=0.7,
            thesis="Seed MSFT.",
            invalidation="Below 385.",
            reason="Seed.",
        ),
        approved_weight=0.10,
        updated_at=clock.now - timedelta(minutes=25),
    )
    clock.now += timedelta(minutes=25)
    store.add_trigger(PendingTrigger(type=TriggerType.PORTFOLIO_REVIEW, ts=clock.now))
    assert await core.scheduler.step_once() is True

    # Newest 5 plans in history were applied oldest->newest: MSFT, NVDA, AAPL, TSLA, AMZN.
    applied_order = [p.symbol for p in reversed(store.plan_history(limit=5))]
    assert applied_order == ["US.MSFT", "US.NVDA", "US.AAPL", "US.TSLA", "US.AMZN"]


async def test_overnight_gate_edge_cases_preserve_valid_targets_and_flat_keeps(
    tmp_path: Path,
) -> None:
    clock = Clock(datetime(2026, 11, 16, 20, 50, tzinfo=UTC))

    async def noop_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        return AgentRun()

    broker, store, core = _make_core(
        tmp_path,
        clock,
        noop_runner,
        watchlist=("US.NVDA", "US.META", "US.TSLA", "US.AMZN", "US.MSFT"),
    )
    for sym, price in (
        ("US.META", 490.0),
        ("US.TSLA", 250.0),
        ("US.AMZN", 200.0),
        ("US.MSFT", 400.0),
    ):
        broker.set_quote(_quote(sym, price, clock.now))
    # Held NVDA (valid overnight), META (hold=False), TSLA (stop=None), AMZN (stop==last).
    for sym, qty, price, ref in (
        ("US.NVDA", 100, 141.0, "h1"),
        ("US.META", 100, 490.0, "h2"),
        ("US.TSLA", 100, 250.0, "h3"),
        ("US.AMZN", 100, 200.0, "h4"),
    ):
        oid = await broker.place_limit_order(
            OrderRequest(symbol=sym, side=OrderSide.BUY, qty=qty, limit_price=price, ref=ref)
        )
        broker.fill(oid, qty, price)
    await core.startup()

    store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.TARGET,
            target_weight=0.10,
            stop_price=135.0,
            hold_overnight=True,
            confidence=0.9,
            thesis="Valid overnight target.",
            invalidation="Below 135.",
            reason="Keep overnight.",
        ),
        approved_weight=0.10,
        updated_at=clock.now,
    )
    store.save_plan(
        PlanUpdate(
            symbol="US.META",
            stance=PlanStance.KEEP,
            stop_price=480.0,
            hold_overnight=False,
            confidence=0.8,
            thesis="Intraday only.",
            invalidation="Below 480.",
            reason="Keep.",
        ),
        approved_weight=None,
        updated_at=clock.now,
    )
    store.save_plan(
        PlanUpdate(
            symbol="US.TSLA",
            stance=PlanStance.KEEP,
            stop_price=None,
            hold_overnight=True,
            confidence=0.8,
            thesis="Missing stop.",
            invalidation="None.",
            reason="Keep.",
        ),
        approved_weight=None,
        updated_at=clock.now,
    )
    store.save_plan(
        PlanUpdate(
            symbol="US.AMZN",
            stance=PlanStance.KEEP,
            stop_price=200.0,
            hold_overnight=True,
            confidence=0.8,
            thesis="Stop touched.",
            invalidation="Below 200.",
            reason="Keep.",
        ),
        approved_weight=None,
        updated_at=clock.now,
    )
    store.save_plan(
        PlanUpdate(
            symbol="US.MSFT",
            stance=PlanStance.KEEP,
            stop_price=385.0,
            hold_overnight=False,
            confidence=0.7,
            thesis="Flat watchlist KEEP.",
            invalidation="Below 385.",
            reason="Flat keep.",
        ),
        approved_weight=None,
        updated_at=clock.now,
    )

    flattened = await core.scheduler.enforce_overnight_gate(at=clock.now)

    assert sorted(flattened) == ["US.AMZN", "US.META", "US.TSLA"]
    nvda_p = store.plan("US.NVDA")
    msft_p = store.plan("US.MSFT")
    assert nvda_p is not None and nvda_p.stance is PlanStance.TARGET and nvda_p.hold_overnight
    assert msft_p is not None and msft_p.stance is PlanStance.KEEP


async def test_scheduler_renders_full_session_indicators_and_daily_returns_from_startup(
    tmp_path: Path,
) -> None:
    open_bar = datetime(2026, 11, 16, 14, 45, tzinfo=UTC)  # 09:45 ET
    late_afternoon = datetime(2026, 11, 16, 20, 30, tzinfo=UTC)  # 15:30 ET
    clock = Clock(late_afternoon)
    prompts: list[str] = []

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        prompts.append(prompt)
        await _submit(
            tools,
            {
                "symbol": "US.NVDA",
                "stance": "KEEP",
                "confidence": 0.7,
                "thesis": "Watching.",
                "invalidation": "Below 135.",
                "reason": "Checked indicators.",
            },
        )
        return AgentRun(num_turns=1, credits=0.02)

    broker, store, core = _make_core(tmp_path, clock, runner, watchlist=("US.NVDA",))
    m15_bars = [
        Bar(
            symbol="US.NVDA",
            interval=BarInterval.M15,
            end=open_bar + timedelta(minutes=15 * i),
            open=138.0 + i * 0.1,
            high=145.0 if i == 0 else 142.0,
            low=136.0 if i == 0 else 139.0,
            close=141.0,
            volume=200_000 if i == 0 else 20_000,
        )
        for i in range(24)  # 09:45 ET through 15:30 ET
    ]
    daily_bars = [
        Bar(
            symbol="US.NVDA",
            interval=BarInterval.DAY,
            end=late_afternoon - timedelta(days=65 - i),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0 if i < 60 else 120.0,
            volume=1_000_000,
        )
        for i in range(65)
    ]
    broker.set_bars("US.NVDA", BarInterval.M15, m15_bars)
    broker.set_bars("US.NVDA", BarInterval.DAY, daily_bars)

    await core.startup()
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))
    assert await core.scheduler.step_once() is True

    prompt = prompts[0]
    assert "ORB 136.00-145.00" in prompt
    assert "20d +20.00%, 60d +20.00%" in prompt
    assert "Last 16 15m bars" in prompt
    assert "Mon 16 Nov 09:45 ET" not in prompt


class _DailyBarTestBroker(FakeBroker):
    def __init__(self, clock: Clock) -> None:
        super().__init__(clock=clock)
        self.day_error: Exception | None = None

    async def get_bars(self, symbol: str, interval: BarInterval, count: int) -> list[Bar]:
        if interval is BarInterval.DAY and self.day_error is not None:
            raise self.day_error
        return await super().get_bars(symbol, interval, count)


async def test_lazy_daily_backfill_caches_mid_session_symbol_and_handles_errors(
    tmp_path: Path,
) -> None:
    clock = Clock(T_OPEN_1012)
    prompts: list[str] = []

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        prompts.append(prompt)
        await _submit(
            tools,
            {
                "symbol": "US.AMD",
                "stance": "KEEP",
                "confidence": 0.65,
                "thesis": "Added mid-session.",
                "invalidation": "Below 150.",
                "reason": "Evaluated.",
            },
        )
        return AgentRun(num_turns=1, credits=0.02)

    broker = _DailyBarTestBroker(clock=clock)
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    broker.set_quote(_quote("US.AMD", 160.0, clock.now))
    store = StateStore(tmp_path / "drover.db")
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0, bar_delay_s=5.0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    core = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=ingestor,
        decision_runner=runner,
        trigger_config=TriggerConfig(cooldown_s=0.0),
        clock=clock,
    )
    await core.startup()

    # Screen promotes US.AMD mid-session; transport error during daily fetch must not abort eval.
    ingestor.set_watchlist(("US.NVDA", "US.AMD"))
    amd_daily = [
        Bar(
            symbol="US.AMD",
            interval=BarInterval.DAY,
            end=clock.now - timedelta(days=65 - i),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0 if i < 60 else 115.0,
            volume=800_000,
        )
        for i in range(65)
    ]
    broker.set_bars("US.AMD", BarInterval.DAY, amd_daily)
    broker.day_error = BrokerTransportError("temporary kline timeout")
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.AMD", ts=clock.now))
    assert await core.scheduler.step_once() is True
    assert "20d " not in prompts[-1]
    assert store.bars("US.AMD", BarInterval.DAY, 65) == []

    # Recovery caches AMD daily bars into StateStore and populates 20d/60d indicators.
    broker.day_error = None
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.AMD", ts=clock.now))
    assert await core.scheduler.step_once() is True
    assert "20d +15.00%, 60d +15.00%" in prompts[-1]
    assert len(store.bars("US.AMD", BarInterval.DAY, 65)) == 65

    # Auth failure must propagate rather than being swallowed.
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.META", ts=clock.now))
    ingestor.set_watchlist(("US.NVDA", "US.AMD", "US.META"))
    broker.set_quote(_quote("US.META", 500.0, clock.now))
    broker.day_error = BrokerAuthError("expired oauth token")
    with pytest.raises(BrokerAuthError):
        await core.scheduler.step_once()


async def test_execution_lock_serializes_apply_with_lane0_stop_exit(tmp_path: Path) -> None:
    """_apply_updates waits for execution_lock so a stale TARGET never overwrites a Lane 0 EXIT."""
    clock = Clock(T_OPEN_1012)
    agent_entered = asyncio.Event()
    agent_release = asyncio.Event()

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        agent_entered.set()
        await agent_release.wait()
        await _submit(
            tools,
            {
                "symbol": "US.NVDA",
                "stance": "TARGET",
                "target_weight": 0.12,
                "urgency": "IMMEDIATE",
                "stop_price": 136.0,
                "confidence": 0.8,
                "thesis": "Add above 141.",
                "invalidation": "Below 136.",
                "reason": "Stale target.",
            },
        )
        return AgentRun(num_turns=1, credits=0.02)

    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    oid = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=500, limit_price=141.0, ref="seed")
    )
    broker.fill(oid, 500, 141.0)
    store = StateStore(tmp_path / "lock.db")
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    await ingestor.rebuild()

    risk = RiskEngine(store, DEFAULT_RISK_CONFIG)
    risk.update_risk_mode(at=clock.now)
    executor = OrderExecutor(broker, store, DEFAULT_RISK_CONFIG)
    lane0 = Lane0Runner(store, risk, executor)
    lock = asyncio.Lock()
    scheduler = ThreeLaneScheduler(
        store,
        broker,
        risk,
        executor,
        runner,
        ingestor.tradable_symbols,
        ingestor.regime_symbols,
        clock=clock,
        execution_lock=lock,
    )

    seed_eval = risk.evaluate_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.TARGET,
            target_weight=0.10,
            stop_price=135.0,
            confidence=0.8,
            thesis="Initial.",
            invalidation="Below 135.",
            reason="Seed.",
        ),
        tradable_symbols=("US.NVDA",),
        at=clock.now,
    )
    assert seed_eval.plan is not None
    clock.now += timedelta(minutes=25)
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))

    step_task = asyncio.create_task(scheduler.step_once())
    await agent_entered.wait()

    # Hold the execution lock before releasing the decision runner; step_task must block on the lock
    # until Lane 0 writes its stop EXIT and releases it, then reject the stale TARGET.
    async with lock:
        agent_release.set()
        for _ in range(5):
            await asyncio.sleep(0)
        assert not step_task.done()

        crash = _quote("US.NVDA", 130.0, clock.now)
        broker.set_quote(crash)
        store.upsert_quotes([crash])
        outcome = await lane0.on_tick(TickUpdate(at=clock.now, quotes=(crash,)), market_open=True)
        assert outcome.stop_exits == ("US.NVDA",)

    assert await step_task is True
    active = store.plan("US.NVDA")
    assert active is not None and active.stance is PlanStance.EXIT
    assert any(
        "superseded by Lane 0" in err for err in store.agent_runs(limit=1)[0].rejected_errors
    )


async def test_runner_failures_back_off_preserve_triggers_and_preclose_gate(tmp_path: Path) -> None:
    """Runner errors record audit rows, back off retries, and keep pre-close exits active."""
    clock = Clock(datetime(2026, 11, 16, 20, 46, tzinfo=UTC))  # 15:46 ET
    attempts = 0

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise RuntimeError(f"sdk failure #{attempts}")
        for call_sym in ("US.NVDA",):
            await _submit(
                tools,
                {
                    "symbol": call_sym,
                    "stance": "EXIT",
                    "urgency": "IMMEDIATE",
                    "confidence": 0.9,
                    "thesis": "Flatten.",
                    "invalidation": "None.",
                    "reason": "Recovered review.",
                },
            )
        return AgentRun(num_turns=1, credits=0.02)

    broker, store, core = _make_core(tmp_path, clock, runner, watchlist=("US.NVDA",))
    oid = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=141.0, ref="seed")
    )
    broker.fill(oid, 100, 141.0)
    await core.startup()
    store.consume_triggers(
        [t.trigger_id for t in store.pending_triggers() if t.trigger_id is not None]
    )
    # Save non-overnight TARGET plan so 15:46 ET review/gate needs to flatten NVDA.
    store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.TARGET,
            target_weight=0.05,
            stop_price=135.0,
            hold_overnight=False,
            confidence=0.8,
            thesis="Day trade.",
            invalidation="Below 135.",
            reason="Entry.",
        ),
        approved_weight=0.05,
        updated_at=clock.now - timedelta(minutes=25),
    )
    # Run step() in 15:46 ET pre-close window: PORTFOLIO_REVIEW:pre_close fails, backs off 5s,
    # leaves trigger pending, AND enforces overnight gate immediately without waiting for LLM.
    await core.step()
    assert attempts == 1
    assert core.scheduler.in_retry_backoff(clock.now) is True
    assert core.scheduler.next_ready_in(clock.now) == pytest.approx(5.0)
    assert len(store.pending_triggers()) == 1
    runs = store.agent_runs(limit=5)
    assert runs[0].lane == 1
    assert runs[0].accepted_count == 0
    assert "RuntimeError: sdk failure #1" in runs[0].rejected_errors[0]
    active = store.plan("US.NVDA")
    assert active is not None and active.stance is PlanStance.EXIT

    # During backoff, continuous overnight gate via step() still flattens any newly unapproved plan
    # even while PORTFOLIO_REVIEW remains queued and backed off, without calling runner.
    store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.TARGET,
            target_weight=0.05,
            stop_price=135.0,
            hold_overnight=False,
            confidence=0.8,
            thesis="Day trade.",
            invalidation="Below 135.",
            reason="Re-seed during backoff.",
        ),
        approved_weight=0.05,
        updated_at=clock.now,
    )
    clock.now += timedelta(seconds=3)
    await core.step()
    assert attempts == 1
    rechecked = store.plan("US.NVDA")
    assert rechecked is not None and rechecked.stance is PlanStance.EXIT

    # At +5s total, retry runs and doubles exponential backoff to 10s.
    clock.now += timedelta(seconds=2)
    assert core.scheduler.in_retry_backoff(clock.now) is False
    assert await core.scheduler.step_once() is False
    assert attempts == 2
    assert core.scheduler.next_ready_in(clock.now) == pytest.approx(10.0)
    assert len(store.pending_triggers()) == 1

    # At +10s, retry succeeds, resets failure streak, and consumes the trigger.
    clock.now += timedelta(seconds=10)
    assert await core.scheduler.step_once() is True
    assert attempts == 3
    assert core.scheduler.in_retry_backoff(clock.now) is False
    assert store.pending_triggers() == []

    # After a successful recovery, a subsequent Lane 2 failure resets backoff to 5s (not 20s)
    # and _process_lane2 respects retry backoff while leaving triggers pending.
    attempts = 0
    store.add_trigger(
        PendingTrigger(
            type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now + timedelta(seconds=50)
        )
    )
    clock.now += timedelta(seconds=50)
    assert await core.scheduler.step_once() is False
    assert attempts == 1
    assert core.scheduler.next_ready_in(clock.now) == pytest.approx(5.0)
    lane2_runs = store.agent_runs(limit=1)
    assert lane2_runs[0].lane == 2 and lane2_runs[0].accepted_count == 0
    assert await core.scheduler.step_once() is False
    assert attempts == 1

    # Complete attempt 2 (failure -> 10s backoff) and attempt 3 (success), then check cooldown math.
    clock.now += timedelta(seconds=5)
    assert await core.scheduler.step_once() is False
    assert attempts == 2
    clock.now += timedelta(seconds=10)
    assert await core.scheduler.step_once() is True
    assert attempts == 3
    assert store.pending_triggers() == []

    # Triggering again 12s after Lane 2 eval yields 45 - 12 = 33s exact remaining cooldown.
    clock.now += timedelta(seconds=12)
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))
    assert core.scheduler.next_ready_in(clock.now) == pytest.approx(33.0)


async def test_core_run_contains_runner_error_while_lane0_keeps_running(tmp_path: Path) -> None:
    """DroverCore.run keeps Lane 0 alive on runner crashes and propagates BrokerAuthError."""
    clock = Clock(T_OPEN_1012)
    stop = asyncio.Event()
    calls = 0

    class SteppingQuoteBroker(FakeBroker):
        def __init__(self) -> None:
            super().__init__(cash=1_000_000.0, clock=clock)
            self.ticks = 0

        async def get_quotes(self, symbols: Sequence[str]) -> list[Quote]:
            self.ticks += 1
            if self.ticks >= 2:
                crash = _quote("US.NVDA", 130.0, clock.now)
                self.set_quote(crash)
            return await super().get_quotes(symbols)

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient qodercli crash")
        for line in prompt.splitlines():
            if line.startswith("=== "):
                sym = line.removeprefix("=== ").removesuffix(" ===")
                await _submit(
                    tools,
                    {
                        "symbol": sym,
                        "stance": "EXIT",
                        "urgency": "IMMEDIATE",
                        "confidence": 0.9,
                        "thesis": "Stop triggered.",
                        "invalidation": "Stop hit.",
                        "reason": "Ack.",
                    },
                )
        stop.set()
        return AgentRun(num_turns=1, credits=0.02)

    broker = SteppingQuoteBroker()
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    oid = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=141.0, ref="seed")
    )
    broker.fill(oid, 100, 141.0)
    store = StateStore(tmp_path / "run_contain.db")
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0, bar_delay_s=5.0),
        regime_symbols=("US.SPY",),
    )
    risk = RiskEngine(store, DEFAULT_RISK_CONFIG)
    executor = OrderExecutor(broker, store, DEFAULT_RISK_CONFIG)
    execution_lock = asyncio.Lock()
    scheduler = ThreeLaneScheduler(
        store,
        broker,
        risk,
        executor,
        runner,
        ingestor.tradable_symbols,
        ingestor.regime_symbols,
        cooldown_s=0.0,
        execution_lock=execution_lock,
        retry_backoff_s=0.02,
        max_retry_backoff_s=0.1,
    )
    core = DroverCore(
        store=store,
        broker=broker,
        ingestor=ingestor,
        risk=risk,
        executor=executor,
        lane0=Lane0Runner(store, risk, executor),
        detector=TriggerDetector(store, broker, DEFAULT_TRIGGER_CONFIG),
        scheduler=scheduler,
        execution_lock=execution_lock,
    )
    await core.startup()
    risk.evaluate_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.TARGET,
            target_weight=0.05,
            stop_price=135.0,
            confidence=0.8,
            thesis="Held.",
            invalidation="Below 135.",
            reason="Seed.",
        ),
        tradable_symbols=("US.NVDA",),
        at=datetime.now(UTC),
    )
    store.add_trigger(
        PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=T_OPEN_1012)
    )

    await asyncio.wait_for(core.run(stop), timeout=5.0)
    runtime = store.dashboard_state().runtime
    assert runtime is not None and runtime.status == "stopped"
    assert calls >= 2
    active = store.plan("US.NVDA")
    assert active is not None and active.stance is PlanStance.EXIT
    assert store.pending_triggers() == []

    # BrokerAuthError inside decision_runner still propagates and forces HALTED.
    async def auth_fail_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        raise BrokerAuthError("invalid token")

    stop2 = asyncio.Event()
    scheduler2 = ThreeLaneScheduler(
        store,
        broker,
        risk,
        executor,
        auth_fail_runner,
        ingestor.tradable_symbols,
        ingestor.regime_symbols,
        cooldown_s=0.0,
        execution_lock=execution_lock,
    )
    core2 = DroverCore(
        store=store,
        broker=broker,
        ingestor=ingestor,
        risk=risk,
        executor=executor,
        lane0=Lane0Runner(store, risk, executor),
        detector=TriggerDetector(store, broker, DEFAULT_TRIGGER_CONFIG),
        scheduler=scheduler2,
        execution_lock=execution_lock,
    )
    store.add_trigger(
        PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=T_OPEN_1012)
    )
    with pytest.raises(BrokerAuthError):
        await asyncio.wait_for(core2.run(stop2), timeout=5.0)
    runtime = store.dashboard_state().runtime
    assert runtime is not None and runtime.status == "failed"
    risk_after = store.risk_state()
    assert risk_after is not None and risk_after.mode is PortfolioRiskMode.HALTED


async def test_account_poll_serializes_with_executor_reconciliation(tmp_path: Path) -> None:
    """Ingestor.poll_account shares execution_lock with OrderExecutor reconciliation."""
    clock = Clock(T_OPEN_1012)

    class PausingCashBroker(FakeBroker):
        def __init__(self) -> None:
            super().__init__(cash=1_000_000.0, clock=clock)
            self.pause_entered: asyncio.Event | None = None
            self.pause_release: asyncio.Event | None = None
            self.fill_on_cancel_order_id: str | None = None

        async def cancel_order(self, order_id: str) -> None:
            if order_id == self.fill_on_cancel_order_id:
                self.fill_on_cancel_order_id = None
                self.fill(order_id, 100, 141.0)
                raise BrokerApiError("sim_trade_cancel_order", 1, "order already filled")
            await super().cancel_order(order_id)

        async def get_cash(self) -> CashBalance:
            if self.pause_entered is not None and self.pause_release is not None:
                entered, release = self.pause_entered, self.pause_release
                self.pause_entered = None
                self.pause_release = None
                entered.set()
                await release.wait()
            return await super().get_cash()

    async def noop_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        return AgentRun()

    broker = PausingCashBroker()
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    store = StateStore(tmp_path / "sync_lock.db")
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0, daily_backfill_bars=0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    core = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=ingestor,
        decision_runner=noop_runner,
        clock=clock,
    )
    await core.startup()

    # Seed a plan and resting BUY order that fills when cancelled during converge().
    order_id = await broker.place_limit_order(
        OrderRequest(
            symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=141.0, ref="plan-9:1"
        )
    )
    await ingestor.poll_account()
    store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.KEEP,
            stop_price=135.0,
            confidence=0.8,
            thesis="Switch to KEEP.",
            invalidation="Below 135.",
            reason="Cancel stale buy.",
        ),
        approved_weight=None,
        updated_at=clock.now,
    )

    # Direction A: executor reconciliation holds execution_lock paused in get_cash(); concurrent
    # poll_account() must wait for execution_lock rather than reading/writing stale state.
    conv_entered = asyncio.Event()
    conv_release = asyncio.Event()
    broker.fill_on_cancel_order_id = order_id
    broker.pause_entered = conv_entered
    broker.pause_release = conv_release

    conv_task = asyncio.create_task(core.scheduler.converge_if_market_open())
    await conv_entered.wait()

    poll_task = asyncio.create_task(ingestor.poll_account())
    for _ in range(5):
        await asyncio.sleep(0)
    assert not poll_task.done()

    conv_release.set()
    await conv_task
    await poll_task
    assert [(p.symbol, p.qty) for p in store.positions()] == [("US.NVDA", 100)]

    # Direction B: poll_account() holds execution_lock paused in get_cash(); concurrent
    # converge_if_market_open() must wait for execution_lock instead of interleaving.
    poll_entered = asyncio.Event()
    poll_release = asyncio.Event()
    broker.pause_entered = poll_entered
    broker.pause_release = poll_release

    poll_task2 = asyncio.create_task(ingestor.poll_account())
    await poll_entered.wait()

    conv_task2 = asyncio.create_task(core.scheduler.converge_if_market_open())
    for _ in range(5):
        await asyncio.sleep(0)
    assert not conv_task2.done()

    poll_release.set()
    await poll_task2
    await conv_task2


async def test_daily_bars_refresh_across_sessions_and_respect_holidays(tmp_path: Path) -> None:
    """_build_contexts refreshes DAY bars once a new session completes, with error fallback."""
    clock = Clock(T_OPEN_1012)  # Mon 2026-11-16 10:12 ET
    prompts: list[str] = []

    class DailySpyBroker(FakeBroker):
        def __init__(self) -> None:
            super().__init__(cash=1_000_000.0, clock=clock)
            self.day_fetches = 0
            self.day_error: Exception | None = None

        async def get_bars(self, symbol: str, interval: BarInterval, count: int) -> list[Bar]:
            if interval is BarInterval.DAY:
                self.day_fetches += 1
                if self.day_error is not None:
                    raise self.day_error
            return await super().get_bars(symbol, interval, count)

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        prompts.append(prompt)
        await _submit(
            tools,
            {
                "symbol": "US.NVDA",
                "stance": "KEEP",
                "confidence": 0.7,
                "thesis": "Monitor.",
                "invalidation": "Below 90.",
                "reason": "Evaluated.",
            },
        )
        return AgentRun(num_turns=1, credits=0.01)

    friday_close = datetime(2026, 11, 13, 21, 0, tzinfo=UTC)  # Fri 16:00 ET
    daily_through_fri = [
        Bar(
            symbol="US.NVDA",
            interval=BarInterval.DAY,
            end=friday_close - timedelta(days=64 - i),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0 if i < 60 else 110.0,
            volume=1_000_000,
        )
        for i in range(65)
    ]

    broker = DailySpyBroker()
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    broker.set_quote(_quote("US.NVDA", 110.0, clock.now))
    broker.set_bars("US.NVDA", BarInterval.DAY, daily_through_fri)
    store = StateStore(tmp_path / "daily_refresh.db")
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0, bar_delay_s=5.0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    core = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=ingestor,
        decision_runner=runner,
        trigger_config=TriggerConfig(cooldown_s=0.0),
        clock=clock,
    )
    await core.startup()
    fetches_after_startup = broker.day_fetches

    # Same Monday session: Friday 2026-11-13 bar is fresh -> zero extra DAY fetches.
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))
    assert await core.scheduler.step_once() is True
    assert broker.day_fetches == fetches_after_startup
    assert "20d +10.00%, 60d +10.00%" in prompts[-1]

    # Tuesday 2026-11-17 10:12 ET: Monday bar is expected; transient error preserves cached +10%.
    clock.now = datetime(2026, 11, 17, 15, 12, tzinfo=UTC)
    mon_close = datetime(2026, 11, 16, 21, 0, tzinfo=UTC)
    daily_through_mon = [
        *daily_through_fri[1:],
        Bar(
            symbol="US.NVDA",
            interval=BarInterval.DAY,
            end=mon_close,
            open=110.0,
            high=126.0,
            low=109.0,
            close=125.0,
            volume=1_500_000,
        ),
    ]
    broker.set_bars("US.NVDA", BarInterval.DAY, daily_through_mon)
    broker.day_error = BrokerTransportError("kline down")
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))
    assert await core.scheduler.step_once() is True
    assert "20d +10.00%, 60d +10.00%" in prompts[-1]

    # Error clears -> refreshes DAY bars cleanly into SQLite and updates 20d/60d returns to +25%.
    broker.day_error = None
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))
    assert await core.scheduler.step_once() is True
    assert "20d +25.00%, 60d +25.00%" in prompts[-1]
    assert broker.day_fetches == fetches_after_startup + 2

    # Subsequent Tuesday evaluation stays cached without extra broker DAY calls.
    clock.now += timedelta(minutes=30)
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))
    assert await core.scheduler.step_once() is True
    assert broker.day_fetches == fetches_after_startup + 2

    # When broker still lags after market close (16:05 ET), 5m cooldown prevents repeated DAY calls.
    clock.now = datetime(2026, 11, 17, 21, 5, tzinfo=UTC)
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))
    assert await core.scheduler.step_once() is True
    assert broker.day_fetches == fetches_after_startup + 3
    clock.now += timedelta(minutes=2)
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))
    assert await core.scheduler.step_once() is True
    assert broker.day_fetches == fetches_after_startup + 3

    # Holiday lookback: Friday 2026-11-27 10:00 ET treats Wednesday 2026-11-25 bars as fresh
    # (skipping Thanksgiving 2026-11-26).
    wed_close = datetime(2026, 11, 25, 21, 0, tzinfo=UTC)
    store.upsert_bars(
        [
            Bar(
                symbol="US.NVDA",
                interval=BarInterval.DAY,
                end=wed_close,
                open=125.0,
                high=130.0,
                low=124.0,
                close=128.0,
                volume=1_200_000,
            )
        ],
        now=wed_close,
    )
    clock.now = datetime(2026, 11, 27, 15, 0, tzinfo=UTC)
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))
    assert await core.scheduler.step_once() is True
    assert broker.day_fetches == fetches_after_startup + 3


async def test_session_close_retries_until_open_orders_confirm_terminal(tmp_path: Path) -> None:
    """session_close stays unrecorded and retries past 16:30 ET until open orders confirm closed."""
    clock = Clock(datetime(2026, 11, 16, 21, 1, tzinfo=UTC))  # 16:01 ET

    class RejectFirstCancelBroker(FakeBroker):
        def __init__(self) -> None:
            super().__init__(cash=1_000_000.0, clock=clock)
            self.cancel_attempts = 0

        async def cancel_order(self, order_id: str) -> None:
            self.cancel_attempts += 1
            if self.cancel_attempts == 1:
                raise BrokerApiError("sim_trade_cancel_order", 1, "cancel pending")
            await super().cancel_order(order_id)

    async def noop_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        return AgentRun()

    broker = RejectFirstCancelBroker()
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    store = StateStore(tmp_path / "close_retry.db")
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0, daily_backfill_bars=0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    core = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=ingestor,
        decision_runner=noop_runner,
        clock=clock,
    )
    await broker.place_limit_order(
        OrderRequest(
            symbol="US.NVDA", side=OrderSide.BUY, qty=10, limit_price=140.0, ref="plan-1:1"
        )
    )
    await core.startup()

    # First attempt at 16:01 ET fails cancel -> order remains SUBMITTED, session_close not recorded.
    await core.step()
    assert broker.cancel_attempts == 1
    assert len(store.orders(open_only=True)) == 1
    assert store.last_session_event("session_close") is None

    # Retry at 16:35 ET (past 16:30 ET) confirms cancel and records session_close once.
    clock.now = datetime(2026, 11, 16, 21, 35, tzinfo=UTC)
    await core.step()
    assert broker.cancel_attempts == 2
    assert store.orders(open_only=True) == []
    completed_at = clock.now
    assert store.last_session_event("session_close") == completed_at

    # Subsequent tick does not repeat session_close for the same session.
    clock.now += timedelta(minutes=1)
    await core.step()
    assert broker.cancel_attempts == 2
    assert store.last_session_event("session_close") == completed_at


async def test_startup_failure_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        return AgentRun()

    clock = Clock(T_OPEN_1012)
    broker, store, core = _make_core(tmp_path, clock, runner)

    async def failed_cash() -> CashBalance:
        raise BrokerTransportError("unavailable")

    monkeypatch.setattr(broker, "get_cash", failed_cash)
    with pytest.raises(BrokerTransportError):
        await core.startup()
    state = store.dashboard_state()
    assert state.runtime is not None
    assert state.runtime.status == "failed"
    assert state.runtime.started_at == clock.now
    assert state.heartbeat_at is None
    assert state.account_updated_at is None
