import asyncio
import hashlib
import sqlite3
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pytest
import qoder_agent_sdk
from qoder_agent_sdk import SdkMcpTool

from drover.agent.decision import SUBMIT_PLAN
from drover.agent.decision import SYSTEM_PROMPT as DECISION_SYSTEM_PROMPT
from drover.agent.runtime import AgentRole, AgentRun, ToolCall, drover_tool
from drover.agent.shortlist import SUBMIT_WATCHLIST
from drover.broker.base import BrokerApiError, BrokerAuthError, BrokerTransportError
from drover.broker.fake import FakeBroker
from drover.core.ingestion import IngestionConfig, Ingestor, TickUpdate
from drover.core.market_calendar import UnsupportedCalendarDateError
from drover.core.models import (
    AgentRunRecord,
    Bar,
    BarInterval,
    CashBalance,
    MarketSnapshot,
    NewsDigestItem,
    OrderRequest,
    OrderSide,
    PendingTrigger,
    PlanStance,
    PlanUpdate,
    PortfolioRiskMode,
    Quote,
    RiskStateSnapshot,
    RiskTransition,
    ScreenedStock,
    SectorMover,
    TriggerType,
    Urgency,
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
from drover.dashboard.snapshot import read_snapshot
from drover.execution.executor import OrderExecutor
from drover.execution.reflex import Lane0Runner
from drover.risk.config import DEFAULT_RISK_CONFIG, RiskConfig
from drover.risk.engine import RiskEngine
from drover.screener import ScreenerConfig

# Mon 16 Nov 2026 10:12:00 ET = 15:12:00 UTC (inside regular US session).
T_OPEN_1012 = datetime(2026, 11, 16, 15, 12, tzinfo=UTC)
# Mon 16 Nov 2026 09:00:00 ET = 14:00:00 UTC (pre-open).
T_PREOPEN = datetime(2026, 11, 16, 14, 0, tzinfo=UTC)


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class _RunningClock:
    """Starts at a fixed instant and advances with real elapsed time, so polls and retry
    backoffs still progress while the session time no longer depends on the wall clock."""

    def __init__(self, start: datetime) -> None:
        self._start = start
        self._began = time.monotonic()

    def __call__(self) -> datetime:
        return self._start + timedelta(seconds=time.monotonic() - self._began)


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


async def _poll_inputs(broker: FakeBroker, store: StateStore, clock: Clock) -> None:
    """Refresh quotes for every stored symbol and the account, as the live loop would."""
    symbols = sorted({q.symbol for q in store.quotes()})
    ingestor = Ingestor(broker, store, symbols, clock=clock, regime_symbols=())
    await ingestor.poll_quotes()
    await ingestor.poll_account()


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
    broker: FakeBroker | None = None,
) -> tuple[FakeBroker, StateStore, DroverCore]:
    """A core on `tmp_path/drover.db`; pass the previous `broker` to restart over the same state."""
    if broker is None:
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


@pytest.mark.parametrize(
    ("at", "regular", "entry"),
    [
        # Friday 27 Nov 2026 closes at 13:00 ET (18:00 UTC); the gate starts at 12:45 ET.
        (datetime(2026, 11, 27, 17, 44, tzinfo=UTC), True, True),
        (datetime(2026, 11, 27, 17, 45, tzinfo=UTC), True, False),
        (datetime(2026, 11, 27, 18, 0, tzinfo=UTC), False, False),
        (datetime(2026, 11, 27, 20, 50, tzinfo=UTC), False, False),
    ],
)
def test_early_close_session_windows(at: datetime, regular: bool, entry: bool) -> None:
    assert is_regular_session(at) is regular
    assert is_intraday_entry_window(at) is entry


async def test_early_close_gate_and_close(tmp_path: Path) -> None:
    """On an early-close day the overnight gate runs from 12:45 ET, and close housekeeping
    that a restart missed runs once on restart rather than waiting for 16:00 ET."""
    clock = Clock(datetime(2026, 11, 27, 17, 46, tzinfo=UTC))  # 12:46 ET
    prompts: list[str] = []

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        prompts.append(prompt)
        return AgentRun(num_turns=1)

    broker, store, core = _make_core(tmp_path, clock, runner)
    seed = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=141.0, ref="s1")
    )
    broker.fill(seed, 100, 141.0)
    await core.startup()

    await core.step()

    assert any("OVERNIGHT GATE (12:45 ET) (early close today)" in p for p in prompts)
    assert any("flatten automatically before 13:00 ET" in p for p in prompts)
    gate_exit = store.plan("US.NVDA")
    assert gate_exit is not None and gate_exit.stance is PlanStance.EXIT
    assert gate_exit.reason.startswith("12:45 ET overnight gate")

    # The core was down through 13:00 ET; a fresh core at 15:00 ET runs the close once.
    clock.now = datetime(2026, 11, 27, 20, 0, tzinfo=UTC)
    restarted = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=Ingestor(
            broker,
            store,
            ("US.NVDA",),
            IngestionConfig(quote_every_s=0.0, account_every_s=0.0, bar_delay_s=5.0),
            clock=clock,
            regime_symbols=("US.SPY",),
        ),
        decision_runner=runner,
        clock=clock,
    )
    await restarted.startup()
    await restarted.step()
    assert store.last_session_event("session_close") == clock.now
    assert store.orders(open_only=True) == []

    closed_at = clock.now
    clock.now = datetime(2026, 11, 27, 21, 1, tzinfo=UTC)  # 16:01 ET
    await restarted.step()
    assert store.last_session_event("session_close") == closed_at
    report = store.session_report(date(2026, 11, 27))
    assert report is not None and report.window_end == closed_at
    assert report.window_start == datetime(2026, 11, 27, 14, 30, tzinfo=UTC)  # the 09:30 open


@pytest.mark.parametrize(
    ("at", "bootstraps"),
    [
        (datetime(2026, 11, 27, 17, 40, tzinfo=UTC), True),  # 12:40 ET, before the 12:45 gate
        (datetime(2026, 11, 27, 17, 50, tzinfo=UTC), False),  # 12:50 ET, gate already open
    ],
)
async def test_early_close_bootstrap_window(tmp_path: Path, at: datetime, bootstraps: bool) -> None:
    clock = Clock(at)

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        return AgentRun()

    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    store = StateStore(tmp_path / "early_bootstrap.db")
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    core = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=ingestor,
        decision_runner=runner,
        clock=clock,
        enable_discovery=True,
    )

    await core.startup()

    screens = [t for t in store.pending_triggers() if t.type is TriggerType.SCREEN]
    assert bool(screens) is bootstraps


async def test_plan_traces_to_agent_run(tmp_path: Path) -> None:
    """A plan names the agent run that proposed it, and that run consumed its trigger."""
    clock = Clock(T_OPEN_1012)
    output_at = clock.now + timedelta(seconds=1, microseconds=123)
    final = PlanUpdate(
        symbol="US.NVDA",
        stance=PlanStance.TARGET,
        target_weight=0.25,
        urgency=Urgency.IMMEDIATE,
        stop_price=135.0,
        confidence=0.8,
        thesis="Breakout.",
        invalidation="Below 135.",
        reason="Enter.",
    )
    first = final.model_copy(update={"target_weight": 0.05, "reason": "Start small."})

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        await _submit(tools, first.model_dump(mode="json"))
        invalid = await _submit(tools, {**final.model_dump(mode="json"), "target_weight": 2.0})
        assert invalid["is_error"]
        await _submit(tools, final.model_dump(mode="json"))
        clock.now = output_at
        return AgentRun(num_turns=1, credits=0.03, duration_s=0.25)

    _, store, core = _make_core(tmp_path, clock, runner, watchlist=("US.AAPL", "US.NVDA"))
    await core.startup()
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))

    assert await core.scheduler.step_once() is True

    [run] = store.agent_runs()
    plan = store.plan("US.NVDA")
    assert plan is not None and plan.originating_run_id == run.run_id
    assert plan.adjustments == ("clamped weight 0.250 -> 0.150 (symbol cap)",)
    assert run.accepted_count == 1 and run.completed
    [rejected] = run.rejected_errors
    assert "target_weight" in rejected
    assert run.symbols == ("US.NVDA",)
    assert run.started_at == T_OPEN_1012
    turn = run.decision_turn
    assert turn is not None
    assert (turn.label, turn.outcome, turn.available_at) == ("SYMBOL_EVAL", "returned", output_at)
    assert turn.submissions == (first, final)
    assert store.pending_triggers() == []
    [order] = store.orders(open_only=True)
    assert order.ref == f"plan-{plan.plan_id}:1" and order.arrival_price == 141.0


@pytest.mark.parametrize("fails", [False, True])
async def test_run_records_agent_identity(tmp_path: Path, fails: bool) -> None:
    """Prompt and tool hashes are recorded even when the runner fails; the model only if it ran."""
    clock = Clock(T_OPEN_1012)

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        if fails:
            raise RuntimeError("agent unavailable")
        return AgentRun(num_turns=1, model="qwen3-max")

    _, store, core = _make_core(tmp_path, clock, runner)
    await core.startup()
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))

    await core.scheduler.step_once()

    [run] = store.agent_runs()
    assert run.model == (None if fails else "qwen3-max")
    assert run.system_prompt_sha256 == hashlib.sha256(DECISION_SYSTEM_PROMPT.encode()).hexdigest()
    assert run.tools_sha256 is not None and len(run.tools_sha256) == 64
    assert run.sdk_version == qoder_agent_sdk.__version__
    turn = run.decision_turn
    assert turn is not None
    assert turn.outcome == ("failed" if fails else "returned")
    assert turn.available_at == clock.now
    assert turn.submissions == ()


async def test_interrupted_run_left_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure while applying a run's plans leaves the run marked incomplete and its
    triggers pending, so the work is retried instead of silently dropped."""
    clock = Clock(T_OPEN_1012)

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        await _submit(
            tools,
            {
                "symbol": "US.NVDA",
                "stance": "TARGET",
                "target_weight": 0.05,
                "urgency": "IMMEDIATE",
                "stop_price": 135.0,
                "confidence": 0.8,
                "thesis": "Breakout.",
                "invalidation": "Below 135.",
                "reason": "Enter.",
            },
        )
        return AgentRun(num_turns=1)

    def failing_evaluate(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("store unavailable")

    _, store, core = _make_core(tmp_path, clock, runner)
    await core.startup()
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))
    monkeypatch.setattr(RiskEngine, "evaluate_plan", failing_evaluate)

    with pytest.raises(RuntimeError, match="store unavailable"):
        await core.scheduler.step_once()

    [run] = store.agent_runs()
    assert (run.completed, run.accepted_count) == (False, 0)
    turn = run.decision_turn
    assert turn is not None
    assert (turn.outcome, turn.available_at) == ("returned", clock.now)
    assert len(turn.submissions) == 1
    assert [t.type for t in store.pending_triggers()] == [TriggerType.PRICE_BREAK]


async def test_review_capture_precedes_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock(T_OPEN_1012)
    update = PlanUpdate(
        symbol="US.NVDA",
        stance=PlanStance.EXIT,
        confidence=0.8,
        thesis="Reduce exposure.",
        invalidation="N/A",
        reason="Exit the holding.",
    )

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        await _submit(tools, update.model_dump(mode="json"))
        return AgentRun()

    async def interrupt_ordering(*args: object, **kwargs: object) -> list[PlanUpdate]:
        raise asyncio.CancelledError

    broker, store, core = _make_core(tmp_path, clock, runner)
    order_id = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=10, limit_price=141, ref="seed")
    )
    broker.fill(order_id, 10, 141)
    await core.startup()
    store.add_trigger(PendingTrigger(type=TriggerType.PORTFOLIO_REVIEW, ts=clock.now))
    pending = store.pending_triggers()
    monkeypatch.setattr(ThreeLaneScheduler, "_order_lane1_updates", interrupt_ordering)

    with pytest.raises(asyncio.CancelledError):
        await core.scheduler.step_once()

    [run] = store.agent_runs()
    assert not run.completed
    assert run.decision_turn is not None
    assert run.decision_turn.submissions == (update,)
    assert store.pending_triggers() == pending


async def test_cancelled_runner_records_submission(tmp_path: Path) -> None:
    clock = Clock(T_OPEN_1012)
    submitted = asyncio.Event()
    update = PlanUpdate(
        symbol="US.NVDA",
        stance=PlanStance.KEEP,
        confidence=0.7,
        thesis="Range intact.",
        invalidation="Break below support.",
        reason="Maintain the plan.",
    )

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        await _submit(tools, update.model_dump(mode="json"))
        submitted.set()
        await asyncio.Future[None]()
        return AgentRun()

    _, store, core = _make_core(tmp_path, clock, runner)
    await core.startup()
    trigger = store.add_trigger(
        PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now)
    )
    step = asyncio.create_task(core.scheduler.step_once())
    try:
        await asyncio.wait_for(submitted.wait(), timeout=2.0)
    finally:
        step.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(step, timeout=2.0)

    [run] = store.agent_runs()
    assert (run.completed, run.accepted_count) == (False, 0)
    turn = run.decision_turn
    assert turn is not None
    assert (turn.label, turn.outcome, turn.available_at) == ("SYMBOL_EVAL", "interrupted", None)
    assert turn.submissions == (update,)
    assert store.plan("US.NVDA") is None
    assert store.pending_triggers() == [trigger]


def _seed_spend(store: StateStore, credits: float, at: datetime) -> None:
    store.record_agent_run(
        AgentRunRecord(
            lane=2,
            role="decision",
            prompt="earlier",
            accepted_count=0,
            duration_s=1.0,
            credits=credits,
            started_at=at,
        )
    )


async def test_spent_budget_skips_symbol_eval(tmp_path: Path) -> None:
    """With the day's budget used up, Lane 2 consumes triggers without calling the agent."""
    clock = Clock(T_OPEN_1012)
    calls: list[str] = []

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        calls.append(role.name)
        return AgentRun()

    _, store, core = _make_core(
        tmp_path, clock, runner, risk_config=RiskConfig(max_daily_credits=1.0)
    )
    await core.startup()
    _seed_spend(store, 1.0, clock.now)
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))

    assert await core.scheduler.step_once() is True

    assert calls == []
    assert store.pending_triggers() == []
    assert len(store.agent_runs()) == 1  # only the seeded spend


@pytest.mark.parametrize(
    ("trigger", "reviewed"),
    [
        (TriggerType.PORTFOLIO_REVIEW, True),
        (TriggerType.PRICE_BREAK, False),
    ],
)
async def test_reserve_keeps_pre_close_review(
    tmp_path: Path, trigger: TriggerType, reviewed: bool
) -> None:
    """With only the reserve left, the pre-close review runs and a symbol evaluation does not."""
    clock = Clock(datetime(2026, 11, 16, 20, 46, tzinfo=UTC))
    calls: list[str] = []

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        calls.append(role.name)
        return AgentRun()

    broker, store, core = _make_core(
        tmp_path,
        clock,
        runner,
        risk_config=RiskConfig(max_daily_credits=10.0, reserved_review_credits=2.0),
    )
    seed = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=141.0, ref="s1")
    )
    broker.fill(seed, 100, 141.0)
    await core.startup()
    _seed_spend(store, 8.5, clock.now)
    if trigger is TriggerType.PORTFOLIO_REVIEW:
        store.add_trigger(
            PendingTrigger(type=trigger, ts=clock.now, details={"phase": "pre_close"})
        )
    else:
        store.add_trigger(PendingTrigger(type=trigger, symbol="US.NVDA", ts=clock.now))

    assert await core.scheduler.step_once() is True

    assert (len(calls) == 1) is reviewed


@pytest.mark.parametrize(("phase", "flattened"), [("pre_close", True), ("open", False)])
async def test_spent_budget_skips_review(tmp_path: Path, phase: str, flattened: bool) -> None:
    """Reviews are skipped without the agent; before the close the overnight gate still runs
    and exits a holding that has no overnight approval."""
    at = datetime(2026, 11, 16, 20, 46, tzinfo=UTC) if phase == "pre_close" else T_OPEN_1012
    clock = Clock(at)
    calls: list[str] = []

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        calls.append(role.name)
        return AgentRun()

    broker, store, core = _make_core(
        tmp_path, clock, runner, risk_config=RiskConfig(max_daily_credits=1.0)
    )
    seed = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=141.0, ref="s1")
    )
    broker.fill(seed, 100, 141.0)
    await core.startup()
    _seed_spend(store, 1.0, clock.now)
    store.add_trigger(
        PendingTrigger(type=TriggerType.PORTFOLIO_REVIEW, ts=clock.now, details={"phase": phase})
    )

    assert await core.scheduler.step_once() is True

    assert calls == []
    review_left = [t for t in store.pending_triggers() if t.type is TriggerType.PORTFOLIO_REVIEW]
    assert review_left == []
    plan = store.plan("US.NVDA")
    assert (plan is not None and plan.stance is PlanStance.EXIT) is flattened


async def test_spent_budget_screens_without_shortlist(tmp_path: Path) -> None:
    """The screener falls back to its quant picks instead of calling the Shortlist agent."""
    clock = Clock(datetime(2026, 11, 16, 16, 15, tzinfo=UTC))  # 11:15 ET
    calls: list[str] = []

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        calls.append(role.name)
        return AgentRun()

    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    picks = (("US.NVDA", 150.0), ("US.AMD", 140.0), ("US.MSFT", 420.0))
    for sym, px in picks:
        broker.set_quote(_quote(sym, px, clock.now))
    broker.set_screened_stocks(
        [
            ScreenedStock(
                symbol=sym,
                name=sym.removeprefix("US."),
                last_price=px,
                market_cap=100e9,
                change_1d_pct=2.0,
                turnover_1d=1e9,
                avg_turnover_20d=500e6,
            )
            for sym, px in picks
        ]
    )
    store = StateStore(tmp_path / "budget_screen.db")
    _seed_spend(store, 1.0, clock.now)
    core = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=Ingestor(
            broker,
            store,
            ("US.NVDA",),
            IngestionConfig(quote_every_s=0.0, account_every_s=0.0),
            clock=clock,
            regime_symbols=("US.SPY",),
        ),
        decision_runner=runner,
        risk_config=RiskConfig(max_daily_credits=1.0),
        clock=clock,
        enable_discovery=True,
        screener_config=ScreenerConfig(min_watchlist_size=2, max_watchlist_size=3),
    )
    await core.startup()

    await core.step()

    assert calls == []
    assert {entry.symbol for entry in store.watchlist()} == {sym for sym, _ in picks}
    screen_run = store.agent_runs()[0]
    assert screen_run.role == "shortlist" and screen_run.credits is None
    assert screen_run.rejected_errors[0].startswith("shortlist skipped: agent credit budget")
    assert screen_run.tools_sha256 is not None  # recorded though the agent never ran
    [screen] = store.screen_history()
    assert {c.symbol for c in screen.candidates} == {sym for sym, _ in picks}
    startup, revision = store.watchlist_history()
    assert (startup.source, startup.symbols) == ("startup", ("US.NVDA",))  # seed until screened
    assert (revision.source, revision.screen_id) == ("screen", screen.screen_id)
    assert set(revision.symbols) == {sym for sym, _ in picks}


async def test_startup_refuses_uncovered_calendar(tmp_path: Path) -> None:
    clock = Clock(datetime(2028, 12, 15, 15, 0, tzinfo=UTC))  # 30-day horizon passes 2028

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        return AgentRun()

    _, store, core = _make_core(tmp_path, clock, runner)

    with pytest.raises(UnsupportedCalendarDateError, match="2029-01-14"):
        await core.startup()
    runtime = store.dashboard_state().runtime
    assert runtime is not None and runtime.status == "failed"


@pytest.mark.parametrize(
    ("mode", "day_start", "reset_day_start"),
    [
        (PortfolioRiskMode.HALTED, 1_040_000.0, 1_000_000.0),
        (PortfolioRiskMode.DEFENSIVE, 1_025_000.0, 1_000_000.0),
        (PortfolioRiskMode.NORMAL, 1_005_000.0, 1_005_000.0),  # left alone, not re-anchored
    ],
)
async def test_reset_risk_at_startup(
    tmp_path: Path, mode: PortfolioRiskMode, day_start: float, reset_day_start: float
) -> None:
    """An owner reset clears today's mode and measures the day from current equity."""
    clock = Clock(T_OPEN_1012)
    _, store, core = _make_core(tmp_path, clock, _noop_runner)
    earlier = clock.now - timedelta(minutes=10)
    store.save_risk_state(
        RiskStateSnapshot(
            mode=mode,
            day_start_equity=day_start,
            session_peak_equity=day_start,
            updated_at=earlier,
            halted_at=earlier if mode is PortfolioRiskMode.HALTED else None,
        )
    )

    await core.startup(reset_risk=True)
    await core.step()

    risk = store.risk_state()
    assert risk is not None
    assert (risk.mode, risk.day_start_equity) == (PortfolioRiskMode.NORMAL, reset_day_start)


async def test_reset_risk_refuses_kill_switch(tmp_path: Path) -> None:
    kill = tmp_path / "KILL"
    kill.touch()
    clock = Clock(T_OPEN_1012)
    _, store, core = _make_core(
        tmp_path, clock, _noop_runner, risk_config=RiskConfig(kill_switch_path=kill)
    )

    with pytest.raises(RuntimeError, match="remove the kill switch file"):
        await core.startup(reset_risk=True)

    risk, runtime = store.risk_state(), store.dashboard_state().runtime
    assert risk is not None and risk.mode is PortfolioRiskMode.HALTED
    assert runtime is not None and runtime.status == "failed"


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
    timed_out_update = PlanUpdate(
        symbol="US.AAPL",
        stance=PlanStance.EXIT,
        confidence=0.8,
        thesis="Support broken.",
        invalidation="Recovery above support.",
        reason="Exit after the stop.",
    )
    timeout_at = clock.now + timedelta(seconds=1)

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        sym = (
            "US.AAPL"
            if "=== US.AAPL ===" in prompt and "=== US.NVDA ===" not in prompt
            else "US.NVDA"
        )
        order_of_runs.append((1 if role.max_turns == 12 else 2, prompt.splitlines()[0]))
        if sym == "US.AAPL" and "STOP_EXIT" in prompt:
            await _submit(tools, timed_out_update.model_dump(mode="json"))
            clock.now = timeout_at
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
    assert timed_out_run.accepted_count == 0
    assert "agent run timed out" in timed_out_run.rejected_errors
    turn = timed_out_run.decision_turn
    assert turn is not None
    assert (turn.outcome, turn.available_at) == ("timed_out", timeout_at)
    assert turn.submissions == (timed_out_update,)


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

    # 2. Broker fills buy order and price lifts +1.6% -> next step emits FILL trigger ->
    #    agent submits KEEP stop=140.0, hold_overnight=True and bypasses routine 45s cooldown!
    clock.now += timedelta(seconds=5)
    broker.fill(buy_order.order_id, 843, 142.20)
    broker.set_quote(_quote("US.NVDA", 144.50, clock.now))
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
    #    NVDA (+1.8% cushion) stays KEEP (hold_overnight=True + stop 135), AAPL gets forced EXIT!
    clock.now = datetime(2026, 11, 16, 20, 46, tzinfo=UTC)
    broker.set_quote(_quote("US.NVDA", 142.5, clock.now))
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
    # The forced AAPL exit never filled, so its shares carry overnight behind an open alert.
    alerts = [e for e in store.dashboard_state().execution_events if e.kind == "EXIT_BLOCKED"]
    assert [(e.symbol, e.detail, e.resolved_at) for e in alerts] == [
        ("US.AAPL", "EXIT unfilled at session close; position carried overnight", None)
    ]
    # The close also writes the day's attribution report.
    report = store.session_report(date(2026, 11, 16))
    assert report is not None and report.window_end == clock.now
    assert report.gate_exits == 1 and report.alerts == {"EXIT_BLOCKED": 1}
    assert [s.symbol for s in report.symbols] == ["US.AAPL", "US.NVDA"]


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


async def test_lane0_stop_does_not_wait_for_news_poll(tmp_path: Path) -> None:
    clock = Clock(T_OPEN_1012)
    news_started = asyncio.Event()
    release_news = asyncio.Event()

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        return AgentRun()

    broker, store, core = _make_core(tmp_path, clock, runner)
    buy_id = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=141.0, ref="seed")
    )
    broker.fill(buy_id, 100, 141.0)
    await core.startup()
    store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.KEEP,
            stop_price=138.0,
            confidence=1.0,
            thesis="Initial holding.",
            invalidation="Below 138.",
            reason="Protect the seeded position.",
        ),
        approved_weight=None,
        updated_at=clock.now,
    )

    original_get_news = broker.get_news

    async def slow_get_news(symbol: str, limit: int = 5) -> list[NewsDigestItem]:
        news_started.set()
        await release_news.wait()
        return await original_get_news(symbol, limit)

    broker.get_news = slow_get_news  # type: ignore[method-assign]
    clock.now += timedelta(seconds=DEFAULT_TRIGGER_CONFIG.news_poll_every_s)
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    stop = asyncio.Event()
    run_task = asyncio.create_task(core.run(stop))
    try:
        await asyncio.wait_for(news_started.wait(), timeout=2.0)
        clock.now += timedelta(seconds=5)
        broker.set_quote(_quote("US.NVDA", 137.0, clock.now))
        for _ in range(75):
            if any(o.side is OrderSide.SELL for o in store.orders(open_only=True)):
                break
            await asyncio.sleep(0.02)
        assert [(o.symbol, o.side, o.qty) for o in store.orders(open_only=True)] == [
            ("US.NVDA", OrderSide.SELL, 100)
        ]
    finally:
        stop.set()
        # Shutdown should cancel the still-blocked news request, not wait for a reply.
        try:
            await asyncio.wait_for(run_task, timeout=2.0)
        finally:
            release_news.set()


async def test_live_news_poll_wakes_decision_worker(tmp_path: Path) -> None:
    clock = Clock(T_OPEN_1012)
    news_started = asyncio.Event()
    release_news = asyncio.Event()
    quotes_waiting = asyncio.Event()
    release_quotes = asyncio.Event()
    news_reviewed = asyncio.Event()

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        if "NEWS" in prompt and "Fresh headline" in prompt:
            news_reviewed.set()
        return AgentRun()

    broker, store, core = _make_core(tmp_path, clock, runner)
    await core.startup()
    store.record_session_event("portfolio_review_open", clock.now)
    clock.now += timedelta(seconds=DEFAULT_TRIGGER_CONFIG.news_poll_every_s)
    original_get_quotes = broker.get_quotes

    async def held_quotes(symbols: Sequence[str]) -> list[Quote]:
        if news_started.is_set():
            quotes_waiting.set()
            await release_quotes.wait()
        return await original_get_quotes(symbols)

    async def delayed_headline(symbol: str, limit: int = 5) -> list[NewsDigestItem]:
        news_started.set()
        await release_news.wait()
        return [NewsDigestItem(title="Fresh headline", published_at=clock.now)]

    broker.get_quotes = held_quotes  # type: ignore[method-assign]
    broker.get_news = delayed_headline  # type: ignore[method-assign]
    stop = asyncio.Event()
    run_task = asyncio.create_task(core.run(stop))
    try:
        # No subsequent quote tick can wake the agent worker on behalf of the news task.
        await asyncio.wait_for(quotes_waiting.wait(), timeout=2.0)
        release_news.set()
        await asyncio.wait_for(news_reviewed.wait(), timeout=2.0)
    finally:
        stop.set()
        release_quotes.set()
        await asyncio.wait_for(run_task, timeout=2.0)


@pytest.mark.parametrize("stop_during_halt", [False, True])
async def test_news_auth_failure_waits_for_lane0_risk_write(
    tmp_path: Path, stop_during_halt: bool
) -> None:
    clock = Clock(T_OPEN_1012)
    news_started = asyncio.Event()
    news_failed = asyncio.Event()
    risk_write_started = asyncio.Event()
    release_risk_write = threading.Event()
    loop = asyncio.get_running_loop()

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        return AgentRun()

    broker, store, core = _make_core(tmp_path, clock, runner)
    await core.startup()
    save_risk_state = store.save_risk_state

    def hold_risk_write(
        state: RiskStateSnapshot, *, transition: RiskTransition | None = None
    ) -> None:
        if state.mode is PortfolioRiskMode.NORMAL and not release_risk_write.is_set():
            # The worker has already read the old mode and calculated its next snapshot.
            loop.call_soon_threadsafe(risk_write_started.set)
            assert release_risk_write.wait(timeout=5.0)
        save_risk_state(state, transition=transition)

    async def fail_news(symbol: str, limit: int = 5) -> list[NewsDigestItem]:
        news_started.set()
        await risk_write_started.wait()
        news_failed.set()
        raise BrokerAuthError("news login revoked")

    broker.get_news = fail_news  # type: ignore[method-assign]
    clock.now += timedelta(seconds=DEFAULT_TRIGGER_CONFIG.news_poll_every_s)
    stop = asyncio.Event()
    run_task = asyncio.create_task(core.run(stop))
    try:
        await asyncio.wait_for(news_started.wait(), timeout=2.0)
        store.save_risk_state = hold_risk_write  # type: ignore[method-assign]
        await asyncio.wait_for(news_failed.wait(), timeout=2.0)
        if stop_during_halt:
            stop.set()
        done, _ = await asyncio.wait({run_task}, timeout=0.25)
        assert not done, "news auth failure cancelled the in-flight risk update"
    finally:
        release_risk_write.set()
        with pytest.raises(BrokerAuthError, match="news login revoked"):
            await asyncio.wait_for(run_task, timeout=2.0)
        stop.set()

    state = store.risk_state()
    assert state is not None and state.mode is PortfolioRiskMode.HALTED


@pytest.mark.parametrize("phase", ["waiting-for-lock", "writing-halt", "failing-halt"])
async def test_cancelled_news_auth_still_halts(
    tmp_path: Path, phase: Literal["waiting-for-lock", "writing-halt", "failing-halt"]
) -> None:
    clock = Clock(T_OPEN_1012)
    news_started = asyncio.Event()
    release_news = asyncio.Event()
    news_failed = asyncio.Event()
    halt_started = asyncio.Event()
    release_halt = threading.Event()
    auth_error = BrokerAuthError("news login revoked")
    halt_error = sqlite3.OperationalError("database is locked")
    loop = asyncio.get_running_loop()

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        return AgentRun()

    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    store = StateStore(tmp_path / "drover.db")
    ingestor = Ingestor(broker, store, ("US.NVDA",), clock=clock, regime_symbols=())
    risk = RiskEngine(store, DEFAULT_RISK_CONFIG)
    executor = OrderExecutor(broker, store, DEFAULT_RISK_CONFIG, clock=clock)
    execution_lock = asyncio.Lock()
    scheduler = ThreeLaneScheduler(
        store,
        broker,
        risk,
        executor,
        runner,
        ingestor.tradable_symbols,
        clock=clock,
        execution_lock=execution_lock,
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
        clock=clock,
    )
    await core.startup()
    save_risk_state = store.save_risk_state

    async def fail_news(symbol: str, limit: int = 5) -> list[NewsDigestItem]:
        news_started.set()
        await release_news.wait()
        news_failed.set()
        raise auth_error

    def hold_halt(state: RiskStateSnapshot, *, transition: RiskTransition | None = None) -> None:
        if state.mode is PortfolioRiskMode.HALTED:
            fail_first_write = phase == "failing-halt" and not release_halt.is_set()
            loop.call_soon_threadsafe(halt_started.set)
            assert release_halt.wait(timeout=5.0)
            if fail_first_write:
                raise halt_error
        save_risk_state(state, transition=transition)

    broker.get_news = fail_news  # type: ignore[method-assign]
    store.save_risk_state = hold_halt  # type: ignore[method-assign]
    clock.now += timedelta(seconds=DEFAULT_TRIGGER_CONFIG.news_poll_every_s)
    run = asyncio.create_task(core.run(asyncio.Event()))

    async def cancel_run() -> None:
        assert run.cancel()
        # Let the parent and its TaskGroup children receive cancellation while the phase is held.
        for _ in range(3):
            await asyncio.sleep(0)

    try:
        await asyncio.wait_for(news_started.wait(), timeout=2.0)
        if phase == "waiting-for-lock":
            async with execution_lock:
                release_news.set()
                await asyncio.wait_for(news_failed.wait(), timeout=2.0)
                await cancel_run()
                assert not halt_started.is_set()
        else:
            release_news.set()
            await asyncio.wait_for(halt_started.wait(), timeout=2.0)
            await cancel_run()
            assert execution_lock.locked()
    finally:
        release_news.set()
        release_halt.set()
        with pytest.raises(BrokerAuthError, match="news login revoked") as raised:
            await asyncio.wait_for(run, timeout=5.0)

    assert raised.value is auth_error
    if phase == "failing-halt":
        assert raised.value.__cause__ is halt_error
    assert not execution_lock.locked()
    state = store.risk_state()
    assert state is not None and state.mode is PortfolioRiskMode.HALTED
    runtime = store.dashboard_state().runtime
    assert runtime is not None and runtime.status == "failed"


async def test_failed_news_halt_keeps_auth_error(tmp_path: Path) -> None:
    clock = Clock(T_OPEN_1012)
    auth_error = BrokerAuthError("news login revoked")
    halt_error = sqlite3.OperationalError("database is locked")

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        return AgentRun()

    broker, store, core = _make_core(tmp_path, clock, runner)
    await core.startup()
    save_risk_state = store.save_risk_state

    async def fail_news(symbol: str, limit: int = 5) -> list[NewsDigestItem]:
        raise auth_error

    def fail_halt(state: RiskStateSnapshot, *, transition: RiskTransition | None = None) -> None:
        if state.mode is PortfolioRiskMode.HALTED:
            raise halt_error
        save_risk_state(state, transition=transition)

    broker.get_news = fail_news  # type: ignore[method-assign]
    store.save_risk_state = fail_halt  # type: ignore[method-assign]
    clock.now += timedelta(seconds=DEFAULT_TRIGGER_CONFIG.news_poll_every_s)

    with pytest.raises(BrokerAuthError, match="news login revoked") as raised:
        await asyncio.wait_for(core.run(asyncio.Event()), timeout=5.0)

    assert raised.value is auth_error
    assert raised.value.__cause__ is halt_error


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
    transitions = store.risk_transitions(clock.now, clock.now + timedelta(seconds=1))
    assert [t.reason for t in transitions if t.mode is PortfolioRiskMode.HALTED] == [
        "broker_auth_failure",
    ]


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
    await _poll_inputs(broker, store, clock)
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
    await _poll_inputs(broker, store, clock)
    store.add_trigger(PendingTrigger(type=TriggerType.PORTFOLIO_REVIEW, ts=clock.now))
    assert await core.scheduler.step_once() is True

    # Newest 5 plans in history were applied oldest->newest: MSFT, NVDA, AAPL, TSLA, AMZN.
    applied_order = [p.symbol for p in reversed(store.plan_history(limit=5))]
    assert applied_order == ["US.MSFT", "US.NVDA", "US.AAPL", "US.TSLA", "US.AMZN"]
    [run] = store.agent_runs()
    assert run.symbols == ("US.AAPL", "US.AMZN", "US.MSFT", "US.NVDA")
    turn = run.decision_turn
    assert turn is not None and turn.label == "PORTFOLIO_REVIEW"
    assert [update.symbol for update in turn.submissions] == [
        "US.TSLA",
        "US.AMZN",
        "US.AAPL",
        "US.NVDA",
        "US.MSFT",
    ]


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
        ("US.NVDA", 144.0),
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


def _keep(symbol: str, *, hold: bool = True) -> PlanUpdate:
    return PlanUpdate(
        symbol=symbol,
        stance=PlanStance.KEEP,
        stop_price=135.0,
        hold_overnight=hold,
        confidence=0.8,
        thesis="Holding.",
        invalidation="Below 135.",
        reason="Keep.",
    )


async def _noop_runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
    return AgentRun()


async def test_gate_exits_lapsed_approvals(tmp_path: Path) -> None:
    """Friday's approvals do not cover Monday's close; Monday's do."""
    friday = datetime(2026, 11, 13, 20, 50, tzinfo=UTC)
    clock = Clock(datetime(2026, 11, 16, 20, 46, tzinfo=UTC))  # Mon 15:46 ET
    broker, store, core = _make_core(
        tmp_path, clock, _noop_runner, watchlist=("US.NVDA", "US.META", "US.AAPL")
    )
    for sym in ("US.NVDA", "US.META"):
        oid = await broker.place_limit_order(
            OrderRequest(symbol=sym, side=OrderSide.BUY, qty=100, limit_price=141.0, ref=sym)
        )
        broker.fill(oid, 100, 141.0)
    broker.set_quote(_quote("US.META", 144.0, clock.now))
    await core.startup()
    store.save_plan(_keep("US.NVDA"), approved_weight=None, updated_at=friday)
    store.save_plan(_keep("US.META"), approved_weight=None, updated_at=clock.now)
    store.save_plan(
        PlanUpdate(
            symbol="US.AAPL",
            stance=PlanStance.TARGET,
            target_weight=0.05,
            stop_price=135.0,
            hold_overnight=True,
            confidence=0.8,
            thesis="Unfilled entry.",
            invalidation="Below 135.",
            reason="Enter.",
        ),
        approved_weight=0.05,
        updated_at=friday,
    )

    flattened = await core.scheduler.enforce_overnight_gate(at=clock.now)

    assert sorted(flattened) == ["US.AAPL", "US.NVDA"]
    nvda = store.plan("US.NVDA")
    assert nvda is not None and nvda.stance is PlanStance.EXIT
    assert "approval for the 2026-11-13 close has lapsed" in nvda.reason
    meta = store.plan("US.META")
    assert meta is not None and meta.stance is PlanStance.KEEP and meta.hold_overnight


async def test_restart_next_session_late_fill(tmp_path: Path) -> None:
    """A restart drill: a buy fills while the core is down overnight.

    The restarted core records the fill once, measures the day from the prior close, and
    still requires the holding's overnight approval to be renewed before the next close.
    """
    clock = Clock(datetime(2026, 11, 16, 20, 30, tzinfo=UTC))  # Mon 15:30 ET
    broker, store, core = _make_core(tmp_path, clock, _noop_runner)
    await core.startup()
    oid = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=141.0, ref="p:1")
    )
    store.save_plan(_keep("US.NVDA"), approved_weight=None, updated_at=clock.now)
    store.close()  # the core goes down before the close with the buy still working

    broker.fill(oid, 100, 140.0)
    clock.now = datetime(2026, 11, 17, 16, 0, tzinfo=UTC)  # Tue 11:00 ET
    broker.set_quote(_quote("US.NVDA", 139.0, clock.now).model_copy(update={"prev_close": 141.0}))
    broker, store, core = _make_core(tmp_path, clock, _noop_runner, broker=broker)

    fills = await core.startup()
    await core.step()

    assert [(f.order_id, f.qty) for f in fills] == [(oid, 100)]
    assert [(f.order_id, f.qty) for f in store.fills()] == [(oid, 100)]
    risk = store.risk_state()
    # Cash after the 140 fill plus the shares at Monday's close (141): not cost, not live (139).
    assert risk is not None and risk.day_start_equity == pytest.approx(986_000.0 + 14_100.0)
    clock.now = datetime(2026, 11, 17, 20, 46, tzinfo=UTC)  # Tue 15:46 ET
    assert await core.scheduler.enforce_overnight_gate(at=clock.now) == ["US.NVDA"]


async def test_stale_pre_close_review_dropped(tmp_path: Path) -> None:
    """A 15:45 review still failing after midnight is dropped, not run against today's close."""

    async def failing_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        raise RuntimeError("agent unavailable")

    clock = Clock(datetime(2026, 11, 16, 20, 46, tzinfo=UTC))  # Mon 15:46 ET
    broker, store, core = _make_core(tmp_path, clock, failing_runner)
    oid = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=141.0, ref="p:1")
    )
    broker.fill(oid, 100, 141.0)
    broker.set_quote(_quote("US.NVDA", 144.0, clock.now))
    await core.startup()
    store.save_plan(_keep("US.NVDA"), approved_weight=None, updated_at=clock.now)
    await core.step()
    assert any(t.type is TriggerType.PORTFOLIO_REVIEW for t in store.pending_triggers())

    clock.now = datetime(2026, 11, 17, 5, 5, tzinfo=UTC)  # Tue 00:05 ET
    await core.step()

    plan = store.plan("US.NVDA")
    assert plan is not None and plan.stance is PlanStance.KEEP
    assert not any(t.type is TriggerType.PORTFOLIO_REVIEW for t in store.pending_triggers())


async def test_stale_pre_close_drop_keeps_today(tmp_path: Path) -> None:
    """Restarting in today's pre-close window drops yesterday's review but still runs today's."""
    tuesday = datetime(2026, 11, 17, 20, 46, tzinfo=UTC)  # Tue 15:46 ET
    pre_close_calls: list[datetime] = []

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        if clock.now < tuesday:
            raise RuntimeError("agent unavailable")
        if "PORTFOLIO_REVIEW:PRE_CLOSE" in prompt:
            pre_close_calls.append(clock.now)
        return AgentRun(num_turns=1, credits=0.0)

    clock = Clock(datetime(2026, 11, 16, 20, 46, tzinfo=UTC))  # Mon 15:46 ET
    broker, store, core = _make_core(tmp_path, clock, runner)
    oid = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=141.0, ref="p:1")
    )
    broker.fill(oid, 100, 141.0)
    broker.set_quote(_quote("US.NVDA", 144.0, clock.now))
    await core.startup()
    store.save_plan(_keep("US.NVDA"), approved_weight=None, updated_at=clock.now)
    await core.step()
    clock.now = datetime(2026, 11, 16, 21, 5, tzinfo=UTC)  # Mon 16:05 ET, close runs
    await core.step()
    assert store.last_session_event("session_close") == clock.now
    assert any(t.type is TriggerType.PORTFOLIO_REVIEW for t in store.pending_triggers())
    store.close()

    clock.now = tuesday
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    broker, store, core = _make_core(tmp_path, clock, runner, broker=broker)
    await core.startup()
    await core.step()

    assert pre_close_calls == [tuesday]
    assert not any(t.type is TriggerType.PORTFOLIO_REVIEW for t in store.pending_triggers())


async def test_restart_after_close_completes_close(tmp_path: Path) -> None:
    """A core that was down at 16:00 cancels, reports and records the close on restart."""
    clock = Clock(datetime(2026, 11, 16, 20, 50, tzinfo=UTC))  # Mon 15:50 ET
    broker, store, core = _make_core(tmp_path, clock, _noop_runner)
    await core.startup()
    await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=140.0, ref="p:1")
    )
    store.close()

    clock.now = datetime(2026, 11, 16, 21, 20, tzinfo=UTC)  # Mon 16:20 ET
    broker, store, core = _make_core(tmp_path, clock, _noop_runner, broker=broker)
    await core.startup()
    await core.step()

    assert store.orders(open_only=True) == []
    assert store.last_session_event("session_close") == clock.now
    assert store.session_report(date(2026, 11, 16)) is not None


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
    executor = OrderExecutor(broker, store, DEFAULT_RISK_CONFIG, clock=clock)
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


async def test_cancelled_apply_keeps_later_exit(tmp_path: Path) -> None:
    """A step cancelled while its risk worker is mid-evaluation keeps the execution lock until
    the worker has committed, so an EXIT written afterwards is not overwritten by its TARGET."""
    clock = Clock(T_OPEN_1012)

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        await _submit(
            tools,
            {
                "symbol": "US.NVDA",
                "stance": "TARGET",
                "target_weight": 0.05,
                "urgency": "IMMEDIATE",
                "stop_price": 135.0,
                "confidence": 0.8,
                "thesis": "Breakout.",
                "invalidation": "Below 135.",
                "reason": "Enter.",
            },
        )
        return AgentRun(num_turns=1)

    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    store = StateStore(tmp_path / "cancel.db")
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
    lock = asyncio.Lock()
    scheduler = ThreeLaneScheduler(
        store,
        broker,
        risk,
        OrderExecutor(broker, store, DEFAULT_RISK_CONFIG, clock=clock),
        runner,
        ingestor.tradable_symbols,
        ingestor.regime_symbols,
        clock=clock,
        execution_lock=lock,
    )
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))

    save_started = threading.Event()
    release_save = threading.Event()
    save_finished = threading.Event()
    save_plan = store.save_plan

    def blocked_save(*args: Any, **kwargs: Any) -> Any:
        save_started.set()
        release_save.wait(timeout=5.0)
        try:
            return save_plan(*args, **kwargs)
        finally:
            save_finished.set()

    lock_held_on_arrival: list[bool] = []

    async def exit_under_lock() -> None:
        lock_held_on_arrival.append(lock.locked())
        exit_update = PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.EXIT,
            confidence=1.0,
            thesis="Halted.",
            invalidation="N/A",
            reason="Flatten.",
        )
        async with lock:
            await asyncio.to_thread(
                save_plan, exit_update, approved_weight=0.0, updated_at=clock.now
            )

    store.save_plan = blocked_save  # type: ignore[method-assign]
    step = asyncio.create_task(scheduler.step_once())
    try:
        assert await asyncio.to_thread(save_started.wait, 5.0)
        step.cancel()
        # Starts only after the step has been handed its cancellation.
        exit_task = asyncio.create_task(exit_under_lock())
        while not lock_held_on_arrival:
            await asyncio.sleep(0)
    finally:
        release_save.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(step, timeout=5.0)
    await asyncio.wait_for(exit_task, timeout=5.0)
    assert await asyncio.to_thread(save_finished.wait, 5.0)
    assert lock_held_on_arrival == [True]
    active = store.plan("US.NVDA")
    assert active is not None and active.stance is PlanStance.EXIT
    assert [p.stance for p in store.plan_history("US.NVDA")] == [
        PlanStance.EXIT,
        PlanStance.TARGET,
    ]


async def _assert_cancel_keeps_save_lock(
    store: StateStore, lock: asyncio.Lock, start: Callable[[], Coroutine[Any, Any, Any]]
) -> None:
    save_started = threading.Event()
    release_save = threading.Event()
    save_finished = threading.Event()
    save_plan = store.save_plan

    def blocked_save(*args: Any, **kwargs: Any) -> Any:
        save_started.set()
        release_save.wait(timeout=5.0)
        try:
            return save_plan(*args, **kwargs)
        finally:
            save_finished.set()

    lock_held_on_arrival: list[bool] = []
    committed_before_contender: list[bool] = []

    async def contender() -> None:
        lock_held_on_arrival.append(lock.locked())
        async with lock:
            committed_before_contender.append(save_finished.is_set())

    store.save_plan = blocked_save  # type: ignore[method-assign]
    task = asyncio.create_task(start())
    try:
        assert await asyncio.to_thread(save_started.wait, 5.0)
        task.cancel()
        contender_task = asyncio.create_task(contender())
        while not lock_held_on_arrival:
            await asyncio.sleep(0)
    finally:
        release_save.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5.0)
    await asyncio.wait_for(contender_task, timeout=5.0)
    assert lock_held_on_arrival == [True]
    assert committed_before_contender == [True]


async def test_cancelled_overnight_gate_keeps_lock(tmp_path: Path) -> None:
    """Cancelling an overnight-gate write keeps the execution lock until the write commits."""
    clock = Clock(datetime(2026, 11, 16, 20, 50, tzinfo=UTC))  # 15:50 ET
    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    store = StateStore(tmp_path / "gate-cancel.db")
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
    store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.TARGET,
            target_weight=0.10,
            stop_price=135.0,
            hold_overnight=False,
            confidence=0.8,
            thesis="Intraday target.",
            invalidation="Below 135.",
            reason="Target.",
        ),
        approved_weight=0.10,
        updated_at=clock.now,
    )
    lock = asyncio.Lock()

    async def noop_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        return AgentRun()

    scheduler = ThreeLaneScheduler(
        store,
        broker,
        risk,
        OrderExecutor(broker, store, DEFAULT_RISK_CONFIG, clock=clock),
        noop_runner,
        ingestor.tradable_symbols,
        ingestor.regime_symbols,
        clock=clock,
        execution_lock=lock,
    )

    await _assert_cancel_keeps_save_lock(
        store, lock, lambda: scheduler.enforce_overnight_gate(at=clock.now)
    )
    active = store.plan("US.NVDA")
    assert active is not None and active.stance is PlanStance.EXIT


async def test_cancelled_lane0_write_keeps_lock(tmp_path: Path) -> None:
    """Cancelling a Lane 0 stop write keeps the execution lock until the write commits."""
    clock = Clock(T_OPEN_1012)
    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    store = StateStore(tmp_path / "lane0-cancel.db")
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0, bar_delay_s=5.0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    risk = RiskEngine(store, DEFAULT_RISK_CONFIG)
    executor = OrderExecutor(broker, store, DEFAULT_RISK_CONFIG, clock=clock)
    lock = asyncio.Lock()

    async def noop_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        return AgentRun()

    core = DroverCore(
        store=store,
        broker=broker,
        ingestor=ingestor,
        risk=risk,
        executor=executor,
        lane0=Lane0Runner(store, risk, executor),
        detector=TriggerDetector(store, broker),
        scheduler=ThreeLaneScheduler(
            store,
            broker,
            risk,
            executor,
            noop_runner,
            ingestor.tradable_symbols,
            ingestor.regime_symbols,
            clock=clock,
            execution_lock=lock,
        ),
        execution_lock=lock,
        clock=clock,
    )
    await core.startup()
    buy_id = await broker.place_limit_order(
        OrderRequest(
            symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=141.0, ref="plan-1:1"
        )
    )
    broker.fill(buy_id, 100, 141.0)
    await ingestor.poll_account()
    store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.TARGET,
            target_weight=0.10,
            stop_price=140.0,
            confidence=0.8,
            thesis="Breakout.",
            invalidation="Below 140.",
            reason="Enter.",
        ),
        approved_weight=0.10,
        updated_at=clock.now,
    )
    clock.now = clock.now + timedelta(seconds=5)
    broker.set_quote(_quote("US.NVDA", 139.0, clock.now))

    await _assert_cancel_keeps_save_lock(store, lock, core.tick)
    active = store.plan("US.NVDA")
    assert active is not None and active.stance is PlanStance.EXIT


async def test_late_tick_halt_reuses_flatten_plan(tmp_path: Path) -> None:
    """A halt triggered on a late tick stamps its flatten plan so later ticks reuse it."""
    prior_at = datetime(2026, 11, 17, 5, 0, 5, tzinfo=UTC)
    late_at = datetime(2026, 11, 17, 4, 59, 58, tzinfo=UTC)
    clock = Clock(prior_at)
    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.NVDA", 141.0, prior_at))
    store = StateStore(tmp_path / "late-halt.db")
    buy_id = await broker.place_limit_order(
        OrderRequest(
            symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=141.0, ref="plan-1:1"
        )
    )
    broker.fill(buy_id, 100, 141.0)
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0),
        clock=clock,
        regime_symbols=(),
    )
    await ingestor.rebuild()
    risk = RiskEngine(store, DEFAULT_RISK_CONFIG)
    risk.update_risk_mode(at=prior_at)
    lane0 = Lane0Runner(store, risk, OrderExecutor(broker, store, DEFAULT_RISK_CONFIG, clock=clock))

    # Drop cash so the late tick crosses the 3.5% halt loss threshold.
    store.publish_account(
        [],
        await broker.get_positions(),
        CashBalance(
            cash=900_000.0, buying_power=1_800_000.0, total_assets=914_100.0, market_value=14_100.0
        ),
        at=prior_at,
    )
    await lane0.on_tick(TickUpdate(at=late_at, quotes=(_quote("US.NVDA", 141.0, late_at),)))
    first_plan = store.plan("US.NVDA")
    assert first_plan is not None and first_plan.stance is PlanStance.EXIT

    later_at = prior_at + timedelta(seconds=5)
    clock.now = later_at
    broker.set_quote(_quote("US.NVDA", 141.0, later_at))
    store.upsert_quotes([_quote("US.NVDA", 141.0, later_at)], received_at=later_at)
    await lane0.on_tick(TickUpdate(at=later_at, quotes=(_quote("US.NVDA", 141.0, later_at),)))

    reused_plan = store.plan("US.NVDA")
    assert reused_plan is not None
    assert reused_plan.plan_id == first_plan.plan_id
    assert len(store.plan_history("US.NVDA")) == 1


async def test_cancelled_queued_apply_dropped(tmp_path: Path) -> None:
    """An evaluation still queued behind a busy executor when its step is cancelled never runs."""
    clock = Clock(T_OPEN_1012)
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)
    submitted = False
    worker_held = asyncio.Event()
    release_worker = threading.Event()

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        nonlocal submitted
        await _submit(
            tools,
            {
                "symbol": "US.NVDA",
                "stance": "TARGET",
                "target_weight": 0.05,
                "urgency": "IMMEDIATE",
                "stop_price": 135.0,
                "confidence": 0.8,
                "thesis": "Breakout.",
                "invalidation": "Below 135.",
                "reason": "Enter.",
            },
        )
        submitted = True
        return AgentRun(num_turns=1)

    def hold_worker() -> None:
        loop.call_soon_threadsafe(worker_held.set)
        release_worker.wait(timeout=5.0)

    _, store, core = _make_core(tmp_path, clock, runner)
    await core.startup()
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))
    pending_triggers = store.pending_triggers

    def occupy_worker_after(*args: Any, **kwargs: Any) -> list[PendingTrigger]:
        nonlocal submitted
        if submitted:
            # The last store read before the evaluation: queue the hold ahead of it.
            submitted = False
            loop.call_soon_threadsafe(executor.submit, hold_worker)
        return pending_triggers(*args, **kwargs)

    store.pending_triggers = occupy_worker_after  # type: ignore[method-assign]
    step = asyncio.create_task(core.scheduler.step_once())
    try:
        await asyncio.wait_for(worker_held.wait(), timeout=5.0)
        step.cancel()
        # Let the step take its cancellation while the evaluation is still queued.
        for _ in range(5):
            await asyncio.sleep(0)
    finally:
        release_worker.set()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(step, timeout=5.0)
    await loop.run_in_executor(None, lambda: None)
    assert store.plan_history("US.NVDA") == []
    assert [t.type for t in pending_triggers()] == [TriggerType.PRICE_BREAK]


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


async def test_cancelled_auth_audit_still_halts(tmp_path: Path) -> None:
    """A shutdown that lands during the failed turn's audit write must not hide the auth error."""
    clock = Clock(T_OPEN_1012)

    async def auth_fail_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        raise BrokerAuthError("invalid token")

    _, store, core = _make_core(tmp_path, clock, auth_fail_runner)
    await core.startup()
    store.add_trigger(
        PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=T_OPEN_1012)
    )
    write_started = threading.Event()
    release_write = threading.Event()
    write_finished = threading.Event()
    record_agent_run = store.record_agent_run

    def blocked_record(record: AgentRunRecord) -> int:
        write_started.set()
        release_write.wait(timeout=5.0)
        try:
            return record_agent_run(record)
        finally:
            write_finished.set()

    store.record_agent_run = blocked_record  # type: ignore[method-assign]
    run = asyncio.create_task(core.run(asyncio.Event()))
    try:
        assert await asyncio.to_thread(write_started.wait, 5.0)
        run.cancel()
    finally:
        release_write.set()

    with pytest.raises(BrokerAuthError, match="invalid token"):
        await asyncio.wait_for(run, timeout=5.0)
    assert await asyncio.to_thread(write_finished.wait, 5.0)
    state = store.risk_state()
    assert state is not None and state.mode is PortfolioRiskMode.HALTED


class _CancellingClock(Clock):
    """Cancels `target` the first time that task itself reads the clock, and records what
    `probe` returns on each of its later reads."""

    target: asyncio.Task[None] | None = None
    probe: Callable[[], bool] = bool
    before_cancel: Callable[[], None] | None = None
    cancelled = False

    def __init__(self, now: datetime) -> None:
        super().__init__(now)
        self.later_reads: list[bool] = []

    def __call__(self) -> datetime:
        on_loop = threading.current_thread() is threading.main_thread()
        if on_loop and self.target is not None and asyncio.current_task() is self.target:
            if self.cancelled:
                self.later_reads.append(self.probe())
            else:
                if self.before_cancel is not None:
                    self.before_cancel()
                self.cancelled = True
                self.target.cancel()
        return self.now


@pytest.mark.parametrize("queued", [False, True], ids=["started", "queued"])
async def test_pending_cancel_auth_still_halts(tmp_path: Path, queued: bool) -> None:
    """Pending cancellation cannot drop the halt or advance final status before it commits."""
    clock = _CancellingClock(T_OPEN_1012)
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)

    async def auth_fail_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        raise BrokerAuthError("invalid token")

    _, store, core = _make_core(tmp_path, clock, auth_fail_runner)
    await core.startup()
    store.add_trigger(
        PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=T_OPEN_1012)
    )
    worker_held = asyncio.Event()
    release_worker = threading.Event()
    halt_committed = threading.Event()
    save_risk_state = store.save_risk_state

    def hold_worker() -> None:
        loop.call_soon_threadsafe(worker_held.set)
        assert release_worker.wait(timeout=5.0)

    def occupy_executor() -> None:
        # Queue the blocker before the auth handler submits its halt to the same executor.
        executor.submit(hold_worker)

    def blocked_halt(state: RiskStateSnapshot, *, transition: RiskTransition | None = None) -> None:
        if state.mode is not PortfolioRiskMode.HALTED:
            save_risk_state(state, transition=transition)
            return
        if not queued:
            hold_worker()
        save_risk_state(state, transition=transition)
        halt_committed.set()

    store.save_risk_state = blocked_halt  # type: ignore[method-assign]
    run = asyncio.create_task(core.run(asyncio.Event()))
    # The run task first reads the clock in the auth handler, where it is cancelled, and next
    # when it starts recording its final status.
    clock.target = run
    clock.probe = halt_committed.is_set
    if queued:
        clock.before_cancel = occupy_executor
    try:
        await asyncio.wait_for(worker_held.wait(), timeout=5.0)
        # The cancellation is delivered within these loop turns; a handler that does not wait
        # for a queued or started halt reaches its final status read here.
        for _ in range(10):
            await asyncio.sleep(0)
    finally:
        release_worker.set()

    with pytest.raises(BrokerAuthError, match="invalid token"):
        await asyncio.wait_for(run, timeout=5.0)
    assert clock.cancelled
    assert clock.later_reads == [True]
    state = store.risk_state()
    assert state is not None and state.mode is PortfolioRiskMode.HALTED


async def test_failed_halt_write_keeps_auth_error(tmp_path: Path) -> None:
    clock = Clock(T_OPEN_1012)

    async def auth_fail_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        raise BrokerAuthError("invalid token")

    _, store, core = _make_core(tmp_path, clock, auth_fail_runner)
    await core.startup()
    store.add_trigger(
        PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=T_OPEN_1012)
    )
    save_risk_state = store.save_risk_state

    def failing_halt(state: RiskStateSnapshot, *, transition: RiskTransition | None = None) -> None:
        if state.mode is PortfolioRiskMode.HALTED:
            raise sqlite3.OperationalError("database is locked")
        save_risk_state(state, transition=transition)

    store.save_risk_state = failing_halt  # type: ignore[method-assign]

    with pytest.raises(BrokerAuthError, match="invalid token") as raised:
        await asyncio.wait_for(core.run(asyncio.Event()), timeout=5.0)
    assert isinstance(raised.value.__cause__, sqlite3.OperationalError)


async def test_failed_status_write_keeps_auth_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    clock = Clock(T_OPEN_1012)

    async def auth_fail_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        raise BrokerAuthError("invalid token")

    _, store, core = _make_core(tmp_path, clock, auth_fail_runner)
    await core.startup()
    store.add_trigger(
        PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=T_OPEN_1012)
    )

    def failing_status(status: str, at: datetime) -> None:
        raise sqlite3.OperationalError("database is locked")

    store.runtime_status = failing_status  # type: ignore[method-assign]

    with pytest.raises(BrokerAuthError, match="invalid token"):
        await asyncio.wait_for(core.run(asyncio.Event()), timeout=5.0)
    assert "could not record the core's final status" in caplog.text


async def test_cancelled_status_write_keeps_auth_error(tmp_path: Path) -> None:
    """A shutdown that lands while the failed status is being written neither replaces the
    auth error nor loses the status."""
    clock = Clock(T_OPEN_1012)

    async def auth_fail_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        raise BrokerAuthError("invalid token")

    _, store, core = _make_core(tmp_path, clock, auth_fail_runner)
    await core.startup()
    store.add_trigger(
        PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=T_OPEN_1012)
    )
    write_started = threading.Event()
    release_write = threading.Event()
    released: list[bool] = []
    runtime_status = store.runtime_status

    def blocked_status(
        status: Literal["starting", "running", "stopped", "failed"], at: datetime
    ) -> None:
        write_started.set()
        released.append(release_write.wait(timeout=5.0))
        runtime_status(status, at)

    store.runtime_status = blocked_status  # type: ignore[method-assign]
    run = asyncio.create_task(core.run(asyncio.Event()))
    try:
        assert await asyncio.to_thread(write_started.wait, 5.0)
        assert run.cancel()
        # Let the cancellation reach the run task while its write is still blocked.
        for _ in range(10):
            await asyncio.sleep(0)
    finally:
        release_write.set()

    with pytest.raises(BrokerAuthError, match="invalid token"):
        await asyncio.wait_for(run, timeout=5.0)
    # The write was still held when the cancellation was requested, not timed out.
    assert released == [True]
    runtime = store.dashboard_state().runtime
    assert runtime is not None and runtime.status == "failed"


async def test_core_run_contains_runner_error_while_lane0_keeps_running(tmp_path: Path) -> None:
    """DroverCore.run keeps Lane 0 alive on runner crashes and propagates BrokerAuthError."""
    # Every component shares one in-session clock; on the wall clock the outcome depended on
    # whether the real market was inside a session window when the test ran.
    clock = _RunningClock(T_OPEN_1012)
    stop = asyncio.Event()
    calls = 0

    class SteppingQuoteBroker(FakeBroker):
        def __init__(self) -> None:
            super().__init__(cash=1_000_000.0, clock=clock)
            self.ticks = 0

        async def get_quotes(self, symbols: Sequence[str]) -> list[Quote]:
            self.ticks += 1
            if self.ticks >= 2:
                crash = _quote("US.NVDA", 130.0, clock())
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
    broker.set_quote(_quote("US.SPY", 600.0, clock()))
    broker.set_quote(_quote("US.NVDA", 141.0, clock()))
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
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    risk = RiskEngine(store, DEFAULT_RISK_CONFIG)
    executor = OrderExecutor(broker, store, DEFAULT_RISK_CONFIG, clock=clock)
    execution_lock = asyncio.Lock()
    scheduler = ThreeLaneScheduler(
        store,
        broker,
        risk,
        executor,
        runner,
        ingestor.tradable_symbols,
        ingestor.regime_symbols,
        clock,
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
        clock=clock,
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
        at=clock(),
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
    # Lane 0 kept running through the crash: its stop fired on the drop to 130.
    assert active.reason.startswith("Lane 0 stop_loss triggered at 130.0")
    assert store.pending_triggers() == []

    # BrokerAuthError inside decision_runner still propagates and forces HALTED.
    before_auth_failure = _keep("US.NVDA", hold=False)

    async def auth_fail_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        await _submit(tools, before_auth_failure.model_dump(mode="json"))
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
        clock,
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
        clock=clock,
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
    latest = store.agent_runs()[0]
    assert not latest.completed and latest.accepted_count == 0
    assert latest.decision_turn is not None
    assert latest.decision_turn.outcome == "failed"
    assert latest.decision_turn.submissions == (before_auth_failure,)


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


def _closing_core(
    tmp_path: Path, clock: Clock, broker: FakeBroker
) -> tuple[DroverCore, StateStore]:
    """A core at the session close holding one resting NVDA buy for 10 shares."""

    async def noop_runner(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        return AgentRun()

    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    store = StateStore(tmp_path / "closing.db")
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0, daily_backfill_bars=0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    core = DroverCore.build(
        store=store, broker=broker, ingestor=ingestor, decision_runner=noop_runner, clock=clock
    )
    return core, store


async def test_report_counts_fills_found_at_close(tmp_path: Path) -> None:
    """A partial fill first seen when the close cancels its order is attributed as bought.

    The broker stamps the cancellation, and so the fill, after the close tick's time.
    """
    clock = Clock(datetime(2026, 11, 16, 21, 1, tzinfo=UTC))  # 16:01 ET

    class LateCancelBroker(FakeBroker):
        async def cancel_order(self, order_id: str) -> None:
            tick = clock.now
            clock.now = tick + timedelta(seconds=30)
            try:
                self.fill(order_id, 4, 140.0)
                await super().cancel_order(order_id)
            finally:
                clock.now = tick

    broker = LateCancelBroker(cash=1_000_000.0, clock=clock)
    core, store = _closing_core(tmp_path, clock, broker)
    await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=10, limit_price=140.0, ref="p:1")
    )
    await core.startup()

    await core.step()

    assert store.last_session_event("session_close") == clock.now
    assert store.fills()[0].ts > clock.now
    report = store.session_report(date(2026, 11, 16))
    assert report is not None
    assert report.filled_qty == 4
    assert [(s.symbol, s.start_qty, s.bought_qty, s.end_qty) for s in report.symbols] == [
        ("US.NVDA", 0, 4, 4)
    ]


async def test_report_save_failure_spares_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A database error saving the report is logged; the close still completes."""
    clock = Clock(datetime(2026, 11, 16, 21, 1, tzinfo=UTC))  # 16:01 ET
    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    core, store = _closing_core(tmp_path, clock, broker)
    await core.startup()

    def locked(*_: object, **__: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "save_session_report", locked)
    await core.step()

    assert store.last_session_event("session_close") == clock.now
    assert "session attribution report failed" in caplog.text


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


async def test_closed_loop_discovery_rotation_priming_and_restart_hydration(
    tmp_path: Path,
) -> None:
    """Gate 2 end-to-end: pre_open -> breakout fill -> post_open rotation -> restart."""
    clock = Clock(datetime(2026, 11, 16, 13, 50, tzinfo=UTC))  # 08:50 ET
    db_path = tmp_path / "discovery.db"
    universe_syms = [
        "US.NVDA",
        "US.AMD",
        "US.MSFT",
        "US.AAPL",
        "US.AMZN",
        "US.META",
        "US.AVGO",
        "US.NFLX",
        "US.TSLA",
        "US.CRM",
        "US.ORCL",
        "US.ADBE",
        "US.QCOM",
        "US.MU",
    ]
    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    for idx, sym in enumerate(universe_syms):
        px = 100.0 + idx * 5.0
        broker.set_quote(_quote(sym, px, clock.now))
        broker.set_bars(
            sym,
            BarInterval.M15,
            [
                Bar(
                    symbol=sym,
                    interval=BarInterval.M15,
                    end=clock.now - timedelta(minutes=15 * (6 - k)),
                    open=px - 1.0,
                    high=px + 1.0,
                    low=px - 1.5,
                    close=px,
                    volume=100_000,
                )
                for k in range(6)
            ],
        )
    broker.set_screened_stocks(
        [
            ScreenedStock(
                symbol=sym,
                name=sym.removeprefix("US."),
                last_price=100.0 + idx * 5.0,
                market_cap=50_000_000_000.0,
                change_1d_pct=3.0 - idx * 0.2,
                change_20d_pct=10.0,
                amplitude_1d_pct=2.5,
                turnover_1d=1_000_000_000.0 - idx * 50_000_000.0,
                avg_turnover_20d=500_000_000.0,
            )
            for idx, sym in enumerate(universe_syms)
        ]
    )
    broker.set_market_snapshots(
        [
            MarketSnapshot(
                symbol=sym,
                name=sym.removeprefix("US."),
                last_price=100.0 + idx * 5.0,
                prev_close=98.0 + idx * 5.0,
                open=99.0 + idx * 5.0,
                high=102.0 + idx * 5.0,
                low=98.0 + idx * 5.0,
                volume=2_000_000,
                turnover=200_000_000.0,
                amplitude_pct=3.0,
                volume_ratio=2.2 - idx * 0.1,
                market_cap=50_000_000_000.0,
                pre_price=100.0 + idx * 5.0,
                pre_change_pct=2.0,
                pre_turnover=20_000_000.0,
                pre_amplitude_pct=2.0,
            )
            for idx, sym in enumerate(universe_syms)
        ]
    )
    broker.set_sector_movers(
        [
            SectorMover(
                plate_code="US.SEMI",
                plate_name="Semiconductors",
                change_pct=2.4,
                turnover=8e9,
                leaders=("US.NVDA", "US.AMD", "US.AVGO"),
            )
        ]
    )

    shortlist_prompts: list[str] = []

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        if role.name == "shortlist":
            shortlist_prompts.append(prompt)
            submit = next(t for t in tools if t.name == SUBMIT_WATCHLIST)
            if "SCREEN:PRE_OPEN" in prompt:
                picks = universe_syms[:8]
                entries = [
                    {
                        "symbol": sym,
                        "thesis": f"Pre-open watch for {sym}.",
                        "watch_levels": [101.0 + i * 5.0],
                        "stop_price": 96.0 + i * 5.0,
                        "screen_score": round(0.95 - i * 0.03, 2),
                    }
                    for i, sym in enumerate(picks)
                ]
            else:
                # Propose replacing 6 prior flat names with 6 brand-new symbols.
                picks = [*universe_syms[:2], *universe_syms[8:14]]
                entries = [
                    {
                        "symbol": sym,
                        "thesis": f"Post-open leader {sym}.",
                        "watch_levels": [120.0 + i * 5.0],
                        "stop_price": 95.0 + i * 5.0,
                        "screen_score": round(0.96 - i * 0.02, 2),
                    }
                    for i, sym in enumerate(picks)
                ]
            reply = await submit.handler({"entries": entries, "summary": "Shortlist picks"})
            assert not reply.get("is_error"), reply
            return AgentRun(
                tool_calls=[ToolCall(drover_tool(SUBMIT_WATCHLIST), {"count": len(picks)}, None)],
                num_turns=2,
                credits=0.05,
                duration_s=1.1,
            )

        if "PRICE_BREAK" in prompt and "=== US.NVDA ===" in prompt:
            await _submit(
                tools,
                {
                    "symbol": "US.NVDA",
                    "stance": "TARGET",
                    "target_weight": 0.10,
                    "urgency": "IMMEDIATE",
                    "stop_price": 96.0,
                    "watch_levels": [105.0],
                    "confidence": 0.85,
                    "thesis": "Breakout above 101 watch level.",
                    "invalidation": "Below 96.",
                    "reason": "Enter NVDA breakout.",
                },
            )
        elif "=== US.NFLX ===" in prompt:
            await _submit(
                tools,
                {
                    "symbol": "US.NFLX",
                    "stance": "KEEP",
                    "stop_price": 130.0,
                    "confidence": 0.6,
                    "thesis": "Flat watch.",
                    "invalidation": "Below 130.",
                    "reason": "Watching.",
                },
            )
        return AgentRun(num_turns=1, credits=0.02, duration_s=0.5)

    store = StateStore(db_path)
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0, bar_delay_s=5.0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    cfg = ScreenerConfig(min_watchlist_size=8, max_watchlist_size=8, max_post_open_replacements=4)
    core = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=ingestor,
        decision_runner=runner,
        trigger_config=TriggerConfig(cooldown_s=0.0),
        clock=clock,
        enable_discovery=True,
        screener_config=cfg,
    )
    await core.startup()

    # 1. 08:50 ET pre_open SCREEN seeds 8 picks and primes quotes + bars.
    await core.step()
    pre_watchlist = store.watchlist()
    assert [w.symbol for w in pre_watchlist] == universe_syms[:8]
    assert set(ingestor.tradable_symbols()) == set(universe_syms[:8])
    assert store.bars("US.NFLX", BarInterval.M15, 10) != []

    # 2. 09:40 ET: US.NVDA breaks 101.0 -> TARGET order fills -> US.NVDA becomes a holding.
    # Also seed a flat KEEP plan on US.NFLX (ranked lowest of the initial 8).
    clock.now = datetime(2026, 11, 16, 14, 40, tzinfo=UTC)
    store.record_session_event("portfolio_review_open", clock.now)
    broker.set_quote(_quote("US.NVDA", 101.5, clock.now))
    await core.step()
    open_orders = store.orders(open_only=True)
    assert len(open_orders) == 1 and open_orders[0].symbol == "US.NVDA"
    broker.fill(open_orders[0].order_id, open_orders[0].qty, 101.5)
    store.save_plan(
        PlanUpdate(
            symbol="US.NFLX",
            stance=PlanStance.KEEP,
            stop_price=130.0,
            confidence=0.6,
            thesis="Flat NFLX watch.",
            invalidation="Below 130.",
            reason="Seed flat plan.",
        ),
        approved_weight=None,
        updated_at=clock.now,
    )

    # 3. 10:08 ET post_open SCREEN rotates <= 4 flat symbols, preserves NVDA holding & 3 prior flat.
    clock.now = datetime(2026, 11, 16, 15, 8, tzinfo=UTC)
    for sym in universe_syms:
        broker.set_quote(_quote(sym, 100.0 + universe_syms.index(sym) * 5.0, clock.now))
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    await core.step()

    post_watchlist = store.watchlist()
    post_syms = {w.symbol for w in post_watchlist}
    pre_syms = {w.symbol for w in pre_watchlist}
    assert len(post_watchlist) == 8
    assert "US.NVDA" in post_syms
    assert len(post_syms - pre_syms) == 4
    assert len(pre_syms - post_syms) == 4
    # Dropped flat plan (US.NFLX) is retired; newly rotated-in symbols have primed bars & receipts.
    assert "US.NFLX" not in post_syms
    assert store.plan("US.NFLX") is None
    added = sorted(post_syms - pre_syms)
    assert store.bars(added[0], BarInterval.M15, 10) != []

    snap = read_snapshot(db_path, at=clock.now, stream_id="test", sequence=1)
    assert snap.health.status == "live"

    runs = store.agent_runs(limit=10)
    shortlist_runs = [r for r in runs if r.role == "shortlist"]
    assert len(shortlist_runs) == 2
    assert all(r.lane == 1 and r.accepted_count == 8 for r in shortlist_runs)
    assert all(r.decision_turn is None for r in shortlist_runs)
    with sqlite3.connect(db_path) as raw:
        screen_run_ids = [
            row[0]
            for row in raw.execute(
                "SELECT consumed_by_run_id FROM triggers WHERE type='SCREEN' ORDER BY trigger_id"
            ).fetchall()
        ]
    assert all(rid is not None and rid > 0 for rid in screen_run_ids)
    store.close()

    # 4. Restarting core with empty CLI seed hydrates ingestor from persisted SQLite watchlist.
    restarted_store = StateStore(db_path)
    restarted_ingestor = Ingestor(
        broker,
        restarted_store,
        ("US.DUMMY",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    restarted_core = DroverCore.build(
        store=restarted_store,
        broker=broker,
        ingestor=restarted_ingestor,
        decision_runner=runner,
        clock=clock,
        enable_discovery=True,
        screener_config=cfg,
    )
    await restarted_core.startup()
    assert set(restarted_ingestor.tradable_symbols()) == post_syms
    assert "US.DUMMY" not in restarted_ingestor.tradable_symbols()
    restarted_store.close()


async def test_discovery_fallback_preservation_and_midsession_bootstrap(tmp_path: Path) -> None:
    clock = Clock(datetime(2026, 11, 16, 16, 15, tzinfo=UTC))  # 11:15 ET (after 10:45 window)
    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    for sym, px in (("US.NVDA", 150.0), ("US.AMD", 140.0), ("US.MSFT", 420.0)):
        broker.set_quote(_quote(sym, px, clock.now))
    broker.set_screened_stocks(
        [
            ScreenedStock(
                symbol=sym,
                name=sym.removeprefix("US."),
                last_price=px,
                market_cap=100e9,
                change_1d_pct=2.0,
                turnover_1d=1e9,
                avg_turnover_20d=500e6,
            )
            for sym, px in (("US.NVDA", 150.0), ("US.AMD", 140.0), ("US.MSFT", 420.0))
        ]
    )

    fail_runner = True

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        if fail_runner:
            raise RuntimeError("qodercli unavailable")
        return AgentRun(timed_out=True)

    store = StateStore(tmp_path / "bootstrap.db")
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    core = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=ingestor,
        decision_runner=runner,
        clock=clock,
        enable_discovery=True,
        screener_config=ScreenerConfig(min_watchlist_size=2, max_watchlist_size=3),
    )
    await core.startup()
    # Cold mid-session start enqueued one bootstrap SCREEN trigger.
    pending = store.pending_triggers()
    assert [t.type for t in pending] == [TriggerType.SCREEN]
    assert pending[0].details.get("bootstrap") is True

    # Runner raises on cold empty watchlist -> deterministic quant fallback seeds 3 symbols.
    await core.step()
    seeded = store.watchlist()
    assert {w.symbol for w in seeded} == {"US.NVDA", "US.AMD", "US.MSFT"}
    assert store.pending_triggers() == []

    # Subsequent timeout on non-empty watchlist preserves prior watchlist without overwriting.
    fail_runner = False
    store.add_trigger(
        PendingTrigger(type=TriggerType.SCREEN, ts=clock.now, details={"phase": "post_open"})
    )
    await core.scheduler.step_once()
    assert [w.symbol for w in store.watchlist()] == [w.symbol for w in seeded]
    runs = store.agent_runs(limit=5)
    assert runs[0].timed_out is True and runs[0].accepted_count == 0
    store.close()


async def test_discovery_priming_survives_bar_transport_errors(tmp_path: Path) -> None:
    class FlakyBarBroker(FakeBroker):
        async def get_bars(self, symbol: str, interval: BarInterval, count: int) -> list[Bar]:
            if symbol == "US.AMD":
                raise BrokerTransportError("kline timeout")
            return await super().get_bars(symbol, interval, count)

    clock = Clock(T_PREOPEN)
    broker = FlakyBarBroker(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    broker.set_quote(_quote("US.NVDA", 150.0, clock.now))
    broker.set_quote(_quote("US.AMD", 140.0, clock.now))
    broker.set_screened_stocks(
        [
            ScreenedStock(
                symbol=sym,
                name=sym.removeprefix("US."),
                last_price=px,
                market_cap=100e9,
                change_1d_pct=2.0,
                turnover_1d=1e9,
                avg_turnover_20d=500e6,
            )
            for sym, px in (("US.NVDA", 150.0), ("US.AMD", 140.0))
        ]
    )

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        submit = next(t for t in tools if t.name == SUBMIT_WATCHLIST)
        await submit.handler(
            {
                "entries": [
                    {
                        "symbol": "US.NVDA",
                        "thesis": "Leader.",
                        "watch_levels": [155.0],
                        "screen_score": 0.9,
                    },
                    {
                        "symbol": "US.AMD",
                        "thesis": "Runner.",
                        "watch_levels": [145.0],
                        "screen_score": 0.85,
                    },
                ]
            }
        )
        return AgentRun(num_turns=1, credits=0.02, duration_s=0.4)

    store = StateStore(tmp_path / "prime_err.db")
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    core = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=ingestor,
        decision_runner=runner,
        clock=clock,
        enable_discovery=True,
        screener_config=ScreenerConfig(min_watchlist_size=2, max_watchlist_size=2),
    )
    await core.startup()
    await core.step()

    assert {w.symbol for w in store.watchlist()} == {"US.NVDA", "US.AMD"}
    assert store.quote("US.AMD") is not None
    store.close()


async def test_screen_broker_error_retries_with_backoff_and_recovers(tmp_path: Path) -> None:
    class FlakyScreenBroker(FakeBroker):
        def __init__(self, clock_fn: Clock) -> None:
            super().__init__(cash=1_000_000.0, clock=clock_fn)
            self.failures_left = 1

        async def screen_stocks(self, filters: Any = None) -> list[ScreenedStock]:
            if self.failures_left > 0:
                self.failures_left -= 1
                raise BrokerTransportError("screener timeout")
            return await super().screen_stocks(filters)

    clock = Clock(T_PREOPEN)
    broker = FlakyScreenBroker(clock)
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    broker.set_quote(_quote("US.NVDA", 150.0, clock.now))
    broker.set_screened_stocks(
        [
            ScreenedStock(
                symbol="US.NVDA",
                name="NVIDIA",
                last_price=150.0,
                market_cap=100e9,
                change_1d_pct=2.0,
                turnover_1d=1e9,
                avg_turnover_20d=500e6,
            )
        ]
    )

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        submit = next(t for t in tools if t.name == SUBMIT_WATCHLIST)
        await submit.handler(
            {
                "entries": [
                    {
                        "symbol": "US.NVDA",
                        "thesis": "Leader.",
                        "watch_levels": [155.0],
                        "screen_score": 0.9,
                    }
                ]
            }
        )
        return AgentRun(num_turns=1, credits=0.02, duration_s=0.3)

    store = StateStore(tmp_path / "retry_screen.db")
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    core = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=ingestor,
        decision_runner=runner,
        clock=clock,
        enable_discovery=True,
        screener_config=ScreenerConfig(min_watchlist_size=1, max_watchlist_size=4),
    )
    await core.startup()

    # Transient broker timeout leaves SCREEN unconsumed and schedules 5s retry backoff.
    await core.step()
    assert len(store.pending_triggers()) == 1
    assert core.scheduler.in_retry_backoff(clock.now) is True
    assert core.scheduler.next_ready_in(clock.now) == pytest.approx(5.0)

    # At +5s, retry succeeds, clears backoff, writes watchlist, and resets lane 1 to idle.
    clock.now += timedelta(seconds=5)
    await core.step()
    assert store.pending_triggers() == []
    assert core.scheduler.in_retry_backoff(clock.now) is False
    assert [w.symbol for w in store.watchlist()] == ["US.NVDA"]
    lane1 = next(la for la in store.dashboard_state().lane_activity if la.lane == 1)
    assert lane1.status == "idle"

    # Exhausting 3 consecutive broker errors consumes SCREEN rather than wedging Lane 2.
    broker.failures_left = 3
    store.add_trigger(
        PendingTrigger(type=TriggerType.SCREEN, ts=clock.now, details={"phase": "post_open"})
    )
    for step_s in (0, 5, 10):
        clock.now += timedelta(seconds=step_s)
        await core.scheduler.step_once()
    assert store.pending_triggers() == []
    assert core.scheduler.in_retry_backoff(clock.now) is False
    store.close()


async def test_fixed_watchlist_ignores_db_and_stale_watchlist_bootstraps_day2(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "day2.db"
    day1 = datetime(2026, 11, 16, 14, 0, tzinfo=UTC)
    day2_midsession = datetime(2026, 11, 17, 16, 15, tzinfo=UTC)  # 11:15 ET Day 2

    store = StateStore(db_path)
    store.replace_watchlist(
        [
            WatchlistEntry(
                symbol="US.AMD", thesis="Day 1 pick.", watch_levels=(145.0,), screen_score=0.9
            )
        ],
        updated_at=day1,
    )
    store.close()

    broker = FakeBroker(cash=1_000_000.0, clock=lambda: day2_midsession)
    for sym, px in (("US.SPY", 600.0), ("US.NVDA", 150.0), ("US.AMD", 140.0)):
        broker.set_quote(_quote(sym, px, day2_midsession))

    async def noop(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        return AgentRun()

    # 1. With enable_discovery=False (--fixed-watchlist), stale DB watchlist does not override CLI.
    fixed_store = StateStore(db_path)
    fixed_ingestor = Ingestor(
        broker,
        fixed_store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0),
        clock=lambda: day2_midsession,
        regime_symbols=("US.SPY",),
    )
    fixed_core = DroverCore.build(
        store=fixed_store,
        broker=broker,
        ingestor=fixed_ingestor,
        decision_runner=noop,
        clock=lambda: day2_midsession,
        enable_discovery=False,
    )
    await fixed_core.startup()
    assert fixed_ingestor.tradable_symbols() == ["US.NVDA"]
    assert fixed_store.pending_triggers() == []
    seeded, fixed = fixed_store.watchlist_history()
    assert (seeded.source, seeded.symbols) == ("screen", ("US.AMD",))
    assert (fixed.source, fixed.symbols, fixed.updated_at) == (
        "fixed",
        ("US.NVDA",),
        day2_midsession,
    )
    fixed_store.close()

    # 2. With enable_discovery=True on Day 2 after 10:45 ET, stale Day-1 watchlist bootstraps.
    disc_store = StateStore(db_path)
    disc_ingestor = Ingestor(
        broker,
        disc_store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0),
        clock=lambda: day2_midsession,
        regime_symbols=("US.SPY",),
    )
    disc_core = DroverCore.build(
        store=disc_store,
        broker=broker,
        ingestor=disc_ingestor,
        decision_runner=noop,
        clock=lambda: day2_midsession,
        enable_discovery=True,
    )
    await disc_core.startup()
    pending = disc_store.pending_triggers()
    assert len(pending) == 1
    assert pending[0].type is TriggerType.SCREEN
    assert pending[0].details == {"phase": "post_open", "bootstrap": True}
    *_, startup = disc_store.watchlist_history()
    assert (startup.source, startup.symbols) == ("startup", ("US.AMD",))
    assert [e.thesis for e in startup.entries] == ["Day 1 pick."]  # stored entries kept
    disc_store.close()


async def test_pre_open_commit_validates_stops_against_premarket_price(tmp_path: Path) -> None:
    clock = Clock(T_PREOPEN)
    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    # Stored quote still has yesterday's close (140), while pre-market gapped to 155!
    broker.set_quote(_quote("US.NVDA", 140.0, clock.now))
    broker.set_screened_stocks(
        [
            ScreenedStock(
                symbol="US.NVDA",
                name="NVIDIA",
                last_price=140.0,
                market_cap=100e9,
                change_1d_pct=1.0,
                turnover_1d=1e9,
                avg_turnover_20d=500e6,
            )
        ]
    )
    broker.set_market_snapshots(
        [
            MarketSnapshot(
                symbol="US.NVDA",
                name="NVIDIA",
                last_price=140.0,
                prev_close=140.0,
                open=140.0,
                high=141.0,
                low=139.0,
                volume=1_000_000,
                turnover=140e6,
                pre_price=155.0,
                pre_change_pct=10.7,
                pre_turnover=30e6,
                pre_amplitude_pct=2.0,
            )
        ]
    )

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        submit = next(t for t in tools if t.name == SUBMIT_WATCHLIST)
        await submit.handler(
            {
                "entries": [
                    {
                        "symbol": "US.NVDA",
                        "thesis": "Pre-market gap leader.",
                        "watch_levels": [156.0],
                        "stop_price": 148.0,
                        "screen_score": 0.92,
                    }
                ]
            }
        )
        return AgentRun(num_turns=1, credits=0.02, duration_s=0.3)

    store = StateStore(tmp_path / "pre_stop.db")
    ingestor = Ingestor(
        broker,
        store,
        ("US.NVDA",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    core = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=ingestor,
        decision_runner=runner,
        clock=clock,
        enable_discovery=True,
        screener_config=ScreenerConfig(min_watchlist_size=1, max_watchlist_size=4),
    )
    await core.startup()
    await core.step()

    [entry] = store.watchlist()
    # Stop at 148.0 is valid below pre-market price 155.0 and must NOT be cleared by stale 140.0!
    assert entry.stop_price == pytest.approx(148.0)
    store.close()


async def test_midsession_bootstrap_uses_cash_metrics_and_unrestricted_replacement(
    tmp_path: Path,
) -> None:
    day1 = datetime(2026, 11, 16, 14, 0, tzinfo=UTC)
    day2_midsession = datetime(2026, 11, 17, 16, 15, tzinfo=UTC)  # 11:15 ET Day 2

    class _SectorCaptureBroker(FakeBroker):
        def __init__(self) -> None:
            super().__init__(cash=1_000_000.0, clock=lambda: day2_midsession)
            self.sector_pre_market_calls: list[bool] = []

        async def get_sector_movers(
            self, limit: int = 8, leaders_per_sector: int = 3, *, pre_market: bool = False
        ) -> list[SectorMover]:
            self.sector_pre_market_calls.append(pre_market)
            return await super().get_sector_movers(
                limit=limit, leaders_per_sector=leaders_per_sector, pre_market=pre_market
            )

    db_path = tmp_path / "midsession_bootstrap.db"
    seed_store = StateStore(db_path)
    seed_store.replace_watchlist(
        [
            WatchlistEntry(
                symbol=sym,
                thesis=f"Day 1 pick {sym}.",
                watch_levels=(105.0,),
                screen_score=0.9,
            )
            for sym in ("US.HELD", "US.OLD0", "US.OLD1", "US.OLD2", "US.OLD3")
        ],
        updated_at=day1,
    )
    # Seed a stale Day-1 stored quote for US.NEW0 at $100 to verify fresh cash price ($130) wins.
    seed_store.upsert_quotes([_quote("US.NEW0", 100.0, day1)], received_at=day1)
    seed_store.close()

    broker = _SectorCaptureBroker()
    broker.set_quote(_quote("US.SPY", 600.0, day2_midsession))
    for sym in ("US.HELD", "US.OLD0", "US.OLD1", "US.OLD2", "US.OLD3"):
        broker.set_quote(_quote(sym, 130.0, day2_midsession))
    for sym in ("US.NEW0", "US.NEW1", "US.NEW2", "US.NEW3"):
        broker.set_quote(_quote(sym, 130.0, day2_midsession))

    oid = await broker.place_limit_order(
        OrderRequest(symbol="US.HELD", side=OrderSide.BUY, qty=100, limit_price=130.0, ref="held")
    )
    broker.fill(oid, 100, 130.0)

    screened_syms = ("US.HELD", "US.NEW0", "US.NEW1", "US.NEW2", "US.NEW3")
    broker.set_screened_stocks(
        [
            ScreenedStock(
                symbol=sym,
                name=sym.removeprefix("US."),
                last_price=130.0,
                market_cap=80_000_000_000.0,
                change_1d_pct=8.33,
                turnover_1d=1_000_000_000.0,
                avg_turnover_20d=500_000_000.0,
            )
            for sym in screened_syms
        ]
    )
    broker.set_market_snapshots(
        [
            MarketSnapshot(
                symbol=sym,
                name=sym.removeprefix("US."),
                last_price=130.0,
                prev_close=120.0,
                open=125.0,
                high=131.0,
                low=124.0,
                volume=5_000_000,
                turnover=650_000_000.0,
                amplitude_pct=5.8,
                volume_ratio=3.5,
                market_cap=80_000_000_000.0,
                pre_price=100.0,
                pre_change_pct=1.0,
                pre_turnover=5_000_000.0,
                pre_amplitude_pct=1.5,
            )
            for sym in screened_syms
        ]
    )

    shortlist_prompts: list[str] = []

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        if role.name != "shortlist":
            await _submit(
                tools,
                {
                    "symbol": "US.HELD",
                    "stance": "KEEP",
                    "stop_price": 118.0,
                    "confidence": 0.8,
                    "thesis": "Held position.",
                    "invalidation": "Below 118.",
                    "reason": "Acknowledge fill.",
                },
            )
            return AgentRun(num_turns=1, credits=0.01, duration_s=0.1)
        shortlist_prompts.append(prompt)
        submit = next(t for t in tools if t.name == SUBMIT_WATCHLIST)
        reply = await submit.handler(
            {
                "entries": [
                    {
                        "symbol": sym,
                        "thesis": f"Cash-session leader {sym}.",
                        "watch_levels": [132.0],
                        "stop_price": 122.0 if sym == "US.NEW0" else 118.0,
                        "screen_score": 0.95 - idx * 0.02,
                    }
                    for idx, sym in enumerate(screened_syms)
                ]
            }
        )
        assert not reply.get("is_error"), reply
        return AgentRun(num_turns=1, credits=0.02, duration_s=0.4)

    store = StateStore(db_path)
    ingestor = Ingestor(
        broker,
        store,
        ("US.HELD",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0, bar_delay_s=5.0),
        clock=lambda: day2_midsession,
        regime_symbols=("US.SPY",),
    )
    core = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=ingestor,
        decision_runner=runner,
        clock=lambda: day2_midsession,
        enable_discovery=True,
        screener_config=ScreenerConfig(
            min_watchlist_size=5,
            max_watchlist_size=5,
            max_post_open_replacements=1,
        ),
    )
    await core.startup()
    await core.step()

    assert broker.sector_pre_market_calls == [False]
    assert len(shortlist_prompts) == 1
    assert "Run: SCREEN:POST_OPEN_BOOTSTRAP" in shortlist_prompts[0]
    assert "BOOTSTRAP RULE:" in shortlist_prompts[0]
    assert "replace at most" not in shortlist_prompts[0]
    assert "US.NEW0 (NEW0): last $130.00" in shortlist_prompts[0]
    assert "last $100.00" not in shortlist_prompts[0]

    watchlist = store.watchlist()
    assert {w.symbol for w in watchlist} == set(screened_syms)
    new0 = next(w for w in watchlist if w.symbol == "US.NEW0")
    # Stop at 122.0 is valid below cash $130.0 and must not be cleared by stale $100.0 prices.
    assert new0.stop_price == pytest.approx(122.0)
    store.close()


async def test_commit_watchlist_ignores_zombie_quotes_and_applies_post_snapshot_quotes(
    tmp_path: Path,
) -> None:
    day1 = datetime(2026, 11, 16, 14, 0, tzinfo=UTC)
    t0 = datetime(2026, 11, 17, 16, 10, tzinfo=UTC)  # 11:10 ET Day 2

    async def _run_case(
        db_name: str,
        *,
        phase: str,
        start_time: datetime,
        fail_missing_snap: bool,
    ) -> dict[str, WatchlistEntry]:
        clock = Clock(start_time)
        db_path = tmp_path / db_name
        seed_store = StateStore(db_path)
        seed_store.upsert_quotes([_quote("US.PLTR", 100.0, day1)], received_at=day1)
        seed_store.close()

        store = StateStore(db_path)

        class _LiveScreenBroker(FakeBroker):
            async def get_sector_movers(
                self, limit: int = 8, leaders_per_sector: int = 3, *, pre_market: bool = False
            ) -> list[SectorMover]:
                # Simulate an Ingestor poll firing mid-screen (before get_market_snapshots).
                stale_mid_ts = clock.now + timedelta(seconds=1)
                store.upsert_quotes(
                    [_quote("US.AMD", 95.0, stale_mid_ts)], received_at=stale_mid_ts
                )
                clock.now += timedelta(seconds=3)
                return await super().get_sector_movers(
                    limit=limit, leaders_per_sector=leaders_per_sector, pre_market=pre_market
                )

            async def get_market_snapshots(self, symbols: Sequence[str]) -> list[MarketSnapshot]:
                if fail_missing_snap and list(symbols) == ["US.PLTR"]:
                    raise BrokerTransportError("missing snapshot timeout")
                return await super().get_market_snapshots(symbols)

        broker = _LiveScreenBroker(cash=1_000_000.0, clock=clock)
        broker.set_quote(_quote("US.SPY", 600.0, clock.now))
        broker.set_quote(_quote("US.NVDA", 150.0, clock.now))
        broker.set_quote(_quote("US.AMD", 140.0, clock.now))
        broker.set_quote(_quote("US.PLTR", 130.0, clock.now))
        broker.set_screened_stocks(
            [
                ScreenedStock(
                    symbol="US.NVDA",
                    name="NVIDIA",
                    last_price=150.0,
                    market_cap=100e9,
                    change_1d_pct=6.0,
                    turnover_1d=2e9,
                    avg_turnover_20d=500e6,
                ),
                ScreenedStock(
                    symbol="US.AMD",
                    name="AMD",
                    last_price=140.0,
                    market_cap=80e9,
                    change_1d_pct=1.0,
                    turnover_1d=500e6,
                    avg_turnover_20d=500e6,
                ),
            ]
        )
        broker.set_market_snapshots(
            [
                MarketSnapshot(
                    symbol="US.NVDA",
                    name="NVIDIA",
                    last_price=150.0,
                    prev_close=141.0,
                    open=145.0,
                    high=151.0,
                    low=144.0,
                    volume=5_000_000,
                    turnover=750e6,
                    amplitude_pct=4.5,
                    volume_ratio=3.5,
                    market_cap=100e9,
                    pre_price=155.0,
                    pre_change_pct=9.9,
                    pre_turnover=30e6,
                    pre_amplitude_pct=2.0,
                ),
                MarketSnapshot(
                    symbol="US.AMD",
                    name="AMD",
                    last_price=140.0,
                    prev_close=138.0,
                    open=139.0,
                    high=141.0,
                    low=138.0,
                    volume=2_000_000,
                    turnover=280e6,
                    amplitude_pct=2.0,
                    volume_ratio=1.2,
                    market_cap=80e9,
                    pre_price=142.0,
                    pre_change_pct=2.9,
                    pre_turnover=10e6,
                    pre_amplitude_pct=1.5,
                ),
                MarketSnapshot(
                    symbol="US.PLTR",
                    name="Palantir",
                    last_price=130.0,
                    prev_close=125.0,
                    open=126.0,
                    high=131.0,
                    low=125.0,
                    volume=3_000_000,
                    turnover=390e6,
                    amplitude_pct=4.8,
                    volume_ratio=2.4,
                    market_cap=70e9,
                ),
            ]
        )

        async def runner(
            role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
        ) -> AgentRun:
            # Post-snapshot quote arrives while the Shortlist agent runs.
            clock.now += timedelta(seconds=2)
            store.upsert_quotes([_quote("US.NVDA", 115.0, clock.now)], received_at=clock.now)
            submit = next(t for t in tools if t.name == SUBMIT_WATCHLIST)
            reply = await submit.handler(
                {
                    "entries": [
                        {
                            "symbol": "US.NVDA",
                            "thesis": "Leader.",
                            "watch_levels": [156.0],
                            "stop_price": 122.0,
                            "screen_score": 0.95,
                        },
                        {
                            "symbol": "US.AMD",
                            "thesis": "Outside top-1 shortlist_candidates.",
                            "watch_levels": [145.0],
                            "stop_price": 130.0,
                            "screen_score": 0.90,
                        },
                        {
                            "symbol": "US.PLTR",
                            "thesis": "Off-universe mover.",
                            "watch_levels": [132.0],
                            "stop_price": 122.0,
                            "screen_score": 0.85,
                        },
                    ]
                }
            )
            assert not reply.get("is_error"), reply
            return AgentRun(num_turns=1, credits=0.02, duration_s=0.4)

        ingestor = Ingestor(
            broker,
            store,
            ("US.NVDA",),
            IngestionConfig(quote_every_s=0.0, account_every_s=0.0),
            clock=clock,
            regime_symbols=("US.SPY",),
        )
        core = DroverCore.build(
            store=store,
            broker=broker,
            ingestor=ingestor,
            decision_runner=runner,
            clock=clock,
            enable_discovery=True,
            screener_config=ScreenerConfig(
                shortlist_candidates=1,
                min_watchlist_size=3,
                max_watchlist_size=3,
            ),
        )
        await core.startup()
        store.consume_triggers(
            [t.trigger_id for t in store.pending_triggers() if t.trigger_id is not None]
        )
        store.add_trigger(
            PendingTrigger(type=TriggerType.SCREEN, ts=clock.now, details={"phase": phase})
        )
        assert await core.scheduler.step_once() is True
        result = {e.symbol: e for e in store.watchlist()}
        store.close()
        return result

    post_res = await _run_case(
        "post_fresh.db", phase="post_open", start_time=t0, fail_missing_snap=False
    )
    assert post_res["US.NVDA"].stop_price is None
    assert post_res["US.AMD"].stop_price == pytest.approx(130.0)
    assert post_res["US.PLTR"].stop_price == pytest.approx(122.0)

    fallback_res = await _run_case(
        "post_snap_err.db", phase="post_open", start_time=t0, fail_missing_snap=True
    )
    assert fallback_res["US.PLTR"].stop_price == pytest.approx(122.0)

    pre_res = await _run_case(
        "pre_open.db", phase="pre_open", start_time=T_PREOPEN, fail_missing_snap=False
    )
    assert pre_res["US.NVDA"].stop_price == pytest.approx(122.0)


async def test_regular_post_open_unrestricted_on_stale_watchlist_then_capped_when_fresh(
    tmp_path: Path,
) -> None:
    day1 = datetime(2026, 11, 16, 14, 0, tzinfo=UTC)
    day2_1010 = datetime(2026, 11, 17, 15, 10, tzinfo=UTC)  # 10:10 ET (regular post_open)
    clock = Clock(day2_1010)
    db_path = tmp_path / "regular_post_open.db"

    seed_store = StateStore(db_path)
    seed_store.replace_watchlist(
        [
            WatchlistEntry(
                symbol=f"US.OLD{i}",
                thesis=f"Day 1 pick OLD{i}.",
                watch_levels=(105.0,),
                screen_score=0.90 - i * 0.02,
            )
            for i in range(4)
        ],
        updated_at=day1,
    )
    seed_store.close()

    all_syms = [*(f"US.NEW{i}" for i in range(4)), *(f"US.LATE{i}" for i in range(4))]
    broker = FakeBroker(cash=1_000_000.0, clock=clock)
    broker.set_quote(_quote("US.SPY", 600.0, clock.now))
    for sym in all_syms:
        broker.set_quote(_quote(sym, 120.0, clock.now))
    broker.set_screened_stocks(
        [
            ScreenedStock(
                symbol=sym,
                name=sym.removeprefix("US."),
                last_price=120.0,
                market_cap=80e9,
                change_1d_pct=3.0,
                turnover_1d=1e9,
                avg_turnover_20d=500e6,
            )
            for sym in all_syms
        ]
    )

    shortlist_prompts: list[str] = []
    submitted_batches = [
        [f"US.NEW{i}" for i in range(4)],
        [f"US.LATE{i}" for i in range(4)],
    ]

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        shortlist_prompts.append(prompt)
        picks = submitted_batches[len(shortlist_prompts) - 1]
        submit = next(t for t in tools if t.name == SUBMIT_WATCHLIST)
        reply = await submit.handler(
            {
                "entries": [
                    {
                        "symbol": sym,
                        "thesis": f"Post-open candidate {sym}.",
                        "watch_levels": [125.0],
                        "stop_price": 112.0,
                        "screen_score": 0.95 - i * 0.02,
                    }
                    for i, sym in enumerate(picks)
                ]
            }
        )
        assert not reply.get("is_error"), reply
        return AgentRun(num_turns=1, credits=0.02, duration_s=0.3)

    store = StateStore(db_path)
    ingestor = Ingestor(
        broker,
        store,
        ("US.DUMMY",),
        IngestionConfig(quote_every_s=0.0, account_every_s=0.0),
        clock=clock,
        regime_symbols=("US.SPY",),
    )
    core = DroverCore.build(
        store=store,
        broker=broker,
        ingestor=ingestor,
        decision_runner=runner,
        clock=clock,
        enable_discovery=True,
        screener_config=ScreenerConfig(
            min_watchlist_size=4,
            max_watchlist_size=4,
            max_post_open_replacements=1,
        ),
    )
    await core.startup()
    await core.step()  # Enqueues and processes regular screen_post_open (Day-1 watchlist is stale)

    assert len(shortlist_prompts) == 1
    assert "Run: SCREEN:POST_OPEN_BOOTSTRAP" in shortlist_prompts[0]
    assert "BOOTSTRAP RULE:" in shortlist_prompts[0]
    first_syms = {w.symbol for w in store.watchlist()}
    assert first_syms == {f"US.NEW{i}" for i in range(4)}
    assert store.watchlist_updated_at() == day2_1010

    # Second regular post_open run on the same NY day must respect max_post_open_replacements=1.
    clock.now = day2_1010 + timedelta(minutes=5)
    store.add_trigger(
        PendingTrigger(type=TriggerType.SCREEN, ts=clock.now, details={"phase": "post_open"})
    )
    assert await core.scheduler.step_once() is True

    assert len(shortlist_prompts) == 2
    assert "Run: SCREEN:POST_OPEN at " in shortlist_prompts[1]
    assert "POST_OPEN RULE:" in shortlist_prompts[1]
    assert "replace at most 1 flat symbols" in shortlist_prompts[1]
    second_syms = {w.symbol for w in store.watchlist()}
    assert len(second_syms & first_syms) == 3
    assert len(second_syms - first_syms) == 1
    store.close()


async def test_lane2_pre_close_cleared_overnight_flattens_before_converging(
    tmp_path: Path,
) -> None:
    """When RiskEngine clears hold_overnight in pre-close, Lane 2 exits instead of buying."""
    clock = Clock(datetime(2026, 11, 16, 20, 46, tzinfo=UTC))  # 15:46 ET

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        if "=== US.NVDA ===" in prompt:
            await _submit(
                tools,
                {
                    "symbol": "US.NVDA",
                    "stance": "TARGET",
                    "target_weight": 0.10,
                    "urgency": "IMMEDIATE",
                    "stop_price": 135.0,
                    "hold_overnight": True,
                    "confidence": 0.85,
                    "thesis": "Add into close.",
                    "invalidation": "Below 135.",
                    "reason": "Add to position during pre-close.",
                },
            )
        return AgentRun(num_turns=1, credits=0.04, duration_s=0.4)

    broker, store, core = _make_core(tmp_path, clock, runner, watchlist=("US.NVDA",))
    b1 = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=140.0, ref="s1")
    )
    broker.fill(b1, 100, 140.0)
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))  # +0.71% < +1.5% cushion
    await core.startup()
    # Mark pre-close review done so the step runs the queued Lane 2 trigger directly.
    store.record_session_event("portfolio_review_open", clock.now)
    store.record_session_event("portfolio_review_pre_close", clock.now)
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))

    await core.step()

    plan = store.plan("US.NVDA")
    assert plan is not None and plan.stance is PlanStance.EXIT
    open_orders = store.orders(open_only=True)
    assert [(o.symbol, o.side, o.qty) for o in open_orders] == [("US.NVDA", OrderSide.SELL, 100)]
    store.close()


async def test_lane2_pre_close_gate_waits_for_pending_review_on_other_holdings(
    tmp_path: Path,
) -> None:
    """Lane 2 pre-close gating only checks the evaluated symbol, sparing unreviewed holdings."""
    clock = Clock(datetime(2026, 11, 16, 20, 44, 50, tzinfo=UTC))  # 15:44:50 ET (pre-gate)

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        if "=== US.NVDA ===" in prompt:
            # Turn crosses into the 15:45 ET pre-close window while running.
            clock.now = datetime(2026, 11, 16, 20, 46, tzinfo=UTC)
            await _submit(
                tools,
                {
                    "symbol": "US.NVDA",
                    "stance": "TARGET",
                    "target_weight": 0.10,
                    "urgency": "IMMEDIATE",
                    "stop_price": 135.0,
                    "hold_overnight": True,
                    "confidence": 0.85,
                    "thesis": "Add.",
                    "invalidation": "Below 135.",
                    "reason": "Add.",
                },
            )
        return AgentRun(num_turns=1, credits=0.04, duration_s=0.4)

    broker, store, core = _make_core(tmp_path, clock, runner, watchlist=("US.NVDA", "US.AAPL"))
    b1 = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=140.0, ref="s1")
    )
    b2 = await broker.place_limit_order(
        OrderRequest(symbol="US.AAPL", side=OrderSide.BUY, qty=100, limit_price=200.0, ref="s2")
    )
    broker.fill(b1, 100, 140.0)
    broker.fill(b2, 100, 200.0)
    broker.set_quote(_quote("US.NVDA", 141.0, clock.now))
    broker.set_quote(_quote("US.AAPL", 205.0, clock.now))
    await core.startup()
    store.record_session_event("portfolio_review_open", clock.now)
    store.add_trigger(PendingTrigger(type=TriggerType.PRICE_BREAK, symbol="US.NVDA", ts=clock.now))

    await core.step()

    nvda_plan = store.plan("US.NVDA")
    assert nvda_plan is not None and nvda_plan.stance is PlanStance.EXIT
    assert store.plan("US.AAPL") is None
    open_orders = store.orders(open_only=True)
    assert [(o.symbol, o.side, o.qty) for o in open_orders] == [("US.NVDA", OrderSide.SELL, 100)]
    store.close()


async def test_continuous_gate_rechecks_overnight_profit_cushion(tmp_path: Path) -> None:
    """An approved overnight position that loses its profit cushion before close is flattened."""
    clock = Clock(datetime(2026, 11, 16, 20, 46, tzinfo=UTC))  # 15:46 ET

    async def runner(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        if "=== US.NVDA ===" in prompt:
            await _submit(
                tools,
                {
                    "symbol": "US.NVDA",
                    "stance": "KEEP",
                    "stop_price": 135.0,
                    "hold_overnight": True,
                    "confidence": 0.85,
                    "thesis": "Strong leader.",
                    "invalidation": "Below 135.",
                    "reason": "Hold overnight.",
                },
            )
        return AgentRun(num_turns=1, credits=0.04, duration_s=0.4)

    broker, store, core = _make_core(tmp_path, clock, runner, watchlist=("US.NVDA",))
    b1 = await broker.place_limit_order(
        OrderRequest(symbol="US.NVDA", side=OrderSide.BUY, qty=100, limit_price=140.0, ref="s1")
    )
    broker.fill(b1, 100, 140.0)
    broker.set_quote(_quote("US.NVDA", 142.8, clock.now))  # +2.0% cushion at 15:46 ET
    await core.startup()
    store.record_session_event("portfolio_review_open", clock.now)

    await core.step()
    approved = store.plan("US.NVDA")
    assert approved is not None and approved.hold_overnight is True
    assert store.orders(open_only=True) == []

    # Price drops to +0.5% uPnL at 15:50 ET with no new agent turn -> continuous gate flattens.
    clock.now = datetime(2026, 11, 16, 20, 50, tzinfo=UTC)
    broker.set_quote(_quote("US.NVDA", 140.7, clock.now))
    await core.step()

    flattened = store.plan("US.NVDA")
    assert flattened is not None and flattened.stance is PlanStance.EXIT
    assert "cushion" in flattened.reason
    open_orders = store.orders(open_only=True)
    assert [(o.symbol, o.side, o.qty) for o in open_orders] == [("US.NVDA", OrderSide.SELL, 100)]
    store.close()
