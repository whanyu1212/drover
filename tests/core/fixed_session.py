"""The offline fixed-watchlist paper session shared by acceptance and export tests."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from qoder_agent_sdk import SdkMcpTool

from drover.agent.decision import SUBMIT_PLAN
from drover.agent.runtime import AgentRole, AgentRun
from drover.broker.fake import FakeBroker
from drover.core.ingestion import IngestionConfig, Ingestor
from drover.core.models import Bar, BarInterval, Quote
from drover.core.scheduler import DecisionRunner, DroverCore
from drover.core.store import StateStore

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


def fixed_core(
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


def set_price(broker: FakeBroker, at: datetime, price: float) -> None:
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


def publish_first_bar(broker: FakeBroker, at: datetime) -> None:
    set_price(broker, at, 142.20)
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


async def decision(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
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


async def record_session(
    path: Path, *, until: datetime = SESSION_CLOSE, turn_duration: timedelta = timedelta()
) -> None:
    """Run the whole session against a new store at `path`, stopping after the step at `until`.

    The core enters on the first bar, is partially filled, exits at its stop before the
    pre-close review and is flat at the close. Each Decision turn delivers its output
    `turn_duration` after it starts.
    """
    clock = Clock(SESSION_OPEN - timedelta(minutes=30))
    broker = FakeBroker(cash=STARTING_CASH, clock=clock)
    set_price(broker, clock.now, 141.0)
    store = StateStore(path)

    async def timed_decision(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        clock.now += turn_duration
        return await decision(role, prompt, tools)

    try:
        core = fixed_core(store, broker, clock, timed_decision)
        await core.startup()

        entry_at = FIRST_BAR_CLOSE + timedelta(seconds=6)
        stop_at = PRE_CLOSE - timedelta(seconds=5)

        def fill_open_order(qty: int | None, price: float) -> None:
            [order] = store.orders(open_only=True)
            broker.fill(order.order_id, qty or order.qty - order.filled_qty, price)

        steps = (
            (SESSION_OPEN, lambda: None),
            (entry_at, lambda: publish_first_bar(broker, entry_at)),
            (entry_at + timedelta(seconds=5), lambda: fill_open_order(100, 142.20)),
            (stop_at, lambda: set_price(broker, stop_at, 139.50)),
            (PRE_CLOSE, lambda: None),
            (PRE_CLOSE + timedelta(seconds=5), lambda: fill_open_order(None, 139.50)),
            (SESSION_CLOSE, lambda: None),
        )
        for at, broker_event in steps:
            if at > until:
                break
            clock.now = at
            broker_event()
            await core.step()
    finally:
        store.close()
