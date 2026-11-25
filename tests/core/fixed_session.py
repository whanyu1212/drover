"""The offline fixed-watchlist paper session shared by acceptance and export tests."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from qoder_agent_sdk import SdkMcpTool

from drover.agent.decision import SUBMIT_PLAN
from drover.agent.runtime import AgentRole, AgentRun
from drover.broker.base import BrokerApiError
from drover.broker.fake import FakeBroker
from drover.core.ingestion import IngestionConfig, Ingestor
from drover.core.models import Bar, BarInterval, NewsDigestItem, Position, Quote
from drover.core.scheduler import DecisionRunner, DroverCore
from drover.core.store import StateStore
from drover.core.triggers import DEFAULT_TRIGGER_CONFIG, TriggerConfig
from drover.risk.config import DEFAULT_RISK_CONFIG, RiskConfig

SYMBOL = "US.NVDA"
STARTING_CASH = 1_000_000.0
SESSION_OPEN = datetime(2026, 11, 16, 14, 30, tzinfo=UTC)  # 09:30 ET
FIRST_BAR_CLOSE = SESSION_OPEN + timedelta(minutes=15)
PRE_CLOSE = SESSION_OPEN + timedelta(hours=6, minutes=15)
SESSION_CLOSE = SESSION_OPEN + timedelta(hours=6, minutes=30)
HEADLINE = NewsDigestItem(title="NVDA wins a data-centre order", source="Wire")


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@dataclass(frozen=True)
class PaperAccount:
    """A broker account that persists across the sessions recorded against it."""

    clock: Clock
    broker: FakeBroker


def paper_account() -> PaperAccount:
    clock = Clock(SESSION_OPEN - timedelta(minutes=30))
    return PaperAccount(clock, FakeBroker(cash=STARTING_CASH, clock=clock))


def fixed_core(
    store: StateStore,
    broker: FakeBroker,
    clock: Clock,
    runner: DecisionRunner,
    risk_config: RiskConfig = DEFAULT_RISK_CONFIG,
    *,
    trigger_config: TriggerConfig = DEFAULT_TRIGGER_CONFIG,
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
        risk_config=risk_config,
        trigger_config=trigger_config,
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


def publish_first_bar(
    broker: FakeBroker, at: datetime, *, end: datetime = FIRST_BAR_CLOSE, close: float = 142.20
) -> None:
    set_price(broker, at, close)
    broker.set_bars(
        SYMBOL,
        BarInterval.M15,
        [
            Bar(
                symbol=SYMBOL,
                interval=BarInterval.M15,
                end=end,
                open=141,
                high=max(141, close),
                low=141,
                close=close,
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


async def _keep_overnight(
    role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
) -> AgentRun:
    """`decision`, except that the pre-close review keeps the position overnight."""
    if "Run: PORTFOLIO_REVIEW:PRE_CLOSE" not in prompt:
        return await decision(role, prompt, tools)
    submit = next(tool for tool in tools if tool.name == SUBMIT_PLAN)
    await submit.handler(
        {
            "symbol": SYMBOL,
            "stance": "KEEP",
            "stop_price": 140.0,
            "hold_overnight": True,
            "confidence": 0.8,
            "thesis": "The opening move held.",
            "invalidation": "Below 140.",
            "reason": "Hold through the close.",
        }
    )
    return AgentRun(num_turns=1, credits=0.04)


# "stop_exit": enter on the first bar, partially filled, exit at the stop, flat at the close.
# "hold_overnight": enter on the first bar, fully filled, held through the close.
# "carried_stop": no entry; a position held from the previous day exits at its stop.
type Scenario = Literal["stop_exit", "hold_overnight", "carried_stop"]


async def record_session(
    path: Path,
    *,
    until: datetime | None = None,
    turn_duration: timedelta = timedelta(),
    account: PaperAccount | None = None,
    days_later: int = 0,
    scenario: Scenario = "stop_exit",
    risk_config: RiskConfig = DEFAULT_RISK_CONFIG,
    restart: bool = False,
    news_at: datetime | None = None,
) -> None:
    """Run a whole session against the store at `path`, stopping after the step at `until`.

    The session is `days_later` days after 16 Nov 2026 and runs `scenario`, against a new
    paper account or `account`, kept from an earlier session. Each Decision turn delivers its
    output `turn_duration` after it starts. With `restart`, the core stops before the entry's
    fill reaches it, and a new core on the same database rebuilds it five seconds later. With
    `news_at`, between the fill and the stop, `HEADLINE` is published with a fresh quote.
    """
    shift = timedelta(days=days_later)
    account = account or paper_account()
    clock, broker = account.clock, account.broker
    clock.now = SESSION_OPEN + shift - timedelta(minutes=30)
    set_price(broker, clock.now, 141.0)
    store = StateStore(path)
    runner = _keep_overnight if scenario == "hold_overnight" else decision

    async def timed_decision(
        role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        clock.now += turn_duration
        return await runner(role, prompt, tools)

    try:
        core = fixed_core(store, broker, clock, timed_decision, risk_config)
        await core.startup()

        entry_at = FIRST_BAR_CLOSE + shift + timedelta(seconds=6)
        fill_at = entry_at + timedelta(seconds=5)
        stop_at = PRE_CLOSE + shift - timedelta(seconds=5)

        def fill_open_order(qty: int | None, price: float) -> None:
            [order] = store.orders(open_only=True)
            broker.fill(order.order_id, qty or order.qty - order.filled_qty, price)

        steps: list[tuple[datetime, Callable[[], None]]] = [(SESSION_OPEN + shift, lambda: None)]
        if scenario != "carried_stop":
            entry_qty = 100 if scenario == "stop_exit" else None
            steps += [
                (
                    entry_at,
                    lambda: publish_first_bar(broker, entry_at, end=FIRST_BAR_CLOSE + shift),
                ),
                (fill_at, lambda: fill_open_order(entry_qty, 142.20)),
            ]
            if restart:
                # The restarted core's first step, after its rebuild.
                steps.append((fill_at + timedelta(seconds=10), lambda: None))
        if news_at is not None:

            def publish_news() -> None:
                set_price(broker, news_at, 142.20)
                broker.set_news(SYMBOL, [HEADLINE])

            steps.append((news_at, publish_news))
        if scenario != "hold_overnight":
            steps.append((stop_at, lambda: set_price(broker, stop_at, 139.50)))
        else:
            # Lift above the +1.5% overnight profit cushion before the 15:45 ET gate.
            steps.append((stop_at, lambda: set_price(broker, stop_at, 145.0)))
        steps.append((PRE_CLOSE + shift, lambda: None))
        if scenario != "hold_overnight":
            steps.append(
                (PRE_CLOSE + shift + timedelta(seconds=5), lambda: fill_open_order(None, 139.50))
            )
        steps.append((SESSION_CLOSE + shift, lambda: None))
        for at, broker_event in steps:
            if until is not None and at > until:
                break
            clock.now = at
            broker_event()
            if restart and at == fill_at:
                # The core stops without polling the fill, so only its successor sees it.
                store.close()
                clock.now += timedelta(seconds=5)
                store = StateStore(path)
                core = fixed_core(store, broker, clock, timed_decision, risk_config)
                await core.startup()
                continue
            await core.step()
    finally:
        store.close()


WATCH_LEVEL = 142.0
BREAK_AT = SESSION_OPEN + timedelta(minutes=16)
REARM_AT = BREAK_AT + timedelta(seconds=20)
REBREAK_AT = BREAK_AT + timedelta(seconds=DEFAULT_TRIGGER_CONFIG.cooldown_s + 0.01)


class DeferredFillBroker(FakeBroker):
    """A broker whose `defer_fill` order fills only at `reveal`, rejecting its cancels until then.

    Live, the broker had already filled the order when the core's cancel arrived, so the
    cancel failed and the fill only reached the core at a later sync.
    """

    def __init__(self, clock: Clock) -> None:
        super().__init__(cash=STARTING_CASH, clock=clock)
        self._deferred: tuple[str, int, float] | None = None

    def defer_fill(self, order_id: str, qty: int, price: float) -> None:
        """Queue a fill the broker has made but does not report until `reveal`."""
        self._deferred = (order_id, qty, price)

    def reveal(self) -> None:
        """Report the deferred fill now."""
        assert self._deferred is not None
        order_id, qty, price = self._deferred
        self._deferred = None
        super().fill(order_id, qty, price)

    async def cancel_order(self, order_id: str) -> None:
        if self._deferred is not None and order_id == self._deferred[0]:
            # Mirrors moomoo, which answers a bad cancel with a generic business error.
            raise BrokerApiError("sim_trade_cancel_order", -5, "backend business error")
        await super().cancel_order(order_id)


class ZeroRowBroker(FakeBroker):
    """A broker that, like moomoo, keeps reporting a closed position as a zero row that day."""

    def __init__(self, clock: Clock) -> None:
        super().__init__(cash=STARTING_CASH, clock=clock)
        self._closed: set[str] = set()

    def fill(self, order_id: str, qty: int, price: float) -> None:
        held = set(self._positions)
        super().fill(order_id, qty, price)
        self._closed |= held - set(self._positions)

    async def get_positions(self) -> list[Position]:
        held = await super().get_positions()
        flat = sorted(self._closed - {position.symbol for position in held})
        return [
            *held,
            *(Position(symbol=symbol, qty=0, avg_cost=0.0, market_value=0.0) for symbol in flat),
        ]


class DelayedQuotes(FakeBroker):
    """A broker whose next quote poll returns `delay` after it starts, as a live poll does."""

    def __init__(self, clock: Clock) -> None:
        super().__init__(cash=STARTING_CASH, clock=clock)
        self._delayed_clock = clock
        self.delay = timedelta()

    async def get_quotes(self, symbols: Sequence[str]) -> list[Quote]:
        self._delayed_clock.now += self.delay
        self.delay = timedelta()
        return await super().get_quotes(symbols)


async def _watch_level(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
    """Watch `WATCH_LEVEL` after the first bar close, and change nothing on a break."""
    if "BAR_CLOSE" in prompt:
        submit = next(tool for tool in tools if tool.name == SUBMIT_PLAN)
        await submit.handler(
            {
                "symbol": SYMBOL,
                "stance": "KEEP",
                "watch_levels": [WATCH_LEVEL],
                "confidence": 0.6,
                "thesis": "Watching the opening range high.",
                "invalidation": "No break.",
                "reason": "Wait for a break.",
            }
        )
    return AgentRun(num_turns=1, credits=0.04)


async def record_rebreak(
    path: Path,
    *,
    trigger_config: TriggerConfig = DEFAULT_TRIGGER_CONFIG,
    bar_close: float = 141.8,
    rearm_price: float = 141.0,
    rebreak_at: datetime = REBREAK_AT,
) -> None:
    """Record `WATCH_LEVEL` breaking up at `BREAK_AT` and, once re-armed, at `rebreak_at`.

    Each time is a tick start. The first break's quotes arrive two seconds after its tick
    starts and the second's 0.3 seconds after, so the breaks are just past the detector's
    default cooldown by tick start, but under it by receipt.
    """
    clock = Clock(SESSION_OPEN - timedelta(minutes=30))
    broker = DelayedQuotes(clock)
    set_price(broker, clock.now, 141.0)
    steps: list[tuple[datetime, Callable[[], None], timedelta]] = [
        (SESSION_OPEN, lambda: None, timedelta()),
        (
            FIRST_BAR_CLOSE + timedelta(seconds=6),
            lambda: publish_first_bar(broker, clock.now, close=bar_close),
            timedelta(),
        ),
        (BREAK_AT, lambda: set_price(broker, BREAK_AT, 142.1), timedelta(seconds=2)),
        (REARM_AT, lambda: set_price(broker, REARM_AT, rearm_price), timedelta()),
        (rebreak_at, lambda: set_price(broker, rebreak_at, 142.1), timedelta(seconds=0.3)),
        # The scheduler's own cooldown defers the second break's turn to this tick.
        (rebreak_at + timedelta(seconds=5), lambda: None, timedelta()),
    ]
    store = StateStore(path)
    try:
        core = fixed_core(store, broker, clock, _watch_level, trigger_config=trigger_config)
        await core.startup()
        for at, broker_event, delay in steps:
            clock.now = at
            broker_event()
            broker.delay = delay
            await core.step()
    finally:
        store.close()


async def record_rejected_cancel(path: Path) -> None:
    """Record a session whose entry fills at the broker while hidden, then is cancel-rejected.

    The first bar's TARGET fills the entry in full, but the broker keeps reporting it
    SUBMITTED and rejecting its cancel until the reveal step. The second bar's TARGET
    supersedes the first plan, so its cancel of the working order fails; the fill only
    reaches the store at the reveal sync. The position is kept overnight.
    """
    clock = Clock(SESSION_OPEN - timedelta(minutes=30))
    broker = DeferredFillBroker(clock)
    set_price(broker, clock.now, 141.0)
    store = StateStore(path)
    try:
        core = fixed_core(store, broker, clock, _keep_overnight)
        await core.startup()

        entry_at = FIRST_BAR_CLOSE + timedelta(seconds=6)
        second_close = FIRST_BAR_CLOSE + timedelta(minutes=15)
        revise_at = second_close + timedelta(seconds=6)
        reveal_at = revise_at + timedelta(seconds=30)
        for at in (SESSION_OPEN, entry_at, revise_at, reveal_at, PRE_CLOSE, SESSION_CLOSE):
            clock.now = at
            if at == entry_at:
                publish_first_bar(broker, at)
            elif at == revise_at:
                publish_first_bar(broker, at, end=second_close)
            elif at >= reveal_at:
                set_price(broker, at, 142.20)
            if at == reveal_at:
                broker.reveal()
            await core.step()
            if at == entry_at:
                [entry] = store.orders(open_only=True)
                broker.defer_fill(entry.order_id, entry.qty, 142.20)
    finally:
        store.close()
