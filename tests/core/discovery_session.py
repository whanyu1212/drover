"""An offline discovery-mode paper session, screened by the real `DiscoveryService`."""

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from qoder_agent_sdk import SdkMcpTool

from drover.agent.decision import SUBMIT_PLAN
from drover.agent.runtime import AgentRole, AgentRun
from drover.agent.shortlist import SUBMIT_WATCHLIST
from drover.core.ingestion import IngestionConfig, Ingestor
from drover.core.models import Bar, BarInterval, Quote, ScreenedStock
from drover.core.scheduler import DecisionRunner, DroverCore
from drover.core.store import StateStore
from drover.screener import ScreenerConfig
from tests.core.fixed_session import (
    FIRST_BAR_CLOSE,
    PRE_CLOSE,
    SESSION_CLOSE,
    SESSION_OPEN,
    SYMBOL,
    Clock,
    PaperAccount,
    ZeroRowBroker,
    paper_account,
)

ADDED = "US.AMD"
STARTED = SESSION_OPEN + timedelta(minutes=1)  # 09:31 ET, after the pre-open screen window
SCREEN_AT = SESSION_OPEN + timedelta(minutes=35, seconds=5)  # in the post-open screen window
SHORTLIST_DURATION = timedelta(seconds=3)
PRIMED_BAR_CLOSE = SESSION_OPEN + timedelta(minutes=30)
ENTRY_BAR_CLOSE = SESSION_OPEN + timedelta(minutes=45)
ENTRY_AT = ENTRY_BAR_CLOSE + timedelta(seconds=6)
FILL_AT = ENTRY_AT + timedelta(seconds=5)
RESTART_AT = FILL_AT + timedelta(seconds=5)

# "replace": the screen replaces the seed watchlist with US.AMD, which the core then enters.
# "keep": the screen has no candidates and commits nothing, so the seed watchlist trades.
type ScreenOutcome = Literal["replace", "keep"]


def _bar(symbol: str, end: datetime, close: float) -> Bar:
    return Bar(
        symbol=symbol,
        interval=BarInterval.M15,
        end=end,
        open=141,
        high=max(141, close),
        low=min(141, close),
        close=close,
        volume=100_000,
    )


def _proposal(symbol: str, stance: Literal["KEEP", "TARGET", "EXIT"]) -> dict[str, object]:
    proposal: dict[str, object] = {
        "symbol": symbol,
        "stance": stance,
        "confidence": 0.8,
        "thesis": "Synthetic session.",
        "invalidation": "Below 140.",
        "reason": f"{stance} on the trigger.",
    }
    if stance == "KEEP":
        return {**proposal, "stop_price": 140.0}
    if stance == "TARGET":
        return {
            **proposal,
            "target_weight": 0.12,
            "urgency": "IMMEDIATE",
            "limit_band": [141.5, 143.0],
            "stop_price": 140.0,
        }
    return {**proposal, "urgency": "IMMEDIATE"}


def _runner(clock: Clock, screen: ScreenOutcome, screen_at: datetime) -> DecisionRunner:
    """The Shortlist and Decision agents. A bar close before `screen_at` is only watched."""

    async def run(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        if role.name == "shortlist":
            clock.now += SHORTLIST_DURATION
            if screen == "replace":
                submit = next(tool for tool in tools if tool.name == SUBMIT_WATCHLIST)
                entry = {
                    "symbol": ADDED,
                    "thesis": "Post-open leader.",
                    "watch_levels": [150.0],
                    "screen_score": 0.9,
                }
                await submit.handler({"entries": [entry], "summary": "One pick."})
            return AgentRun(
                num_turns=1, credits=0.05, duration_s=SHORTLIST_DURATION.total_seconds()
            )
        if "STOP_EXIT" in prompt:
            stance = "EXIT"
        elif "BAR_CLOSE" in prompt:
            stance = "KEEP" if clock.now < screen_at else "TARGET"
        else:
            return AgentRun(num_turns=1, credits=0.04)
        symbol = ADDED if f"=== {ADDED} ===" in prompt else SYMBOL
        submit = next(tool for tool in tools if tool.name == SUBMIT_PLAN)
        await submit.handler(_proposal(symbol, stance))
        return AgentRun(num_turns=1, credits=0.04)

    return run


def _discovery_core(store: StateStore, account: PaperAccount, runner: DecisionRunner) -> DroverCore:
    return DroverCore.build(
        store=store,
        broker=account.broker,
        ingestor=Ingestor(
            account.broker,
            store,
            (SYMBOL,),
            IngestionConfig(quote_every_s=0, account_every_s=0, daily_backfill_bars=0),
            clock=account.clock,
            regime_symbols=("US.SPY",),
        ),
        decision_runner=runner,
        clock=account.clock,
        enable_discovery=True,
        screener_config=ScreenerConfig(min_watchlist_size=1, max_watchlist_size=3),
    )


async def record_discovery_session(
    path: Path,
    *,
    screen: ScreenOutcome = "replace",
    restart: bool = False,
    account: PaperAccount | None = None,
    days_later: int = 0,
) -> None:
    """Run a discovery-mode session against the store at `path`, seeded with US.NVDA.

    The session is `days_later` days after 16 Nov 2026, against a new paper account or
    `account`. A bar close on US.NVDA gets a KEEP plan; the post-open screen runs as `screen`
    says; the core enters the symbol it then trades on the next bar close and exits it at its
    stop before the close. The screen primes a strong closed bar for the symbol it adds, which
    must not reach the core as a bar close. With `restart`, the core stops before the entry's
    fill reaches it, and a new core on the same database rebuilds it five seconds later.
    """
    shift = timedelta(days=days_later)
    account = account or paper_account()
    clock, broker = account.clock, account.broker
    traded = ADDED if screen == "replace" else SYMBOL
    runner = _runner(clock, screen, SCREEN_AT + shift)
    prices = {SYMBOL: 141.0, ADDED: 141.0}
    bars: dict[str, list[Bar]] = {SYMBOL: [], ADDED: []}

    def publish(price: float | None = None) -> None:
        if price is not None:
            prices[traded] = price
        for symbol, last in prices.items():
            broker.set_quote(
                Quote(
                    symbol=symbol,
                    last_price=last,
                    prev_close=141,
                    open=141,
                    high=max(141, last),
                    low=min(141, last),
                    volume=100_000,
                    ts=clock.now,
                )
            )

    def add_bar(symbol: str, end: datetime, close: float) -> None:
        bars[symbol].append(_bar(symbol, end + shift, close))
        broker.set_bars(symbol, BarInterval.M15, bars[symbol])

    def first_bar() -> None:
        publish(142.20)
        add_bar(SYMBOL, FIRST_BAR_CLOSE, 142.20)

    def screen_universe() -> None:
        publish()
        listed = ScreenedStock(
            symbol=ADDED,
            name="AMD",
            last_price=141,
            market_cap=100e9,
            change_1d_pct=2.0,
            turnover_1d=1e9,
            avg_turnover_20d=500e6,
        )
        broker.set_screened_stocks([listed] if screen == "replace" else [])
        add_bar(ADDED, FIRST_BAR_CLOSE, 141.1)
        add_bar(ADDED, PRIMED_BAR_CLOSE, 143.0)

    def entry_bar() -> None:
        publish(142.20)
        add_bar(traded, ENTRY_BAR_CLOSE, 142.20)

    def fill_open_orders() -> None:
        publish()
        for order in store.orders(open_only=True):
            assert order.limit_price is not None  # The core places limit orders only.
            broker.fill(order.order_id, order.qty - order.filled_qty, order.limit_price)

    steps: list[tuple[datetime, Callable[[], None]]] = [
        (FIRST_BAR_CLOSE + timedelta(seconds=6), first_bar),
        (SCREEN_AT, screen_universe),
        (ENTRY_AT, entry_bar),
        (FILL_AT, fill_open_orders),
    ]
    if restart:
        # The restarted core's first step, after its rebuild.
        steps.append((RESTART_AT + timedelta(seconds=5), publish))
    steps += [
        (PRE_CLOSE - timedelta(seconds=5), lambda: publish(139.50)),
        (PRE_CLOSE, publish),
        (PRE_CLOSE + timedelta(seconds=5), fill_open_orders),
        (SESSION_CLOSE, publish),
    ]
    clock.now = STARTED + shift
    publish()
    store = StateStore(path)
    try:
        core = _discovery_core(store, account, runner)
        await core.startup()
        for at, broker_event in steps:
            clock.now = at + shift
            broker_event()
            if restart and at == FILL_AT:
                # The core stops without polling the fill, so only its successor sees it.
                store.close()
                clock.now = RESTART_AT + shift
                publish()
                store = StateStore(path)
                core = _discovery_core(store, account, runner)
                await core.startup()
                continue
            await core.step()
    finally:
        store.close()


# Sorts after US.NVDA, so US.NVDA's turn runs first when both bars close on one tick.
PICK = "US.TSLA"
STOP_AT = SESSION_OPEN + timedelta(minutes=28)  # 09:58 ET, before the post-open screen
FLAT_BAR_CLOSE = SESSION_OPEN + timedelta(minutes=45)


def _flat_runner(clock: Clock) -> DecisionRunner:
    """Enter US.NVDA on its first bar, exit it at its stop, and keep it flat after the screen."""

    async def run(role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]) -> AgentRun:
        if role.name == "shortlist":
            clock.now += SHORTLIST_DURATION
            submit = next(tool for tool in tools if tool.name == SUBMIT_WATCHLIST)
            entry = {
                "symbol": PICK,
                "thesis": "Post-open leader.",
                "watch_levels": [150.0],
                "screen_score": 0.9,
            }
            await submit.handler({"entries": [entry], "summary": "One pick."})
            return AgentRun(num_turns=1, credits=0.05)
        if "STOP_EXIT" in prompt:
            stance = "EXIT"
        elif "BAR_CLOSE" in prompt:
            stance = "KEEP" if clock.now > SCREEN_AT else "TARGET"
        else:
            return AgentRun(num_turns=1, credits=0.04)
        symbol = PICK if f"=== {PICK} ===" in prompt else SYMBOL
        submit = next(tool for tool in tools if tool.name == SUBMIT_PLAN)
        await submit.handler(_proposal(symbol, stance))
        return AgentRun(num_turns=1, credits=0.04)

    return run


async def record_closed_drop(path: Path) -> None:
    """Record a discovery session whose screen drops US.NVDA after its position closed.

    US.NVDA is entered on its first bar close and exits at its stop before the post-open
    screen, which replaces the watchlist with US.TSLA. The broker keeps the closed position as
    a zero row, as moomoo does, so US.NVDA must drop out of the tradable and polled sets and
    its later bar close must not start a Decision turn.
    """
    clock = Clock(STARTED)
    broker = ZeroRowBroker(clock)
    account = PaperAccount(clock, broker)
    prices = {SYMBOL: 141.0, PICK: 141.0}
    bars: dict[str, list[Bar]] = {SYMBOL: [], PICK: []}

    def publish(**update: float) -> None:
        prices.update({f"US.{name}": price for name, price in update.items()})
        for symbol, last in prices.items():
            broker.set_quote(
                Quote(
                    symbol=symbol,
                    last_price=last,
                    prev_close=141,
                    open=141,
                    high=max(141, last),
                    low=min(141, last),
                    volume=100_000,
                    ts=clock.now,
                )
            )

    def add_bar(symbol: str, end: datetime, close: float) -> None:
        bars[symbol].append(_bar(symbol, end, close))
        broker.set_bars(symbol, BarInterval.M15, bars[symbol])

    def first_bar() -> None:
        publish(NVDA=142.20)
        add_bar(SYMBOL, FIRST_BAR_CLOSE, 142.20)

    def screen_universe() -> None:
        publish()
        listed = ScreenedStock(
            symbol=PICK,
            name="Tesla",
            last_price=141,
            market_cap=100e9,
            change_1d_pct=2.0,
            turnover_1d=1e9,
            avg_turnover_20d=500e6,
        )
        broker.set_screened_stocks([listed])

    def flat_bar() -> None:
        publish(NVDA=142.20, TSLA=142.20)
        add_bar(SYMBOL, FLAT_BAR_CLOSE, 142.20)
        add_bar(PICK, FLAT_BAR_CLOSE, 142.20)

    def fill_open_orders() -> None:
        publish()
        for order in store.orders(open_only=True):
            assert order.limit_price is not None  # The core places limit orders only.
            broker.fill(order.order_id, order.qty - order.filled_qty, order.limit_price)

    steps: list[tuple[datetime, Callable[[], None]]] = [
        (FIRST_BAR_CLOSE + timedelta(seconds=6), first_bar),
        (FIRST_BAR_CLOSE + timedelta(seconds=11), fill_open_orders),
        (STOP_AT, lambda: publish(NVDA=139.50)),
        (STOP_AT + timedelta(seconds=5), fill_open_orders),
        (SCREEN_AT, screen_universe),
        (FLAT_BAR_CLOSE + timedelta(seconds=6), flat_bar),
        (SESSION_CLOSE, publish),
    ]
    publish()
    store = StateStore(path)
    try:
        core = _discovery_core(store, account, _flat_runner(clock))
        await core.startup()
        for at, broker_event in steps:
            clock.now = at
            broker_event()
            await core.step()
    finally:
        store.close()
