"""Replay one fixed-watchlist session from a versioned, point-in-time fixture."""

from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from contextlib import closing
from datetime import date, datetime, timedelta
from itertools import pairwise
from math import isfinite
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from qoder_agent_sdk import SdkMcpTool

from drover.agent.decision import SUBMIT_PLAN
from drover.agent.runtime import AgentRole, AgentRun
from drover.broker.fake import FakeBroker
from drover.core import market_calendar
from drover.core.ingestion import DEFAULT_REGIME_SYMBOLS, IngestionConfig, Ingestor
from drover.core.models import (
    AgentRunRecord,
    Bar,
    BarInterval,
    CashBalance,
    Fill,
    OrderRequest,
    OrderSide,
    PlanUpdate,
    Position,
    Quote,
    ReceivedBar,
    SessionReport,
    SymbolPlan,
)
from drover.core.scheduler import DroverCore
from drover.core.store import StateStore

type UsSymbol = Annotated[str, Field(pattern=r"^US\.[A-Z0-9][A-Z0-9.-]*$")]


class ReplayError(ValueError):
    """The fixture cannot reproduce the core's requested input."""


class _ReplayModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class ReplayFill(_ReplayModel):
    """Additional shares filled on a previously placed order, identified by its ref."""

    ref: str = Field(min_length=1)
    qty: int = Field(gt=0)
    price: FiniteFloat = Field(gt=0)


class ReplayDecision(_ReplayModel):
    """One recorded decision invocation, including turns with no submitted plans."""

    label: str = Field(min_length=1)
    symbols: tuple[UsSymbol, ...] = Field(min_length=1)
    plans: tuple[PlanUpdate, ...] = ()
    credits: FiniteFloat = Field(default=0.0, ge=0)
    started_at: AwareDatetime | None = None
    available_at: AwareDatetime | None = None
    timed_out: bool = False

    @classmethod
    def from_run(cls, run: AgentRunRecord) -> Self:
        """Convert a captured turn whose scheduler processing finished."""
        turn = run.decision_turn
        if turn is None:
            raise ReplayError(f"run {run.run_id} has no structured Decision turn")
        if turn.outcome in ("failed", "interrupted"):
            raise ReplayError(f"run {run.run_id} {turn.outcome} before applying its proposals")
        if not run.completed:
            raise ReplayError(f"run {run.run_id} did not finish processing its proposals")
        return cls(
            label=turn.label,
            symbols=run.symbols,
            plans=turn.submissions,
            credits=run.credits or 0.0,
            started_at=run.started_at,
            available_at=turn.available_at,
            timed_out=turn.outcome == "timed_out",
        )

    @model_validator(mode="after")
    def _starts_before_output(self) -> Self:
        if (
            self.started_at is not None
            and self.available_at is not None
            and self.started_at > self.available_at
        ):
            raise ValueError(f"decision {self.label} starts after its output is available")
        return self

    @model_validator(mode="after")
    def _finite_prices(self) -> Self:
        for plan in self.plans:
            prices = (
                plan.stop_price,
                plan.take_profit_price,
                *plan.watch_levels,
                *(plan.limit_band or ()),
            )
            if any(price is not None and not isfinite(price) for price in prices):
                raise ValueError(f"{plan.symbol} plan prices must be finite")
        return self


class ReplayFrame(_ReplayModel):
    """One core step. Market inputs and fills become available at this receipt time."""

    at: AwareDatetime
    quotes: tuple[Quote, ...] = ()
    bars: tuple[Bar, ...] = ()
    fills: tuple[ReplayFill, ...] = ()
    decisions: tuple[ReplayDecision, ...] = ()

    @model_validator(mode="after")
    def _validate_receipts(self) -> Self:
        for quote in self.quotes:
            if quote.ts.utcoffset() is None or quote.ts > self.at:
                raise ValueError(f"{quote.symbol} quote needs a source time at or before {self.at}")
            prices = (quote.last_price, quote.prev_close, quote.open, quote.high, quote.low)
            if not all(map(isfinite, prices)):
                raise ValueError(f"{quote.symbol} quote prices must be finite")
        for bar in self.bars:
            if bar.end.utcoffset() is None:
                raise ValueError("bar close timestamps must have a time zone")
            if bar.interval not in (BarInterval.M15, BarInterval.DAY):
                raise ValueError("replay supports 15m bars and 1d context")
            if not all(map(isfinite, (bar.open, bar.high, bar.low, bar.close))):
                raise ValueError(f"{bar.symbol} bar prices must be finite")
        for decision in self.decisions:
            if decision.available_at is not None and decision.available_at > self.at:
                raise ValueError(f"decision {decision.label} is unavailable at {self.at}")
        return self


class ReplaySession(_ReplayModel):
    """One New York trading date, with a flat initial account and an explicit time line."""

    version: Literal[1]
    session_date: date
    watchlist: tuple[UsSymbol, ...] = Field(min_length=1)
    starting_cash: FiniteFloat = Field(default=1_000_000.0, gt=0)
    frames: tuple[ReplayFrame, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _validate_session(self) -> Self:
        market_calendar.ensure_coverage(self.session_date)
        if market_calendar.session_for(self.session_date) is None:
            raise ValueError(f"{self.session_date} is not a trading session")
        if len(self.watchlist) != len(set(self.watchlist)):
            raise ValueError("watchlist symbols must be unique")
        if any(
            frame.at.astimezone(market_calendar.NEW_YORK).date() != self.session_date
            for frame in self.frames
        ):
            raise ValueError(f"frame receipt times must be on {self.session_date} New York time")
        if any(first.at >= second.at for first, second in pairwise(self.frames)):
            raise ValueError("frame receipt times must be strictly increasing")
        if self.frames[0].fills or self.frames[0].decisions:
            raise ValueError("the startup frame can only contain market data")
        missing = set(self.watchlist) - {quote.symbol for quote in self.frames[0].quotes}
        if missing:
            raise ValueError(f"startup frame is missing quotes for {', '.join(sorted(missing))}")
        tracked = {*self.watchlist, *DEFAULT_REGIME_SYMBOLS}
        observed = {item.symbol for frame in self.frames for item in (*frame.quotes, *frame.bars)}
        if untracked := observed - tracked:
            raise ValueError(f"market data has untracked symbols: {', '.join(sorted(untracked))}")
        return self


def require_single_frame_turns(frames: Sequence[ReplayFrame]) -> None:
    """Refuse a recorded turn that began at or before the frame preceding its output.

    Replay runs a whole turn inside the core step of its output frame. A turn that was
    already running when an earlier frame arrived would be replayed as if it started later,
    with inputs the recorded turn never saw.

    Raises:
        ReplayError: a turn's start and output fall in different frame intervals.
    """
    for previous, frame in pairwise(frames):
        for decision in frame.decisions:
            if decision.started_at is not None and decision.started_at <= previous.at:
                raise ReplayError(
                    f"decision {decision.label} for {', '.join(decision.symbols)} started at "
                    f"{decision.started_at.isoformat()}, at or before the frame at "
                    f"{previous.at.isoformat()}, but its output enters the frame at "
                    f"{frame.at.isoformat()}; turns that span frames are not supported"
                )


class ReplayResult(_ReplayModel):
    """Deterministic core outputs. A window ending before the close has no report."""

    plan_revisions: tuple[SymbolPlan, ...]
    order_intents: tuple[OrderRequest, ...]
    fills: tuple[Fill, ...]
    report: SessionReport | None


class ReplayBroker(FakeBroker):
    """Serve recorded market data and apply only the explicitly supplied fills."""

    def __init__(self, cash: float, clock: Callable[[], datetime]) -> None:
        super().__init__(cash=cash, clock=clock)
        self._replay_clock = clock
        self._receipt: datetime | None = None
        self._frame_quotes: dict[str, Quote] = {}
        self._latest_quotes: dict[str, Quote] = {}
        self._bar_versions: dict[tuple[str, BarInterval], dict[datetime, ReceivedBar]] = (
            defaultdict(dict)
        )
        self.order_intents: list[OrderRequest] = []

    def apply_market_data(self, frame: ReplayFrame) -> None:
        """Expose this frame to broker reads at the current virtual time."""
        if frame.at != self._replay_clock() or (
            self._receipt is not None and frame.at <= self._receipt
        ):
            raise ReplayError(f"market frame at {frame.at} is out of order for the replay clock")
        self._receipt = frame.at
        self._frame_quotes = {quote.symbol: quote for quote in frame.quotes}
        self._latest_quotes.update(self._frame_quotes)
        for bar in frame.bars:
            series = (bar.symbol, bar.interval)
            self._bar_versions[series][bar.end] = ReceivedBar(
                bar=bar, received_at=frame.at, closed=bar.end <= frame.at
            )

    async def get_quotes(self, symbols: Sequence[str]) -> list[Quote]:
        # Serving a cached quote on a frame without a receipt would reset the core's freshness.
        if self._receipt != self._replay_clock():
            return []
        return [self._frame_quotes[symbol] for symbol in symbols if symbol in self._frame_quotes]

    async def get_bars(self, symbol: str, interval: BarInterval, count: int) -> list[Bar]:
        return self._visible_bars(symbol, interval)[-count:]

    async def get_history_bars(
        self, symbol: str, interval: BarInterval, *, start: date, end: date
    ) -> list[Bar]:
        if end < start:
            raise ValueError(f"end date {end} precedes start date {start}")
        now = self._replay_clock()
        return [
            bar
            for bar in self._visible_bars(symbol, interval)
            if bar.end <= now
            and start <= bar.end.astimezone(market_calendar.NEW_YORK).date() <= end
        ]

    def _visible_bars(self, symbol: str, interval: BarInterval) -> list[Bar]:
        now = self._replay_clock()
        versions = self._bar_versions.get((symbol, interval), {})
        # A cached forming revision would be treated as closed by StateStore after bar.end.
        return [
            revision.bar
            for _, revision in sorted(versions.items())
            if revision.received_at <= now and (revision.closed or now < revision.bar.end)
        ]

    async def get_positions(self) -> list[Position]:
        # Mark to the latest observation without serving it as a fresh quote receipt.
        return [
            position.model_copy(
                update={
                    "market_value": position.qty * self._latest_quotes[position.symbol].last_price
                }
            )
            for position in await super().get_positions()
        ]

    async def get_cash(self) -> CashBalance:
        balance = await super().get_cash()
        market_value = sum(position.market_value for position in await self.get_positions())
        return balance.model_copy(
            update={"market_value": market_value, "total_assets": balance.cash + market_value}
        )

    async def place_limit_order(self, request: OrderRequest) -> str:
        order_id = await super().place_limit_order(request)
        self.order_intents.append(request)
        return order_id

    async def apply_fill(self, fill: ReplayFill, *, since: datetime) -> None:
        at = self._replay_clock()
        order = await self.find_order(fill.ref, since)
        if order is None:
            raise ReplayError(f"no earlier order with ref {fill.ref} for the fill at {at}")
        limit = order.limit_price
        assert limit is not None  # FakeBroker only accepts limit orders.
        if (order.side is OrderSide.BUY and fill.price > limit) or (
            order.side is OrderSide.SELL and fill.price < limit
        ):
            raise ReplayError(f"fill for {fill.ref} is outside its limit at {at}")
        try:
            self.fill(order.order_id, fill.qty, fill.price)
        except ValueError as err:
            raise ReplayError(f"cannot apply fill for {fill.ref} at {at}: {err}") from err


class _RecordedDecisions:
    def __init__(self) -> None:
        self.pending: deque[ReplayDecision] = deque()
        self.failure: ReplayError | None = None

    async def __call__(
        self, role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        run_line = prompt.partition("\n")[0]
        label = run_line.removeprefix("Run: ").partition(" at ")[0]
        try:
            return await self._submit(role, label, tools)
        except ReplayError as err:
            # The scheduler contains runner errors. Check the failure after the deterministic step.
            if self.failure is None:
                self.failure = err
            return AgentRun(timed_out=True)

    async def _submit(
        self,
        role: AgentRole,
        label: str,
        tools: Sequence[SdkMcpTool[Any]],
    ) -> AgentRun:
        if not self.pending:
            raise ReplayError(f"missing recorded decision for {label}")
        decision = self.pending[0]
        if decision.label != label:
            raise ReplayError(f"expected decision {decision.label}, core requested {label}")
        submit = next(tool for tool in tools if tool.name == SUBMIT_PLAN)
        for plan in decision.plans:
            args = plan.model_dump(mode="json")
            if reason := role.check_args(SUBMIT_PLAN, args):
                raise ReplayError(reason)
            response = await submit.handler(args)
            if response.get("is_error"):
                raise ReplayError(f"recorded submission rejected by tool for {plan.symbol}")
        self.pending.popleft()
        return AgentRun(credits=decision.credits, timed_out=decision.timed_out)

    def check_frame(self, frame: ReplayFrame, store: StateStore) -> None:
        if self.failure is not None:
            raise ReplayError(f"decision mismatch at {frame.at}: {self.failure}") from self.failure
        if self.pending:
            raise ReplayError(f"unused recorded decision {self.pending[0].label} at {frame.at}")
        if not frame.decisions:
            return
        runs = list(reversed(store.agent_runs(limit=len(frame.decisions))))
        expected = [decision.symbols for decision in frame.decisions]
        observed = [run.symbols for run in runs if run.started_at == frame.at]
        if observed != expected:
            raise ReplayError(
                f"decision symbols at {frame.at}: expected {expected}, core evaluated {observed}"
            )


async def run_replay(session: ReplaySession) -> ReplayResult:
    """Drive the real core offline with a fresh SQLite store and a virtual clock."""
    require_single_frame_turns(session.frames)
    market_session = market_calendar.session_for(session.session_date)
    assert market_session is not None  # ReplaySession validates the exchange date.
    initial = session.frames[0]
    now = initial.at

    def clock() -> datetime:
        return now

    broker = ReplayBroker(session.starting_cash, clock)
    decisions = _RecordedDecisions()
    with closing(StateStore(Path(":memory:"))) as store:
        ingestor = Ingestor(
            broker,
            store,
            session.watchlist,
            IngestionConfig(quote_every_s=0, account_every_s=0),
            clock=clock,
        )
        core = DroverCore.build(
            store=store,
            broker=broker,
            ingestor=ingestor,
            decision_runner=decisions,
            clock=clock,
        )
        broker.apply_market_data(initial)
        await core.startup()
        for frame in session.frames[1:]:
            now = frame.at
            broker.apply_market_data(frame)
            for fill in frame.fills:
                await broker.apply_fill(fill, since=initial.at)
            if frame.bars:
                await ingestor.receive_bars(frame.bars, at=now)
            decisions.pending.extend(frame.decisions)
            await core.step()
            decisions.check_frame(frame, store)

        report = store.session_report(session.session_date)
        if now >= market_session.close and report is None:
            raise ReplayError(f"core did not produce a closing report for {session.session_date}")
        activity = store.session_activity(initial.at, now + timedelta(microseconds=1))
        return ReplayResult(
            plan_revisions=activity.plan_revisions,
            order_intents=tuple(broker.order_intents),
            fills=activity.fills,
            report=report,
        )
