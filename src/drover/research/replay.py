"""Replay one recorded session from a versioned, point-in-time fixture."""

import asyncio
import hashlib
import shutil
from collections import defaultdict, deque
from collections.abc import Callable, Collection, Coroutine, Generator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from itertools import count, pairwise
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any, Literal, Self, cast

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    field_serializer,
    field_validator,
    model_validator,
)
from qoder_agent_sdk import SdkMcpTool

from drover.agent.decision import SUBMIT_PLAN
from drover.agent.runtime import AgentRole, AgentRun
from drover.broker.base import BrokerAdapter, BrokerApiError
from drover.broker.fake import FakeBroker
from drover.core import market_calendar
from drover.core.ingestion import DEFAULT_REGIME_SYMBOLS, IngestionConfig, Ingestor, TickUpdate
from drover.core.models import (
    AgentRunRecord,
    Bar,
    BarInterval,
    CashBalance,
    Fill,
    OrderRequest,
    OrderSide,
    PendingTrigger,
    PlanUpdate,
    Position,
    Quote,
    ReceivedBar,
    SessionReport,
    SymbolPlan,
    TriggerType,
    WatchlistEntry,
)
from drover.core.scheduler import DroverCore, ScreenHandler
from drover.core.store import StateStore
from drover.core.triggers import LEGACY_V1_TRIGGER_CONFIG, TriggerConfig
from drover.risk.config import LEGACY_V1_RISK_CONFIG, RiskConfig

type UsSymbol = Annotated[str, Field(pattern=r"^US\.[A-Z0-9][A-Z0-9.-]*$")]

# The intraday bars a tick polls, live and in replay, which both run the default interval.
BAR_TICK_INTERVAL = IngestionConfig().bar_interval


class ReplayError(ValueError):
    """The fixture cannot reproduce the core's requested input."""


def file_sha256(path: Path) -> str:
    """The SHA-256 hex digest of a file's bytes."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def quote_source_limit(received_at: datetime) -> datetime:
    """Latest source time a quote received at `received_at` may carry.

    Before a trading day's regular open, moomoo can stamp quotes with that day's 09:30 ET open;
    from the open onward, and outside trading days, a quote's source time cannot exceed its
    receipt. Replay still serves every quote only at `received_at`.
    """
    session = market_calendar.session_at(received_at)
    if session is not None and received_at < session.open:
        return session.open
    return received_at


class _ReplayModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class ReplayPosition(_ReplayModel):
    """A position held when the session starts. A negative quantity is a short."""

    symbol: UsSymbol
    qty: int
    avg_cost: FiniteFloat = Field(gt=0)

    @model_validator(mode="after")
    def _held(self) -> Self:
        if self.qty == 0:
            raise ValueError(f"{self.symbol} starting position must have a non-zero quantity")
        return self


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
    outcome: Literal["returned", "timed_out", "failed", "interrupted"] = "returned"

    @model_validator(mode="before")
    @classmethod
    def _migrate_timed_out(cls, value: object) -> object:
        # Older v1 fixtures wrote `timed_out: true` before `outcome` replaced it.
        if not isinstance(value, dict):
            return value
        raw = cast(dict[str, object], value)
        if "timed_out" not in raw:
            return raw
        data = dict(raw)
        timed_out = data.pop("timed_out")
        if "outcome" not in data:
            if timed_out:
                data["outcome"] = "timed_out"
        elif bool(timed_out) != (data["outcome"] == "timed_out"):
            raise ValueError("timed_out disagrees with outcome")
        return data

    @classmethod
    def from_run(cls, run: AgentRunRecord) -> Self:
        """Convert a captured turn whose scheduler processing finished, or was interrupted."""
        turn = run.decision_turn
        if turn is None:
            raise ReplayError(f"run {run.run_id} has no structured Decision turn")
        if turn.outcome != "interrupted" and not run.completed:
            raise ReplayError(f"run {run.run_id} did not finish processing its proposals")
        if turn.outcome != "interrupted" and turn.available_at is None:
            raise ReplayError(f"run {run.run_id} has no output availability time")
        return cls(
            label=turn.label,
            symbols=run.symbols,
            plans=turn.submissions,
            credits=run.credits or 0.0,
            started_at=run.started_at,
            available_at=turn.available_at,
            outcome=turn.outcome,
        )

    @model_validator(mode="after")
    def _starts_before_output(self) -> Self:
        if self.outcome == "interrupted" and self.available_at is not None:
            raise ValueError(f"interrupted decision {self.label} cannot have an available_at time")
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


def _check_bars(bars: Sequence[Bar]) -> None:
    for bar in bars:
        if bar.end.utcoffset() is None:
            raise ValueError("bar close timestamps must have a time zone")
        if bar.interval not in (BarInterval.M15, BarInterval.DAY):
            raise ValueError("replay supports 15m bars and 1d context")
        if not all(map(isfinite, (bar.open, bar.high, bar.low, bar.close))):
            raise ValueError(f"{bar.symbol} bar prices must be finite")


class ReplayScreen(_ReplayModel):
    """One recorded screen, delivered at the frame of its output.

    `entries` is the reconciled watchlist the screen committed, or None when it committed
    nothing and the prior watchlist stayed. `primed_bars` are the bars the screen backfilled
    for the symbols it added; they reach the store directly, never as bar closes.
    """

    started_at: AwareDatetime
    phase: Literal["pre_open", "post_open"]
    bootstrap: bool = False
    entries: tuple[WatchlistEntry, ...] | None = None
    primed_bars: tuple[Bar, ...] = ()
    credits: FiniteFloat = Field(default=0.0, ge=0)

    @property
    def symbols(self) -> tuple[str, ...]:
        """The committed watchlist's symbols, empty when the screen committed nothing."""
        return tuple(entry.symbol for entry in self.entries or ())

    @model_validator(mode="after")
    def _validate_commit(self) -> Self:
        if len(self.symbols) != len(set(self.symbols)):
            raise ValueError(f"screen at {self.started_at} commits duplicate symbols")
        _check_bars(self.primed_bars)
        if stray := {bar.symbol for bar in self.primed_bars} - set(self.symbols):
            raise ValueError(
                f"screen at {self.started_at} primes bars for symbols it did not commit: "
                f"{', '.join(sorted(stray))}"
            )
        return self


class ReplayNewsTrigger(_ReplayModel):
    """A recorded `NEWS` trigger, with the poll time it was stamped with and its details."""

    symbol: UsSymbol
    ts: AwareDatetime
    details: dict[str, JsonValue]

    @classmethod
    def from_trigger(cls, trigger: PendingTrigger) -> Self:
        """Convert a recorded trigger, which the news poll always stamps with its symbol."""
        if trigger.symbol is None:
            raise ReplayError(f"NEWS trigger {trigger.trigger_id} at {trigger.ts} has no symbol")
        return cls(symbol=trigger.symbol, ts=trigger.ts, details=trigger.details)

    def pending(self) -> PendingTrigger:
        """The trigger as the news poll writes it to the store."""
        return PendingTrigger(
            type=TriggerType.NEWS, symbol=self.symbol, ts=self.ts, details=self.details
        )


class ReplayFrame(_ReplayModel):
    """One core tick, or a receipt inside one. Market inputs and fills arrive at this time.

    A restart frame is where a new core starts on the same store and broker, instead of a
    tick; it carries what that core received while starting, and no agent output. `news`
    holds the recorded `NEWS` triggers, enqueued after the frame's tick or restart, since
    replay polls no headlines. `tick_at`, when known, is the time the live tick that polled
    the frame's quotes, or the last of a bar tick's bars, started, before its receipt; that
    tick stamped its trigger detection and Lane 0 checks with it. `tick_open` marks a frame
    inside a live bar tick that a later frame with bars closes: its bars are stored at this
    receipt, as that tick's poll stored them, but its tick polls and reports nothing and only
    advances the session, so the closing frame's tick reports every bar the poll closed at
    once.
    """

    at: AwareDatetime
    tick_at: AwareDatetime | None = None
    tick_open: bool = False
    quotes: tuple[Quote, ...] = ()
    bars: tuple[Bar, ...] = ()
    fills: tuple[ReplayFill, ...] = ()
    decisions: tuple[ReplayDecision, ...] = ()
    screens: tuple[ReplayScreen, ...] = ()
    news: tuple[ReplayNewsTrigger, ...] = ()
    restart: bool = False

    @model_validator(mode="after")
    def _validate_tick_open(self) -> Self:
        if not self.tick_open:
            return self
        if self.restart:
            raise ValueError(f"the frame at {self.at} inside a bar tick cannot be a restart")
        if self.tick_at is not None:
            raise ValueError(f"the frame at {self.at} inside a bar tick cannot carry a tick start")
        if self.quotes and not self.screens:
            # A screen primes its quotes from the scheduler's side; any other quotes are a tick's.
            raise ValueError(
                f"the frame at {self.at} inside a bar tick can only carry quotes a screen primed"
            )
        return self

    @model_validator(mode="after")
    def _validate_tick_start(self) -> Self:
        if self.tick_at is None:
            return self
        if not self.quotes and not self.bars:
            raise ValueError(
                f"the frame at {self.at} has neither quotes nor bars, so it has no tick start"
            )
        if self.restart or self.screens:
            # Their quotes come from a core's rebuild or a screen's priming, not from a tick.
            raise ValueError(f"the restart or screen frame at {self.at} cannot carry a tick start")
        if self.tick_at > self.at:
            raise ValueError(f"tick start {self.tick_at} is after the frame's receipt at {self.at}")
        return self

    @model_validator(mode="after")
    def _validate_receipts(self) -> Self:
        limit = quote_source_limit(self.at)
        for quote in self.quotes:
            if quote.ts.utcoffset() is None:
                raise ValueError(f"{quote.symbol} quote source time must be timezone-aware")
            if quote.ts > limit:
                raise ValueError(f"{quote.symbol} quote needs a source time at or before {limit}")
            prices = (quote.last_price, quote.prev_close, quote.open, quote.high, quote.low)
            if not all(map(isfinite, prices)):
                raise ValueError(f"{quote.symbol} quote prices must be finite")
        _check_bars(self.bars)
        for decision in self.decisions:
            if decision.available_at is not None and decision.available_at > self.at:
                raise ValueError(f"decision {decision.label} is unavailable at {self.at}")
        for news in self.news:
            if news.ts > self.at:
                raise ValueError(f"{news.symbol} news trigger at {news.ts} is after {self.at}")
        if self.restart and (self.decisions or self.screens):
            raise ValueError(f"the restart frame at {self.at} cannot carry agent output")
        return self


class ReplaySession(_ReplayModel):
    """One New York trading date, its starting account and state, and an explicit time line.

    The core starts from an empty store, or from the pre-session database whose SHA-256 is
    `initial_state_sha256`. It runs the session's `risk_config`, or the default without one.
    `watchlist` is the watchlist at startup; a `discovery` session runs in discovery mode,
    where recorded screens replace it. `rejected_cancels` holds the refs of orders whose
    cancellation the live broker rejected; the replay broker rejects every cancel of them.
    """

    version: Literal[1]
    session_date: date
    watchlist: tuple[UsSymbol, ...] = Field(min_length=1)
    discovery: bool = False
    starting_cash: FiniteFloat = Field(default=1_000_000.0, gt=0)
    starting_positions: tuple[ReplayPosition, ...] = ()
    initial_state_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    risk_config: RiskConfig | None = None
    trigger_config: TriggerConfig | None = None
    rejected_cancels: tuple[str, ...] = ()
    frames: tuple[ReplayFrame, ...] = Field(min_length=2)

    @field_validator("risk_config", mode="before")
    @classmethod
    def _legacy_risk_config(cls, value: object) -> object:
        # Fixtures exported before newer risk guards existed must not inherit their defaults.
        if isinstance(value, Mapping):
            mapping = dict(cast(Mapping[str, object], value))
            for key in (
                "max_new_entries_per_window",
                "max_extended_day_gain_pct",
                "max_extended_intraday_gain_pct",
                "reentry_cooldown_minutes",
                "min_overnight_profit_pct",
                "min_stop_tighten_profit_pct",
            ):
                mapping.setdefault(key, None)
            return mapping
        return value

    @field_validator("trigger_config", mode="before")
    @classmethod
    def _legacy_trigger_config(cls, value: object) -> object:
        # Fixtures exported before flat-symbol trigger gating existed must keep legacy defaults.
        if isinstance(value, Mapping):
            mapping = dict(cast(Mapping[str, object], value))
            mapping.setdefault("flat_bar_close_cooldown_s", 0.0)
            mapping.setdefault("flat_news_cooldown_s", 0.0)
            return mapping
        return value

    @field_serializer("risk_config")
    def _whole_risk_config(self, config: RiskConfig | None) -> dict[str, object] | None:
        # Written in full even when defaults are excluded, so a later change to a
        # `RiskConfig` default cannot alter what an existing fixture replays.
        if config is None:
            return None
        return config.model_dump(mode="json", exclude={"kill_switch_path"})

    @field_serializer("trigger_config")
    def _whole_trigger_config(self, config: TriggerConfig | None) -> dict[str, object] | None:
        # Written in full even when defaults are excluded, so a later change to a
        # `TriggerConfig` default cannot alter what an existing fixture replays.
        if config is None:
            return None
        return config.model_dump(mode="json")

    @model_validator(mode="after")
    def _validate_session(self) -> Self:
        market_calendar.ensure_coverage(self.session_date)
        if market_calendar.session_for(self.session_date) is None:
            raise ValueError(f"{self.session_date} is not a trading session")
        if len(self.watchlist) != len(set(self.watchlist)):
            raise ValueError("watchlist symbols must be unique")
        held = [position.symbol for position in self.starting_positions]
        if len(held) != len(set(held)):
            raise ValueError("starting position symbols must be unique")
        if len(self.rejected_cancels) != len(set(self.rejected_cancels)):
            raise ValueError("rejected cancel refs must be unique")
        if any(not ref for ref in self.rejected_cancels):
            raise ValueError("rejected cancel refs must be non-empty")
        if self.risk_config is not None and self.risk_config.kill_switch_path is not None:
            raise ValueError("risk_config cannot set kill_switch_path; replay never reads one")
        if any(
            frame.at.astimezone(market_calendar.NEW_YORK).date() != self.session_date
            for frame in self.frames
        ):
            raise ValueError(f"frame receipt times must be on {self.session_date} New York time")
        if any(first.at >= second.at for first, second in pairwise(self.frames)):
            raise ValueError("frame receipt times must be strictly increasing")
        startup = self.frames[0]
        if startup.fills or startup.decisions or startup.screens or startup.news or startup.restart:
            raise ValueError("the startup frame can only contain market data")
        if startup.tick_at is not None:
            raise ValueError("the startup frame cannot carry a tick start")
        if startup.tick_open:
            raise ValueError("the startup frame cannot be inside a bar tick")
        self._validate_tick_starts()
        self._validate_bar_ticks()
        if not self.discovery and any(frame.screens for frame in self.frames):
            raise ValueError("only a discovery-mode session can replay screens")
        self._validate_turns()
        # The broker marks held positions from the latest quote, so they need one from startup.
        missing = {*self.watchlist, *held} - {quote.symbol for quote in startup.quotes}
        if missing:
            raise ValueError(f"startup frame is missing quotes for {', '.join(sorted(missing))}")
        screened = {
            symbol for frame in self.frames for screen in frame.screens for symbol in screen.symbols
        }
        tracked = {*self.watchlist, *screened, *held, *DEFAULT_REGIME_SYMBOLS}
        observed = {
            item.symbol
            for frame in self.frames
            for item in (*frame.quotes, *frame.bars, *frame.news)
        }
        if untracked := observed - tracked:
            raise ValueError(f"market data has untracked symbols: {', '.join(sorted(untracked))}")
        return self

    def _validate_tick_starts(self) -> None:
        """Each tick starts after the previous tick's last receipt, of quotes or of bars."""
        previous_receipt = self.frames[0].at
        for frame in self.frames[1:]:
            if frame.tick_at is not None and frame.tick_at <= previous_receipt:
                raise ValueError(
                    f"the tick received at {frame.at.isoformat()} starts at "
                    f"{frame.tick_at.isoformat()}, not after the previous tick's last receipt at "
                    f"{previous_receipt.isoformat()}"
                )
            if frame.tick_open:
                continue
            # A screen primes its quotes while a tick may be in flight, and a Decision turn
            # refreshes daily bars at any time.
            if (frame.quotes and not frame.screens) or any(
                bar.interval is BAR_TICK_INTERVAL for bar in frame.bars
            ):
                previous_receipt = frame.at

    def _validate_bar_ticks(self) -> None:
        """Each run of frames inside a bar tick is closed by the next frame, which has bars."""
        opened: ReplayFrame | None = None
        for frame in self.frames:
            if frame.tick_open:
                opened = opened or frame
                continue
            if opened is None:
                continue
            if not frame.bars or frame.restart:
                raise ValueError(
                    f"the bar tick open at {opened.at.isoformat()} must be closed by the next "
                    f"frame, but the frame at {frame.at.isoformat()} is a restart or has no bars"
                )
            if frame.tick_at is not None and frame.tick_at >= opened.at:
                raise ValueError(
                    f"the bar tick received at {frame.at.isoformat()} starts at "
                    f"{frame.tick_at.isoformat()}, not before its frame at "
                    f"{opened.at.isoformat()}"
                )
            opened = None
        if opened is not None:
            raise ValueError(
                f"the bar tick open at {opened.at.isoformat()} has no later frame to close it"
            )

    def _validate_turns(self) -> None:
        """Each turn starts at a frame after a startup, one at a time, and not across a restart."""
        startup_at = self.frames[0].at
        frame_times = {frame.at for frame in self.frames}
        restarts = [frame.at for frame in self.frames if frame.restart]
        previous: _Turn | None = None
        for turn in _recorded_turns(self.frames):
            name = turn.describe()
            if turn.start_at not in frame_times:
                raise ValueError(
                    f"{name} starts at {turn.start_at.isoformat()}, which has no frame"
                )
            if turn.start_at == startup_at:
                raise ValueError(f"{name} cannot start in the startup frame")
            if turn.start_at > turn.output_at:
                raise ValueError(
                    f"{name} starts at {turn.start_at.isoformat()}, after the frame at "
                    f"{turn.output_at.isoformat()} that carries its output"
                )
            if previous is not None and turn.start_at < previous.output_at:
                raise ValueError(
                    f"{name} starts at {turn.start_at.isoformat()}, before the previous turn "
                    f"{previous.describe()} delivers at {previous.output_at.isoformat()}; "
                    "recorded turns must not overlap"
                )
            if restart := next(
                (at for at in restarts if turn.start_at <= at < turn.output_at), None
            ):
                raise ValueError(
                    f"{name} runs from {turn.start_at.isoformat()} to "
                    f"{turn.output_at.isoformat()}, across the restart at {restart.isoformat()}"
                )
            previous = turn


@dataclass(frozen=True)
class _Turn:
    """A Decision turn or screen, between the frame it starts at and the one with its output."""

    work: ReplayDecision | ReplayScreen
    start_at: datetime
    output_at: datetime

    def describe(self) -> str:
        if isinstance(self.work, ReplayScreen):
            return f"{self.work.phase} screen"
        return f"decision {self.work.label} for {', '.join(self.work.symbols)}"


def _recorded_turns(frames: Sequence[ReplayFrame]) -> deque[_Turn]:
    """Turns in recorded order. A decision without a start time starts at its output frame."""
    turns: deque[_Turn] = deque()
    for frame in frames:
        delivered = [
            *(
                _Turn(decision, start_at=decision.started_at or frame.at, output_at=frame.at)
                for decision in frame.decisions
            ),
            *(
                _Turn(screen, start_at=screen.started_at, output_at=frame.at)
                for screen in frame.screens
            ),
        ]
        # Stable, so decisions sharing a start keep their recorded order.
        turns.extend(sorted(delivered, key=lambda turn: turn.start_at))
    return turns


class ReplayResult(_ReplayModel):
    """Deterministic core outputs. A window ending before the close has no report."""

    plan_revisions: tuple[SymbolPlan, ...]
    order_intents: tuple[OrderRequest, ...]
    fills: tuple[Fill, ...]
    report: SessionReport | None


class ReplayBroker(FakeBroker):
    """Serve recorded market data and apply only the explicitly supplied fills.

    The account starts with `cash` and the `positions` held at the session's start. Order IDs
    skip `used_order_ids`, the orders an initial store already holds, so a new order never
    takes over an earlier session's order record. `rejected_cancels` names orders whose
    cancellation the live broker rejected; every cancel of them fails here too, and `rejected`
    collects the refs actually rejected. A position a replayed fill closes stays in
    `get_positions` as a zero row for the rest of the replay, as moomoo reports it that day.
    """

    def __init__(
        self,
        cash: float,
        clock: Callable[[], datetime],
        *,
        positions: Sequence[ReplayPosition] = (),
        used_order_ids: Collection[str] = (),
        rejected_cancels: Collection[str] = (),
    ) -> None:
        super().__init__(cash=cash, clock=clock)
        self._order_ids = (order_id for n in count(1) if (order_id := str(n)) not in used_order_ids)
        self._rejected_cancels = frozenset(rejected_cancels)
        self.rejected: set[str] = set()
        self._closed: set[str] = set()
        for held in positions:
            # get_positions marks the value from the latest quote.
            self._positions[held.symbol] = Position(
                symbol=held.symbol,
                qty=held.qty,
                avg_cost=held.avg_cost,
                market_value=held.qty * held.avg_cost,
            )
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

    def prime_bars(self, bars: Sequence[Bar], *, at: datetime) -> None:
        """Expose the bars a screen backfilled at `at` to later broker reads.

        A restart's rebuild and the daily-bar poll read bars back from the broker, and would
        otherwise overwrite a primed bar in the store with the revision cached before it.
        """
        for bar in bars:
            self._bar_versions[(bar.symbol, bar.interval)][bar.end] = ReceivedBar(
                bar=bar, received_at=at, closed=bar.end <= at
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
        held = [
            position.model_copy(
                update={
                    "market_value": position.qty * self._latest_quotes[position.symbol].last_price
                }
            )
            for position in await super().get_positions()
        ]
        held_symbols = {position.symbol for position in held}
        flat = (
            Position(symbol=symbol, qty=0, avg_cost=0.0, market_value=0.0)
            for symbol in sorted(self._closed)
            if symbol not in held_symbols
        )
        return [*held, *flat]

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

    async def cancel_order(self, order_id: str) -> None:
        order = self._orders.get(order_id)
        ref = order.ref if order is not None else None
        if ref is not None and ref in self._rejected_cancels:
            self.rejected.add(ref)
            # Mirrors moomoo, which answers a bad cancel with a generic business error.
            raise BrokerApiError("sim_trade_cancel_order", -5, "backend business error")
        await super().cancel_order(order_id)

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
        was_held = await self._holds(order.symbol)
        try:
            self.fill(order.order_id, fill.qty, fill.price)
        except ValueError as err:
            raise ReplayError(f"cannot apply fill for {fill.ref} at {at}: {err}") from err
        if was_held and not await self._holds(order.symbol):
            self._closed.add(order.symbol)

    async def _holds(self, symbol: str) -> bool:
        return any(position.symbol == symbol for position in await super().get_positions())


class _RecordedWork:
    """The decision runner and screen handler, served from one worker task the replay releases.

    Live, a single agent worker runs one Decision turn or screen at a time while ticks
    continue. Here the worker task enters the runner or the screen handler at a recorded start
    frame and waits there until the frame that carries the output releases it, so the harness
    and the worker never run at once.
    """

    def __init__(self) -> None:
        self._failure: ReplayError | None = None
        self._turn: _Turn | None = None
        self._worker: asyncio.Task[bool] | None = None
        self._entered = asyncio.Event()
        self._release = asyncio.Event()

    @property
    def in_flight(self) -> _Turn | None:
        return self._turn

    def _fail(self, err: ReplayError) -> None:
        # The scheduler contains runner and screen errors. The harness surfaces this one.
        if self._failure is None:
            self._failure = err

    async def __call__(
        self, role: AgentRole, prompt: str, tools: Sequence[SdkMcpTool[Any]]
    ) -> AgentRun:
        run_line = prompt.partition("\n")[0]
        label = run_line.removeprefix("Run: ").partition(" at ")[0]
        try:
            decision = self._enter_decision(label)
            await self._release.wait()
            return await self._submit(role, decision, tools)
        except ReplayError as err:
            self._fail(err)
            return AgentRun(timed_out=True)

    def screen_handler(
        self,
        store: StateStore,
        broker: ReplayBroker,
        ingestor: Ingestor,
        clock: Callable[[], datetime],
    ) -> ScreenHandler:
        """The screen handler for a core that trades through `ingestor`."""

        async def handle(trigger: PendingTrigger) -> None:
            try:
                screen = self._enter_screen(trigger)
                await self._release.wait()
                await _commit_screen(screen, trigger, store, broker, ingestor, at=clock())
            except ReplayError as err:
                self._fail(err)

        return handle

    def _enter_decision(self, label: str) -> ReplayDecision:
        self._entered.set()
        if self._turn is None:
            raise ReplayError(f"missing recorded decision for {label}")
        decision = self._turn.work
        if isinstance(decision, ReplayScreen):
            raise ReplayError(f"expected {self._turn.describe()}, core requested decision {label}")
        if decision.label != label:
            raise ReplayError(f"expected decision {decision.label}, core requested {label}")
        return decision

    def _enter_screen(self, trigger: PendingTrigger) -> ReplayScreen:
        self._entered.set()
        # DiscoveryService reads any phase other than post_open as pre_open.
        phase = "post_open" if trigger.details.get("phase") == "post_open" else "pre_open"
        if self._turn is None or not isinstance(self._turn.work, ReplayScreen):
            recorded = "nothing" if self._turn is None else self._turn.describe()
            raise ReplayError(f"core requested a {phase} screen, but {recorded} is recorded there")
        screen = self._turn.work
        if screen.phase != phase:
            raise ReplayError(f"expected {self._turn.describe()}, core requested a {phase} screen")
        return screen

    async def _submit(
        self,
        role: AgentRole,
        decision: ReplayDecision,
        tools: Sequence[SdkMcpTool[Any]],
    ) -> AgentRun:
        submit = next(tool for tool in tools if tool.name == SUBMIT_PLAN)
        for plan in decision.plans:
            args = plan.model_dump(mode="json")
            if reason := role.check_args(SUBMIT_PLAN, args):
                raise ReplayError(reason)
            response = await submit.handler(args)
            if response.get("is_error"):
                raise ReplayError(f"recorded submission rejected by tool for {plan.symbol}")
        if decision.outcome == "failed":
            raise RuntimeError("recorded decision failed")
        if decision.outcome == "interrupted":
            raise asyncio.CancelledError("recorded decision interrupted")
        return AgentRun(credits=decision.credits, timed_out=decision.outcome == "timed_out")

    async def start(
        self, turn: _Turn, step_once: Callable[[], Coroutine[Any, Any, bool]], at: datetime
    ) -> None:
        """Run scheduler steps until one enters the runner or screen handler, and hold it there.

        Raises:
            ReplayError: the core had no agent work for the turn, or requested another one.
        """
        self._turn = turn
        while True:
            self._entered.clear()
            self._release.clear()
            worker = asyncio.create_task(step_once())
            self._worker = worker
            entered = asyncio.create_task(self._entered.wait())
            try:
                await asyncio.wait((worker, entered), return_when=asyncio.FIRST_COMPLETED)
            finally:
                entered.cancel()
            if self._entered.is_set():
                break
            self._worker = None
            # A step that returns True without entering the runner did deterministic work only.
            if not worker.result():
                self._turn = None
                raise ReplayError(
                    f"unused recorded {turn.describe()} at {at.isoformat()}: the core had no "
                    "work for the recorded turn"
                )
        if self._failure is not None:
            await self._finish()
            self._raise_failure(at)

    async def deliver(self, at: datetime) -> None:
        """Release the turn in flight and wait until the core has applied its output."""
        self._release.set()
        await self._finish()
        self._raise_failure(at)

    async def _finish(self) -> None:
        worker = self._worker
        turn = self._turn
        assert worker is not None  # Only a started turn finishes.
        interrupted = (
            turn is not None
            and isinstance(turn.work, ReplayDecision)
            and turn.work.outcome == "interrupted"
        )
        try:
            await worker
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if not interrupted or (current is not None and current.cancelling() > 0):
                raise
        finally:
            self._worker = None
            self._turn = None

    def _raise_failure(self, at: datetime) -> None:
        if self._failure is not None:
            raise ReplayError(f"recorded turn mismatch at {at}: {self._failure}") from self._failure

    async def stop(self) -> None:
        """Cancel a worker left in flight by an error, and wait for it to unwind."""
        worker, self._worker = self._worker, None
        self._turn = None
        if worker is None or worker.done():
            return
        worker.cancel()
        await asyncio.wait((worker,))


async def _commit_screen(
    screen: ReplayScreen,
    trigger: PendingTrigger,
    store: StateStore,
    broker: ReplayBroker,
    ingestor: Ingestor,
    *,
    at: datetime,
) -> None:
    """Apply a recorded screen at `at` the way `DiscoveryService.run_screen` commits one.

    The recorded entries are already the reconciled watchlist, so neither the ranker nor the
    reconciler runs. Added symbols get the recorded bars and the frame's quotes, as the screen
    primed them; the trigger detector is not primed, so their first tick anchors their levels.
    """
    screen_id = store.record_screen(
        phase=screen.phase,
        bootstrap=screen.bootstrap,
        at=screen.started_at,
        universe_count=0,
        candidates=(),
    )
    prior = {entry.symbol for entry in store.watchlist()}
    if screen.entries is not None:
        _commit_watchlist(screen.entries, screen_id, store, ingestor, prior=prior, at=at)
    store.record_agent_run(
        AgentRunRecord(
            lane=1,
            role="shortlist",
            symbols=screen.symbols if screen.entries is not None else tuple(sorted(prior)),
            prompt="",
            accepted_count=len(screen.symbols),
            credits=screen.credits,
            duration_s=(at - screen.started_at).total_seconds(),
            started_at=screen.started_at,
        ),
        consumed_trigger_ids=() if trigger.trigger_id is None else (trigger.trigger_id,),
    )
    if screen.primed_bars:
        # Stored directly, as the screen did, so that no bar-close trigger fires for them.
        store.upsert_bars(screen.primed_bars, at)
        broker.prime_bars(screen.primed_bars, at=at)
    added = [symbol for symbol in screen.symbols if symbol not in prior]
    if added and (quotes := await broker.get_quotes(added)):
        store.upsert_quotes(quotes, received_at=at)


def _commit_watchlist(
    entries: Sequence[WatchlistEntry],
    screen_id: int,
    store: StateStore,
    ingestor: Ingestor,
    *,
    prior: Collection[str],
    at: datetime,
) -> None:
    """Replace the watchlist, and retire the plans and triggers of the symbols it dropped.

    Held positions and symbols with open orders stay tradable, as `_commit_watchlist` in the
    screener keeps them.
    """
    pinned = {position.symbol for position in store.positions() if position.qty > 0} | {
        order.symbol for order in store.orders(open_only=True)
    }
    store.replace_watchlist(entries, updated_at=at, screen_id=screen_id)
    ingestor.set_watchlist([entry.symbol for entry in entries])
    tradable = {*ingestor.tradable_symbols(), *pinned}
    for symbol in sorted({*prior, *(plan.symbol for plan in store.plans())} - tradable):
        store.remove_plan(symbol)
        store.consume_triggers(
            [
                trigger.trigger_id
                for trigger in store.pending_triggers(symbol)
                if trigger.trigger_id is not None
            ]
        )


def _check_delivered(turn: _Turn, store: StateStore, at: datetime) -> None:
    """The core's newest run is the delivered turn's, started at its recorded frame.

    Raises:
        ReplayError: the core recorded another run, or a screen left another watchlist.
    """
    work = turn.work
    newest = [run for run in store.agent_runs(limit=1) if run.started_at == turn.start_at]
    if isinstance(work, ReplayDecision):
        expected = [work.symbols]
        observed = [run.symbols for run in newest]
        if observed != expected:
            raise ReplayError(
                f"decision symbols at {at}: expected {expected}, core evaluated {observed}"
            )
        return
    if [run.role for run in newest] != ["shortlist"]:
        raise ReplayError(f"{turn.describe()} delivered at {at} recorded no shortlist run")
    watchlist = sorted(entry.symbol for entry in store.watchlist())
    if work.entries is not None and watchlist != sorted(work.symbols):
        raise ReplayError(
            f"watchlist after {turn.describe()} at {at}: expected {sorted(work.symbols)}, the "
            f"core holds {watchlist}"
        )


def _enqueue_news(store: StateStore, frame: ReplayFrame) -> None:
    """Write the frame's recorded `NEWS` triggers; the core's news poll finds no headlines here."""
    for news in frame.news:
        store.add_trigger(news.pending())


class _ReplayIngestor(Ingestor):
    """An ingestor whose tick polls and reports nothing while `in_bar_tick` says so.

    Live, ingestion is still inside a bar poll then, so the core's tick for such a frame
    only advances the session, as the live session loop keeps doing during the poll.
    """

    def __init__(
        self,
        broker: BrokerAdapter,
        store: StateStore,
        watchlist: Collection[str],
        config: IngestionConfig,
        clock: Callable[[], datetime],
        *,
        in_bar_tick: Callable[[], bool],
    ) -> None:
        super().__init__(broker, store, watchlist, config, clock)
        self._in_bar_tick = in_bar_tick

    async def tick(self) -> TickUpdate:
        if self._in_bar_tick():
            # No data and no failure, so `DroverCore.tick` processes nothing for it.
            return TickUpdate(at=self._clock())
        return await super().tick()


def _ingestor_tick_starts(frames: Sequence[ReplayFrame]) -> dict[datetime, datetime]:
    """The time the ingestor's tick starts on each frame where that is before the frame.

    A frame between a recorded tick start and that tick's receipt, such as a turn's start,
    had no tick of its own live. Its tick here starts no later than the one in flight, or the
    ingestor would count the in-flight tick's quote poll as not yet due. A frame inside a bar
    tick polls nothing, so it has no start.
    """
    starts: dict[datetime, datetime] = {}
    in_flight: datetime | None = None
    for frame in reversed(frames):
        if frame.tick_at is not None:
            in_flight = frame.tick_at
        if in_flight is not None and in_flight < frame.at and not frame.tick_open:
            starts[frame.at] = in_flight
    return starts


async def _run_due_turns(
    work: _RecordedWork,
    turns: deque[_Turn],
    core: DroverCore,
    store: StateStore,
    at: datetime,
) -> None:
    """Deliver the turn whose output is due at `at`, and start the turns recorded to start."""
    while True:
        in_flight = work.in_flight
        if in_flight is not None:
            if in_flight.output_at != at:
                return
            await work.deliver(at)
            _check_delivered(in_flight, store, at)
        elif turns and turns[0].start_at == at:
            await work.start(turns.popleft(), core.scheduler.step_once, at)
        else:
            return


@contextmanager
def _replay_store(expected_sha256: str | None, initial_state: Path | None) -> Generator[StateStore]:
    """An empty in-memory store, or a private copy of the pre-session database.

    Raises:
        ReplayError: the fixture names a pre-session database and none was given, names none
            and one was given, or names another digest.
        OSError: the pre-session database cannot be copied.
    """
    if initial_state is None:
        if expected_sha256 is not None:
            raise ReplayError(
                f"the fixture starts from a pre-session database with SHA-256 "
                f"{expected_sha256[:12]}, but none was given"
            )
        with closing(StateStore(Path(":memory:"))) as store:
            yield store
        return
    if expected_sha256 is None:
        raise ReplayError(
            f"the fixture starts from an empty store, but pre-session database {initial_state} "
            "was given"
        )
    with TemporaryDirectory(prefix="drover-replay-") as directory:
        # The store migrates and writes its file, so it only ever opens this copy.
        copy = Path(shutil.copyfile(initial_state, Path(directory) / "initial.db"))
        actual = file_sha256(copy)
        if actual != expected_sha256:
            raise ReplayError(
                f"pre-session database {initial_state} has SHA-256 {actual[:12]}, but the "
                f"fixture expects {expected_sha256[:12]}"
            )
        with closing(StateStore(copy)) as store:
            yield store


async def run_replay(session: ReplaySession, *, initial_state: Path | None = None) -> ReplayResult:
    """Drive the real core offline with a virtual clock.

    Args:
        session: the replay input.
        initial_state: the pre-session database the fixture names by digest, if any. The core
            runs on a temporary copy of it; without one it runs on an empty store.

    Raises:
        ReplayError: the core diverged from the recording, or `initial_state` does not match.
    """
    market_session = market_calendar.session_for(session.session_date)
    assert market_session is not None  # ReplaySession validates the exchange date.
    initial = session.frames[0]
    now = initial.at
    tick_start: datetime | None = None
    tick_open = False

    def clock() -> datetime:
        return now

    def ingestor_clock() -> datetime:
        """The frame's recorded tick start for the read `Ingestor.tick` begins with, then `now`.

        Live, a tick reads its start before it polls and stamps its receipts after, and Lane 0
        and the trigger detector run at that start. The rest of the core keeps reading `now`,
        so its time never runs backwards past a frame between a tick's start and its receipt.
        """
        nonlocal tick_start
        start, tick_start = tick_start, None
        return now if start is None else start

    def in_bar_tick() -> bool:
        return tick_open

    work = _RecordedWork()
    turns = _recorded_turns(session.frames)
    tick_starts = _ingestor_tick_starts(session.frames)
    with _replay_store(session.initial_state_sha256, initial_state) as store:
        broker = ReplayBroker(
            session.starting_cash,
            clock,
            positions=session.starting_positions,
            used_order_ids={order.order_id for order in store.orders()},
            rejected_cancels=session.rejected_cancels,
        )

        def build_core() -> tuple[DroverCore, Ingestor]:
            """A core as the live process builds one at each startup, with no in-memory state."""
            ingestor = _ReplayIngestor(
                broker,
                store,
                session.watchlist,
                IngestionConfig(quote_every_s=0, account_every_s=0),
                clock=ingestor_clock,
                in_bar_tick=in_bar_tick,
            )
            core = DroverCore.build(
                store=store,
                broker=broker,
                ingestor=ingestor,
                decision_runner=work,
                risk_config=session.risk_config or LEGACY_V1_RISK_CONFIG,
                trigger_config=session.trigger_config or LEGACY_V1_TRIGGER_CONFIG,
                clock=clock,
                screen_handler=(
                    work.screen_handler(store, broker, ingestor, clock)
                    if session.discovery
                    else None
                ),
                enable_discovery=session.discovery,
            )
            return core, ingestor

        core, ingestor = build_core()
        broker.apply_market_data(initial)
        await core.startup()
        try:
            for frame in session.frames[1:]:
                now = frame.at
                broker.apply_market_data(frame)
                for fill in frame.fills:
                    await broker.apply_fill(fill, since=initial.at)
                if frame.restart:
                    # Validation keeps turns from running across a restart, so none is in flight.
                    core, ingestor = build_core()
                    await core.startup()
                    _enqueue_news(store, frame)
                    continue
                if frame.bars:
                    await ingestor.receive_bars(frame.bars, at=now)
                # Agent work runs only at recorded starts; other frames tick under a turn in flight.
                # Inside a bar tick the ingestor polls and reports nothing, so the bars' closes
                # stay queued until the frame that ends the poll, and the tick only advances the
                # session, as the live session loop does while the poll runs.
                tick_open = frame.tick_open
                tick_start = tick_starts.get(now)
                await core.tick()
                assert tick_start is None, "Ingestor.tick did not read its start from its clock"
                _enqueue_news(store, frame)
                await _run_due_turns(work, turns, core, store, now)
            if (unfinished := work.in_flight or (turns[0] if turns else None)) is not None:
                raise ReplayError(
                    f"recorded {unfinished.describe()} starting at "
                    f"{unfinished.start_at.isoformat()} was never started or delivered"
                )
        finally:
            await work.stop()

        if unused := sorted(set(session.rejected_cancels) - broker.rejected):
            raise ReplayError(
                f"unused recorded cancel rejection for {', '.join(unused)}: "
                "the core never tried to cancel the order"
            )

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
