"""Domain types shared by the core, the agents, the risk engine and the broker adapters."""

from datetime import date, datetime
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    field_validator,
    model_validator,
)

from drover.core import market_calendar

# moomoo stores up to 100 bytes of order note; Drover uses it to tie orders to plans.
MAX_ORDER_REF_BYTES = 100


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Urgency(StrEnum):
    PASSIVE = "PASSIVE"
    NORMAL = "NORMAL"
    IMMEDIATE = "IMMEDIATE"


class PlanStance(StrEnum):
    TARGET = "TARGET"  # converge position to target_weight (open, add, or trim)
    KEEP = "KEEP"  # hold current share count; update stops, watch_levels, or thesis only
    EXIT = "EXIT"  # flatten entire position (target_weight = 0.0)


class PortfolioRiskMode(StrEnum):
    NORMAL = "NORMAL"
    DEFENSIVE = "DEFENSIVE"
    HALTED = "HALTED"


class TriggerType(StrEnum):
    STOP_EXIT = "STOP_EXIT"
    FILL = "FILL"
    PRICE_BREAK = "PRICE_BREAK"
    NEWS = "NEWS"
    VOL_SPIKE = "VOL_SPIKE"
    BAR_CLOSE = "BAR_CLOSE"
    SCREEN = "SCREEN"
    PORTFOLIO_REVIEW = "PORTFOLIO_REVIEW"
    RISK_REVIEW = "RISK_REVIEW"


class PendingTrigger(_Model):
    """One market or portfolio trigger waiting in a mailbox or recorded in the audit log."""

    trigger_id: int | None = None
    type: TriggerType
    symbol: str | None = None
    ts: datetime
    details: dict[str, Any] = Field(default_factory=dict)


def _require_positive_levels(levels: tuple[float, ...]) -> tuple[float, ...]:
    if any(level <= 0 for level in levels):
        raise ValueError("all watch_levels must be positive")
    return levels


class PlanUpdate(_Model):
    """Intent submitted by an agent for one symbol; the risk engine clamps and approves it."""

    symbol: str = Field(
        min_length=1,
        description="Tradable symbol with 'US.' prefix, e.g. 'US.NVDA'.",
    )
    stance: PlanStance
    target_weight: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Target portfolio weight in (0, 1] when stance='TARGET'. "
            "Must be null/omitted when stance='KEEP'."
        ),
    )
    urgency: Urgency = Urgency.NORMAL
    # Prices are finite so a recorded submission stays valid JSON and replayable.
    limit_band: tuple[FiniteFloat, FiniteFloat] | None = None
    stop_price: FiniteFloat | None = Field(default=None, gt=0)
    take_profit_price: FiniteFloat | None = Field(default=None, gt=0)
    watch_levels: tuple[FiniteFloat, ...] = ()
    hold_overnight: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
    thesis: str = Field(min_length=1)
    invalidation: str = Field(min_length=1)
    reason: str = Field(min_length=1)

    @field_validator("watch_levels")
    @classmethod
    def _positive_levels(cls, levels: tuple[float, ...]) -> tuple[float, ...]:
        return _require_positive_levels(levels)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        self._check_stance()
        self._check_price_levels()
        return self

    def _check_stance(self) -> None:
        if self.stance is PlanStance.TARGET:
            if self.target_weight is None or self.target_weight <= 0:
                raise ValueError("TARGET stance requires a positive target_weight")
            if self.stop_price is None:
                raise ValueError("TARGET stance requires stop_price")
        elif self.stance is PlanStance.KEEP:
            if self.target_weight is not None:
                raise ValueError("KEEP stance must omit target_weight")
        elif self.stance is PlanStance.EXIT:
            if self.target_weight not in (None, 0.0):
                raise ValueError("EXIT stance cannot carry a positive target_weight")
            if self.hold_overnight:
                raise ValueError("EXIT stance cannot set hold_overnight=True")

    def _check_price_levels(self) -> None:
        if self.limit_band is not None:
            low, high = self.limit_band
            if low <= 0 or low > high:
                raise ValueError(f"limit_band {self.limit_band} must have 0 < low <= high")
            if (
                self.stance is PlanStance.TARGET
                and self.stop_price is not None
                and self.stop_price >= low
            ):
                raise ValueError(f"stop_price {self.stop_price} must be below limit_band low {low}")
        if (
            self.stop_price is not None
            and self.take_profit_price is not None
            and self.stop_price >= self.take_profit_price
        ):
            raise ValueError(
                f"stop_price {self.stop_price} must be below take_profit_price "
                f"{self.take_profit_price}"
            )


class SymbolPlan(_Model):
    """Persisted symbol plan on the StateStore whiteboard after risk evaluation."""

    plan_id: int = Field(gt=0)
    symbol: str = Field(min_length=1)
    stance: PlanStance
    requested_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    approved_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    urgency: Urgency = Urgency.NORMAL
    limit_band: tuple[float, float] | None = None
    stop_price: float | None = Field(default=None, gt=0)
    take_profit_price: float | None = Field(default=None, gt=0)
    watch_levels: tuple[float, ...] = ()
    hold_overnight: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
    thesis: str = Field(min_length=1)
    invalidation: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    config_hash: str = ""
    updated_at: datetime
    # Provenance: the agent run that proposed this revision (None for plans written by Lane 0,
    # the overnight gate or a halt, whose reason names the source) and the risk engine's
    # adjustments to what was proposed.
    originating_run_id: int | None = None
    adjustments: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _consistent_approval(self) -> Self:
        if self.stance is PlanStance.EXIT and self.approved_weight not in (None, 0.0):
            raise ValueError("EXIT stance cannot carry a positive approved_weight")
        return self

    @property
    def overnight_session(self) -> date | None:
        """The session whose close `hold_overnight` covers, or None without an approval.

        An approval covers the close of the session on the New York date of the revision that
        set it (the next session on a non-trading day), so it must be renewed every session it
        is meant to hold through. A review that finishes just after the close still covers it.
        """
        if not self.hold_overnight:
            return None
        return market_calendar.session_on_or_after(self.updated_at).day


class RiskStateSnapshot(_Model):
    """Current portfolio risk state evaluated by Lane 0."""

    mode: PortfolioRiskMode
    day_start_equity: float = Field(gt=0)
    session_peak_equity: float = Field(gt=0)
    updated_at: datetime
    halted_at: datetime | None = None
    day_start_provisional: bool = False


type RiskTransitionReason = Literal[
    "initial",
    "session_rollover",
    "baseline_reconciled",
    "owner_reset",
    "kill_switch",
    "day_loss_limit",
    "drawdown_limit",
    "broker_auth_failure",
    "forced_halt",
]


class RiskTransition(_Model):
    """A portfolio risk decision and the valuation evidence available at the time."""

    at: AwareDatetime
    previous_mode: PortfolioRiskMode | None
    mode: PortfolioRiskMode
    reason: RiskTransitionReason
    equity: float
    day_start_equity: float
    session_peak_equity: float
    broker_equity: float
    broker_market_value: float
    position_market_value: float
    account_received_at: AwareDatetime | None
    cash_received_at: AwareDatetime | None
    oldest_held_quote_at: AwareDatetime | None
    missing_held_quotes: int = Field(ge=0)
    day_start_provisional: bool = False


class DecisionTurn(_Model):
    """Validated submissions in tool-call order, before risk or deduplication."""

    label: str = Field(min_length=1)
    # When the runner returned or failed. Cancellation can leave no result to apply.
    available_at: AwareDatetime | None
    outcome: Literal["returned", "timed_out", "failed", "interrupted"]
    submissions: tuple[PlanUpdate, ...] = ()

    @model_validator(mode="after")
    def _availability_matches_outcome(self) -> Self:
        if (self.available_at is None) != (self.outcome == "interrupted"):
            raise ValueError("only interrupted decision turns lack an availability timestamp")
        return self


class AgentRunRecord(_Model):
    """Audit record for one Lane 1 or Lane 2 agent execution."""

    run_id: int | None = None
    lane: Literal[1, 2]
    role: str = Field(min_length=1)
    symbols: tuple[str, ...] = ()
    prompt: str
    tool_calls_json: str = "[]"
    accepted_count: int = Field(ge=0)
    rejected_errors: tuple[str, ...] = ()
    num_turns: int | None = None
    credits: float | None = None
    duration_s: float = Field(ge=0)
    timed_out: bool = False
    started_at: datetime
    # False while the run's proposals are still being applied, and after a failure in
    # between. `accepted_count` counts proposals accepted, which can exceed the plans that
    # name the run: a repeated EXIT keeps the existing (possibly core-written) plan.
    completed: bool = True
    # Which agent ran: the model the SDK reported (None if it never answered), hashes of the
    # system prompt and tool definitions it was given, and the SDK version.
    model: str | None = None
    system_prompt_sha256: str | None = None
    tools_sha256: str | None = None
    sdk_version: str | None = None
    decision_turn: DecisionTurn | None = None


class BookLevel(_Model):
    price: float = Field(gt=0)
    volume: int = Field(ge=0)


class OrderBookSnapshot(_Model):
    """Top-of-book depth served to agents via Drover's mediated MCP."""

    symbol: str
    bids: tuple[BookLevel, ...] = ()
    asks: tuple[BookLevel, ...] = ()
    ts: datetime

    @property
    def spread_bps(self) -> float | None:
        if not self.bids or not self.asks:
            return None
        mid = (self.bids[0].price + self.asks[0].price) / 2
        return ((self.asks[0].price - self.bids[0].price) / mid) * 10_000


class NewsDigestItem(_Model):
    """Sanitised, HTML-stripped news item returned by Drover's mediated tools."""

    title: str
    summary: str = ""
    source: str = ""
    published_at: datetime | None = None


class FundamentalsDigest(_Model):
    """Compact analyst consensus, valuation and catalyst summary for one symbol."""

    symbol: str
    consensus_rating: str | None = None
    target_price: float | None = None
    pe_ttm: float | None = None
    market_cap: float | None = None
    short_interest_pct: float | None = None
    next_earnings_date: str | None = None


class MacroEvent(_Model):
    """High-impact economic release on the session calendar."""

    title: str
    scheduled_at: datetime | None = None
    country: str = "US"
    importance: str = ""
    actual: str | None = None
    forecast: str | None = None
    previous: str | None = None


class WatchlistEntry(_Model):
    symbol: str = Field(min_length=1)
    thesis: str = Field(min_length=1)
    watch_levels: tuple[float, ...] = ()
    stop_price: float | None = Field(default=None, gt=0)
    screen_score: float

    @field_validator("watch_levels")
    @classmethod
    def _positive_levels(cls, levels: tuple[float, ...]) -> tuple[float, ...]:
        return _require_positive_levels(levels)


class ScreenSortField(StrEnum):
    TURNOVER_1D = "turnover_1d"
    ABS_CHANGE_1D = "abs_change_1d"
    CHANGE_1D = "change_1d"
    CHANGE_20D = "change_20d"
    AMPLITUDE_1D = "amplitude_1d"
    MARKET_CAP = "market_cap"


class ScreenFilter(_Model):
    """Server-side liquidity, price and market-cap filter for `screen_stocks`."""

    min_price: float = Field(default=10.0, gt=0)
    max_price: float | None = Field(default=None, gt=0)
    min_market_cap: float = Field(default=2_000_000_000.0, ge=0)
    max_market_cap: float | None = Field(default=None, gt=0)
    min_avg_turnover_20d: float = Field(default=50_000_000.0, ge=0)
    min_change_1d_pct: float | None = None
    max_change_1d_pct: float | None = None
    min_amplitude_1d_pct: float | None = Field(default=None, ge=0)
    sort_by: ScreenSortField = ScreenSortField.TURNOVER_1D
    limit: int = Field(default=200, ge=1, le=600)

    @model_validator(mode="after")
    def _valid_bounds(self) -> Self:
        if self.max_price is not None and self.min_price > self.max_price:
            raise ValueError("min_price cannot exceed max_price")
        if self.max_market_cap is not None and self.min_market_cap > self.max_market_cap:
            raise ValueError("min_market_cap cannot exceed max_market_cap")
        if (
            self.min_change_1d_pct is not None
            and self.max_change_1d_pct is not None
            and self.min_change_1d_pct > self.max_change_1d_pct
        ):
            raise ValueError("min_change_1d_pct cannot exceed max_change_1d_pct")
        return self


class ScreenedStock(_Model):
    """Pass-1 screened equity candidate returned by `BrokerAdapter.screen_stocks`."""

    symbol: str = Field(min_length=1)
    name: str = ""
    last_price: float = Field(gt=0)
    market_cap: float = Field(ge=0)
    change_1d_pct: float = 0.0
    change_20d_pct: float = 0.0
    amplitude_1d_pct: float = Field(default=0.0, ge=0)
    turnover_1d: float = Field(default=0.0, ge=0)
    avg_turnover_20d: float = Field(default=0.0, ge=0)


class MarketSnapshot(_Model):
    """Rich quote snapshot including pre-market activity and equity validity flags."""

    symbol: str = Field(min_length=1)
    name: str = ""
    last_price: float
    prev_close: float
    open: float
    high: float
    low: float
    volume: int = 0
    turnover: float = 0.0
    amplitude_pct: float = 0.0
    volume_ratio: float = 0.0
    turnover_rate_pct: float = 0.0
    market_cap: float | None = None
    pe_ttm: float | None = None
    sec_status: str = "NORMAL"
    suspended: bool = False
    equity_valid: bool = True
    pre_price: float | None = None
    pre_change_pct: float | None = None
    pre_high: float | None = None
    pre_low: float | None = None
    pre_turnover: float = 0.0
    pre_amplitude_pct: float = 0.0


class SectorMover(_Model):
    """Active US industry plate and its highest-turnover equity leaders."""

    plate_code: str = Field(min_length=1)
    plate_name: str = Field(min_length=1)
    change_pct: float
    turnover: float = Field(default=0.0, ge=0)
    amplitude_pct: float = Field(default=0.0, ge=0)
    leaders: tuple[str, ...] = ()


class WatchlistCandidate(_Model):
    """Validated watchlist pick submitted by the shortlist agent."""

    symbol: str = Field(
        min_length=4,
        description="Tradable US equity symbol with 'US.' prefix, e.g. 'US.NVDA'.",
    )
    thesis: str = Field(min_length=1)
    watch_levels: tuple[float, ...] = Field(min_length=1, max_length=6)
    stop_price: float | None = Field(default=None, gt=0)
    screen_score: float = Field(ge=0.0, le=1.0)

    @field_validator("symbol")
    @classmethod
    def _us_symbol(cls, symbol: str) -> str:
        if not symbol.startswith("US.") or not symbol.removeprefix("US.").strip():
            raise ValueError(f"symbol {symbol!r} must use 'US.<TICKER>' format")
        return symbol

    @field_validator("watch_levels")
    @classmethod
    def _positive_levels(cls, levels: tuple[float, ...]) -> tuple[float, ...]:
        return _require_positive_levels(levels)

    @model_validator(mode="after")
    def _stop_below_watch_ceiling(self) -> Self:
        if self.stop_price is not None and self.stop_price >= max(self.watch_levels):
            raise ValueError(
                f"stop_price {self.stop_price} must be below max watch_level "
                f"{max(self.watch_levels)}"
            )
        return self

    def to_entry(self) -> WatchlistEntry:
        return WatchlistEntry(
            symbol=self.symbol,
            thesis=self.thesis,
            watch_levels=self.watch_levels,
            stop_price=self.stop_price,
            screen_score=self.screen_score,
        )


class WatchlistSubmission(_Model):
    """Shortlist submission validated on the `submit_watchlist` tool boundary."""

    entries: tuple[WatchlistCandidate, ...] = Field(min_length=1, max_length=20)
    summary: str = ""


class RankedCandidate(_Model):
    """Deterministic Pass-2 candidate handed to the shortlist agent or fallback seeder."""

    symbol: str
    name: str = ""
    last_price: float
    move_pct: float
    change_20d_pct: float
    rvol: float
    range_pct: float
    avg_turnover_20d: float
    market_cap: float
    sector_name: str | None = None
    sector_change_pct: float | None = None
    screen_score: float
    seed_watch_levels: tuple[float, ...]
    seed_stop_price: float


class Quote(_Model):
    symbol: str  # moomoo form, e.g. "US.AAPL"
    last_price: float
    prev_close: float
    open: float
    high: float
    low: float
    volume: int
    ts: datetime  # exchange time of the last trade, UTC


class BarInterval(StrEnum):
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    M60 = "60m"
    DAY = "1d"


class Bar(_Model):
    symbol: str
    interval: BarInterval
    end: datetime  # bar close time, UTC; the newest bar may still be forming in session
    open: float
    high: float
    low: float
    close: float
    volume: int


class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(StrEnum):
    SUBMITTED = "SUBMITTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    UNKNOWN = "UNKNOWN"  # a broker status code Drover has not seen yet


class OrderRequest(_Model):
    """A limit order the executor wants placed."""

    symbol: str
    side: OrderSide
    qty: int = Field(gt=0)
    limit_price: float = Field(gt=0)
    ref: str = Field(min_length=1)  # caller-chosen, unique per order; stored as the order note

    @field_validator("limit_price")
    @classmethod
    def _on_cent_tick(cls, price: float) -> float:
        if abs(round(price, 2) - price) > 1e-9:
            raise ValueError(f"limit_price {price} is not on a $0.01 tick")
        return price

    @field_validator("ref")
    @classmethod
    def _fits_order_note(cls, ref: str) -> str:
        if len(ref.encode()) > MAX_ORDER_REF_BYTES:
            raise ValueError(f"ref is longer than {MAX_ORDER_REF_BYTES} bytes: {ref!r}")
        return ref


class Order(_Model):
    """An order as the broker reports it."""

    order_id: str
    symbol: str
    side: OrderSide
    qty: int
    limit_price: float | None
    status: OrderStatus
    status_code: int  # the broker's raw code, kept for codes Drover does not map yet
    filled_qty: int
    avg_fill_price: float | None
    ref: str
    created_at: datetime
    updated_at: datetime
    # Drover's own record, not the broker's: the last price the order was priced from, the
    # reference for slippage. None for orders Drover did not place or that predate it.
    arrival_price: float | None = None


class Fill(_Model):
    """Quantity that filled between two looks at an order."""

    order_id: str
    symbol: str
    side: OrderSide
    qty: int
    price: float
    ts: datetime
    ref: str


class Position(_Model):
    symbol: str
    qty: int  # negative for a short
    avg_cost: float
    market_value: float


class CashBalance(_Model):
    cash: float
    buying_power: float
    total_assets: float
    market_value: float


class RiskInputs(_Model):
    """Account, market and risk inputs from one database snapshot."""

    cash: CashBalance | None
    positions: tuple[Position, ...]
    quotes: tuple[Quote, ...]
    quote_receipts: dict[str, datetime]
    account_received_at: datetime | None
    cash_received_at: datetime | None
    day_start_provisional: bool = False


class AccountObservation(_Model):
    """Cash and positions from one account publication, ordered by receipt and id."""

    observation_id: int
    received_at: datetime
    complete: bool  # Whether the order reconciliation was complete.
    cash: CashBalance
    positions: tuple[Position, ...]


class EquitySnapshot(_Model):
    at: datetime
    total_assets: float
    cash: float
    market_value: float
    # Context for attribution: the benchmark price and risk mode when the snapshot was taken.
    spy_price: float | None = None
    risk_mode: PortfolioRiskMode | None = None
    # Data quality at snapshot time, in seconds since receipt; None where nothing was received.
    account_sync_age_s: float | None = None
    spy_quote_age_s: float | None = None
    max_position_quote_age_s: float | None = None
    missing_position_quotes: int | None = None


class ReceivedBar(_Model):
    """One version of a bar as received; a forming bar has several before it closes."""

    bar: Bar
    closed: bool
    received_at: datetime


class ReceivedQuote(_Model):
    """A polled quote as it was received, for point-in-time replay."""

    quote: Quote
    received_at: datetime


class OrderEvent(_Model):
    """An order's status or filled quantity as Drover first saw it."""

    order_id: str
    status: OrderStatus
    status_code: int
    filled_qty: int
    avg_fill_price: float | None
    broker_updated_at: datetime
    seen_at: datetime
    source: Literal["submitted", "sync"]


class ScreenRecord(_Model):
    """One deterministic screen pass and the ranked candidates it handed the shortlist."""

    screen_id: int
    phase: Literal["pre_open", "post_open"]
    bootstrap: bool  # whether the shortlist prompt allowed a full replacement
    at: datetime
    universe_count: int
    candidates: tuple[RankedCandidate, ...]


class WatchlistRevision(_Model):
    """The tradable watchlist from `updated_at` until the next revision.

    `source` is "screen" for a committed screen, "fixed" for `--fixed-watchlist`, and
    "startup" for what a discovery-mode core trades from startup until its next screen.
    """

    revision_id: int
    updated_at: datetime
    source: Literal["screen", "fixed", "startup"]
    screen_id: int | None
    symbols: tuple[str, ...]
    entries: tuple[WatchlistEntry, ...]  # empty for a fixed watchlist


class CoreRuntime(_Model):
    instance_id: str
    started_at: datetime
    status: Literal["starting", "running", "stopped", "failed"]
    updated_at: datetime


class LaneActivity(_Model):
    lane: Literal[0, 1, 2]
    operation: str
    status: Literal["running", "idle", "failed", "cancelled"]
    updated_at: datetime
    instance_id: str | None = None


class ExecutionEvent(_Model):
    event_id: int | None = None
    kind: str
    symbol: str
    detail: str
    order_id: str | None = None
    ref: str | None = None
    at: datetime
    resolved_at: datetime | None = None


class SessionActivity(_Model):
    """Everything recorded during one session window, read in one snapshot for reporting."""

    fills: tuple[Fill, ...]
    orders: tuple[Order, ...]  # orders created in the window
    plan_revisions: tuple[SymbolPlan, ...]
    events: tuple[ExecutionEvent, ...]
    equity: tuple[EquitySnapshot, ...]
    agent_runs: int
    agent_credits: float


class SymbolAttribution(_Model):
    """One symbol's session P&L, marked to market against the prior close.

    Shares carried in start at the prior close and fills update an average cost, so
    `realized_pnl` is what today's sells locked in and `unrealized_pnl` what the shares held at
    the close are up or down on that basis; together they are the day's mark-to-market P&L.
    Both are None when the symbol has no quote to price it.
    """

    symbol: str
    start_qty: int
    end_qty: int
    bought_qty: int
    sold_qty: int
    realized_pnl: float | None
    unrealized_pnl: float | None

    @property
    def day_pnl(self) -> float | None:
        if self.realized_pnl is None or self.unrealized_pnl is None:
            return None
        return self.realized_pnl + self.unrealized_pnl


class SessionReport(_Model):
    """End-of-session attribution (spec: daily attribution report)."""

    report_version: int = 1
    session_date: date
    window_start: datetime
    window_end: datetime
    start_equity: float | None
    end_equity: float | None
    net_return_pct: float | None
    spy_return_pct: float | None
    max_drawdown_pct: float | None
    turnover: float | None  # filled value / average equity
    orders_placed: int
    ordered_qty: int
    filled_qty: int  # of the orders placed this session
    fill_ratio: float | None
    unfilled_orders: int
    slippage_bps: float | None  # value-weighted fill vs arrival price; positive is a cost
    fills_without_arrival: int
    risk_modes: tuple[PortfolioRiskMode, ...]  # modes seen, in order, repeats collapsed
    stop_exits: int
    target_exits: int
    gate_exits: int
    halt_flattens: int
    alerts: dict[str, int]
    agent_runs: int
    agent_credits: float
    symbols: tuple[SymbolAttribution, ...]

    @property
    def excess_return_pct(self) -> float | None:
        if self.net_return_pct is None or self.spy_return_pct is None:
            return None
        return self.net_return_pct - self.spy_return_pct


class SessionSummary(_Model):
    """Full-session totals computed in SQLite independently of recent-row display limits."""

    runs: int = 0
    credits: float | None = None
    rejected_errors: tuple[str, ...] = ()
    plan_adjustments: tuple[tuple[str, ...], ...] = ()
    keeps: int = 0
    avg_slippage_bps: float | None = None


class DashboardState(_Model):
    # Buy checks cover the active universe, independently of the display row limits.
    tradable_symbols: tuple[str, ...]
    buy_inputs: RiskInputs | None
    cash: CashBalance | None
    positions: tuple[Position, ...]
    quotes: tuple[Quote, ...]
    plans: tuple[SymbolPlan, ...]
    watchlist: tuple[WatchlistEntry, ...]
    risk_state: RiskStateSnapshot | None
    orders: tuple[Order, ...]
    fills: tuple[Fill, ...]
    triggers: tuple[PendingTrigger, ...]
    agent_runs: tuple[AgentRunRecord, ...]
    equity: tuple[EquitySnapshot, ...]
    runtime: CoreRuntime | None
    lane_activity: tuple[LaneActivity, ...]
    execution_events: tuple[ExecutionEvent, ...]
    open_order_count: int = Field(ge=0)
    unresolved_execution_count: int = Field(ge=0)
    account_updated_at: datetime | None
    quotes_received_at: datetime | None
    quote_receipts: dict[str, datetime]
    heartbeat_at: datetime | None
    consumed_triggers: dict[int, tuple[PendingTrigger, ...]] = Field(
        default_factory=dict[int, tuple[PendingTrigger, ...]]
    )
    plan_history: tuple[SymbolPlan, ...] = ()
    screens: tuple[ScreenRecord, ...] = ()
    watchlist_revisions: tuple[WatchlistRevision, ...] = ()
    risk_transitions: tuple[RiskTransition, ...] = ()
    sparkline_bars: dict[str, tuple[float, ...]] = Field(
        default_factory=dict[str, tuple[float, ...]]
    )
    session_summary: SessionSummary | None = None
