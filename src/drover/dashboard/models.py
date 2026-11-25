"""Versioned public telemetry contract; no broker credentials or agent prompts."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from drover.core.models import PortfolioRiskMode
from drover.risk.config import DEFAULT_RISK_CONFIG


class ResponseModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, frozen=True)


class BlockedSymbol(ResponseModel):
    symbol: str
    reason: str


class BuyStatus(ResponseModel):
    status: Literal["clear", "partial", "blocked", "unavailable"]
    reason: str
    blocked_symbols: tuple[BlockedSymbol, ...] = ()


type MarketSession = Literal["regular", "closed", "unknown"]


class Health(ResponseModel):
    status: Literal["live", "stale", "unavailable"]
    reasons: tuple[str, ...] = ()
    core_heartbeat_at: datetime | None = None
    quote_sync_at: datetime | None = None
    account_sync_at: datetime | None = None
    market_session: MarketSession = "unknown"


class RegimeQuote(ResponseModel):
    sym: str
    price: str
    pct: str
    vwap: str = ""
    up: bool
    pts: tuple[float, ...] = ()


class SymbolPlanItem(ResponseModel):
    sym: str
    name: str
    plan_id: str
    stance: Literal["TARGET", "KEEP", "WATCH", "EXIT"]
    hold_overnight: bool
    qty: int
    avg_cost: float | None
    last: float | None
    day_pct: float | None
    current_weight: float | None
    approved_weight: float | None
    stop: float | None
    stop_distance_pct: float | None = None
    band: tuple[float, float] | None
    watch: float | None
    tp: float | None
    pl: float | None
    order_ref: str
    confidence: float | None
    urgency: Literal["PASSIVE", "NORMAL", "IMMEDIATE"]
    spark: tuple[float, ...] = ()
    thesis: str
    invalidation: str


class ChartFillMarker(ResponseModel):
    kind: Literal["up", "down"]
    label: str


class EquityTick(ResponseModel):
    t: str
    eq: float
    spy_ret: float | None = None
    exp: float | None = None
    fill: ChartFillMarker | None = None


class ChartTick(ResponseModel):
    idx: int
    label: str


class ChartSeries(ResponseModel):
    y_min: float
    y_max: float
    y_labels: tuple[float, ...]
    points: tuple[EquityTick, ...]
    x_ticks: tuple[ChartTick, ...]
    benchmark_available: bool = False


class ConsoleLogItem(ResponseModel):
    ts: str
    tag: Literal["L0", "L1", "L2", "EXEC", "RISK"]
    tone: Literal["emerald", "cyan", "amber", "crimson"]
    msg: str


class McpCallTrace(ResponseModel):
    tool: str
    src: str
    ms: float


class ExecutionPlanDiff(ResponseModel):
    symbol: str
    plan_id: int
    prev_stance: str | None = None
    stance: str
    prev_weight: float | None = None
    requested_weight: float | None = None
    approved_weight: float | None = None
    prev_stop: float | None = None
    stop: float | None = None
    tp: float | None = None
    adjustments: tuple[str, ...] = ()


class ExecutionRecord(ResponseModel):
    id: str
    time: str
    lane: Literal["L0", "L1", "L2"]
    sym: str
    tags: tuple[Literal["target_exit", "keep", "clamped_blocked", "l0_screen", "noop"], ...] = ()
    pill_text: str
    pill_tone: Literal["emerald", "amber", "crimson"]
    n1: str
    n2: str
    n3: str
    n4: str
    thesis: str
    stats: str
    mcp: tuple[McpCallTrace, ...] = ()
    kind: Literal["agent_run", "l0_exit", "screen", "risk_transition"] = "agent_run"
    headline: str = ""
    invalidation: str = ""
    is_noop: bool = False
    model: str | None = None
    slippage_bps: float | None = None
    plan_diffs: tuple[ExecutionPlanDiff, ...] = ()


class DisciplineMetrics(ResponseModel):
    stops_covered: int = 0
    held_count: int = 0
    guardrails_fired: int = 0
    clamps_count: int = 0
    vetoes_count: int = 0
    zero_churn_keeps: int = 0
    avg_slippage_bps: float | None = None
    session_credits: float | None = None
    session_runs: int = 0
    pending_triggers: int = 0


class WorkingOrder(ResponseModel):
    id: str
    symbol: str
    side: str
    quantity: int
    status: str
    order_type: str
    limit_price: float | None
    stop_price: float | None = None
    filled_quantity: int


class Issue(ResponseModel):
    id: str
    severity: Literal["warning", "error", "info"]
    message: str
    symbol: str | None
    created_at: datetime | None


class TerminalSnapshot(ResponseModel):
    schema_version: Literal[1] = 1
    stream_id: str
    sequence: int = Field(ge=1)
    session_date: str
    generated_at: datetime
    health: Health
    buy_status: BuyStatus = BuyStatus(status="unavailable", reason="Buy checks unavailable")
    core_instance_id: str | None = None
    mode: PortfolioRiskMode | None = None
    clock_label: str
    nlv: float | None = None
    nlv_ret_text: str = "Unavailable"
    alpha_text: str = ""
    day_pnl: float | None = None
    day_pnl_pct: float | None = None
    drawdown_text: str = "Drawdown unavailable"
    gross_exposure_pct: float | None = None
    deployed_usd: float | None = None
    cash_usd: float | None = None
    stops_summary: str = "Stop coverage unavailable"
    runs_summary: str = "No recorded runs"
    lane0_summary: str = "No recorded activity"
    lane0_badge: str = "UNKNOWN"
    lane1_summary: str = "No recorded activity"
    lane1_badge: str = "UNKNOWN"
    lane2_summary: str = "No recorded activity"
    lane2_badge: str = "UNKNOWN"
    risk_defensive_pct: float = -DEFAULT_RISK_CONFIG.defensive_day_loss_pct * 100
    risk_halt_pct: float = -DEFAULT_RISK_CONFIG.halted_day_loss_pct * 100
    discipline: DisciplineMetrics = Field(default_factory=DisciplineMetrics)
    regime: tuple[RegimeQuote, ...] = ()
    plans: tuple[SymbolPlanItem, ...] = ()
    logs: tuple[ConsoleLogItem, ...] = ()
    executions: tuple[ExecutionRecord, ...] = ()
    orders: tuple[WorkingOrder, ...] = ()
    issues: tuple[Issue, ...] = ()
    series5d: ChartSeries | None = Field(default=None, alias="series5d")
    series1d: ChartSeries | None = Field(default=None, alias="series1d")
