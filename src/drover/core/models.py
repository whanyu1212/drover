"""Domain types shared by the core, the agents, the risk gate and the broker adapters."""

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# moomoo stores up to 100 bytes of order note; Drover uses it to tie orders to decisions.
MAX_ORDER_REF_BYTES = 100


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EventType(StrEnum):
    BAR_CLOSE = "BAR_CLOSE"
    PRICE_BREAK = "PRICE_BREAK"
    VOL_SPIKE = "VOL_SPIKE"
    FILL = "FILL"
    RISK_WARN = "RISK_WARN"
    SCREEN = "SCREEN"
    PORTFOLIO_REVIEW = "PORTFOLIO_REVIEW"
    SESSION_OPEN = "SESSION_OPEN"
    SESSION_CLOSE = "SESSION_CLOSE"
    HEARTBEAT = "HEARTBEAT"
    NEWS = "NEWS"


class Event(_Model):
    """Something the core noticed that may need a decision."""

    id: str  # deterministic, so a duplicated event cannot double an order
    type: EventType
    symbol: str | None
    ts: datetime
    payload: dict[str, Any] = Field(default_factory=dict)


class Decision(_Model):
    """What the decision agent asks for; the risk gate has the final say."""

    action: Literal["BUY", "SELL", "HOLD"]
    symbol: str
    qty: int = Field(ge=0)
    order_type: Literal["LIMIT", "MARKET"]
    limit_price: float | None = Field(default=None, gt=0)
    stop_price: float | None = Field(default=None, gt=0)  # a level the core enforces
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.action != "HOLD" and self.qty == 0:
            raise ValueError(f"{self.action} needs a positive qty")
        if self.order_type == "LIMIT" and self.action != "HOLD" and self.limit_price is None:
            raise ValueError("a LIMIT order needs limit_price")
        return self


class WatchlistEntry(_Model):
    symbol: str
    thesis: str
    entry_level: float | None  # becomes a PRICE_BREAK trigger
    exit_level: float | None  # becomes a PRICE_BREAK trigger
    screen_score: float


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
