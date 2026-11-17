"""The interface every broker path implements, and the errors it raises."""

from collections.abc import Sequence
from datetime import date, datetime
from typing import Protocol

from drover.core.models import (
    Bar,
    BarInterval,
    CashBalance,
    FundamentalsDigest,
    MacroEvent,
    MarketSnapshot,
    NewsDigestItem,
    Order,
    OrderBookSnapshot,
    OrderRequest,
    Position,
    Quote,
    ScreenedStock,
    ScreenFilter,
    SectorMover,
)


class BrokerError(Exception):
    """Base class for broker failures."""


class BrokerAuthError(BrokerError):
    """The broker login is gone; retrying will not help until a person logs in again."""


class BrokerTransportError(BrokerError):
    """The broker could not be reached, or the call timed out."""


class BrokerApiError(BrokerError):
    """The broker answered with an error."""

    def __init__(self, tool: str, code: int | None, message: str) -> None:
        super().__init__(f"{tool} failed: code={code} message={message!r}")
        self.tool = tool
        self.code = code


class BrokerResponseError(BrokerError):
    """The broker answered with a payload Drover does not understand."""


class ToolNotAllowedError(BrokerError):
    """Drover's own guard refused a broker tool before it was called."""


class AccountMismatchError(BrokerError):
    """A call would act on an account other than the configured paper account."""


class OrderOutcomeUnknownError(BrokerError):
    """Placing an order failed in transit and no order with its ref has appeared yet.

    The order may still exist. The caller must look it up by ref before trying again.
    """

    def __init__(self, ref: str) -> None:
        super().__init__(f"outcome of order {ref!r} is unknown; look it up before retrying")
        self.ref = ref


class BrokerAdapter(Protocol):
    """Market data, sanitised context digests and paper trading for the core and agents."""

    async def get_quotes(self, symbols: Sequence[str]) -> list[Quote]: ...

    async def get_bars(self, symbol: str, interval: BarInterval, count: int) -> list[Bar]:
        """Return the latest `count` bars, oldest first."""
        ...

    async def get_history_bars(
        self,
        symbol: str,
        interval: BarInterval,
        *,
        start: date,
        end: date,
    ) -> list[Bar]:
        """Return bars whose New York session date is in `[start, end]`, oldest first."""
        ...

    async def get_order_book(self, symbol: str, depth: int = 5) -> OrderBookSnapshot: ...

    async def get_news(self, symbol: str, limit: int = 5) -> list[NewsDigestItem]: ...

    async def get_fundamentals(self, symbol: str) -> FundamentalsDigest: ...

    async def get_macro_calendar(
        self, date_yyyymmdd: str | None = None, limit: int = 10
    ) -> list[MacroEvent]: ...

    async def get_cash(self) -> CashBalance: ...

    async def get_positions(self) -> list[Position]: ...

    async def place_limit_order(self, request: OrderRequest) -> str:
        """Place the order and return its broker order id.

        Raises:
            OrderOutcomeUnknownError: The call failed in transit and the order is not
                visible yet.
        """
        ...

    async def cancel_order(self, order_id: str) -> None: ...

    async def list_orders(self, since: datetime) -> list[Order]:
        """Return orders created at or after `since`, newest first."""
        ...

    async def find_order(self, ref: str, since: datetime) -> Order | None: ...

    async def screen_stocks(self, filters: ScreenFilter | None = None) -> list[ScreenedStock]: ...

    async def get_market_snapshots(self, symbols: Sequence[str]) -> list[MarketSnapshot]: ...

    async def get_sector_movers(
        self, limit: int = 8, leaders_per_sector: int = 3, *, pre_market: bool = False
    ) -> list[SectorMover]: ...
