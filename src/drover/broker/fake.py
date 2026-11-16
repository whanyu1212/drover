"""In-memory BrokerAdapter for tests, replay and offline runs of the core."""

import itertools
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from drover.broker.base import BrokerApiError
from drover.core.models import (
    Bar,
    BarInterval,
    CashBalance,
    FundamentalsDigest,
    MacroEvent,
    NewsDigestItem,
    Order,
    OrderBookSnapshot,
    OrderRequest,
    OrderSide,
    OrderStatus,
    Position,
    Quote,
)


class FakeBroker:
    """A paper account that fills only when a test says so.

    Market data and context digests are whatever the test sets. Orders rest until `fill` or
    `cancel_order`. Cash and positions follow fills at the fill price; there are no fees.
    """

    def __init__(
        self,
        cash: float = 1_000_000.0,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._cash = cash
        self._clock = clock
        self._quotes: dict[str, Quote] = {}
        self._bars: dict[tuple[str, BarInterval], list[Bar]] = {}
        self._books: dict[str, OrderBookSnapshot] = {}
        self._news: dict[str, list[NewsDigestItem]] = {}
        self._fundamentals: dict[str, FundamentalsDigest] = {}
        self._calendar: list[MacroEvent] = []
        self._orders: dict[str, Order] = {}
        self._positions: dict[str, Position] = {}
        self._order_ids = (str(n) for n in itertools.count(1))

    def set_quote(self, quote: Quote) -> None:
        self._quotes[quote.symbol] = quote

    def set_bars(self, symbol: str, interval: BarInterval, bars: Sequence[Bar]) -> None:
        self._bars[(symbol, interval)] = sorted(bars, key=lambda bar: bar.end)

    def set_order_book(self, book: OrderBookSnapshot) -> None:
        self._books[book.symbol] = book

    def set_news(self, symbol: str, items: Sequence[NewsDigestItem]) -> None:
        self._news[symbol] = list(items)

    def set_fundamentals(self, digest: FundamentalsDigest) -> None:
        self._fundamentals[digest.symbol] = digest

    def set_macro_calendar(self, events: Sequence[MacroEvent]) -> None:
        self._calendar = list(events)

    def fill(self, order_id: str, qty: int, price: float) -> None:
        """Fill `qty` more shares of a resting order at `price`."""
        order = self._orders[order_id]
        if order.status not in (OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED):
            raise ValueError(f"order {order_id} is {order.status}, not open")
        if not 0 < qty <= order.qty - order.filled_qty:
            raise ValueError(f"order {order_id} has {order.qty - order.filled_qty} left, not {qty}")
        filled = order.filled_qty + qty
        previous_cost = (order.avg_fill_price or 0.0) * order.filled_qty
        self._orders[order_id] = order.model_copy(
            update={
                "filled_qty": filled,
                "avg_fill_price": (previous_cost + price * qty) / filled,
                "status": OrderStatus.FILLED
                if filled == order.qty
                else OrderStatus.PARTIALLY_FILLED,
                "updated_at": self._clock(),
            }
        )
        signed = qty if order.side is OrderSide.BUY else -qty
        self._cash -= signed * price
        self._apply_to_position(order.symbol, signed, price)

    async def get_quotes(self, symbols: Sequence[str]) -> list[Quote]:
        return [self._quotes[symbol] for symbol in symbols if symbol in self._quotes]

    async def get_bars(self, symbol: str, interval: BarInterval, count: int) -> list[Bar]:
        return self._bars.get((symbol, interval), [])[-count:]

    async def get_order_book(self, symbol: str, depth: int = 5) -> OrderBookSnapshot:
        book = self._books.get(symbol)
        if book is None:
            return OrderBookSnapshot(symbol=symbol, ts=self._clock())
        return book.model_copy(update={"bids": book.bids[:depth], "asks": book.asks[:depth]})

    async def get_news(self, symbol: str, limit: int = 5) -> list[NewsDigestItem]:
        return self._news.get(symbol, [])[:limit]

    async def get_fundamentals(self, symbol: str) -> FundamentalsDigest:
        return self._fundamentals.get(symbol, FundamentalsDigest(symbol=symbol))

    async def get_macro_calendar(
        self, date_yyyymmdd: str | None = None, limit: int = 10
    ) -> list[MacroEvent]:
        return self._calendar[:limit]

    async def get_cash(self) -> CashBalance:
        market_value = sum(p.market_value for p in self._positions.values())
        return CashBalance(
            cash=self._cash,
            buying_power=self._cash,
            total_assets=self._cash + market_value,
            market_value=market_value,
        )

    async def get_positions(self) -> list[Position]:
        return list(self._positions.values())

    async def place_limit_order(self, request: OrderRequest) -> str:
        order_id = next(self._order_ids)
        now = self._clock()
        self._orders[order_id] = Order(
            order_id=order_id,
            symbol=request.symbol,
            side=request.side,
            qty=request.qty,
            limit_price=request.limit_price,
            status=OrderStatus.SUBMITTED,
            status_code=2,
            filled_qty=0,
            avg_fill_price=None,
            ref=request.ref,
            created_at=now,
            updated_at=now,
        )
        return order_id

    async def cancel_order(self, order_id: str) -> None:
        order = self._orders.get(order_id)
        if order is None or order.status not in (
            OrderStatus.SUBMITTED,
            OrderStatus.PARTIALLY_FILLED,
        ):
            # Mirrors moomoo, which answers a bad cancel with a generic business error.
            raise BrokerApiError("sim_trade_cancel_order", -5, "backend business error")
        self._orders[order_id] = order.model_copy(
            update={"status": OrderStatus.CANCELLED, "status_code": 5, "updated_at": self._clock()}
        )

    async def list_orders(self, since: datetime) -> list[Order]:
        orders = [order for order in self._orders.values() if order.created_at >= since]
        return sorted(orders, key=lambda order: order.created_at, reverse=True)

    async def find_order(self, ref: str, since: datetime) -> Order | None:
        return next((o for o in await self.list_orders(since) if o.ref == ref), None)

    def _apply_to_position(self, symbol: str, signed_qty: int, price: float) -> None:
        current = self._positions.get(symbol)
        old_qty = current.qty if current else 0
        new_qty = old_qty + signed_qty
        if new_qty == 0:
            self._positions.pop(symbol, None)
            return
        if current is None or (old_qty > 0) != (new_qty > 0):
            avg_cost = price
        elif abs(new_qty) > abs(old_qty):
            avg_cost = (current.avg_cost * abs(old_qty) + price * abs(signed_qty)) / abs(new_qty)
        else:
            avg_cost = current.avg_cost
        self._positions[symbol] = Position(
            symbol=symbol, qty=new_qty, avg_cost=avg_cost, market_value=new_qty * price
        )
