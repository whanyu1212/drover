"""In-memory BrokerAdapter for tests, replay and offline runs of the core."""

import itertools
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

from drover.broker.base import BrokerApiError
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
    OrderSide,
    OrderStatus,
    Position,
    Quote,
    ScreenedStock,
    ScreenFilter,
    ScreenSortField,
    SectorMover,
)

_REGIME_SYMBOLS = frozenset(
    {"US.SPY", "US.QQQ", "US.IWM", "US.TLT", "US.XLK", "US.XLF", "US.XLE", "US.SOXX"}
)
NEW_YORK = ZoneInfo("America/New_York")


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
        self._screened: list[ScreenedStock] | None = None
        self._snapshots: dict[str, MarketSnapshot] = {}
        self._sector_movers: list[SectorMover] = []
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

    def set_screened_stocks(self, stocks: Sequence[ScreenedStock]) -> None:
        self._screened = list(stocks)

    def set_market_snapshots(self, snapshots: Sequence[MarketSnapshot]) -> None:
        for snap in snapshots:
            self._snapshots[snap.symbol] = snap

    def set_sector_movers(self, movers: Sequence[SectorMover]) -> None:
        self._sector_movers = list(movers)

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

    async def get_history_bars(
        self,
        symbol: str,
        interval: BarInterval,
        *,
        start: date,
        end: date,
    ) -> list[Bar]:
        if end < start:
            raise ValueError(f"end date {end} precedes start date {start}")
        return [
            bar
            for bar in self._bars.get((symbol, interval), [])
            if start <= bar.end.astimezone(NEW_YORK).date() <= end
        ]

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

    async def screen_stocks(self, filters: ScreenFilter | None = None) -> list[ScreenedStock]:
        criteria = filters or ScreenFilter()
        pool = (
            list(self._screened)
            if self._screened is not None
            else [self._quote_to_screened(q, criteria) for q in self._quotes.values()]
        )
        filtered = [
            stock
            for stock in pool
            if stock is not None
            and stock.last_price >= criteria.min_price
            and (criteria.max_price is None or stock.last_price <= criteria.max_price)
            and stock.market_cap >= criteria.min_market_cap
            and (criteria.max_market_cap is None or stock.market_cap <= criteria.max_market_cap)
            and stock.avg_turnover_20d >= criteria.min_avg_turnover_20d
            and (
                criteria.min_change_1d_pct is None
                or stock.change_1d_pct >= criteria.min_change_1d_pct
            )
            and (
                criteria.max_change_1d_pct is None
                or stock.change_1d_pct <= criteria.max_change_1d_pct
            )
            and (
                criteria.min_amplitude_1d_pct is None
                or stock.amplitude_1d_pct >= criteria.min_amplitude_1d_pct
            )
        ]
        filtered.sort(key=lambda s: _screen_sort_key(s, criteria.sort_by))
        return filtered[: criteria.limit]

    async def get_market_snapshots(self, symbols: Sequence[str]) -> list[MarketSnapshot]:
        snapshots: list[MarketSnapshot] = []
        for symbol in dict.fromkeys(symbols):
            if symbol in self._snapshots:
                snapshots.append(self._snapshots[symbol])
                continue
            quote = self._quotes.get(symbol)
            if quote is not None:
                fund = self._fundamentals.get(symbol)
                amp_pct = (
                    ((quote.high - quote.low) / quote.prev_close) * 100.0
                    if quote.prev_close > 0
                    else 0.0
                )
                snapshots.append(
                    MarketSnapshot(
                        symbol=quote.symbol,
                        name=quote.symbol.removeprefix("US."),
                        last_price=quote.last_price,
                        prev_close=quote.prev_close,
                        open=quote.open,
                        high=quote.high,
                        low=quote.low,
                        volume=quote.volume,
                        turnover=quote.last_price * quote.volume,
                        amplitude_pct=max(0.0, amp_pct),
                        volume_ratio=1.5 if quote.volume > 0 else 0.0,
                        market_cap=fund.market_cap if fund else None,
                        pe_ttm=fund.pe_ttm if fund else None,
                    )
                )
        return snapshots

    async def get_sector_movers(
        self, limit: int = 8, leaders_per_sector: int = 3, *, pre_market: bool = False
    ) -> list[SectorMover]:
        del pre_market
        if not 1 <= limit <= 25:
            raise ValueError(f"limit must be 1 to 25, got {limit}")
        if not 0 <= leaders_per_sector <= 10:
            raise ValueError(f"leaders_per_sector must be 0 to 10, got {leaders_per_sector}")
        ordered = sorted(
            self._sector_movers,
            key=lambda m: (-abs(m.change_pct), -m.turnover, m.plate_code),
        )
        return [
            m.model_copy(update={"leaders": m.leaders[:leaders_per_sector]})
            for m in ordered[:limit]
        ]

    def _quote_to_screened(self, quote: Quote, criteria: ScreenFilter) -> ScreenedStock | None:
        if not quote.symbol.startswith("US.") or quote.symbol in _REGIME_SYMBOLS:
            return None
        if quote.last_price <= 0:
            return None
        change_1d = (
            ((quote.last_price / quote.prev_close) - 1.0) * 100.0 if quote.prev_close > 0 else 0.0
        )
        amplitude_1d = (
            ((quote.high - quote.low) / quote.prev_close) * 100.0 if quote.prev_close > 0 else 0.0
        )
        turnover_1d = max(0.0, quote.last_price * quote.volume)
        fund = self._fundamentals.get(quote.symbol)
        market_cap = (
            fund.market_cap
            if fund is not None and fund.market_cap is not None
            else max(2_000_000_000.0, criteria.min_market_cap)
        )
        avg_turnover_20d = (
            max(turnover_1d, criteria.min_avg_turnover_20d) if turnover_1d > 0 else 0.0
        )
        return ScreenedStock(
            symbol=quote.symbol,
            name=quote.symbol.removeprefix("US."),
            last_price=quote.last_price,
            market_cap=market_cap,
            change_1d_pct=change_1d,
            change_20d_pct=change_1d,
            amplitude_1d_pct=max(0.0, amplitude_1d),
            turnover_1d=turnover_1d,
            avg_turnover_20d=avg_turnover_20d,
        )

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


def _screen_sort_key(stock: ScreenedStock, sort_by: ScreenSortField) -> tuple[float, str]:
    metric = {
        ScreenSortField.TURNOVER_1D: -stock.turnover_1d,
        ScreenSortField.ABS_CHANGE_1D: -abs(stock.change_1d_pct),
        ScreenSortField.CHANGE_1D: -stock.change_1d_pct,
        ScreenSortField.CHANGE_20D: -stock.change_20d_pct,
        ScreenSortField.AMPLITUDE_1D: -stock.amplitude_1d_pct,
        ScreenSortField.MARKET_CAP: -stock.market_cap,
    }[sort_by]
    return (metric, stock.symbol)
