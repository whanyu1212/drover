"""BrokerAdapter for moomoo's paper account, over the hosted MCP.

Payload notes from the 15-16 Nov 2026 probes:
- Quotes use "US.AAPL"; order history uses "AAPL" with market 2. Symbols are normalised to
  the "US.AAPL" form here and nowhere else.
- Quote, bar and news times are epoch milliseconds; order times are epoch microseconds as
  strings; economic calendar times are epoch seconds.
- A 15-minute bar's `time_key` is its close time: the session's last bar is stamped
  16:00 New York time.
- `quote_order_book` and `quote_economic_calendar_hot` return `data` as a JSON array rather
  than an object; `quote_order_book` lists NASDAQ and ARCA books separately, so bids and asks
  are merged across venues into one consolidated top-of-book.
- `news_search` returns raw HTML in `content` and sometimes blank `abstract`; HTML tags and
  entities are stripped and truncated here before any model sees the text.
"""

import logging
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from typing import Any, cast

from drover.broker.base import (
    AccountMismatchError,
    BrokerApiError,
    BrokerError,
    BrokerResponseError,
    BrokerTransportError,
    OrderOutcomeUnknownError,
)
from drover.broker.moomoo_mcp import GuardedToolCaller, McpToolCaller, PaperAccount
from drover.core.models import (
    Bar,
    BarInterval,
    BookLevel,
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

logger = logging.getLogger(__name__)

_KTYPE = {
    BarInterval.M1: 1,
    BarInterval.M5: 6,
    BarInterval.M15: 7,
    BarInterval.M30: 8,
    BarInterval.M60: 9,
    BarInterval.DAY: 2,
}
_ORDER_MARKET_PREFIX = {2: "US", 100: "US"}
_MARKET_PREFIXES = frozenset({"US", "HK", "SH", "SZ", "SG", "JP", "AU", "CA"})
_SIDES = {1: OrderSide.BUY, 2: OrderSide.SELL}
_SIDE_CODES = {side: code for code, side in _SIDES.items()}
_RATING_LABELS = {
    1: "Sell",
    2: "Underperform",
    3: "Hold",
    4: "Buy",
    5: "Strong Buy",
}
_STATUS_SUBMITTED = 2
_STATUS_CANCELLED = 5
_LIMIT_ORDER = 1
_REGULAR_HOURS_ONLY = 1
_ORDER_PAGE_SIZE = 50
_MAX_KLINE_BARS = 370
_MAX_BOOK_DEPTH = 60
_MAX_NEWS_LIMIT = 50
_MAX_CALENDAR_LIMIT = 20
_MAX_SUMMARY_CHARS = 250
# How far back to look for an order whose placement failed in transit.
_LOOKUP_WINDOW = timedelta(minutes=10)


class _HtmlStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("p", "br", "li", "div"):
            self._parts.append(" ")

    def text(self) -> str:
        return " ".join("".join(self._parts).split())


def strip_html(raw: str, *, max_chars: int = _MAX_SUMMARY_CHARS) -> str:
    """Strip HTML tags/entities, collapse whitespace and cap length."""
    stripper = _HtmlStripper()
    stripper.feed(raw)
    stripper.close()
    cleaned = stripper.text()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


class MoomooBroker:
    """Paper trading, market data and sanitised context digests on one moomoo paper account.

    Call `verify_account` once before anything that touches the account: moomoo answers a
    wrong account id with empty data rather than an error.
    """

    def __init__(
        self,
        caller: McpToolCaller,
        account: PaperAccount,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._tools = GuardedToolCaller(caller, account)
        self._account = account
        self._clock = clock
        self._verified = False

    async def verify_account(self) -> None:
        """Check that the configured paper account belongs to this login.

        Raises:
            AccountMismatchError: The login has no paper account with this id and market.
        """
        payload = await self._tools.call("sim_trade_account_list", {})
        accounts = _items(payload, "sim_trade_account_list", "accounts")
        for account in accounts:
            if (
                str(_field(account, "account_id")) == self._account.acc_id
                and _field(account, "market_id") == self._account.market
            ):
                self._verified = True
                return
        raise AccountMismatchError(
            f"no paper account {self._account.acc_id} on market {self._account.market} "
            f"for this login"
        )

    async def get_quotes(self, symbols: Sequence[str]) -> list[Quote]:
        payload = await self._tools.call("quote_stock_quote", {"code_list": list(symbols)})
        return [_parse_quote(item) for item in _items(payload, "quote_stock_quote", "quote_list")]

    async def get_bars(self, symbol: str, interval: BarInterval, count: int) -> list[Bar]:
        if not 1 <= count <= _MAX_KLINE_BARS:
            raise ValueError(f"count must be 1 to {_MAX_KLINE_BARS}, got {count}")
        payload = await self._tools.call(
            "quote_cur_kline", {"symbol": symbol, "ktype": _KTYPE[interval], "num": count}
        )
        items = _items(payload, "quote_cur_kline", "kline_list")
        return sorted((_parse_bar(item, interval) for item in items), key=lambda bar: bar.end)

    async def get_order_book(self, symbol: str, depth: int = 5) -> OrderBookSnapshot:
        if not 1 <= depth <= _MAX_BOOK_DEPTH:
            raise ValueError(f"depth must be 1 to {_MAX_BOOK_DEPTH}, got {depth}")
        payload = await self._tools.call("quote_order_book", {"code": symbol, "num": depth})
        entries = _data_list(payload, "quote_order_book")
        return _parse_order_book(symbol, entries, depth=depth, default_ts=self._clock())

    async def get_news(self, symbol: str, limit: int = 5) -> list[NewsDigestItem]:
        if not 1 <= limit <= _MAX_NEWS_LIMIT:
            raise ValueError(f"limit must be 1 to {_MAX_NEWS_LIMIT}, got {limit}")
        keyword = _strip_market_prefix(symbol)
        payload = await self._tools.call(
            "news_search", {"keyword": keyword, "lang": "en", "page_size": limit}
        )
        items = _items(payload, "news_search", "items")
        return [_parse_news_item(item) for item in items[:limit]]

    async def get_fundamentals(self, symbol: str) -> FundamentalsDigest:
        snap_payload = await self._tools.call("quote_market_snapshot", {"code_list": [symbol]})
        snapshots = _items(snap_payload, "quote_market_snapshot", "snapshot_list")
        snap: Mapping[str, Any] = snapshots[0] if snapshots else {}
        consensus: Mapping[str, Any] = {}
        try:
            cons_payload = await self._tools.call(
                "quote_research_analyst_consensus", {"symbol": symbol}
            )
            consensus = _data(cons_payload, "quote_research_analyst_consensus")
        except BrokerApiError:
            # Index/sector ETFs have no analyst consensus; valuation fields still return cleanly.
            consensus = {}
        return _parse_fundamentals(symbol, snap, consensus)

    async def get_macro_calendar(
        self, date_yyyymmdd: str | None = None, limit: int = 10
    ) -> list[MacroEvent]:
        if not 1 <= limit <= _MAX_CALENDAR_LIMIT:
            raise ValueError(f"limit must be 1 to {_MAX_CALENDAR_LIMIT}, got {limit}")
        args: dict[str, Any] = {"limit": limit, "timezone": "America/New_York"}
        if date_yyyymmdd is not None:
            args["date"] = date_yyyymmdd
        payload = await self._tools.call("quote_economic_calendar_hot", args)
        return [
            _parse_macro_event(item) for item in _data_list(payload, "quote_economic_calendar_hot")
        ]

    async def get_cash(self) -> CashBalance:
        self._require_verified()
        payload = await self._tools.call("sim_trade_cash_info", {"acc_id": self._account.acc_id})
        data = _data(payload, "sim_trade_cash_info")
        return CashBalance(
            cash=float(_field(data, "balance")),
            buying_power=float(_field(data, "max_power_long")),
            total_assets=float(_field(data, "total_asset")),
            market_value=float(_field(data, "mv")),
        )

    async def get_positions(self) -> list[Position]:
        self._require_verified()
        payload = await self._tools.call("sim_trade_position_list", self._account_args())
        items = _items(payload, "sim_trade_position_list", "positions")
        return [_parse_position(item) for item in items]

    async def place_limit_order(self, request: OrderRequest) -> str:
        self._require_verified()
        started = self._clock()
        args = {
            **self._account_args(),
            "symbol": request.symbol,
            "order_type": _LIMIT_ORDER,
            "order_side": _SIDE_CODES[request.side],
            "qty": str(request.qty),
            "price": f"{request.limit_price:.2f}",
            "order_trade_time_type": _REGULAR_HOURS_ONLY,
            "text": request.ref,
        }
        try:
            payload = await self._tools.call("sim_trade_input_order", args)
        except (BrokerTransportError, BrokerApiError) as err:
            # Placing is not idempotent, and moomoo's error codes are too generic to prove
            # nothing was placed, so look the order up by ref instead of resending.
            logger.warning("placing %s failed (%s); looking it up", request.ref, err)
            try:
                existing = await self.find_order(request.ref, since=started - _LOOKUP_WINDOW)
            except BrokerError as lookup_err:
                raise OrderOutcomeUnknownError(request.ref) from lookup_err
            if existing is not None:
                return existing.order_id
            if isinstance(err, BrokerApiError):
                raise  # moomoo answered, and no order carries the ref: a real rejection
            raise OrderOutcomeUnknownError(request.ref) from err
        return str(_field(_data(payload, "sim_trade_input_order"), "order_id"))

    async def cancel_order(self, order_id: str) -> None:
        self._require_verified()
        await self._tools.call(
            "sim_trade_cancel_order", {**self._account_args(), "order_id": order_id}
        )

    async def list_orders(self, since: datetime) -> list[Order]:
        self._require_verified()
        orders: list[Order] = []
        next_key = ""
        while True:
            args: dict[str, Any] = {
                **self._account_args(),
                "page_size": _ORDER_PAGE_SIZE,
                # No time_end: an order moomoo stamps slightly ahead of the local clock
                # would otherwise be missed by the lookup right after placing it.
                "time_begin": _to_micros(since),
            }
            if next_key:
                args["next_key"] = next_key
            payload = await self._tools.call("sim_trade_history_order_list", args)
            items = _items(payload, "sim_trade_history_order_list", "orders")
            orders.extend(_parse_order(item) for item in items)
            pagination: Mapping[str, Any] = payload.get("pagination") or {}
            next_key = str(pagination.get("next_key") or "")
            if not pagination.get("has_more") or not items or next_key in ("", "0"):
                break
        return [order for order in orders if order.created_at >= since]

    async def find_order(self, ref: str, since: datetime) -> Order | None:
        return next((o for o in await self.list_orders(since) if o.ref == ref), None)

    def _account_args(self) -> dict[str, Any]:
        return {"acc_id": self._account.acc_id, "market": self._account.market}

    def _require_verified(self) -> None:
        if not self._verified:
            raise AccountMismatchError("call verify_account() before using the paper account")


def _data(payload: Mapping[str, Any], tool: str) -> Mapping[str, Any]:
    data = payload.get("data")
    if not isinstance(data, Mapping):
        raise BrokerResponseError(f"{tool} reply has no data object")
    return data  # pyright: ignore[reportUnknownVariableType]


def _data_list(payload: Mapping[str, Any], tool: str) -> list[Mapping[str, Any]]:
    data = payload.get("data")
    if not isinstance(data, list):
        raise BrokerResponseError(f"{tool} reply has no data list")
    return data  # pyright: ignore[reportUnknownVariableType]


def _items(payload: Mapping[str, Any], tool: str, key: str) -> list[Mapping[str, Any]]:
    items = _data(payload, tool).get(key)
    if not isinstance(items, list):
        raise BrokerResponseError(f"{tool} reply has no {key} list")
    return items  # pyright: ignore[reportUnknownVariableType]


def _field(item: Mapping[str, Any], key: str) -> Any:
    if key not in item:
        raise BrokerResponseError(f"moomoo item lacks {key!r}; it has {sorted(item)}")
    return item[key]


def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    num = float(value)
    return num if num > 0 else None


def _from_seconds(value: Any) -> datetime:
    return datetime.fromtimestamp(int(value), UTC)


def _from_millis(value: Any) -> datetime:
    return datetime.fromtimestamp(int(value) / 1000, UTC)


def _from_micros(value: Any) -> datetime:
    return datetime.fromtimestamp(int(value) / 1_000_000, UTC)


def _to_micros(moment: datetime) -> int:
    return int(moment.timestamp() * 1_000_000)


def _whole(value: Any, key: str) -> int:
    number = float(value)
    if not number.is_integer():
        raise BrokerResponseError(f"{key}={value!r} is not a whole number of shares")
    return int(number)


def _strip_market_prefix(symbol: str) -> str:
    head, dot, tail = symbol.partition(".")
    return tail if dot and head in _MARKET_PREFIXES else symbol


def _normalise_symbol(raw_symbol: str, market: Any) -> str:
    prefix = _ORDER_MARKET_PREFIX.get(market, "US" if market is None else None)
    if prefix is None:
        raise BrokerResponseError(f"symbol {raw_symbol!r} has unknown market {market!r}")
    head, dot, _ = raw_symbol.partition(".")
    if dot and head in _MARKET_PREFIXES:
        if head != prefix:
            raise BrokerResponseError(
                f"symbol {raw_symbol!r} prefix disagrees with market {market!r}"
            )
        return raw_symbol
    return f"{prefix}.{raw_symbol}"


def _parse_quote(item: Mapping[str, Any]) -> Quote:
    return Quote(
        symbol=_field(item, "code"),
        last_price=float(_field(item, "last_price")),
        prev_close=float(_field(item, "prev_close_price")),
        open=float(_field(item, "open_price")),
        high=float(_field(item, "high_price")),
        low=float(_field(item, "low_price")),
        volume=int(_field(item, "volume")),
        ts=_from_millis(_field(item, "data_time")),
    )


def _parse_bar(item: Mapping[str, Any], interval: BarInterval) -> Bar:
    return Bar(
        symbol=_field(item, "code"),
        interval=interval,
        end=_from_millis(_field(item, "time_key")),
        open=float(_field(item, "open_price")),
        high=float(_field(item, "high_price")),
        low=float(_field(item, "low_price")),
        close=float(_field(item, "close_price")),
        volume=int(_field(item, "volume")),
    )


def _parse_order_book(
    symbol: str,
    entries: Sequence[Mapping[str, Any]],
    *,
    depth: int,
    default_ts: datetime,
) -> OrderBookSnapshot:
    bid_vols: dict[float, int] = defaultdict(int)
    ask_vols: dict[float, int] = defaultdict(int)
    latest_ms = 0
    for entry in entries:
        books = entry.get("books")
        if not isinstance(books, list):
            continue
        for raw_book in cast(list[object], books):
            if not isinstance(raw_book, Mapping):
                continue
            book = cast(Mapping[str, Any], raw_book)
            latest_ms = max(latest_ms, int(book.get("exchange_data_time_ms") or 0))
            _accumulate_levels(bid_vols, book.get("bid_list"))
            _accumulate_levels(ask_vols, book.get("ask_list"))
    bids = tuple(
        BookLevel(price=p, volume=bid_vols[p]) for p in sorted(bid_vols, reverse=True)[:depth]
    )
    asks = tuple(BookLevel(price=p, volume=ask_vols[p]) for p in sorted(ask_vols)[:depth])
    ts = _from_millis(latest_ms) if latest_ms > 0 else default_ts
    return OrderBookSnapshot(symbol=symbol, bids=bids, asks=asks, ts=ts)


def _accumulate_levels(totals: dict[float, int], raw_levels: Any) -> None:
    if not isinstance(raw_levels, list):
        return
    for raw_item in cast(list[object], raw_levels):
        if isinstance(raw_item, Mapping):
            level = cast(Mapping[str, Any], raw_item)
            price = float(level.get("price") or 0)
            volume = int(level.get("volume") or 0)
            if price > 0 and volume >= 0:
                totals[price] += volume


def _parse_news_item(item: Mapping[str, Any]) -> NewsDigestItem:
    title = strip_html(str(item.get("title") or ""), max_chars=160)
    raw_abstract = strip_html(str(item.get("abstract") or ""))
    summary = raw_abstract or strip_html(str(item.get("content") or ""))
    pub_ms = int(item.get("publish_time") or 0)
    return NewsDigestItem(
        title=title or "(untitled)",
        summary=summary,
        source=str(item.get("source") or ""),
        published_at=_from_millis(pub_ms) if pub_ms > 0 else None,
    )


def _parse_fundamentals(
    symbol: str, snap: Mapping[str, Any], consensus: Mapping[str, Any]
) -> FundamentalsDigest:
    total = int(consensus.get("total") or 0)
    rating_code = int(consensus.get("rating") or 0)
    label = _RATING_LABELS.get(rating_code)
    rating_str = f"{label} (n={total})" if label and total > 0 else None
    target = _opt_float(consensus.get("average")) if total > 0 else None
    return FundamentalsDigest(
        symbol=symbol,
        consensus_rating=rating_str,
        target_price=target,
        pe_ttm=_opt_float(snap.get("pe_ttm_ratio")),
        market_cap=_opt_float(snap.get("total_market_val")),
    )


def _parse_macro_event(item: Mapping[str, Any]) -> MacroEvent:
    ts_sec = int(item.get("event_time") or 0)
    star = item.get("star")
    return MacroEvent(
        title=str(_field(item, "event_text")),
        scheduled_at=_from_seconds(ts_sec) if ts_sec > 0 else None,
        country=str(item.get("country") or "US"),
        importance=f"{star}/3" if star is not None else "",
        actual=_opt_str(item.get("announce")),
        forecast=_opt_str(item.get("predictive")),
        previous=_opt_str(item.get("previous")),
    )


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parse_order(item: Mapping[str, Any]) -> Order:
    symbol = _normalise_symbol(str(_field(item, "symbol")), _field(item, "market"))
    side = _SIDES.get(_field(item, "side"))
    if side is None:
        raise BrokerResponseError(f"order {item.get('order_id')} has unknown side {item['side']}")
    qty = _whole(_field(item, "qty"), "qty")
    filled_qty = _whole(_field(item, "cum_qty"), "cum_qty")
    status_code = int(_field(item, "status"))
    avg_fill_price = float(_field(item, "avg_fill_price"))
    price = item.get("price")
    return Order(
        order_id=str(_field(item, "order_id")),
        symbol=symbol,
        side=side,
        qty=qty,
        limit_price=float(price) if price is not None else None,
        status=_order_status(status_code, qty, filled_qty, str(item["order_id"])),
        status_code=status_code,
        filled_qty=filled_qty,
        avg_fill_price=avg_fill_price if filled_qty > 0 else None,
        ref=str(item.get("text") or ""),
        created_at=_from_micros(_field(item, "create_time")),
        updated_at=_from_micros(_field(item, "update_time")),
    )


def _order_status(status_code: int, qty: int, filled_qty: int, order_id: str) -> OrderStatus:
    if qty > 0 and filled_qty >= qty:
        return OrderStatus.FILLED
    if status_code == _STATUS_CANCELLED:
        return OrderStatus.CANCELLED
    if filled_qty > 0:
        return OrderStatus.PARTIALLY_FILLED
    if status_code == _STATUS_SUBMITTED:
        return OrderStatus.SUBMITTED
    logger.warning("order %s has unmapped status code %s", order_id, status_code)
    return OrderStatus.UNKNOWN


def _parse_position(item: Mapping[str, Any]) -> Position:
    # No position has been observed yet (the probe ran with an empty book). These field
    # names are unverified; a mismatch raises with the real keys listed, so the first live
    # fill shows what to change.
    symbol = _normalise_symbol(str(_field(item, "symbol")), item.get("market"))
    return Position(
        symbol=symbol,
        qty=_whole(_field(item, "qty"), "qty"),
        avg_cost=float(_field(item, "cost_price")),
        market_value=float(_field(item, "market_val")),
    )
