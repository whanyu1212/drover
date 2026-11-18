"""Polls the broker and keeps the state store current (spec sections 4 and 5, milestone 2).

The hosted MCP cannot push, so ingestion polls: quotes often, the account (cash, positions,
orders) less often, and bars just after each bar boundary. Two symbol tiers are tracked in
SQLite: non-tradable market regime benchmarks (`DEFAULT_REGIME_SYMBOLS`) and the active
tradable watchlist plus any held position.

Each `tick()` returns a `TickUpdate` so Lane 0 reflexes (virtual stops, risk state machine,
order convergence) can react immediately on every poll.
"""

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from drover.broker.base import BrokerAdapter, BrokerAuthError, BrokerError
from drover.core.models import Bar, BarInterval, Fill, Quote
from drover.core.store import StateStore

logger = logging.getLogger(__name__)

DEFAULT_REGIME_SYMBOLS: frozenset[str] = frozenset(
    {
        "US.SPY",
        "US.QQQ",
        "US.IWM",
        "US.TLT",
        "US.XLK",
        "US.XLF",
        "US.XLE",
        "US.SOXX",
    }
)

_INTERVAL_LENGTH = {
    BarInterval.M1: timedelta(minutes=1),
    BarInterval.M5: timedelta(minutes=5),
    BarInterval.M15: timedelta(minutes=15),
    BarInterval.M30: timedelta(minutes=30),
    BarInterval.M60: timedelta(minutes=60),
}

_EQUITY_EVERY = timedelta(minutes=1)
# Allowance for the broker's clock running ahead of ours when reaching back to a sync.
_CLOCK_SKEW = timedelta(minutes=5)


@dataclass(frozen=True)
class IngestionConfig:
    """Polling cadence. Each MCP call costs a session (0.3 to 1 s) and rate limits are
    untested, so bars are polled per boundary rather than on the quote cadence."""

    quote_every_s: float = 5.0
    account_every_s: float = 15.0
    bar_interval: BarInterval = BarInterval.M15
    bar_delay_s: float = 5.0  # wait after a boundary so the closed bar is published
    backfill_bars: int = 52  # two sessions of 15-minute bars
    daily_backfill_bars: int = 65  # ~3 months of daily bars for 20d/60d return context
    bar_poll_count: int = 3
    order_lookback: timedelta = timedelta(days=1)


@dataclass(frozen=True)
class TickUpdate:
    """Market and account changes observed on one ingestion tick."""

    at: datetime
    quotes: tuple[Quote, ...] = ()
    closed_bars: tuple[Bar, ...] = ()
    fills: tuple[Fill, ...] = ()

    @property
    def any_data(self) -> bool:
        return bool(self.quotes or self.closed_bars or self.fills)


type OnTickHook = Callable[[TickUpdate], Awaitable[object]]


class Ingestor:
    """Owns the polling for one broker account and writes to one store."""

    def __init__(
        self,
        broker: BrokerAdapter,
        store: StateStore,
        watchlist: Collection[str],
        config: IngestionConfig = IngestionConfig(),  # frozen, so sharing the default is safe
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        *,
        regime_symbols: Collection[str] = DEFAULT_REGIME_SYMBOLS,
        account_lock: asyncio.Lock | None = None,
    ) -> None:
        if config.bar_interval not in _INTERVAL_LENGTH:
            raise ValueError(f"bar_interval must be intraday, got {config.bar_interval}")
        self._broker = broker
        self._store = store
        self._watchlist = frozenset(watchlist)
        self._regime_symbols = frozenset(regime_symbols)
        self._config = config
        self._clock = clock
        self._account_lock = account_lock
        self._next_quotes = datetime.min.replace(tzinfo=UTC)
        self._next_account = datetime.min.replace(tzinfo=UTC)
        self._next_bars = datetime.min.replace(tzinfo=UTC)
        self._pending_fills: list[Fill] = []
        self._pending_quotes: dict[str, Quote] = {}
        self._pending_bars: list[Bar] = []

    def set_watchlist(self, symbols: Collection[str]) -> None:
        self._watchlist = frozenset(symbols)

    def watchlist_symbols(self) -> list[str]:
        """The active session watchlist, without holdings."""
        return sorted(self._watchlist)

    def set_account_lock(self, lock: asyncio.Lock | None) -> None:
        """Serialize account polls with order placement and cancellation reconciliation."""
        self._account_lock = lock

    def regime_symbols(self) -> list[str]:
        """Benchmarks and sector ETFs polled for market context."""
        return sorted(self._regime_symbols)

    def tradable_symbols(self) -> list[str]:
        """The active session watchlist plus any held position (spec section 4)."""
        held = {position.symbol for position in self._store.positions()}
        return sorted(self._watchlist | held)

    def symbols(self) -> list[str]:
        """Every symbol polled for quotes and bars: regime benchmarks, watchlist and holdings."""
        held = {position.symbol for position in self._store.positions()}
        return sorted(self._regime_symbols | self._watchlist | held)

    async def rebuild(self) -> list[Fill]:
        """Load the broker's state before anything else runs.

        Raises:
            BrokerError: Any failure. The core must not start on stale state.
        """
        fills = await self.poll_account(lookback=self._config.order_lookback)
        for symbol in self.symbols():
            bars = await self._broker.get_bars(
                symbol, self._config.bar_interval, self._config.backfill_bars
            )
            await asyncio.to_thread(self._store.upsert_bars, bars, self._clock())
        await self.poll_daily_bars()
        await self.poll_quotes()
        logger.info("rebuilt state: %d symbols, %d new fills", len(self.symbols()), len(fills))
        return fills

    async def poll_daily_bars(self) -> None:
        """Backfill or refresh daily bars for all tracked symbols."""
        if self._config.daily_backfill_bars <= 0:
            return
        for symbol in self.symbols():
            daily = await self._broker.get_bars(
                symbol, BarInterval.DAY, self._config.daily_backfill_bars
            )
            await asyncio.to_thread(self._store.upsert_bars, daily, self._clock())

    async def poll_quotes(self) -> list[Quote]:
        tracked = self.symbols()
        if not tracked:
            return []
        quotes = await self._broker.get_quotes(tracked)
        await asyncio.to_thread(self._store.upsert_quotes, quotes, received_at=self._clock())
        return quotes

    async def poll_bars(self) -> list[Bar]:
        """Fetch the latest few bars per symbol; return the bars that have just closed."""
        for symbol in self.symbols():
            bars = await self._broker.get_bars(
                symbol, self._config.bar_interval, self._config.bar_poll_count
            )
            closed = await asyncio.to_thread(self._store.upsert_bars, bars, self._clock())
            self._pending_bars.extend(closed)
        closed_bars = list(self._pending_bars)
        self._pending_bars.clear()
        return closed_bars

    async def poll_account(self, lookback: timedelta = timedelta(hours=1)) -> list[Fill]:
        """Refresh cash, positions and orders; return fills not recorded before."""
        lock_ctx = (
            self._account_lock if self._account_lock is not None else contextlib.nullcontext()
        )
        async with lock_ctx:
            now = self._clock()
            since = now - lookback
            # list_orders filters on creation time, so reach back to every open order, and
            # to the last sync so that orders created during an outage are not missed.
            last_sync = await asyncio.to_thread(self._store.last_order_sync)
            oldest_open = await asyncio.to_thread(self._store.oldest_open_order_time)
            reach_back = last_sync - _CLOCK_SKEW if last_sync else None
            for bound in (oldest_open, reach_back):
                if bound is not None and bound < since:
                    since = bound
            orders = await self._broker.list_orders(since)
            positions = await self._broker.get_positions()
            cash = await self._broker.get_cash()
            fills = await asyncio.to_thread(
                self._store.publish_account,
                orders,
                positions,
                cash,
                at=self._clock(),
                equity_every=_EQUITY_EVERY,
            )
            for fill in fills:
                logger.info(
                    "fill: %s %s %s @ %s (%s)",
                    fill.side,
                    fill.qty,
                    fill.symbol,
                    fill.price,
                    fill.ref,
                )
            return fills

    async def tick(self) -> TickUpdate:
        """Run every poll that is due now and return what arrived.

        Updates persisted before a later poll fails stay buffered until a `tick()` finishes
        or `run()` flushes them to `on_tick`, so once-only events (fills, closed bars) are
        never dropped by transient broker errors.
        """
        now = self._clock()
        if now >= self._next_account:
            self._pending_fills.extend(await self.poll_account())
            self._next_account = now + timedelta(seconds=self._config.account_every_s)
        if now >= self._next_quotes:
            for quote in await self.poll_quotes():
                self._pending_quotes[quote.symbol] = quote
            self._next_quotes = now + timedelta(seconds=self._config.quote_every_s)
        if now >= self._next_bars:
            self._pending_bars.extend(await self.poll_bars())
            self._next_bars = self._next_bar_poll(now)
        return self._drain_pending(now)

    async def run(self, stop: asyncio.Event, *, on_tick: OnTickHook | None = None) -> None:
        """Poll until `stop` is set. Broker hiccups are logged and retried next tick.

        Raises:
            BrokerAuthError: The login is gone; retrying cannot fix that.
        """
        while not stop.is_set():
            try:
                update = await self.tick()
            except BrokerAuthError:
                await self._flush_pending(on_tick)
                logger.exception("broker login lost; stopping ingestion")
                raise
            except BrokerError:
                logger.exception("poll failed; retrying on the next tick")
                # Tick even with nothing new: Lane 0 is what notices that quotes have gone
                # stale and alerts on exits and stops it can no longer price or check.
                if on_tick is not None:
                    await on_tick(self._drain_pending(self._clock()))
            else:
                if on_tick is not None and update.any_data:
                    await on_tick(update)
            due = min(self._next_quotes, self._next_account, self._next_bars)
            wait_s = max((due - self._clock()).total_seconds(), 0.5)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=wait_s)

    def _drain_pending(self, at: datetime) -> TickUpdate:
        quotes = tuple(self._pending_quotes[s] for s in sorted(self._pending_quotes))
        closed_bars = tuple(self._pending_bars)
        fills = tuple(self._pending_fills)
        self._pending_quotes.clear()
        self._pending_bars.clear()
        self._pending_fills.clear()
        return TickUpdate(at=at, quotes=quotes, closed_bars=closed_bars, fills=fills)

    async def _flush_pending(self, on_tick: OnTickHook | None) -> None:
        update = self._drain_pending(self._clock())
        if on_tick is not None and update.any_data:
            await on_tick(update)

    def _next_bar_poll(self, now: datetime) -> datetime:
        length = _INTERVAL_LENGTH[self._config.bar_interval]
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        boundary = epoch + ((now - epoch) // length + 1) * length
        return boundary + timedelta(seconds=self._config.bar_delay_s)
