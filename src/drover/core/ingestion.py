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
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from time import monotonic

from drover.broker.base import BrokerAdapter, BrokerAuthError, BrokerError
from drover.core import market_calendar
from drover.core.market_calendar import NEW_YORK
from drover.core.models import Bar, BarInterval, Fill, Quote
from drover.core.store import StateStore
from drover.core.threading import finish_in_thread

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
_BAR_RETRY_DELAY = timedelta(seconds=15)
_MIN_POLL_RETRY_S = 1.0
_MAX_POLL_WAIT_S = 0.5
_ZERO_INTERVAL_YIELD_S = 0.05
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
    poll_failed: bool = False

    @property
    def any_data(self) -> bool:
        return bool(self.quotes or self.closed_bars or self.fills)


type OnTickHook = Callable[[TickUpdate], Awaitable[object]]


def daily_bars_fresh(
    daily_bars: Sequence[Bar],
    *,
    at: datetime,
    last_received_at: datetime | None = None,
) -> bool:
    """Whether cached daily bars cover through the latest completed NYSE session."""
    if not daily_bars:
        return False
    latest_date = daily_bars[-1].end.astimezone(NEW_YORK).date()
    completed = market_calendar.latest_completed_session(at)
    if latest_date < completed:
        return False
    if latest_date == completed and last_received_at is not None:
        session = market_calendar.session_for(completed)
        if session is not None and last_received_at < session.close:
            return False
    return True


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

    def _held_symbols(self) -> set[str]:
        return {position.symbol for position in self._store.positions() if position.qty != 0}

    def tradable_symbols(self) -> list[str]:
        """The active session watchlist plus any held position (spec section 4)."""
        return sorted(self._watchlist | self._held_symbols())

    def symbols(self) -> list[str]:
        """Every symbol polled for quotes and bars: regime benchmarks, watchlist and holdings."""
        return sorted(self._regime_symbols | self._watchlist | self._held_symbols())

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
        await self.poll_daily_bars(skip_fresh=True)
        await self.poll_quotes()
        logger.info("rebuilt state: %d symbols, %d new fills", len(self.symbols()), len(fills))
        return fills

    def _cached_daily_bars_ready(self, symbol: str, *, at: datetime) -> bool:
        cached = self._store.bars(symbol, BarInterval.DAY, self._config.daily_backfill_bars)
        if len(cached) < self._config.daily_backfill_bars:
            return False
        received_at = self._store.latest_bar_received_at(symbol, BarInterval.DAY, cached[-1].end)
        return daily_bars_fresh(cached, at=at, last_received_at=received_at)

    async def poll_daily_bars(self, *, skip_fresh: bool = False) -> None:
        """Backfill or refresh daily bars for all tracked symbols."""
        if self._config.daily_backfill_bars <= 0:
            return
        for symbol in self.symbols():
            if skip_fresh and await asyncio.to_thread(
                self._cached_daily_bars_ready, symbol, at=self._clock()
            ):
                continue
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
            await self.receive_bars(bars, at=self._clock())
        closed_bars = list(self._pending_bars)
        self._pending_bars.clear()
        return closed_bars

    async def receive_bars(self, bars: Sequence[Bar], *, at: datetime) -> None:
        """Store an observed batch and queue closes for the configured intraday interval."""
        closed = await asyncio.to_thread(self._store.upsert_bars, bars, at)
        self._pending_bars.extend(
            bar for bar in closed if bar.interval is self._config.bar_interval
        )

    async def poll_account(self, lookback: timedelta = timedelta(hours=1)) -> list[Fill]:
        """Refresh cash, positions and orders; return fills not recorded before."""
        lock_ctx = (
            self._account_lock if self._account_lock is not None else contextlib.nullcontext()
        )
        async with lock_ctx:
            started = monotonic()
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
            received_at = self._clock()
            fills = await finish_in_thread(
                partial(
                    self._store.publish_account,
                    orders,
                    positions,
                    cash,
                    at=received_at,
                    equity_every=_EQUITY_EVERY,
                ),
                required=False,
            )
            logger.info(
                "account_refresh received_at=%s duration_ms=%.3f",
                received_at.isoformat(),
                (monotonic() - started) * 1_000,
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
        """Try each due poll; return partial updates even when a recoverable broker call fails."""
        now = self._clock()
        failed = False
        if now >= self._next_account:
            fills = await self._try_poll("account", self.poll_account)
            if fills is None:
                failed = True
                self._next_account = self._retry_at(self._config.account_every_s)
            else:
                self._pending_fills.extend(fills)
                self._next_account = now + timedelta(seconds=self._config.account_every_s)
        if now >= self._next_quotes:
            quotes = await self._try_poll("quotes", self.poll_quotes)
            if quotes is None:
                failed = True
                self._next_quotes = self._retry_at(self._config.quote_every_s)
            else:
                self._pending_quotes.update((quote.symbol, quote) for quote in quotes)
                self._next_quotes = now + timedelta(seconds=self._config.quote_every_s)
        if now >= self._next_bars:
            bars = await self._try_poll("bars", self.poll_bars)
            if bars is None:
                failed = True
                self._next_bars = self._clock() + _BAR_RETRY_DELAY
            else:
                self._pending_bars.extend(bars)
                self._next_bars = self._next_bar_poll(now)
        return self._drain_pending(self._clock() if failed else now, poll_failed=failed)

    async def _try_poll[T](
        self, name: str, poll: Callable[[], Awaitable[list[T]]]
    ) -> list[T] | None:
        try:
            return await poll()
        except BrokerAuthError:
            raise
        except BrokerError:
            logger.warning("%s poll failed; delaying retry", name, exc_info=True)
            return None

    def _retry_at(self, interval_s: float) -> datetime:
        # Count from completion, not the tick start: a slow failure must not retry immediately.
        return self._clock() + timedelta(seconds=max(interval_s, _MIN_POLL_RETRY_S))

    async def run(self, stop: asyncio.Event, *, on_tick: OnTickHook | None = None) -> None:
        """Poll account, quotes, and bars independently until `stop` is set.

        Quote polling stays fresh during slow account refreshes and bar retries so stale-quote
        gaps do not build up; Lane 0 runs unimpeded during bar retries and account retry backoffs.
        Updates are coalesced and delivered serially to `on_tick`.

        Raises:
            BrokerAuthError: The login is gone; retrying cannot fix that.
        """
        dirty = asyncio.Event()
        delivery_stop = asyncio.Event()
        poller_stop = asyncio.Event()
        poll_failed = False
        poller_auth_error: BrokerAuthError | None = None

        async def wait_until(due: datetime) -> bool:
            while not stop.is_set() and not poller_stop.is_set():
                wait_s = (due - self._clock()).total_seconds()
                if wait_s <= 0:
                    await asyncio.sleep(0)
                    return not stop.is_set() and not poller_stop.is_set()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=min(wait_s, _MAX_POLL_WAIT_S))
            return False

        async def account_loop() -> None:
            nonlocal poll_failed
            while await wait_until(self._next_account):
                now = self._clock()
                fills = await self._try_poll("account", self.poll_account)
                if fills is None:
                    self._next_account = self._retry_at(self._config.account_every_s)
                    if on_tick is not None:
                        poll_failed = True
                        dirty.set()
                else:
                    self._next_account = now + timedelta(seconds=self._config.account_every_s)
                    if on_tick is not None and fills:
                        self._pending_fills.extend(fills)
                        dirty.set()
                    if self._config.account_every_s <= 0:
                        await asyncio.sleep(_ZERO_INTERVAL_YIELD_S)

        async def quote_loop() -> None:
            nonlocal poll_failed
            while await wait_until(self._next_quotes):
                now = self._clock()
                quotes = await self._try_poll("quotes", self.poll_quotes)
                if quotes is None:
                    self._next_quotes = self._retry_at(self._config.quote_every_s)
                    if on_tick is not None:
                        poll_failed = True
                        dirty.set()
                else:
                    self._next_quotes = now + timedelta(seconds=self._config.quote_every_s)
                    if on_tick is not None and quotes:
                        self._pending_quotes.update((quote.symbol, quote) for quote in quotes)
                        dirty.set()
                    if self._config.quote_every_s <= 0:
                        await asyncio.sleep(_ZERO_INTERVAL_YIELD_S)

        async def bar_loop() -> None:
            nonlocal poll_failed
            while await wait_until(self._next_bars):
                now = self._clock()
                bars = await self._try_poll("bars", self.poll_bars)
                if bars is None:
                    self._next_bars = self._clock() + _BAR_RETRY_DELAY
                    if on_tick is not None:
                        poll_failed = True
                        dirty.set()
                    else:
                        self._pending_bars.clear()
                else:
                    self._next_bars = self._next_bar_poll(now)
                    if on_tick is not None and bars:
                        self._pending_bars.extend(bars)
                        dirty.set()

        async def delivery_loop(hook: OnTickHook) -> None:
            nonlocal poll_failed
            try:
                while not stop.is_set() and not delivery_stop.is_set():
                    await dirty.wait()
                    dirty.clear()
                    if stop.is_set() or delivery_stop.is_set():
                        break
                    failed = poll_failed
                    poll_failed = False
                    update = self._drain_pending(self._clock(), poll_failed=failed)
                    if update.any_data or update.poll_failed:
                        await hook(update)
            finally:
                poller_stop.set()

        delivery_task = asyncio.create_task(delivery_loop(on_tick)) if on_tick is not None else None
        try:
            try:
                async with asyncio.TaskGroup() as tg:
                    pollers = [
                        tg.create_task(account_loop()),
                        tg.create_task(quote_loop()),
                        tg.create_task(bar_loop()),
                    ]
                    stop_waiter = asyncio.create_task(stop.wait())
                    poller_stop_waiter = asyncio.create_task(poller_stop.wait())
                    try:
                        await asyncio.wait(
                            (stop_waiter, poller_stop_waiter),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        stop_waiter.cancel()
                        poller_stop_waiter.cancel()
                        await asyncio.gather(
                            stop_waiter, poller_stop_waiter, return_exceptions=True
                        )
                    for task in pollers:
                        task.cancel()
            except* BrokerAuthError as err_group:
                err: BrokerAuthError | BaseExceptionGroup[BrokerAuthError] = err_group.exceptions[0]
                while isinstance(err, BaseExceptionGroup):
                    err = err.exceptions[0]
                poller_auth_error = err

            if delivery_task is not None:
                delivery_stop.set()
                dirty.set()
                await delivery_task
            await self._flush_pending(on_tick)
            if poller_auth_error is not None:
                logger.exception(
                    "broker login lost; stopping ingestion", exc_info=poller_auth_error
                )
                raise poller_auth_error from poller_auth_error.__cause__
        finally:
            if delivery_task is not None and not delivery_task.done():
                delivery_task.cancel()
                with contextlib.suppress(BaseException):
                    await delivery_task

    def _drain_pending(self, at: datetime, *, poll_failed: bool = False) -> TickUpdate:
        quotes = tuple(self._pending_quotes[s] for s in sorted(self._pending_quotes))
        closed_bars = tuple(self._pending_bars)
        fills = tuple(self._pending_fills)
        self._pending_quotes.clear()
        self._pending_bars.clear()
        self._pending_fills.clear()
        return TickUpdate(
            at=at, quotes=quotes, closed_bars=closed_bars, fills=fills, poll_failed=poll_failed
        )

    async def _flush_pending(self, on_tick: OnTickHook | None) -> None:
        update = self._drain_pending(self._clock())
        if on_tick is not None and update.any_data:
            await on_tick(update)

    def _next_bar_poll(self, now: datetime) -> datetime:
        length = _INTERVAL_LENGTH[self._config.bar_interval]
        epoch = datetime(1970, 1, 1, tzinfo=UTC)
        publication_origin = epoch + timedelta(seconds=self._config.bar_delay_s)
        return publication_origin + ((now - publication_origin) // length + 1) * length
