"""Deterministic intraday market trigger detector (spec section 5).

Detects `PRICE_BREAK`, `VOL_SPIKE`, `BAR_CLOSE` and `NEWS` on tradable symbols (active
watchlist plus holdings), writing `PendingTrigger`s to `StateStore` for Lane 2 coalescing.
Regime-only benchmark symbols are excluded so market-context ticks never wake the LLM alone.
"""

import asyncio
import logging
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from drover.broker.base import BrokerAdapter, BrokerAuthError, BrokerError
from drover.core.models import (
    Bar,
    BarInterval,
    NewsDigestItem,
    PendingTrigger,
    Quote,
    SymbolPlan,
    TriggerType,
    WatchlistEntry,
)
from drover.core.store import StateStore

logger = logging.getLogger(__name__)

_LevelSide = Literal["below", "above", "disarmed_up", "disarmed_down", "unanchored"]
_SourceKey = tuple[Literal["plan", "watchlist"], int, tuple[float, ...]]


@dataclass(frozen=True)
class TriggerConfig:
    """Thresholds, hysteresis and cooldown parameters for intraday triggers."""

    cooldown_s: float = 45.0
    watch_hysteresis_pct: float = 0.002
    vol_spike_mult: float = 2.5
    range_spike_mult: float = 2.5
    vol_baseline_bars: int = 20
    min_baseline_bars: int = 5
    bar_deadband_change_pct: float = 0.003
    bar_deadband_range_pct: float = 0.005
    news_poll_every_s: float = 180.0


DEFAULT_TRIGGER_CONFIG = TriggerConfig()


class TriggerDetector:
    """Evaluates quotes, closed bars and news into persisted `PendingTrigger` rows."""

    def __init__(
        self,
        store: StateStore,
        broker: BrokerAdapter,
        config: TriggerConfig = DEFAULT_TRIGGER_CONFIG,
    ) -> None:
        self._store = store
        self._broker = broker
        self._config = config
        self._source_keys: dict[str, _SourceKey | None] = {}
        self._level_states: dict[str, dict[float, _LevelSide]] = {}
        self._last_prices: dict[str, float] = {}
        self._last_price_break_at: dict[str, datetime] = {}
        self._last_vol_spike_at: dict[str, datetime] = {}
        self._seen_bars: set[tuple[str, BarInterval, datetime]] = set()
        self._seen_news: dict[str, set[tuple[str, str]]] = {}
        self._next_news_poll: datetime | None = None

    async def prime_quotes(
        self, quotes: Sequence[Quote], tradable_symbols: Collection[str]
    ) -> None:
        """Anchor initial watch-level sides from startup quotes without emitting breaks."""
        if not quotes:
            return
        tradable = frozenset(tradable_symbols)
        watchlist_by_sym = {
            entry.symbol: entry for entry in await asyncio.to_thread(self._store.watchlist)
        }
        for quote in quotes:
            if quote.symbol not in tradable:
                continue
            plan = await asyncio.to_thread(self._store.plan, quote.symbol)
            source_key, levels = _watch_source(quote.symbol, plan, watchlist_by_sym)
            if (
                quote.symbol in self._level_states
                and self._source_keys.get(quote.symbol) == source_key
            ):
                continue
            self._source_keys[quote.symbol] = source_key
            self._level_states[quote.symbol] = {
                level: _anchor_side(quote.last_price, level) for level in levels
            }
            self._last_prices[quote.symbol] = quote.last_price

    async def on_quotes(
        self,
        quotes: Sequence[Quote],
        tradable_symbols: Collection[str],
        *,
        at: datetime,
    ) -> list[PendingTrigger]:
        """Detect `PRICE_BREAK` crossings across active `SymbolPlan` or watchlist levels."""
        if not quotes:
            return []
        tradable = frozenset(tradable_symbols)
        watchlist_by_sym = {
            entry.symbol: entry for entry in await asyncio.to_thread(self._store.watchlist)
        }
        emitted: list[PendingTrigger] = []
        for quote in quotes:
            if quote.symbol not in tradable:
                continue
            plan = await asyncio.to_thread(self._store.plan, quote.symbol)
            source_key, levels = _watch_source(quote.symbol, plan, watchlist_by_sym)

            if self._source_keys.get(quote.symbol) != source_key:
                self._source_keys[quote.symbol] = source_key
                self._level_states[quote.symbol] = {}

            if levels:
                emitted.extend(await self._check_symbol_levels(quote, levels, at=at))
            self._last_prices[quote.symbol] = quote.last_price
        return emitted

    async def _check_symbol_levels(
        self,
        quote: Quote,
        levels: tuple[float, ...],
        *,
        at: datetime,
    ) -> list[PendingTrigger]:
        states = self._level_states.setdefault(quote.symbol, {})
        anchor_price = self._last_prices.get(quote.symbol, quote.last_price)
        triggers: list[PendingTrigger] = []

        for level in levels:
            state = states.get(level)
            if state is None:
                state = _anchor_side(anchor_price, level)
                states[level] = state
            elif state == "unanchored":
                state = _anchor_side(quote.last_price, level)
                states[level] = state
                continue

            state = _rearm_if_reset(
                state, level, quote.last_price, self._config.watch_hysteresis_pct
            )
            states[level] = state

            direction = _crossed_direction(state, level, quote.last_price)
            if direction is None:
                continue
            if not self._cooldown_elapsed(self._last_price_break_at.get(quote.symbol), at):
                continue

            self._last_price_break_at[quote.symbol] = at
            states[level] = "disarmed_up" if direction == "up" else "disarmed_down"
            persisted = await asyncio.to_thread(
                self._store.add_trigger,
                PendingTrigger(
                    type=TriggerType.PRICE_BREAK,
                    symbol=quote.symbol,
                    ts=at,
                    details={
                        "level": level,
                        "direction": direction,
                        "price": quote.last_price,
                    },
                ),
            )
            triggers.append(persisted)
        return triggers

    async def on_closed_bars(
        self,
        closed_bars: Sequence[Bar],
        tradable_symbols: Collection[str],
        *,
        at: datetime,
    ) -> list[PendingTrigger]:
        """Detect `VOL_SPIKE` and non-quiet `BAR_CLOSE` triggers on newly closed bars."""
        if not closed_bars:
            return []
        tradable = frozenset(tradable_symbols)
        emitted: list[PendingTrigger] = []
        for bar in closed_bars:
            if bar.symbol not in tradable:
                continue
            bar_key = (bar.symbol, bar.interval, bar.end)
            if bar_key in self._seen_bars:
                continue
            self._seen_bars.add(bar_key)

            history = await asyncio.to_thread(
                self._store.bars,
                bar.symbol,
                bar.interval,
                self._config.vol_baseline_bars + 5,
            )
            prior = [b for b in history if b.end < bar.end][-self._config.vol_baseline_bars :]
            spike = await self._maybe_vol_spike(bar, prior, at=at)
            if spike is not None:
                emitted.append(spike)
            bar_close = await self._maybe_bar_close(bar, at=at)
            if bar_close is not None:
                emitted.append(bar_close)
        return emitted

    async def _maybe_vol_spike(
        self, bar: Bar, prior: Sequence[Bar], *, at: datetime
    ) -> PendingTrigger | None:
        if len(prior) < self._config.min_baseline_bars:
            return None
        if not self._cooldown_elapsed(self._last_vol_spike_at.get(bar.symbol), at):
            return None
        mean_vol = sum(b.volume for b in prior) / len(prior)
        mean_range = sum(b.high - b.low for b in prior) / len(prior)
        rvol = bar.volume / mean_vol if mean_vol > 0 else 0.0
        rrange = (bar.high - bar.low) / mean_range if mean_range > 0 else 0.0
        if rvol < self._config.vol_spike_mult and rrange < self._config.range_spike_mult:
            return None
        self._last_vol_spike_at[bar.symbol] = at
        return await asyncio.to_thread(
            self._store.add_trigger,
            PendingTrigger(
                type=TriggerType.VOL_SPIKE,
                symbol=bar.symbol,
                ts=at,
                details={
                    "rvol": round(rvol, 2),
                    "range_mult": round(rrange, 2),
                    "bar_end": bar.end.isoformat(),
                },
            ),
        )

    async def _maybe_bar_close(self, bar: Bar, *, at: datetime) -> PendingTrigger | None:
        if bar.open <= 0:
            return None
        change_pct = abs(bar.close - bar.open) / bar.open
        range_pct = (bar.high - bar.low) / bar.open
        if (
            change_pct < self._config.bar_deadband_change_pct
            and range_pct < self._config.bar_deadband_range_pct
        ):
            return None
        return await asyncio.to_thread(
            self._store.add_trigger,
            PendingTrigger(
                type=TriggerType.BAR_CLOSE,
                symbol=bar.symbol,
                ts=at,
                details={
                    "close": bar.close,
                    "change_pct": round(change_pct * 100, 2),
                    "volume": bar.volume,
                },
            ),
        )

    async def prime_news(self, tradable_symbols: Collection[str], *, at: datetime) -> None:
        """Record existing headlines at startup so stale items do not fire `NEWS` triggers."""
        for symbol in sorted(set(tradable_symbols)):
            await self._poll_symbol_news(symbol, at=at, emit=False)
        if self._next_news_poll is None:
            self._next_news_poll = at + timedelta(seconds=self._config.news_poll_every_s)

    async def poll_news(
        self,
        tradable_symbols: Collection[str],
        *,
        at: datetime,
        force: bool = False,
    ) -> list[PendingTrigger]:
        """Poll headlines for tradable symbols when due and emit `NEWS` for unseen items."""
        if not force and self._next_news_poll is not None and at < self._next_news_poll:
            return []
        self._next_news_poll = at + timedelta(seconds=self._config.news_poll_every_s)
        emitted: list[PendingTrigger] = []
        for symbol in sorted(set(tradable_symbols)):
            already_primed = symbol in self._seen_news
            trigger = await self._poll_symbol_news(symbol, at=at, emit=already_primed)
            if trigger is not None:
                emitted.append(trigger)
        return emitted

    async def _poll_symbol_news(
        self, symbol: str, *, at: datetime, emit: bool
    ) -> PendingTrigger | None:
        try:
            items = await self._broker.get_news(symbol, limit=5)
        except BrokerAuthError:
            raise
        except BrokerError as err:
            logger.warning("news poll failed for %s: %s", symbol, err)
            return None
        seen = self._seen_news.setdefault(symbol, set())
        new_items: list[NewsDigestItem] = []
        for item in items:
            key = (item.title, item.published_at.isoformat() if item.published_at else "")
            if key not in seen:
                seen.add(key)
                new_items.append(item)
        if not emit or not new_items:
            return None
        newest = new_items[0]
        return await asyncio.to_thread(
            self._store.add_trigger,
            PendingTrigger(
                type=TriggerType.NEWS,
                symbol=symbol,
                ts=at,
                details={
                    "count": len(new_items),
                    "headline": newest.title,
                    "source": newest.source,
                },
            ),
        )

    def _cooldown_elapsed(self, last_ts: datetime | None, at: datetime) -> bool:
        if last_ts is None:
            return True
        return at - last_ts >= timedelta(seconds=self._config.cooldown_s)


def _watch_source(
    symbol: str,
    plan: SymbolPlan | None,
    watchlist_by_sym: dict[str, WatchlistEntry],
) -> tuple[_SourceKey | None, tuple[float, ...]]:
    if plan is not None:
        return ("plan", plan.plan_id, plan.watch_levels), plan.watch_levels
    if (entry := watchlist_by_sym.get(symbol)) is not None:
        return ("watchlist", 0, entry.watch_levels), entry.watch_levels
    return None, ()


def _anchor_side(price: float, level: float) -> _LevelSide:
    if price < level:
        return "below"
    if price > level:
        return "above"
    return "unanchored"


def _rearm_if_reset(
    state: _LevelSide, level: float, last_price: float, hysteresis_pct: float
) -> _LevelSide:
    if state == "disarmed_up" and last_price <= level * (1.0 - hysteresis_pct):
        return "below"
    if state == "disarmed_down" and last_price >= level * (1.0 + hysteresis_pct):
        return "above"
    return state


def _crossed_direction(
    state: _LevelSide, level: float, last_price: float
) -> Literal["up", "down"] | None:
    if state == "below" and last_price >= level:
        return "up"
    if state == "above" and last_price <= level:
        return "down"
    return None
