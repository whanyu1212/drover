import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from drover.broker.base import BrokerAuthError, BrokerTransportError
from drover.broker.fake import FakeBroker
from drover.core.ingestion import DEFAULT_REGIME_SYMBOLS, IngestionConfig, Ingestor, TickUpdate
from drover.core.models import (
    Bar,
    BarInterval,
    CashBalance,
    Order,
    OrderRequest,
    OrderSide,
    Position,
    Quote,
)
from drover.core.store import StateStore

T0 = datetime(2026, 11, 16, 15, 7, 10, tzinfo=UTC)


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class CountingBroker(FakeBroker):
    def __init__(self, clock: Clock) -> None:
        super().__init__(clock=clock)
        self.bar_calls = 0
        self.quote_calls = 0
        self.order_calls = 0

    async def get_bars(self, symbol: str, interval: BarInterval, count: int) -> list[Bar]:
        self.bar_calls += 1
        return await super().get_bars(symbol, interval, count)

    async def get_quotes(self, symbols: Sequence[str]) -> list[Quote]:
        self.quote_calls += 1
        return await super().get_quotes(symbols)

    async def list_orders(self, since: datetime) -> list[Order]:
        self.order_calls += 1
        return await super().list_orders(since)


def _quote(symbol: str, price: float = 100.0) -> Quote:
    return Quote(
        symbol=symbol,
        last_price=price,
        prev_close=99.0,
        open=99.5,
        high=101.0,
        low=99.0,
        volume=1000,
        ts=T0,
    )


def _bars(symbol: str, ends: Sequence[datetime]) -> list[Bar]:
    return [
        Bar(
            symbol=symbol,
            interval=BarInterval.M15,
            end=end,
            open=100,
            high=101,
            low=99,
            close=100,
            volume=1000,
        )
        for end in ends
    ]


def _buy(symbol: str, qty: int, ref: str) -> OrderRequest:
    return OrderRequest(symbol=symbol, side=OrderSide.BUY, qty=qty, limit_price=100.0, ref=ref)


@pytest.fixture
def clock() -> Clock:
    return Clock(T0)


@pytest.fixture
def broker(clock: Clock) -> CountingBroker:
    broker = CountingBroker(clock)
    for symbol in ("US.AAPL", "US.SPY"):
        broker.set_quote(_quote(symbol))
    return broker


@pytest.fixture
def store(tmp_path: Path) -> StateStore:
    return StateStore(tmp_path / "drover.db")


def _ingestor(broker: FakeBroker, store: StateStore, clock: Clock) -> Ingestor:
    return Ingestor(broker, store, ["US.AAPL"], clock=clock, regime_symbols=())


async def test_daily_receipt_updates_context(
    broker: CountingBroker, store: StateStore, clock: Clock
) -> None:
    ingestor = _ingestor(broker, store, clock)
    [bar] = _bars("US.AAPL", [T0 - timedelta(days=1)])
    prior = Bar.model_validate({**bar.model_dump(), "interval": BarInterval.DAY})
    correction = prior.model_copy(update={"close": 100.5})
    store.upsert_bars([prior], T0 - timedelta(seconds=1))

    await ingestor.receive_bars([correction], at=T0)

    assert store.bars("US.AAPL", BarInterval.DAY, 1) == [correction]
    assert (await ingestor.tick()).closed_bars == ()


async def test_rebuild_tracks_held_symbols(
    broker: CountingBroker, store: StateStore, clock: Clock
) -> None:
    """A holding outside the watchlist and regime tier is still tracked and tradable."""
    order_id = await broker.place_limit_order(_buy("US.SPY", 2, "plan-0:1"))
    broker.fill(order_id, 2, 750.0)
    broker.set_bars("US.SPY", BarInterval.M15, _bars("US.SPY", [T0 - timedelta(minutes=7)]))

    ingestor = _ingestor(broker, store, clock)
    await ingestor.rebuild()

    assert [p.symbol for p in store.positions()] == ["US.SPY"]
    assert ingestor.tradable_symbols() == ["US.AAPL", "US.SPY"]
    assert len(store.bars("US.SPY", BarInterval.M15, 10)) == 1
    assert store.quote("US.SPY") is not None
    assert store.cash() is not None


async def test_rebuild_backfills_daily_bars_when_enabled(
    broker: CountingBroker, tmp_path: Path, clock: Clock
) -> None:
    daily = [
        Bar(
            symbol="US.AAPL",
            interval=BarInterval.DAY,
            end=T0 - timedelta(days=65 - i),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0 + i,
            volume=500_000,
        )
        for i in range(65)
    ]
    broker.set_bars("US.AAPL", BarInterval.DAY, daily)
    broker.set_bars("US.AAPL", BarInterval.M15, _bars("US.AAPL", [T0 - timedelta(minutes=7)]))

    default_store = StateStore(tmp_path / "with_daily.db")
    await _ingestor(broker, default_store, clock).rebuild()
    assert len(default_store.bars("US.AAPL", BarInterval.M15, 10)) == 1
    assert len(default_store.bars("US.AAPL", BarInterval.DAY, 100)) == 65
    default_store.close()

    no_daily_store = StateStore(tmp_path / "no_daily.db")
    ingestor = Ingestor(
        broker,
        no_daily_store,
        ["US.AAPL"],
        IngestionConfig(daily_backfill_bars=0),
        clock=clock,
        regime_symbols=(),
    )
    await ingestor.rebuild()
    assert len(no_daily_store.bars("US.AAPL", BarInterval.M15, 10)) == 1
    assert no_daily_store.bars("US.AAPL", BarInterval.DAY, 10) == []
    no_daily_store.close()


def _daily_bars(symbol: str, count: int, end_dt: datetime, *, close: float = 100.0) -> list[Bar]:
    return [
        Bar(
            symbol=symbol,
            interval=BarInterval.DAY,
            end=end_dt - timedelta(days=count - 1 - i),
            open=100.0,
            high=101.0,
            low=99.0,
            close=close,
            volume=500_000,
        )
        for i in range(count)
    ]


async def test_rebuild_skips_fresh_daily_bars_and_refreshes_stale_or_partial(
    broker: CountingBroker, store: StateStore, clock: Clock
) -> None:
    # T0 is Monday 2026-11-16 10:07 ET; latest completed session is Friday 2026-11-13.
    fri_end = datetime(2026, 11, 13, 21, 0, tzinfo=UTC)
    cached_aapl = _daily_bars("US.AAPL", 5, fri_end, close=100.0)
    fresh_aapl = _daily_bars("US.AAPL", 5, fri_end, close=102.0)
    store.upsert_bars(cached_aapl, T0 - timedelta(minutes=5))
    broker.set_bars("US.AAPL", BarInterval.M15, _bars("US.AAPL", [T0 - timedelta(minutes=7)]))
    broker.set_bars("US.AAPL", BarInterval.DAY, fresh_aapl)

    # Hold US.SPY with only partial daily history (2 < 5): rebuild fetches DAY for SPY only.
    order_id = await broker.place_limit_order(_buy("US.SPY", 1, "plan-1:1"))
    broker.fill(order_id, 1, 500.0)
    partial_spy = _daily_bars("US.SPY", 2, fri_end, close=500.0)
    full_spy = _daily_bars("US.SPY", 5, fri_end, close=505.0)
    store.upsert_bars(partial_spy, T0 - timedelta(minutes=5))
    broker.set_bars("US.SPY", BarInterval.M15, _bars("US.SPY", [T0 - timedelta(minutes=7)]))
    broker.set_bars("US.SPY", BarInterval.DAY, full_spy)

    ingestor = Ingestor(
        broker,
        store,
        ["US.AAPL"],
        IngestionConfig(daily_backfill_bars=5),
        clock=clock,
        regime_symbols=(),
    )
    await ingestor.rebuild()

    # 2 M15 calls (AAPL, SPY) + 1 DAY call (SPY partial), skipping fresh AAPL DAY.
    assert broker.bar_calls == 3
    assert store.bars("US.AAPL", BarInterval.DAY, 10) == cached_aapl
    assert store.bars("US.SPY", BarInterval.DAY, 10) == full_spy

    # Explicit poll_daily_bars (e.g. session_close) refreshes even fresh symbols.
    await ingestor.poll_daily_bars()

    assert broker.bar_calls == 5
    assert store.bars("US.AAPL", BarInterval.DAY, 10) == fresh_aapl


async def test_rebuild_refreshes_mid_session_forming_daily_bar_after_close(
    broker: CountingBroker, store: StateStore, clock: Clock
) -> None:
    # Simulate a daily bar stamped at 00:00 ET of Mon 2026-11-16 cached during market hours.
    mon_midnight_et = datetime(2026, 11, 16, 5, 0, tzinfo=UTC)
    forming = _daily_bars("US.AAPL", 5, mon_midnight_et, close=101.0)
    finalized = _daily_bars("US.AAPL", 5, mon_midnight_et, close=105.0)
    store.upsert_bars(forming, T0)  # received at 10:07 ET (< 16:00 ET close)
    broker.set_bars("US.AAPL", BarInterval.M15, _bars("US.AAPL", [T0]))
    broker.set_bars("US.AAPL", BarInterval.DAY, finalized)

    # Restart after Monday close (16:05 ET): cached bar predates close, so rebuild refreshes it.
    clock.now = datetime(2026, 11, 16, 21, 5, tzinfo=UTC)
    ingestor = Ingestor(
        broker,
        store,
        ["US.AAPL"],
        IngestionConfig(daily_backfill_bars=5),
        clock=clock,
        regime_symbols=(),
    )
    await ingestor.rebuild()

    assert broker.bar_calls == 2
    assert store.bars("US.AAPL", BarInterval.DAY, 10) == finalized


async def test_regime_polled_not_tradable(
    broker: CountingBroker, store: StateStore, clock: Clock
) -> None:
    ingestor = Ingestor(broker, store, ["US.AAPL"], clock=clock)

    await ingestor.poll_quotes()

    assert set(DEFAULT_REGIME_SYMBOLS).issubset(ingestor.symbols())
    assert ingestor.tradable_symbols() == ["US.AAPL"]
    assert store.quote("US.SPY") is not None


async def test_closed_zero_position_not_tradable_or_polled(
    broker: CountingBroker, store: StateStore, clock: Clock
) -> None:
    """Off-watchlist qty=0 rows are neither tradable nor polled; held and watchlist ones stay."""
    store.publish_account(
        orders=[],
        positions=[
            Position(symbol="US.AAPL", qty=0, avg_cost=0.0, market_value=0.0),
            Position(symbol="US.NVDA", qty=5, avg_cost=100.0, market_value=500.0),
            Position(symbol="US.PDD", qty=0, avg_cost=0.0, market_value=0.0),
        ],
        cash=CashBalance(
            cash=9_500.0, buying_power=9_500.0, total_assets=10_000.0, market_value=500.0
        ),
        at=T0,
    )
    for symbol in ("US.AAPL", "US.NVDA", "US.PDD"):
        broker.set_quote(_quote(symbol))
        broker.set_bars(symbol, BarInterval.M15, _bars(symbol, [T0 - timedelta(minutes=7)]))
    ingestor = _ingestor(broker, store, clock)

    assert ingestor.tradable_symbols() == ["US.AAPL", "US.NVDA"]
    assert ingestor.symbols() == ["US.AAPL", "US.NVDA"]

    await ingestor.poll_quotes()
    await ingestor.poll_bars()

    assert store.quote("US.PDD") is None
    assert store.bars("US.PDD", BarInterval.M15, 10) == []
    assert store.quote("US.NVDA") is not None
    assert len(store.bars("US.NVDA", BarInterval.M15, 10)) == 1
    assert store.quote("US.AAPL") is not None
    assert len(store.bars("US.AAPL", BarInterval.M15, 10)) == 1


async def test_fill_recorded_once(broker: CountingBroker, store: StateStore, clock: Clock) -> None:
    ingestor = _ingestor(broker, store, clock)
    order_id = await broker.place_limit_order(_buy("US.AAPL", 10, "plan-1:1"))
    broker.fill(order_id, 4, 100.0)

    first = await ingestor.poll_account()
    repeat = await ingestor.poll_account()
    broker.fill(order_id, 6, 101.0)
    rest = await ingestor.poll_account()

    assert [f.qty for f in first] == [4]
    assert repeat == []
    assert [(f.qty, f.price) for f in rest] == [(6, 101.0)]


async def test_state_survives_restart(broker: CountingBroker, tmp_path: Path, clock: Clock) -> None:
    """The milestone's done-when: positions and bars persist, and the broker wins after."""
    path = tmp_path / "drover.db"
    broker.set_bars("US.AAPL", BarInterval.M15, _bars("US.AAPL", [T0 - timedelta(minutes=7)]))
    order_id = await broker.place_limit_order(_buy("US.AAPL", 10, "plan-1:1"))
    broker.fill(order_id, 4, 100.0)
    before = StateStore(path)
    await _ingestor(broker, before, clock).rebuild()
    before.close()

    broker.fill(order_id, 6, 101.0)  # fills while the core is down
    clock.now += timedelta(minutes=30)
    after = StateStore(path)
    persisted = (
        [(p.symbol, p.qty) for p in after.positions()],
        after.bars("US.AAPL", BarInterval.M15, 10),
    )
    fills = await _ingestor(broker, after, clock).rebuild()
    again = await _ingestor(broker, after, clock).rebuild()

    assert persisted[0] == [("US.AAPL", 4)]
    assert len(persisted[1]) == 1
    assert [(f.qty, f.price) for f in fills] == [(6, 101.0)]
    assert again == []
    assert [(p.symbol, p.qty) for p in after.positions()] == [("US.AAPL", 10)]


async def test_equity_point_each_minute_and_fill(
    broker: CountingBroker, store: StateStore, clock: Clock
) -> None:
    ingestor = _ingestor(broker, store, clock)
    await ingestor.poll_account()  # first point
    clock.now += timedelta(seconds=15)
    await ingestor.poll_account()  # too soon, no point
    order_id = await broker.place_limit_order(_buy("US.AAPL", 1, "plan-1:1"))
    broker.fill(order_id, 1, 100.0)
    clock.now += timedelta(seconds=15)
    await ingestor.poll_account()  # a fill, so a point
    clock.now += timedelta(seconds=60)
    await ingestor.poll_account()  # a minute later, a point

    assert len(store.equity_points()) == 3


async def test_long_outage_order_recovered(
    broker: CountingBroker, store: StateStore, clock: Clock
) -> None:
    """An order placed and filled during a long outage is still found on recovery."""
    await _ingestor(broker, store, clock).rebuild()
    clock.now += timedelta(hours=1)  # the core goes down; an order is placed and fills
    order_id = await broker.place_limit_order(_buy("US.AAPL", 3, "plan-9:1"))
    broker.fill(order_id, 3, 100.0)
    clock.now += timedelta(days=3)  # recovery, well past the one-day lookback

    fills = await _ingestor(broker, store, clock).rebuild()

    assert [(f.order_id, f.qty) for f in fills] == [(order_id, 3)]


async def test_old_open_order_still_polled(
    broker: CountingBroker, store: StateStore, clock: Clock
) -> None:
    ingestor = _ingestor(broker, store, clock)
    order_id = await broker.place_limit_order(_buy("US.AAPL", 1, "plan-1:1"))
    await ingestor.poll_account()
    clock.now += timedelta(hours=3)  # beyond the one-hour lookback
    broker.fill(order_id, 1, 100.0)

    fills = await ingestor.poll_account()

    assert [f.order_id for f in fills] == [order_id]


async def test_closed_bar_reported_once(
    broker: CountingBroker, store: StateStore, clock: Clock
) -> None:
    ingestor = _ingestor(broker, store, clock)
    boundary = datetime(2026, 11, 16, 15, 15, tzinfo=UTC)
    broker.set_bars("US.AAPL", BarInterval.M15, _bars("US.AAPL", [boundary]))

    forming = await ingestor.poll_bars()
    clock.now = boundary + timedelta(seconds=5)
    closed = await ingestor.poll_bars()
    again = await ingestor.poll_bars()

    assert forming == []
    assert [b.end for b in closed] == [boundary]
    assert again == []


async def test_bars_polled_after_each_boundary(
    broker: CountingBroker, store: StateStore, clock: Clock
) -> None:
    ingestor = Ingestor(
        broker, store, ["US.AAPL"], IngestionConfig(bar_delay_s=5), clock, regime_symbols=()
    )

    await ingestor.tick()  # 15:07:10, first tick polls everything
    clock.now = datetime(2026, 11, 16, 15, 15, 4, tzinfo=UTC)
    await ingestor.tick()
    calls_before_due = broker.bar_calls
    clock.now = datetime(2026, 11, 16, 15, 15, 5, tzinfo=UTC)
    await ingestor.tick()

    assert calls_before_due == 1
    assert broker.bar_calls == 2


async def test_bar_retry_preserves_publication_poll(store: StateStore, clock: Clock) -> None:
    class OneFailedBarPoll(FakeBroker):
        fail = True

        async def get_bars(self, symbol: str, interval: BarInterval, count: int) -> list[Bar]:
            if self.fail:
                self.fail = False
                raise BrokerTransportError("bar poll failed")
            return await super().get_bars(symbol, interval, count)

    boundary = datetime(2026, 11, 16, 15, 15, tzinfo=UTC)
    clock.now = boundary - timedelta(seconds=13)
    broker = OneFailedBarPoll(clock=clock)
    ingestor = _ingestor(broker, store, clock)
    assert (await ingestor.tick()).poll_failed

    clock.now = boundary + timedelta(seconds=2)  # Retry before the normal publication delay.
    retry = await ingestor.tick()
    assert not retry.poll_failed and not retry.closed_bars

    clock.now = boundary + timedelta(seconds=5)
    broker.set_bars("US.AAPL", BarInterval.M15, _bars("US.AAPL", [boundary]))
    assert [bar.end for bar in (await ingestor.tick()).closed_bars] == [boundary]


async def test_tick_hook_receives_updates(
    broker: CountingBroker, store: StateStore, clock: Clock
) -> None:
    order_id = await broker.place_limit_order(_buy("US.AAPL", 2, "plan-2:1"))
    broker.fill(order_id, 2, 100.0)
    stop = asyncio.Event()
    seen: list[TickUpdate] = []

    async def on_tick(update: TickUpdate) -> None:
        seen.append(update)
        has_quote = any(q.symbol == "US.AAPL" for u in seen for q in u.quotes)
        has_fill = any(f.qty == 2 for u in seen for f in u.fills)
        if has_quote and has_fill:
            stop.set()

    ingestor = _ingestor(broker, store, clock)
    await asyncio.wait_for(ingestor.run(stop, on_tick=on_tick), timeout=5)

    assert [q.symbol for u in seen for q in u.quotes] == ["US.AAPL"]
    assert [f.qty for u in seen for f in u.fills] == [2]


class MidTickFailingBroker(FakeBroker):
    """Fails once on quotes and once on the second symbol's bars after earlier steps wrote data."""

    def __init__(self, clock: Clock) -> None:
        super().__init__(clock=clock)
        self.fail_quotes_once = True
        self.fail_msft_bars_once = True

    async def get_quotes(self, symbols: Sequence[str]) -> list[Quote]:
        if self.fail_quotes_once:
            self.fail_quotes_once = False
            raise BrokerTransportError("quote poll timed out")
        return await super().get_quotes(symbols)

    async def get_bars(self, symbol: str, interval: BarInterval, count: int) -> list[Bar]:
        if symbol == "US.MSFT" and self.fail_msft_bars_once:
            self.fail_msft_bars_once = False
            raise BrokerTransportError("MSFT bar poll timed out")
        return await super().get_bars(symbol, interval, count)


async def test_preserves_updates_across_mid_tick_failure(store: StateStore, clock: Clock) -> None:
    boundary = datetime(2026, 11, 16, 15, 15, tzinfo=UTC)
    clock.now = boundary + timedelta(seconds=5)
    broker = MidTickFailingBroker(clock)
    for symbol in ("US.AAPL", "US.MSFT"):
        broker.set_quote(_quote(symbol))
        broker.set_bars(symbol, BarInterval.M15, _bars(symbol, [boundary]))
    order_id = await broker.place_limit_order(_buy("US.AAPL", 5, "plan-3:1"))
    broker.fill(order_id, 5, 100.0)

    ingestor = Ingestor(
        broker,
        store,
        ["US.AAPL", "US.MSFT"],
        IngestionConfig(quote_every_s=60, account_every_s=60, bar_delay_s=5),
        clock,
        regime_symbols=(),
    )
    stop = asyncio.Event()
    seen: list[TickUpdate] = []
    bar_retry_advanced = False

    async def on_tick(update: TickUpdate) -> None:
        nonlocal bar_retry_advanced
        seen.append(update)
        bars_seen = [b.symbol for u in seen for b in u.closed_bars]
        fills_seen = [f.qty for u in seen for f in u.fills]
        if "US.AAPL" in bars_seen and "US.MSFT" not in bars_seen and not bar_retry_advanced:
            bar_retry_advanced = True
            clock.now += timedelta(seconds=15)  # retry the partial bar batch
        if "US.MSFT" in bars_seen and fills_seen == [5]:
            stop.set()

    await asyncio.wait_for(ingestor.run(stop, on_tick=on_tick), timeout=5)

    assert any(tick.poll_failed for tick in seen)
    assert not seen[-1].poll_failed
    assert [f.qty for u in seen for f in u.fills] == [5]
    assert [b.symbol for u in seen for b in u.closed_bars] == ["US.AAPL", "US.MSFT"]


async def test_tick_returns_partial_updates_after_error(store: StateStore, clock: Clock) -> None:
    boundary = datetime(2026, 11, 16, 15, 15, tzinfo=UTC)
    clock.now = boundary + timedelta(seconds=5)
    broker = MidTickFailingBroker(clock)
    for symbol in ("US.AAPL", "US.MSFT"):
        broker.set_quote(_quote(symbol))
        broker.set_bars(symbol, BarInterval.M15, _bars(symbol, [boundary]))
    order_id = await broker.place_limit_order(_buy("US.AAPL", 3, "plan-4:1"))
    broker.fill(order_id, 3, 100.0)

    ingestor = Ingestor(broker, store, ["US.AAPL", "US.MSFT"], clock=clock, regime_symbols=())
    partial = await ingestor.tick()  # Fills and AAPL's bar survive both failures.
    assert partial.poll_failed
    assert [f.qty for f in partial.fills] == [3]
    assert [b.symbol for b in partial.closed_bars] == ["US.AAPL"]
    assert not partial.quotes

    clock.now += timedelta(seconds=5)
    quote_retry = await ingestor.tick()
    assert not quote_retry.poll_failed
    assert [q.symbol for q in quote_retry.quotes] == ["US.AAPL", "US.MSFT"]
    assert not quote_retry.closed_bars and not quote_retry.fills

    clock.now += timedelta(seconds=10)
    bar_retry = await ingestor.tick()
    assert not bar_retry.poll_failed
    assert [b.symbol for b in bar_retry.closed_bars] == ["US.MSFT"]
    assert not bar_retry.fills


@pytest.mark.parametrize(
    ("elapsed_s", "quotes", "accounts"),
    [(4, 1, 1), (5, 2, 1), (15, 2, 2)],
)
async def test_quote_and_account_cadence(
    broker: CountingBroker,
    store: StateStore,
    clock: Clock,
    elapsed_s: float,
    quotes: int,
    accounts: int,
) -> None:
    config = IngestionConfig(quote_every_s=5, account_every_s=15)
    ingestor = Ingestor(broker, store, ["US.AAPL"], config, clock, regime_symbols=())

    await ingestor.tick()
    clock.now += timedelta(seconds=elapsed_s)
    await ingestor.tick()

    assert (broker.quote_calls, broker.order_calls) == (quotes, accounts)


async def test_account_retry_does_not_starve_quotes(store: StateStore, clock: Clock) -> None:
    class OrderHistoryOutage(CountingBroker):
        unavailable = False

        async def list_orders(self, since: datetime) -> list[Order]:
            if self.unavailable:
                self.order_calls += 1
                raise BrokerTransportError("order history unavailable")
            return await super().list_orders(since)

    broker = OrderHistoryOutage(clock)
    broker.set_quote(_quote("US.AAPL"))
    ingestor = _ingestor(broker, store, clock)
    await ingestor.tick()
    assert store.last_account_update() == T0
    broker.unavailable = True

    for seconds, order_calls in ((15, 2), (20, 2), (25, 2), (30, 3)):
        clock.now = T0 + timedelta(seconds=seconds)
        update = await ingestor.tick()
        assert [q.symbol for q in update.quotes] == ["US.AAPL"]
        assert broker.order_calls == order_calls
        assert store.quote_receipts()["US.AAPL"] == clock.now
        assert store.last_account_update() == T0

    broker.unavailable = False
    clock.now = T0 + timedelta(seconds=45)
    update = await ingestor.tick()
    assert [q.symbol for q in update.quotes] == ["US.AAPL"]
    assert broker.order_calls == 4
    assert store.last_account_update() == clock.now


class FailingBroker(FakeBroker):
    def __init__(self, error: Exception, stop: asyncio.Event) -> None:
        super().__init__()
        self.error = error
        self.stop = stop
        self.attempts = 0

    async def get_positions(self) -> list[Position]:
        self.attempts += 1
        if self.attempts > 1:
            self.stop.set()
        raise self.error


async def test_loop_survives_transport_errors(store: StateStore) -> None:
    stop = asyncio.Event()
    broker = FailingBroker(BrokerTransportError("timed out"), stop)
    config = IngestionConfig(account_every_s=0, quote_every_s=0)

    await asyncio.wait_for(
        Ingestor(broker, store, [], config, regime_symbols=()).run(stop), timeout=5
    )

    assert broker.attempts == 2


async def test_loop_stops_on_lost_login(store: StateStore) -> None:
    stop = asyncio.Event()
    broker = FailingBroker(BrokerAuthError("refresh token expired"), stop)

    with pytest.raises(BrokerAuthError):
        await asyncio.wait_for(Ingestor(broker, store, [], regime_symbols=()).run(stop), timeout=5)


async def test_failed_refresh_keeps_freshness(
    tmp_path: Path, clock: Clock, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingCashBroker(FakeBroker):
        fail = False

        async def get_cash(self) -> CashBalance:
            if self.fail:
                raise BrokerTransportError("cash unavailable")
            cash = await super().get_cash()
            clock.now += timedelta(seconds=2)
            return cash

    broker = FailingCashBroker(clock=clock)
    store = StateStore(tmp_path / "atomic.db")
    ingestor = Ingestor(broker, store, [], clock=clock, regime_symbols=())
    readings = iter((10.0, 10.5, 11.0))
    monkeypatch.setattr("drover.core.ingestion.monotonic", lambda: next(readings))
    caplog.set_level("INFO", logger="drover.core.ingestion")
    await ingestor.poll_account()
    original = store.dashboard_state()
    clock.now += timedelta(seconds=15)
    await broker.place_limit_order(_buy("US.AAPL", 10, "manual"))
    broker.fail = True
    with pytest.raises(BrokerTransportError):
        await ingestor.poll_account()
    current = store.dashboard_state()
    received_at = T0 + timedelta(seconds=2)
    assert current.account_updated_at == original.account_updated_at == received_at
    assert current.orders == original.orders == ()
    assert current.cash == original.cash
    assert [message for message in caplog.messages if message.startswith("account_refresh ")] == [
        f"account_refresh received_at={received_at.isoformat()} duration_ms=500.000"
    ]
    store.close()


async def test_failed_polls_still_tick(store: StateStore, clock: Clock) -> None:
    """During a quote outage Lane 0 must still run: it is what notices stale quotes."""

    class QuotesDown(FakeBroker):
        async def get_quotes(self, symbols: Sequence[str]) -> list[Quote]:
            raise BrokerTransportError("quote_stock_quote timed out")

    ingestor = Ingestor(
        QuotesDown(clock=clock),
        store,
        ["US.AAPL"],
        IngestionConfig(quote_every_s=5, account_every_s=60),
        clock,
        regime_symbols=(),
    )
    stop = asyncio.Event()
    ticks: list[TickUpdate] = []

    async def on_tick(update: TickUpdate) -> None:
        ticks.append(update)
        if len(ticks) == 1:
            clock.now += timedelta(seconds=5)
        else:
            stop.set()

    await asyncio.wait_for(ingestor.run(stop, on_tick=on_tick), timeout=5)

    assert [tick.poll_failed for tick in ticks] == [True, True]
    assert not any(tick.any_data for tick in ticks)


async def test_slow_account_poll_does_not_block_quotes(store: StateStore, clock: Clock) -> None:
    """Slow account refreshes must not delay quote delivery to Lane 0."""
    account_started = asyncio.Event()
    release_account = asyncio.Event()

    class SlowAccountBroker(FakeBroker):
        async def get_cash(self) -> CashBalance:
            account_started.set()
            await release_account.wait()
            return await super().get_cash()

    broker = SlowAccountBroker(clock=clock)
    broker.set_quote(_quote("US.AAPL"))
    ingestor = Ingestor(
        broker,
        store,
        ["US.AAPL"],
        IngestionConfig(quote_every_s=5, account_every_s=15),
        clock,
        regime_symbols=(),
    )
    stop = asyncio.Event()
    quote_ticks = 0

    async def on_tick(update: TickUpdate) -> None:
        nonlocal quote_ticks
        if update.quotes:
            quote_ticks += 1
            clock.now += timedelta(seconds=5)
            if quote_ticks >= 3:
                assert not release_account.is_set()
                release_account.set()
                stop.set()

    try:
        await asyncio.wait_for(ingestor.run(stop, on_tick=on_tick), timeout=5)
    finally:
        release_account.set()

    assert account_started.is_set()
    assert quote_ticks >= 3


async def test_slow_bar_poll_does_not_block_quotes(store: StateStore, clock: Clock) -> None:
    """Slow or retrying bar polls must not delay quote delivery to Lane 0."""
    bar_started = asyncio.Event()
    release_bars = asyncio.Event()

    class SlowBarBroker(FakeBroker):
        async def get_bars(self, symbol: str, interval: BarInterval, count: int) -> list[Bar]:
            bar_started.set()
            await release_bars.wait()
            return await super().get_bars(symbol, interval, count)

    broker = SlowBarBroker(clock=clock)
    broker.set_quote(_quote("US.AAPL"))
    ingestor = Ingestor(
        broker,
        store,
        ["US.AAPL"],
        IngestionConfig(quote_every_s=5, account_every_s=60),
        clock,
        regime_symbols=(),
    )
    stop = asyncio.Event()
    quote_ticks = 0

    async def on_tick(update: TickUpdate) -> None:
        nonlocal quote_ticks
        if update.quotes:
            quote_ticks += 1
            clock.now += timedelta(seconds=5)
            if quote_ticks >= 3:
                assert not release_bars.is_set()
                release_bars.set()
                stop.set()

    try:
        await asyncio.wait_for(ingestor.run(stop, on_tick=on_tick), timeout=5)
    finally:
        release_bars.set()

    assert bar_started.is_set()
    assert quote_ticks >= 3


async def test_on_tick_calls_are_serialized(store: StateStore, clock: Clock) -> None:
    """Concurrent poll completions must never invoke `on_tick` concurrently."""
    broker = FakeBroker(clock=clock)
    broker.set_quote(_quote("US.AAPL"))
    order_id = await broker.place_limit_order(_buy("US.AAPL", 1, "plan-1:1"))
    broker.fill(order_id, 1, 100.0)
    ingestor = Ingestor(
        broker,
        store,
        ["US.AAPL"],
        IngestionConfig(quote_every_s=0, account_every_s=0),
        clock,
        regime_symbols=(),
    )
    stop = asyncio.Event()
    in_flight = 0
    max_in_flight = 0
    calls = 0

    async def on_tick(update: TickUpdate) -> None:
        nonlocal in_flight, max_in_flight, calls
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            calls += 1
            await asyncio.sleep(0.05)
            if calls >= 3:
                stop.set()
        finally:
            in_flight -= 1

    await asyncio.wait_for(ingestor.run(stop, on_tick=on_tick), timeout=5)

    assert calls >= 3
    assert max_in_flight == 1


async def test_poller_auth_error_keeps_in_flight_on_tick(store: StateStore, clock: Clock) -> None:
    """A poller BrokerAuthError must let an in-flight `on_tick` finish before raising."""
    on_tick_entered = asyncio.Event()
    auth_raised = asyncio.Event()
    release_on_tick = asyncio.Event()
    on_tick_completed = False

    class AuthFailingAccountBroker(FakeBroker):
        async def get_cash(self) -> CashBalance:
            await on_tick_entered.wait()
            auth_raised.set()
            raise BrokerAuthError("refresh token expired")

    broker = AuthFailingAccountBroker(clock=clock)
    broker.set_quote(_quote("US.AAPL"))
    ingestor = Ingestor(
        broker,
        store,
        ["US.AAPL"],
        IngestionConfig(quote_every_s=5, account_every_s=15),
        clock,
        regime_symbols=(),
    )
    stop = asyncio.Event()

    async def on_tick(update: TickUpdate) -> None:
        nonlocal on_tick_completed
        on_tick_entered.set()
        await release_on_tick.wait()
        on_tick_completed = True

    task = asyncio.create_task(ingestor.run(stop, on_tick=on_tick))
    try:
        await asyncio.wait_for(on_tick_entered.wait(), timeout=2)
        await asyncio.wait_for(auth_raised.wait(), timeout=2)
        await asyncio.sleep(0.05)
        assert not task.done()
        release_on_tick.set()
        with pytest.raises(BrokerAuthError):
            await asyncio.wait_for(task, timeout=5)
    finally:
        release_on_tick.set()

    assert on_tick_completed


async def test_on_tick_auth_error_does_not_reinvoke_on_tick(
    store: StateStore, clock: Clock
) -> None:
    """A BrokerAuthError raised by `on_tick` must propagate without flushing back into `on_tick`."""
    broker = FakeBroker(clock=clock)
    broker.set_quote(_quote("US.AAPL"))
    ingestor = Ingestor(
        broker,
        store,
        ["US.AAPL"],
        IngestionConfig(quote_every_s=0, account_every_s=60),
        clock,
        regime_symbols=(),
    )
    stop = asyncio.Event()
    calls = 0

    async def on_tick(update: TickUpdate) -> None:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        raise BrokerAuthError("auth failed in hook")

    with pytest.raises(BrokerAuthError):
        await asyncio.wait_for(ingestor.run(stop, on_tick=on_tick), timeout=5)

    assert calls == 1


async def test_normal_shutdown_flushes_pending_fills(store: StateStore, clock: Clock) -> None:
    """Fills buffered while `on_tick` runs must be flushed when `stop` is set."""
    quote_tick_entered = asyncio.Event()

    class DelayedAccountBroker(FakeBroker):
        async def get_cash(self) -> CashBalance:
            await quote_tick_entered.wait()
            return await super().get_cash()

    broker = DelayedAccountBroker(clock=clock)
    broker.set_quote(_quote("US.AAPL"))
    order_id = await broker.place_limit_order(_buy("US.AAPL", 4, "plan-5:1"))
    broker.fill(order_id, 4, 100.0)

    ingestor = Ingestor(
        broker,
        store,
        ["US.AAPL"],
        IngestionConfig(quote_every_s=60, account_every_s=60),
        clock,
        regime_symbols=(),
    )
    stop = asyncio.Event()
    seen: list[TickUpdate] = []

    async def on_tick(update: TickUpdate) -> None:
        seen.append(update)
        if update.quotes and not update.fills:
            quote_tick_entered.set()
            while store.last_account_update() is None:
                await asyncio.sleep(0.005)
            await asyncio.sleep(0)
            stop.set()

    await asyncio.wait_for(ingestor.run(stop, on_tick=on_tick), timeout=5)

    assert [f.qty for u in seen for f in u.fills] == [4]
