from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from drover.broker.base import BrokerAuthError, BrokerTransportError
from drover.broker.fake import FakeBroker
from drover.core.models import (
    Bar,
    BarInterval,
    CashBalance,
    NewsDigestItem,
    Order,
    OrderSide,
    OrderStatus,
    PlanStance,
    PlanUpdate,
    Position,
    Quote,
    TriggerType,
    Urgency,
    WatchlistEntry,
)
from drover.core.store import StateStore
from drover.core.triggers import LEGACY_V1_TRIGGER_CONFIG, TriggerConfig, TriggerDetector

T0 = datetime(2026, 11, 16, 15, 0, tzinfo=UTC)


def _quote(symbol: str, price: float, at: datetime = T0) -> Quote:
    return Quote(
        symbol=symbol,
        last_price=price,
        prev_close=price,
        open=price,
        high=price,
        low=price,
        volume=50_000,
        ts=at,
    )


def _bar(
    symbol: str,
    end: datetime,
    *,
    open_p: float = 100.0,
    high: float = 100.2,
    low: float = 99.9,
    close: float = 100.1,
    volume: int = 10_000,
) -> Bar:
    return Bar(
        symbol=symbol,
        interval=BarInterval.M15,
        end=end,
        open=open_p,
        high=high,
        low=low,
        close=close,
        volume=volume,
    )


@pytest.fixture
def env(tmp_path: Path) -> tuple[FakeBroker, StateStore, TriggerDetector]:
    broker = FakeBroker()
    store = StateStore(tmp_path / "drover.db")
    detector = TriggerDetector(store, broker)
    return broker, store, detector


async def test_price_break_disarms_rearms_via_hysteresis_and_plan_update(
    env: tuple[FakeBroker, StateStore, TriggerDetector],
) -> None:
    _, store, detector = env
    store.replace_watchlist(
        [
            WatchlistEntry(
                symbol="US.NVDA",
                thesis="Breakout.",
                watch_levels=(142.0,),
                screen_score=0.9,
            )
        ],
        updated_at=T0,
    )
    tradable = ("US.NVDA",)

    # Initial quote below 142 anchors "below"; crossing 142 fires once and disarms.
    assert await detector.on_quotes([_quote("US.NVDA", 141.5, T0)], tradable, at=T0) == []
    up = await detector.on_quotes(
        [_quote("US.NVDA", 142.1, T0 + timedelta(seconds=5))],
        tradable,
        at=T0 + timedelta(seconds=5),
    )
    assert len(up) == 1
    assert up[0].type is TriggerType.PRICE_BREAK
    assert up[0].details == {"level": 142.0, "direction": "up", "price": 142.1}

    # Tiny dip inside 0.5% hysteresis (141.5 > 141.29) must not fire down-break or re-arm 142.0.
    t1 = T0 + timedelta(minutes=3)
    assert await detector.on_quotes([_quote("US.NVDA", 141.5, t1)], tradable, at=t1) == []
    assert (
        await detector.on_quotes(
            [_quote("US.NVDA", 142.2, t1 + timedelta(seconds=5))],
            tradable,
            at=t1 + timedelta(seconds=5),
        )
        == []
    )

    # Exact hysteresis reset at 142.0 * (1 - 0.005) = 141.29 re-arms 142.0.
    t2 = T0 + timedelta(minutes=6)
    assert await detector.on_quotes([_quote("US.NVDA", 141.29, t2)], tradable, at=t2) == []
    rearmed = await detector.on_quotes(
        [_quote("US.NVDA", 142.0, t2 + timedelta(seconds=5))],
        tradable,
        at=t2 + timedelta(seconds=5),
    )
    assert len(rearmed) == 1

    # Saving a new SymbolPlan with new watch_levels arms immediately from last seen price (142.0).
    t3 = T0 + timedelta(minutes=9)
    store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.TARGET,
            target_weight=0.10,
            urgency=Urgency.NORMAL,
            stop_price=138.0,
            watch_levels=(140.0, 145.0),
            confidence=0.8,
            thesis="Hold.",
            invalidation="Below 138.",
            reason="Set new levels.",
        ),
        approved_weight=0.10,
        updated_at=t3,
    )
    down = await detector.on_quotes(
        [_quote("US.NVDA", 139.8, t3 + timedelta(seconds=5))],
        tradable,
        at=t3 + timedelta(seconds=5),
    )
    assert len(down) == 1
    assert down[0].details == {"level": 140.0, "direction": "down", "price": 139.8}

    # Exact downside hysteresis reset at 140.0 * (1 + 0.005) = 140.70 re-arms 140.0.
    t4 = T0 + timedelta(minutes=12)
    assert await detector.on_quotes([_quote("US.NVDA", 140.5, t4)], tradable, at=t4) == []
    assert (
        await detector.on_quotes(
            [_quote("US.NVDA", 139.9, t4 + timedelta(seconds=5))],
            tradable,
            at=t4 + timedelta(seconds=5),
        )
        == []
    )
    t5 = T0 + timedelta(minutes=15)
    assert await detector.on_quotes([_quote("US.NVDA", 140.70, t5)], tradable, at=t5) == []
    down_again = await detector.on_quotes(
        [_quote("US.NVDA", 140.0, t5 + timedelta(seconds=5))],
        tradable,
        at=t5 + timedelta(seconds=5),
    )
    assert len(down_again) == 1


async def test_prime_quotes_and_unanchored_exact_level_startup(
    env: tuple[FakeBroker, StateStore, TriggerDetector],
) -> None:
    _, store, detector = env
    store.replace_watchlist(
        [
            WatchlistEntry(
                symbol="US.NVDA",
                thesis="Test exact level.",
                watch_levels=(100.0,),
                screen_score=0.8,
            )
        ],
        updated_at=T0,
    )
    await detector.prime_quotes([], ("US.NVDA",))
    # Startup at exact watch level stays unanchored until price steps away without false firing.
    assert await detector.on_quotes([_quote("US.NVDA", 100.0, T0)], ("US.NVDA",), at=T0) == []
    assert (
        await detector.on_quotes(
            [_quote("US.NVDA", 99.0, T0 + timedelta(seconds=5))],
            ("US.NVDA",),
            at=T0 + timedelta(seconds=5),
        )
        == []
    )
    up = await detector.on_quotes(
        [_quote("US.NVDA", 100.0, T0 + timedelta(seconds=60))],
        ("US.NVDA",),
        at=T0 + timedelta(seconds=60),
    )
    assert len(up) == 1 and up[0].details["direction"] == "up"


async def test_price_break_cooldown_preserves_level_until_ready_and_skips_regime_only(
    env: tuple[FakeBroker, StateStore, TriggerDetector],
) -> None:
    _, store, detector = env
    store.replace_watchlist(
        [
            WatchlistEntry(
                symbol="US.NVDA", thesis="Break.", watch_levels=(142.0, 143.0), screen_score=0.9
            )
        ],
        updated_at=T0,
    )
    tradable = ("US.NVDA",)

    await detector.on_quotes([_quote("US.NVDA", 141.5), _quote("US.SPY", 500.0)], tradable, at=T0)
    # Regime symbol US.SPY is ignored even if a quote arrives; NVDA crosses 142.0.
    first = await detector.on_quotes(
        [_quote("US.NVDA", 142.1), _quote("US.SPY", 510.0)],
        tradable,
        at=T0 + timedelta(seconds=5),
    )
    assert [t.symbol for t in first] == ["US.NVDA"]

    # 143.0 crosses inside 120s cooldown: held armed, not dropped; fires once cooldown elapses.
    t_cd = T0 + timedelta(seconds=60)
    assert await detector.on_quotes([_quote("US.NVDA", 143.2, t_cd)], tradable, at=t_cd) == []
    t_ready = T0 + timedelta(seconds=125)
    second = await detector.on_quotes([_quote("US.NVDA", 143.4, t_ready)], tradable, at=t_ready)
    assert len(second) == 1
    assert second[0].details["level"] == 143.0


async def test_vol_spike_and_bar_close_deadband(tmp_path: Path) -> None:
    broker = FakeBroker()
    store = StateStore(tmp_path / "drover.db")
    detector = TriggerDetector(store, broker, TriggerConfig(flat_bar_close_cooldown_s=0.0))
    # Baseline of 5 bars; wide-range doji tests range spike & wick deadband.
    history = [_bar("US.NVDA", T0 - timedelta(minutes=15 * (5 - i))) for i in range(5)]
    quiet = _bar(
        "US.NVDA",
        T0 + timedelta(minutes=15),
        open_p=100.0,
        high=100.2,
        low=99.9,
        close=100.1,
    )
    loud_vol = _bar(
        "US.NVDA",
        T0 + timedelta(minutes=30),
        open_p=100.0,
        high=100.51,
        low=100.0,
        close=100.51,  # >= 0.50% close change without float rounding ambiguity
        volume=25_000,  # exact 2.5x RVOL
    )
    loud_range = _bar(
        "US.NVDA",
        T0 + timedelta(minutes=45),
        open_p=100.0,
        high=100.6,
        low=99.5,  # range=1.10 (>= 2.5x baseline 0.30, 1.10% >= 1.0% range deadband)
        close=100.05,  # tiny close change (0.05% < 0.5%)
        volume=10_000,  # 1.0x normal volume
    )
    store.upsert_bars([*history, quiet, loud_vol, loud_range], now=loud_range.end)

    assert await detector.on_closed_bars([quiet], ("US.NVDA",), at=quiet.end) == []

    # Same closed bar re-fed does not duplicate; 2.5x volume & >0.5% change triggers both.
    vol_triggers = await detector.on_closed_bars(
        [loud_vol, loud_vol], ("US.NVDA",), at=loud_vol.end
    )
    assert [t.type for t in vol_triggers] == [TriggerType.VOL_SPIKE, TriggerType.BAR_CLOSE]
    assert vol_triggers[0].details["rvol"] == pytest.approx(2.5)
    assert vol_triggers[1].details["change_pct"] == pytest.approx(0.51)

    # Wide-range normal-volume doji triggers VOL_SPIKE (range_mult) and BAR_CLOSE (range_pct).
    range_triggers = await detector.on_closed_bars([loud_range], ("US.NVDA",), at=loud_range.end)
    assert [t.type for t in range_triggers] == [TriggerType.VOL_SPIKE, TriggerType.BAR_CLOSE]
    assert range_triggers[0].details["range_mult"] >= 2.5

    # Zero-volume / zero-range baseline does not divide by zero, and <5 bars skips VOL_SPIKE.
    zero_base = [
        _bar(
            "US.AAPL",
            T0 - timedelta(minutes=15 * (5 - i)),
            open_p=100.0,
            high=100.0,
            low=100.0,
            close=100.0,
            volume=0,
        )
        for i in range(5)
    ]
    zero_test = _bar("US.AAPL", T0 + timedelta(minutes=15), open_p=100.0, close=100.1, volume=5_000)
    zero_open = _bar(
        "US.AAPL",
        T0 + timedelta(minutes=30),
        open_p=0.0,
        high=0.0,
        low=0.0,
        close=0.0,
        volume=0,
    )
    store.upsert_bars([*zero_base, zero_test, zero_open], now=zero_open.end)
    assert (
        await detector.on_closed_bars([zero_test, zero_open], ("US.AAPL",), at=zero_open.end) == []
    )


async def test_news_primes_then_emits_once_per_batch_and_survives_errors(
    tmp_path: Path,
) -> None:
    class FlakyNewsBroker(FakeBroker):
        def __init__(self) -> None:
            super().__init__()
            self.fail_next = False
            self.auth_fail = False

        async def get_news(self, symbol: str, limit: int = 5) -> list[NewsDigestItem]:
            if self.auth_fail:
                raise BrokerAuthError("expired")
            if self.fail_next:
                self.fail_next = False
                raise BrokerTransportError("timeout")
            return await super().get_news(symbol, limit)

    broker = FlakyNewsBroker()
    store = StateStore(tmp_path / "news.db")
    detector = TriggerDetector(
        store, broker, TriggerConfig(news_poll_every_s=180.0, flat_news_cooldown_s=0.0)
    )
    old_item = NewsDigestItem(title="Old item", source="Wire", published_at=T0 - timedelta(hours=2))
    broker.set_news("US.NVDA", [old_item])

    await detector.prime_news(("US.NVDA",), at=T0)
    assert store.pending_triggers("US.NVDA") == []

    # Polling before 180s interval is skipped; transient transport error at 180s does not crash.
    assert await detector.poll_news(("US.NVDA",), at=T0 + timedelta(seconds=60)) == []
    # Incremental priming of a newly discovered symbol keeps the existing poll schedule intact.
    broker.set_news(
        "US.AMD",
        [NewsDigestItem(title="Old AMD item", source="Wire", published_at=T0 - timedelta(hours=1))],
    )
    await detector.prime_news(("US.AMD",), at=T0 + timedelta(seconds=120))
    assert store.pending_triggers("US.AMD") == []
    broker.fail_next = True
    assert await detector.poll_news(("US.NVDA", "US.AMD"), at=T0 + timedelta(minutes=3)) == []

    broker.set_news(
        "US.NVDA",
        [
            NewsDigestItem(
                title="New catalyst 1",
                source="Reuters",
                published_at=T0 + timedelta(minutes=3),
            ),
            NewsDigestItem(
                title="New catalyst 2",
                source="CNBC",
                published_at=T0 + timedelta(minutes=2),
            ),
            old_item,
        ],
    )
    emitted = await detector.poll_news(("US.NVDA",), at=T0 + timedelta(minutes=6))
    assert len(emitted) == 1
    assert emitted[0].type is TriggerType.NEWS
    assert emitted[0].details == {"count": 2, "headline": "New catalyst 1", "source": "Reuters"}

    # Repeated poll before interval is skipped unless force=True; empty result after force=True.
    assert await detector.poll_news(("US.NVDA",), at=T0 + timedelta(minutes=7)) == []
    broker.set_news(
        "US.NVDA",
        [
            NewsDigestItem(
                title="Forced catalyst", source="Wire", published_at=T0 + timedelta(minutes=7)
            )
        ],
    )
    forced = await detector.poll_news(("US.NVDA",), at=T0 + timedelta(minutes=7), force=True)
    assert len(forced) == 1 and forced[0].details["headline"] == "Forced catalyst"

    broker.auth_fail = True
    with pytest.raises(BrokerAuthError):
        await detector.poll_news(("US.NVDA",), at=T0 + timedelta(minutes=12))


async def test_prime_quotes_preserves_existing_live_level_state(
    env: tuple[FakeBroker, StateStore, TriggerDetector],
) -> None:
    _, store, detector = env
    store.replace_watchlist(
        [
            WatchlistEntry(
                symbol="US.AMD",
                thesis="Breakout.",
                watch_levels=(150.0,),
                screen_score=0.9,
            )
        ],
        updated_at=T0,
    )
    tradable = ("US.AMD",)

    assert await detector.on_quotes([_quote("US.AMD", 149.5, T0)], tradable, at=T0) == []
    first = await detector.on_quotes(
        [_quote("US.AMD", 150.2, T0 + timedelta(seconds=5))],
        tradable,
        at=T0 + timedelta(seconds=5),
    )
    assert len(first) == 1

    # Delayed post-screen prime with an older quote must not re-arm the already-disarmed level.
    await detector.prime_quotes([_quote("US.AMD", 149.5, T0)], tradable)
    dup = await detector.on_quotes(
        [_quote("US.AMD", 150.4, T0 + timedelta(seconds=10))],
        tradable,
        at=T0 + timedelta(seconds=10),
    )
    assert dup == []


async def test_keep_plan_preserves_disarmed_levels(
    env: tuple[FakeBroker, StateStore, TriggerDetector],
) -> None:
    _, store, detector = env
    store.replace_watchlist(
        [
            WatchlistEntry(
                symbol="US.NVDA",
                thesis="Breakout.",
                watch_levels=(142.0,),
                screen_score=0.9,
            )
        ],
        updated_at=T0,
    )
    tradable = ("US.NVDA",)

    assert await detector.on_quotes([_quote("US.NVDA", 141.5, T0)], tradable, at=T0) == []
    first = await detector.on_quotes(
        [_quote("US.NVDA", 142.1, T0 + timedelta(seconds=5))],
        tradable,
        at=T0 + timedelta(seconds=5),
    )
    assert len(first) == 1

    # Saving a KEEP plan creates a new plan_id and adds 145.0; 142.0 must stay disarmed.
    t1 = T0 + timedelta(minutes=3)
    store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.KEEP,
            urgency=Urgency.NORMAL,
            watch_levels=(142.0, 145.0),
            confidence=0.7,
            thesis="Hold.",
            invalidation="Below 140.",
            reason="Keep watching 142 and 145.",
        ),
        approved_weight=None,
        updated_at=t1,
    )
    assert await detector.on_quotes([_quote("US.NVDA", 141.8, t1)], tradable, at=t1) == []
    assert (
        await detector.on_quotes(
            [_quote("US.NVDA", 142.2, t1 + timedelta(seconds=5))],
            tradable,
            at=t1 + timedelta(seconds=5),
        )
        == []
    )

    # Newly added 145.0 was anchored from last seen price (142.2) and fires when crossed.
    t2 = T0 + timedelta(minutes=6)
    added = await detector.on_quotes([_quote("US.NVDA", 145.2, t2)], tradable, at=t2)
    assert len(added) == 1
    assert added[0].details == {"level": 145.0, "direction": "up", "price": 145.2}

    # Removing 142.0 drops its state; re-adding it later anchors cleanly to current price ("above").
    t3 = T0 + timedelta(minutes=9)
    store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.KEEP,
            urgency=Urgency.NORMAL,
            watch_levels=(145.0,),
            confidence=0.7,
            thesis="Hold.",
            invalidation="Below 140.",
            reason="Drop 142.",
        ),
        approved_weight=None,
        updated_at=t3,
    )
    assert await detector.on_quotes([_quote("US.NVDA", 145.3, t3)], tradable, at=t3) == []

    t4 = T0 + timedelta(minutes=12)
    store.save_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.KEEP,
            urgency=Urgency.NORMAL,
            watch_levels=(142.0, 145.0),
            confidence=0.7,
            thesis="Hold.",
            invalidation="Below 140.",
            reason="Re-add 142.",
        ),
        approved_weight=None,
        updated_at=t4,
    )
    readded = await detector.on_quotes([_quote("US.NVDA", 141.9, t4)], tradable, at=t4)
    assert len(readded) == 1
    assert readded[0].details == {"level": 142.0, "direction": "down", "price": 141.9}


async def test_flat_bar_close_cooldown_gates_flat_not_active(tmp_path: Path) -> None:
    broker = FakeBroker()
    store = StateStore(tmp_path / "bar_cooldown.db")
    detector = TriggerDetector(store, broker)

    history = [_bar("US.NVDA", T0 - timedelta(minutes=15 * (5 - i))) for i in range(5)]
    b1 = _bar("US.NVDA", T0 + timedelta(minutes=15), open_p=100.0, close=101.0, volume=10_000)
    # 15m later: non-quiet AND 3x volume spike; flat BAR_CLOSE must be suppressed, VOL_SPIKE kept.
    b2 = _bar("US.NVDA", T0 + timedelta(minutes=30), open_p=101.0, close=102.0, volume=30_000)
    # 30m after b1: flat BAR_CLOSE cooldown (1800s) elapsed -> BAR_CLOSE fires again.
    b3 = _bar("US.NVDA", T0 + timedelta(minutes=45), open_p=102.0, close=103.0, volume=10_000)
    store.upsert_bars([*history, b1, b2, b3], now=b3.end)

    t1 = await detector.on_closed_bars([b1], ("US.NVDA",), at=b1.end + timedelta(seconds=8))
    assert [t.type for t in t1] == [TriggerType.BAR_CLOSE]

    t2 = await detector.on_closed_bars([b2], ("US.NVDA",), at=b2.end + timedelta(seconds=5))
    assert [t.type for t in t2] == [TriggerType.VOL_SPIKE]

    # Even though tick time is 1797s (< 1800s) after t1, bar.end is 1800s after b1.end.
    t3 = await detector.on_closed_bars([b3], ("US.NVDA",), at=b3.end + timedelta(seconds=5))
    assert [t.type for t in t3] == [TriggerType.BAR_CLOSE]

    # Active symbols (held, open order, or active TARGET plan) emit consecutive 15m BAR_CLOSE.
    cash = CashBalance(cash=900_000, buying_power=1_800_000, total_assets=1_000_000, market_value=0)
    store.publish_account(
        [],
        [Position(symbol="US.HELD", qty=10, avg_cost=100.0, market_value=1_000.0)],
        cash,
        at=T0,
    )
    store.apply_orders(
        [
            Order(
                order_id="o1",
                symbol="US.OPEN",
                side=OrderSide.BUY,
                qty=10,
                limit_price=100.0,
                status=OrderStatus.SUBMITTED,
                status_code=1,
                filled_qty=0,
                avg_fill_price=None,
                ref="plan-o1:1",
                created_at=T0,
                updated_at=T0,
            )
        ],
        synced_at=T0,
    )
    store.save_plan(
        PlanUpdate(
            symbol="US.PLAN",
            stance=PlanStance.TARGET,
            target_weight=0.05,
            stop_price=95.0,
            confidence=0.8,
            thesis="Pending entry.",
            invalidation="Below 95.",
            reason="Active target.",
        ),
        approved_weight=0.05,
        updated_at=T0,
    )
    for sym in ("US.HELD", "US.OPEN", "US.PLAN"):
        a1 = _bar(sym, T0 + timedelta(minutes=15), open_p=100.0, close=101.0)
        a2 = _bar(sym, T0 + timedelta(minutes=30), open_p=101.0, close=102.0)
        store.upsert_bars([a1, a2], now=a2.end)
        assert [t.type for t in await detector.on_closed_bars([a1], (sym,), at=a1.end)] == [
            TriggerType.BAR_CLOSE
        ]
        assert [t.type for t in await detector.on_closed_bars([a2], (sym,), at=a2.end)] == [
            TriggerType.BAR_CLOSE
        ]


async def test_flat_news_cooldown_rate_limits_flat_not_held(tmp_path: Path) -> None:
    broker = FakeBroker()
    store = StateStore(tmp_path / "news_cooldown.db")
    detector = TriggerDetector(store, broker)
    cash = CashBalance(cash=900_000, buying_power=1_800_000, total_assets=1_000_000, market_value=0)
    store.publish_account(
        [],
        [Position(symbol="US.AAPL", qty=10, avg_cost=200.0, market_value=2_000.0)],
        cash,
        at=T0,
    )

    broker.set_news("US.NVDA", [NewsDigestItem(title="Old NVDA", source="Wire", published_at=T0)])
    broker.set_news("US.AAPL", [NewsDigestItem(title="Old AAPL", source="Wire", published_at=T0)])
    await detector.prime_news(("US.NVDA", "US.AAPL"), at=T0)

    # At +3m: both emit first unseen news.
    t1 = T0 + timedelta(minutes=3)
    broker.set_news("US.NVDA", [NewsDigestItem(title="NVDA #1", source="Wire", published_at=t1)])
    broker.set_news("US.AAPL", [NewsDigestItem(title="AAPL #1", source="Wire", published_at=t1)])
    first = await detector.poll_news(("US.NVDA", "US.AAPL"), at=t1)
    assert [(t.symbol, t.details["headline"]) for t in first] == [
        ("US.AAPL", "AAPL #1"),
        ("US.NVDA", "NVDA #1"),
    ]

    # At +6m (within 20m cooldown): flat US.NVDA is suppressed, held US.AAPL emits immediately.
    t2 = T0 + timedelta(minutes=6)
    broker.set_news("US.NVDA", [NewsDigestItem(title="NVDA #2", source="Wire", published_at=t2)])
    broker.set_news("US.AAPL", [NewsDigestItem(title="AAPL #2", source="Wire", published_at=t2)])
    second = await detector.poll_news(("US.NVDA", "US.AAPL"), at=t2)
    assert [(t.symbol, t.details["headline"]) for t in second] == [("US.AAPL", "AAPL #2")]

    # At +23m (20m after t1): suppressed "NVDA #2" was already marked seen so it does not replay.
    t3 = T0 + timedelta(minutes=23)
    after_no_new = await detector.poll_news(("US.NVDA",), at=t3)
    assert after_no_new == []

    # A brand new headline after cooldown expires emits normally.
    t4 = T0 + timedelta(minutes=26)
    broker.set_news("US.NVDA", [NewsDigestItem(title="NVDA #3", source="Wire", published_at=t4)])
    after_new = await detector.poll_news(("US.NVDA",), at=t4)
    assert [(t.symbol, t.details["headline"]) for t in after_new] == [("US.NVDA", "NVDA #3")]


def test_legacy_v1_trigger_config_disables_flat_cooldowns() -> None:
    assert LEGACY_V1_TRIGGER_CONFIG.flat_bar_close_cooldown_s == 0.0
    assert LEGACY_V1_TRIGGER_CONFIG.flat_news_cooldown_s == 0.0
