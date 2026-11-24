import pytest

from drover.broker.base import BrokerAuthError, BrokerTransportError
from drover.broker.fake import FakeBroker
from drover.core.models import MarketSnapshot, ScreenedStock, SectorMover, WatchlistEntry
from drover.screener import (
    ScreenerConfig,
    candidates_to_watchlist,
    reconcile_watchlist,
    run_quant_screen,
)


def _stock(
    symbol: str,
    *,
    price: float = 100.0,
    chg_1d: float = 2.0,
    chg_20d: float = 8.0,
    amp_1d: float = 3.0,
    turnover_1d: float = 300_000_000.0,
    avg_turnover_20d: float = 100_000_000.0,
    market_cap: float = 20_000_000_000.0,
) -> ScreenedStock:
    return ScreenedStock(
        symbol=symbol,
        name=symbol.removeprefix("US."),
        last_price=price,
        market_cap=market_cap,
        change_1d_pct=chg_1d,
        change_20d_pct=chg_20d,
        amplitude_1d_pct=amp_1d,
        turnover_1d=turnover_1d,
        avg_turnover_20d=avg_turnover_20d,
    )


def _snap(
    symbol: str,
    *,
    last_price: float = 102.0,
    prev_close: float = 100.0,
    high: float = 104.0,
    low: float = 99.0,
    volume_ratio: float = 1.5,
    amplitude_pct: float = 4.0,
    equity_valid: bool = True,
    suspended: bool = False,
    sec_status: str = "NORMAL",
    pre_price: float | None = None,
    pre_change_pct: float | None = None,
    pre_high: float | None = None,
    pre_low: float | None = None,
    pre_turnover: float = 0.0,
    pre_amplitude_pct: float = 0.0,
) -> MarketSnapshot:
    return MarketSnapshot(
        symbol=symbol,
        name=symbol.removeprefix("US."),
        last_price=last_price,
        prev_close=prev_close,
        open=prev_close,
        high=high,
        low=low,
        volume=1_000_000,
        turnover=last_price * 1_000_000,
        amplitude_pct=amplitude_pct,
        volume_ratio=volume_ratio,
        market_cap=20_000_000_000.0,
        equity_valid=equity_valid,
        suspended=suspended,
        sec_status=sec_status,
        pre_price=pre_price,
        pre_change_pct=pre_change_pct,
        pre_high=pre_high,
        pre_low=pre_low,
        pre_turnover=pre_turnover,
        pre_amplitude_pct=pre_amplitude_pct,
    )


async def test_quant_screen_filters_invalid_and_ranks_pre_and_post_open() -> None:
    broker = FakeBroker()
    broker.set_screened_stocks(
        [
            _stock("US.SPY", price=600.0),
            _stock("US.NVDA", price=150.0, chg_20d=18.0, avg_turnover_20d=40_000_000_000.0),
            _stock("US.AMD", price=160.0, chg_20d=10.0, avg_turnover_20d=5_000_000_000.0),
            _stock("US.CRASH", price=80.0, chg_1d=-12.0, chg_20d=-20.0),
            _stock("US.HALT", price=50.0),
            _stock("US.ETF", price=45.0),
        ]
    )
    broker.set_market_snapshots(
        [
            _snap(
                "US.NVDA",
                last_price=150.0,
                prev_close=145.0,
                high=153.0,
                low=147.0,
                volume_ratio=3.2,
                pre_price=152.0,
                pre_change_pct=4.8,
                pre_high=153.5,
                pre_low=149.0,
                pre_turnover=6_000_000_000.0,
                pre_amplitude_pct=3.1,
            ),
            _snap(
                "US.AMD",
                last_price=163.0,
                prev_close=160.0,
                volume_ratio=1.8,
                amplitude_pct=2.2,
                pre_price=162.5,
                pre_change_pct=1.56,
                pre_turnover=300_000_000.0,
                pre_amplitude_pct=2.0,
            ),
            _snap(
                "US.CRASH",
                last_price=70.0,
                prev_close=80.0,
                volume_ratio=2.8,
                pre_price=71.0,
                pre_change_pct=-11.25,
                pre_turnover=50_000_000.0,
                pre_amplitude_pct=5.0,
            ),
            _snap("US.HALT", suspended=True),
            _snap("US.ETF", equity_valid=False),
        ]
    )
    broker.set_sector_movers(
        [
            SectorMover(
                plate_code="US.SEMI",
                plate_name="Semiconductors",
                change_pct=2.8,
                turnover=10e9,
                leaders=("US.NVDA",),
            )
        ]
    )
    cfg = ScreenerConfig(shortlist_candidates=10)

    pre = await run_quant_screen(broker, cfg, phase="pre_open")
    post = await run_quant_screen(broker, cfg, phase="post_open")

    assert [c.symbol for c in pre.candidates] == ["US.NVDA", "US.AMD", "US.CRASH"]
    assert pre.candidates[0].last_price == pytest.approx(152.0)
    assert pre.candidates[0].sector_name == "Semiconductors"
    assert pre.candidates[0].seed_stop_price < pre.candidates[0].last_price
    assert [c.symbol for c in post.candidates] == ["US.NVDA", "US.AMD", "US.CRASH"]
    assert post.candidates[0].last_price == pytest.approx(150.0)


async def test_quant_screen_tolerates_sector_transport_error_but_propagates_auth() -> None:
    class FlakySectorBroker(FakeBroker):
        def __init__(self, exc: Exception) -> None:
            super().__init__()
            self._exc = exc

        async def get_sector_movers(
            self, limit: int = 8, leaders_per_sector: int = 3, *, pre_market: bool = False
        ) -> list[SectorMover]:
            raise self._exc

    broker = FlakySectorBroker(BrokerTransportError("plate endpoint down"))
    broker.set_screened_stocks([_stock("US.NVDA")])
    broker.set_market_snapshots([_snap("US.NVDA")])

    result = await run_quant_screen(broker, phase="post_open")
    assert [c.symbol for c in result.candidates] == ["US.NVDA"]
    assert result.sector_movers == ()

    auth_broker = FlakySectorBroker(BrokerAuthError("expired"))
    auth_broker.set_screened_stocks([_stock("US.NVDA")])
    with pytest.raises(BrokerAuthError):
        await run_quant_screen(auth_broker)


def _entry(symbol: str, score: float, *, stop: float | None = 90.0) -> WatchlistEntry:
    return WatchlistEntry(
        symbol=symbol,
        thesis=f"Thesis for {symbol}",
        watch_levels=(105.0, 95.0),
        stop_price=stop,
        screen_score=score,
    )


def test_reconcile_enforces_pins_size_bounds_stop_sanitation_and_post_open_cap() -> None:
    cfg = ScreenerConfig(
        min_watchlist_size=8,
        max_watchlist_size=10,
        max_post_open_replacements=4,
    )
    prior = [_entry(f"US.OLD{i}", 0.90 - i * 0.02) for i in range(10)]
    # Propose wholesale replacement with 10 new picks (none from prior), plus regime symbol SPY.
    proposed = [_entry("US.SPY", 0.99), *(_entry(f"US.NEW{i}", 0.98 - i * 0.01) for i in range(10))]
    # Pin OLD9 (the lowest-scored prior name) and an off-watchlist holding US.HELD.
    # Also mark US.OLD0 with an invalid stop above live price so reconcile clears stop_price.
    quotes = {
        **{f"US.OLD{i}": 100.0 for i in range(10)},
        **{f"US.NEW{i}": 100.0 for i in range(10)},
        "US.OLD0": 85.0,
        "US.HELD": 100.0,
    }

    reconciled = reconcile_watchlist(
        proposed,
        prior_watchlist=prior,
        pinned_symbols={"US.OLD9", "US.HELD"},
        quotes_by_symbol=quotes,
        phase="post_open",
        config=cfg,
    )

    syms = {entry.symbol for entry in reconciled}
    assert len(reconciled) == 10
    assert "US.SPY" not in syms
    assert "US.HELD" in syms
    assert "US.OLD9" in syms
    new_added = [s for s in syms if s.startswith("US.NEW")]
    old_flat_kept = [s for s in syms if s.startswith("US.OLD") and s != "US.OLD9"]
    assert len(new_added) <= 4
    assert len(old_flat_kept) >= 9 - 4  # at most 4 prior flat symbols dropped
    old0 = next(e for e in reconciled if e.symbol == "US.OLD0")
    assert old0.stop_price is None


def test_reconcile_backfills_pre_open_to_min_size_from_quant_candidates() -> None:
    cfg = ScreenerConfig(min_watchlist_size=4, max_watchlist_size=6)
    from drover.screener.ranker import RankedCandidate

    ranked = [
        RankedCandidate(
            symbol=f"US.S{i}",
            last_price=100.0,
            move_pct=2.0,
            change_20d_pct=5.0,
            rvol=1.5,
            range_pct=2.0,
            avg_turnover_20d=1e8,
            market_cap=1e10,
            screen_score=0.9 - i * 0.1,
            seed_watch_levels=(102.0, 98.0),
            seed_stop_price=96.0,
        )
        for i in range(5)
    ]

    result = reconcile_watchlist(
        [_entry("US.S0", 0.95)],
        prior_watchlist=(),
        pinned_symbols=(),
        quotes_by_symbol={f"US.S{i}": 100.0 for i in range(5)},
        phase="pre_open",
        config=cfg,
        fallback_candidates=ranked,
    )

    assert len(result) == 4
    assert result[0].symbol == "US.S0"
    assert len(candidates_to_watchlist(ranked, count=2)) == 2


def test_reconcile_backfills_post_open_respecting_replacement_cap() -> None:
    cfg = ScreenerConfig(
        min_watchlist_size=4,
        max_watchlist_size=6,
        max_post_open_replacements=2,
    )
    prior = [_entry(f"US.OLD{i}", 0.70 - i * 0.05) for i in range(2)]
    from drover.screener.ranker import RankedCandidate

    ranked = [
        RankedCandidate(
            symbol=f"US.NEW{i}",
            last_price=100.0,
            move_pct=2.0,
            change_20d_pct=5.0,
            rvol=1.5,
            range_pct=2.0,
            avg_turnover_20d=1e8,
            market_cap=1e10,
            screen_score=0.9 - i * 0.05,
            seed_watch_levels=(102.0, 98.0),
            seed_stop_price=96.0,
        )
        for i in range(4)
    ]

    result = reconcile_watchlist(
        [_entry("US.OLD0", 0.75)],
        prior_watchlist=prior,
        pinned_symbols=(),
        quotes_by_symbol={
            **{f"US.OLD{i}": 100.0 for i in range(2)},
            **{f"US.NEW{i}": 100.0 for i in range(4)},
        },
        phase="post_open",
        config=cfg,
        fallback_candidates=ranked,
    )

    syms = {e.symbol for e in result}
    assert len(result) == 4
    assert {"US.OLD0", "US.OLD1"} <= syms
    assert len(syms - {"US.OLD0", "US.OLD1"}) == 2


async def test_pre_open_dormant_stock_does_not_inherit_cash_rvol() -> None:
    broker = FakeBroker()
    broker.set_screened_stocks(
        [
            _stock("US.ACTIVE", price=100.0, avg_turnover_20d=500_000_000.0),
            _stock("US.DORMANT", price=100.0, avg_turnover_20d=500_000_000.0),
        ]
    )
    broker.set_market_snapshots(
        [
            _snap(
                "US.ACTIVE",
                last_price=100.0,
                prev_close=100.0,
                volume_ratio=1.0,
                pre_price=103.0,
                pre_change_pct=3.0,
                pre_turnover=25_000_000.0,
                pre_amplitude_pct=2.0,
            ),
            _snap(
                "US.DORMANT",
                last_price=102.0,
                prev_close=100.0,
                volume_ratio=3.5,
                amplitude_pct=4.5,
                pre_price=None,
            ),
        ]
    )

    pre = await run_quant_screen(broker, ScreenerConfig(shortlist_candidates=5), phase="pre_open")

    assert [c.symbol for c in pre.candidates] == ["US.ACTIVE", "US.DORMANT"]
    assert pre.candidates[0].rvol == pytest.approx(0.05)
    assert pre.candidates[1].rvol == 0.0
    assert pre.candidates[1].move_pct == 0.0


def test_reconcile_post_open_bootstrap_allows_unrestricted_flat_replacement() -> None:
    cfg = ScreenerConfig(
        min_watchlist_size=4,
        max_watchlist_size=4,
        max_post_open_replacements=1,
    )
    prior = [_entry("US.HELD", 0.8), *(_entry(f"US.OLD{i}", 0.9 - i * 0.05) for i in range(3))]
    proposed = [_entry(f"US.NEW{i}", 0.95 - i * 0.02, stop=90.0 if i else 110.0) for i in range(4)]

    reconciled = reconcile_watchlist(
        proposed,
        prior_watchlist=prior,
        pinned_symbols={"US.HELD"},
        quotes_by_symbol={
            "US.HELD": 100.0,
            **{f"US.OLD{i}": 100.0 for i in range(3)},
            **{f"US.NEW{i}": 100.0 for i in range(4)},
        },
        phase="post_open",
        bootstrap=True,
        config=cfg,
    )

    assert {e.symbol for e in reconciled} == {"US.HELD", "US.NEW0", "US.NEW1", "US.NEW2"}
    new0 = next(e for e in reconciled if e.symbol == "US.NEW0")
    assert new0.stop_price is None


async def test_overextended_gap_ranks_below_constructive_move() -> None:
    broker = FakeBroker()
    broker.set_screened_stocks(
        [
            _stock("US.CONSTRUCTIVE", price=100.0, chg_1d=6.0, chg_20d=8.0, avg_turnover_20d=5e8),
            _stock("US.PARABOLIC", price=100.0, chg_1d=24.0, chg_20d=8.0, avg_turnover_20d=5e8),
        ]
    )
    broker.set_market_snapshots(
        [
            _snap("US.CONSTRUCTIVE", last_price=106.0, prev_close=100.0, volume_ratio=2.0),
            _snap("US.PARABOLIC", last_price=124.0, prev_close=100.0, volume_ratio=2.0),
        ]
    )

    result = await run_quant_screen(
        broker, ScreenerConfig(shortlist_candidates=5), phase="post_open"
    )

    assert [c.symbol for c in result.candidates] == ["US.CONSTRUCTIVE", "US.PARABOLIC"]


async def test_quant_screen_caps_single_sector_and_backfills() -> None:
    broker = FakeBroker()
    semis = [f"US.SEMI{i}" for i in range(5)]
    others = ["US.HEALTH", "US.RETAIL", "US.FIN"]
    broker.set_screened_stocks(
        [_stock(sym, chg_20d=20.0 - i, avg_turnover_20d=5e8) for i, sym in enumerate(semis)]
        + [_stock(sym, chg_20d=5.0, avg_turnover_20d=1e8) for sym in others]
    )
    broker.set_market_snapshots(
        [_snap(sym, last_price=106.0, prev_close=100.0, volume_ratio=3.0) for sym in semis]
        + [_snap(sym, last_price=102.0, prev_close=100.0, volume_ratio=1.2) for sym in others]
    )
    broker.set_sector_movers(
        [
            SectorMover(
                plate_code="US.SEMI",
                plate_name="Semiconductors",
                change_pct=4.0,
                turnover=20e9,
                leaders=tuple(semis),
            )
        ]
    )

    capped = await run_quant_screen(
        broker,
        ScreenerConfig(shortlist_candidates=5),
        phase="post_open",
    )
    assert len(capped.candidates) == 5
    semi_picked = [c for c in capped.candidates if c.sector_name == "Semiconductors"]
    assert len(semi_picked) == 3
    assert {"US.HEALTH", "US.RETAIL", "US.FIN"} & {c.symbol for c in capped.candidates}

    # Explicit cap=2 admits all 3 non-sector stocks before backfilling overflow Semiconductors.
    strict = await run_quant_screen(
        broker,
        ScreenerConfig(shortlist_candidates=7, max_candidates_per_sector=2),
        phase="post_open",
    )
    assert len(strict.candidates) == 7
    assert set(others) <= {c.symbol for c in strict.candidates}
    assert sum(1 for c in strict.candidates if c.sector_name == "Semiconductors") == 4
