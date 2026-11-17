import math
from datetime import UTC, datetime, timedelta

import pytest

from drover.core.models import Bar, BarInterval
from drover.research import (
    BacktestPreset,
    preset_default_days,
    preset_interval,
    run_preset_backtest,
)


def _m15_session(
    day_et: tuple[int, int, int],
    specs: list[tuple[float, float, float, float, int]],
    *,
    offset_hours: int = 5,  # EST default (Nov)
) -> list[Bar]:
    """Build consecutive 15m regular-session bars starting at 09:45 ET close."""
    y, m, d = day_et
    first_close = datetime(y, m, d, 9 + offset_hours, 45, tzinfo=UTC)
    return [
        Bar(
            symbol="US.NVDA",
            interval=BarInterval.M15,
            end=first_close + timedelta(minutes=15 * idx),
            open=opn,
            high=high,
            low=low,
            close=close,
            volume=vol,
        )
        for idx, (opn, high, low, close, vol) in enumerate(specs)
    ]


def _day_bars(
    start: datetime,
    specs: list[tuple[float, float, float, float, int]],
) -> list[Bar]:
    bars: list[Bar] = []
    cur = start
    for opn, high, low, close, vol in specs:
        while cur.weekday() >= 5:
            cur += timedelta(days=1)
        bars.append(
            Bar(
                symbol="US.NVDA",
                interval=BarInterval.DAY,
                end=cur,
                open=opn,
                high=high,
                low=low,
                close=close,
                volume=vol,
            )
        )
        cur += timedelta(days=1)
    return bars


def test_orb_breakout_next_open_fill_conservative_stop_and_cost_sensitivity() -> None:
    # 09:45 ORB [99, 102]; 10:00 breaks close=102.5 > 102; 10:15 enters open=103.0 (stop=99, tp=111)
    # 10:30 crosses BOTH stop=99 and target=111 -> conservative rule forces stop at 99.0.
    bars = _m15_session(
        (2026, 11, 16),
        [
            (100.0, 102.0, 99.0, 101.0, 100_000),  # 09:45
            (101.0, 102.6, 100.8, 102.5, 150_000),  # 10:00 signal (1.5x vol)
            (103.0, 105.0, 102.0, 104.5, 110_000),  # 10:15 entry @ 103.0
            (104.5, 112.0, 98.5, 110.0, 120_000),  # 10:30 ambiguous -> stop hits first!
            (110.0, 110.5, 109.5, 110.2, 80_000),  # 10:45
        ],
    )

    summary = run_preset_backtest("US.NVDA", bars, BacktestPreset.ORB_BREAKOUT, cost_bps=5.0)

    assert summary.trade_count == 1
    trade = summary.trades[0]
    assert trade.exit_reason == "stop"
    assert trade.entry_price == pytest.approx(103.0 * 1.0005)
    assert trade.exit_price == pytest.approx(99.0 * 0.9995)
    assert trade.r_multiple < -1.0
    assert [row.cost_bps for row in summary.sensitivity] == [0.0, 5.0, 10.0]
    rets = [row.net_return_pct for row in summary.sensitivity]
    assert rets[0] > rets[1] > rets[2]


def test_orb_breakout_gap_skip_and_session_close_flatten() -> None:
    # Day 1: signal at 10:00, then 10:15 opens at 98.5 <= orb_low 99.0 -> skipped.
    day1 = _m15_session(
        (2026, 11, 16),
        [
            (100.0, 102.0, 99.0, 101.0, 100_000),  # 09:45
            (101.0, 102.6, 100.8, 102.5, 150_000),  # 10:00 signal
            (98.5, 100.0, 98.0, 99.5, 100_000),  # 10:15 gaps below ORB low
            (99.5, 100.5, 99.0, 100.0, 90_000),  # 10:30
        ],
    )
    # Day 2 full session up to 16:00 ET: breakout holds cleanly and flattens at 16:00 open.
    day2_specs = [
        (100.0, 102.0, 99.0, 101.0, 100_000),  # 09:45
        (101.0, 102.6, 100.8, 102.5, 160_000),  # 10:00 signal
        (103.0, 105.0, 102.5, 104.0, 100_000),  # 10:15 entry
    ]
    day2_specs.extend([(104.0, 105.0, 103.5, 104.2, 80_000) for _ in range(21)])  # -> 15:30
    day2_specs.append((104.2, 105.2, 104.0, 104.8, 90_000))  # 15:45 triggers gate
    day2_specs.append((105.5, 106.0, 105.0, 105.8, 120_000))  # 16:00 exit @ open=105.5
    day2 = _m15_session((2026, 11, 17), day2_specs)

    summary = run_preset_backtest(
        "US.NVDA", [*day1, *day2], BacktestPreset.ORB_BREAKOUT, cost_bps=0.0
    )

    assert summary.trade_count == 1
    assert summary.trades[0].exit_reason == "session_close"
    assert summary.trades[0].entry_price == pytest.approx(103.0)
    assert summary.trades[0].exit_price == pytest.approx(105.5)


def test_vwap_pullback_reclaim_and_downtrend_skip() -> None:
    # Day 1: opening drive establishes rising VWAP, 10:30 pulls back near VWAP and reclaims,
    # 10:45 enters at 104.0 and 11:00 hits 2R target.
    day1 = _m15_session(
        (2026, 11, 16),
        [
            (100.0, 101.0, 99.5, 100.8, 100_000),  # 09:45 vwap ~ 100.43
            (100.8, 105.0, 100.8, 104.5, 200_000),  # 10:00 raises vwap above 102.5
            (104.5, 105.0, 102.0, 102.8, 100_000),  # 10:15 pullback low=102.0 <= vwap*1.003
            (102.6, 104.0, 102.2, 103.8, 120_000),  # 10:30 bullish reclaim above vwap & open
            (104.0, 105.5, 103.5, 105.0, 100_000),  # 10:45 entry @ 104.0 (stop ~101.8, tp ~108.4)
            (105.0, 109.5, 104.8, 109.0, 150_000),  # 11:00 hits 2R target
        ],
    )
    # Day 2: downtrend closing below session open -> 0 trades.
    day2 = _m15_session(
        (2026, 11, 17),
        [
            (100.0, 100.5, 99.0, 99.2, 100_000),
            (99.2, 99.5, 98.0, 98.3, 100_000),
            (98.3, 98.8, 97.5, 98.0, 100_000),
            (98.0, 98.5, 97.0, 97.5, 100_000),
        ],
    )

    summary = run_preset_backtest(
        "US.NVDA", [*day1, *day2], BacktestPreset.VWAP_PULLBACK, cost_bps=0.0
    )

    assert summary.trade_count == 1
    assert summary.trades[0].exit_reason == "target"
    assert summary.trades[0].entry_price == pytest.approx(104.0)
    assert summary.trades[0].return_pct > 0


def test_momentum_swing_time_exit_and_non_retroactive_trail() -> None:
    base_start = datetime(2026, 9, 1, 4, 0, tzinfo=UTC)
    # 20 quiet base days [98, 102]
    specs = [(100.0, 102.0, 98.0, 100.0, 1_000_000) for _ in range(20)]
    # Day 20: 20d breakout close=110.0 > 102.0 with volume expansion
    specs.append((102.0, 111.0, 101.5, 110.0, 1_500_000))
    # Days 21..30 (10 held bars): day 21 opens 111.0, rises strongly on day 21 closing at 120.0
    # (note day 21's own close*0.95 = 114.0 MUST NOT retroactively stop out day 21 low=110.0!).
    specs.append((111.0, 121.0, 110.0, 120.0, 1_200_000))
    specs.extend([(119.5, 122.0, 118.0, 121.0, 1_000_000) for _ in range(9)])
    # Day 31: 10-day time exit triggers at day 31 open=121.5
    specs.append((121.5, 122.5, 120.0, 121.0, 1_000_000))

    summary = run_preset_backtest(
        "US.NVDA", _day_bars(base_start, specs), BacktestPreset.MOMENTUM_SWING, cost_bps=0.0
    )

    assert summary.trade_count == 1
    assert summary.trades[0].exit_reason == "time_exit"
    assert summary.trades[0].entry_price == pytest.approx(111.0)
    assert summary.trades[0].exit_price == pytest.approx(121.5)


def test_backtest_validation_and_empty_inputs() -> None:
    assert preset_interval(BacktestPreset.MOMENTUM_SWING) is BarInterval.DAY
    assert preset_default_days(BacktestPreset.ORB_BREAKOUT) == 20

    empty = run_preset_backtest("US.NVDA", [], BacktestPreset.ORB_BREAKOUT)
    assert empty.trade_count == 0 and empty.bar_count == 0 and empty.max_drawdown_pct == 0.0

    wrong_sym = [
        Bar(
            symbol="US.AMD",
            interval=BarInterval.M15,
            end=datetime(2026, 11, 16, 14, 45, tzinfo=UTC),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.5,
            volume=1_000,
        )
    ]
    with pytest.raises(ValueError, match="symbol"):
        run_preset_backtest("US.NVDA", wrong_sym, BacktestPreset.ORB_BREAKOUT)
    with pytest.raises(ValueError, match="preset interval"):
        run_preset_backtest("US.AMD", wrong_sym, BacktestPreset.MOMENTUM_SWING)
    with pytest.raises(ValueError, match="cost_bps"):
        run_preset_backtest("US.NVDA", [], BacktestPreset.ORB_BREAKOUT, cost_bps=-1.0)
    with pytest.raises(ValueError, match="finite"):
        run_preset_backtest("US.NVDA", [], BacktestPreset.ORB_BREAKOUT, cost_bps=math.nan)
    with pytest.raises(ValueError, match="finite"):
        run_preset_backtest(
            "US.NVDA", [], BacktestPreset.ORB_BREAKOUT, sensitivity_bps=(0.0, math.inf)
        )


def test_orb_breakout_skips_partial_leading_session_and_marks_ongoing_end_of_sample() -> None:
    # Truncated morning session starting at 11:15 ET (no 09:45 ORB bar) must be skipped.
    partial_start = datetime(2026, 11, 16, 16, 15, tzinfo=UTC)
    partial_bars = [
        Bar(
            symbol="US.NVDA",
            interval=BarInterval.M15,
            end=partial_start + timedelta(minutes=15 * i),
            open=100.0 + i,
            high=101.0 + i,
            low=99.5 + i,
            close=100.8 + i,
            volume=150_000,
        )
        for i in range(6)
    ]
    # Ongoing regular session ending at 10:45 ET (< 15:45 ET gate) -> exit_reason=end_of_sample.
    ongoing_bars = _m15_session(
        (2026, 11, 17),
        [
            (100.0, 102.0, 99.0, 101.0, 100_000),  # 09:45 ORB
            (101.0, 102.6, 100.8, 102.5, 200_000),  # 10:00 breakout (>1.2x avg vol)
            (103.0, 104.5, 102.0, 104.0, 100_000),  # 10:15 entry @ 103.0
            (104.0, 105.0, 103.5, 104.5, 90_000),  # 10:30
            (104.5, 105.5, 104.2, 105.0, 95_000),  # 10:45 final bar -> end_of_sample @ 105.0
        ],
    )

    assert (
        run_preset_backtest(
            "US.NVDA", partial_bars, BacktestPreset.ORB_BREAKOUT, cost_bps=0.0
        ).trade_count
        == 0
    )
    summary = run_preset_backtest(
        "US.NVDA", [*partial_bars, *ongoing_bars], BacktestPreset.ORB_BREAKOUT, cost_bps=0.0
    )

    assert summary.trade_count == 1
    assert summary.trades[0].entry_time == ongoing_bars[2].end
    assert summary.trades[0].exit_reason == "end_of_sample"
    assert summary.trades[0].exit_price == pytest.approx(105.0)


def test_vwap_pullback_gap_open_stop_and_session_close() -> None:
    # Day 1: 10:45 entry @ 104.0 (stop ~101.8, tp ~108.4); 11:00 gaps open at 101.0 <= stop!
    day1 = _m15_session(
        (2026, 11, 16),
        [
            (100.0, 101.0, 99.5, 100.8, 100_000),
            (100.8, 105.0, 100.8, 104.5, 200_000),
            (104.5, 105.0, 102.0, 102.8, 100_000),
            (102.6, 104.0, 102.2, 103.8, 120_000),
            (104.0, 105.0, 103.0, 104.5, 100_000),
            (101.0, 110.0, 100.5, 109.0, 140_000),  # Gap open below stop triggers on open
        ],
    )
    # Day 2: enters at 104.0 and holds smoothly until 15:45 -> 16:00 open session_close @ 105.2.
    day2_specs = [
        (100.0, 101.0, 99.5, 100.8, 100_000),
        (100.8, 105.0, 100.8, 104.5, 200_000),
        (104.5, 105.0, 102.0, 102.8, 100_000),
        (102.6, 104.0, 102.2, 103.8, 120_000),
        (104.0, 105.0, 103.2, 104.6, 100_000),  # 10:45 entry @ 104.0
    ]
    day2_specs.extend([(104.6, 105.5, 104.0, 104.8, 80_000) for _ in range(19)])  # -> 15:30
    day2_specs.append((104.8, 105.6, 104.2, 105.0, 90_000))  # 15:45 triggers gate
    day2_specs.append((105.2, 105.8, 105.0, 105.4, 110_000))  # 16:00 exit @ 105.2
    day2 = _m15_session((2026, 11, 17), day2_specs)

    summary = run_preset_backtest(
        "US.NVDA", [*day1, *day2], BacktestPreset.VWAP_PULLBACK, cost_bps=0.0
    )

    assert [t.exit_reason for t in summary.trades] == ["stop", "session_close"]
    assert summary.trades[0].exit_price == pytest.approx(101.0)
    assert summary.trades[1].exit_price == pytest.approx(105.2)


def test_momentum_swing_trailing_stop_and_end_of_sample() -> None:
    base_start = datetime(2026, 9, 1, 4, 0, tzinfo=UTC)
    specs = [(100.0, 102.0, 98.0, 100.0, 1_000_000) for _ in range(20)]
    # Day 20 breakout -> Day 21 entry @ 111.0, closes 120.0 (trail raises to 114.0).
    specs.append((102.0, 111.0, 101.5, 110.0, 1_500_000))
    specs.append((111.0, 121.0, 110.0, 120.0, 1_200_000))
    # Day 22 hits raised trailing stop at 114.0 intrabar.
    specs.append((118.0, 119.0, 113.5, 114.5, 1_000_000))
    # Day 23 quiet; Day 24 breaks above 20d high=121.0 -> Day 25 enters @ 126.0, ends Day 26 @ 127.
    specs.append((114.5, 116.0, 113.0, 115.0, 1_000_000))
    specs.append((115.0, 126.0, 114.5, 125.0, 2_000_000))
    specs.append((126.0, 128.0, 125.0, 127.0, 1_200_000))
    specs.append((127.0, 128.5, 126.0, 127.5, 1_100_000))

    summary = run_preset_backtest(
        "US.NVDA", _day_bars(base_start, specs), BacktestPreset.MOMENTUM_SWING, cost_bps=0.0
    )

    assert [t.exit_reason for t in summary.trades] == ["stop", "end_of_sample"]
    assert summary.trades[0].exit_price == pytest.approx(114.0)
    assert summary.trades[1].entry_price == pytest.approx(126.0)
    assert summary.trades[1].exit_price == pytest.approx(127.5)
