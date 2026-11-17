"""Zero-credit local preset backtest engine on cached Moomoo 15m and daily bars."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from enum import StrEnum
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict

from drover.core.models import Bar, BarInterval

NEW_YORK = ZoneInfo("America/New_York")
_RTH_AFTER_OPEN = time(9, 30)
_FIRST_RTH_CLOSE = time(9, 45)
_RTH_CLOSE = time(16, 0)
_ORB_ENTRY_START = time(10, 0)
_VWAP_ENTRY_START = time(10, 15)
_INTRADAY_ENTRY_CUTOFF = time(14, 30)
_PRE_CLOSE_TIME = time(15, 45)
_MAX_ORB_RANGE_FRAC = 0.08
_MIN_SESSION_BARS = 4

type ExitReason = Literal["stop", "target", "session_close", "time_exit", "end_of_sample"]


class BacktestPreset(StrEnum):
    """Built-in strategy presets evaluated without LLM credits."""

    ORB_BREAKOUT = "orb_breakout"
    VWAP_PULLBACK = "vwap_pullback"
    MOMENTUM_SWING = "momentum_swing"


_PRESET_INTERVAL: dict[BacktestPreset, BarInterval] = {
    BacktestPreset.ORB_BREAKOUT: BarInterval.M15,
    BacktestPreset.VWAP_PULLBACK: BarInterval.M15,
    BacktestPreset.MOMENTUM_SWING: BarInterval.DAY,
}

_PRESET_DEFAULT_DAYS: dict[BacktestPreset, int] = {
    BacktestPreset.ORB_BREAKOUT: 20,
    BacktestPreset.VWAP_PULLBACK: 20,
    BacktestPreset.MOMENTUM_SWING: 120,
}


def preset_interval(preset: BacktestPreset) -> BarInterval:
    """Return the native bar interval required by `preset`."""
    return _PRESET_INTERVAL[preset]


def preset_default_days(preset: BacktestPreset) -> int:
    """Return the default trading-day lookback for `preset`."""
    return _PRESET_DEFAULT_DAYS[preset]


class BacktestTrade(BaseModel):
    """One simulated round-trip trade scored at a specific per-leg cost assumption."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    return_pct: float
    r_multiple: float
    exit_reason: ExitReason


class CostSensitivityRow(BaseModel):
    """Summary metrics evaluated under one per-leg transaction cost assumption."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cost_bps: float
    net_return_pct: float
    avg_r: float
    max_drawdown_pct: float


class BacktestSummary(BaseModel):
    """Compact preset backtest result returned to callers and Shortlist tools."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    preset: BacktestPreset
    interval: BarInterval
    bar_count: int
    start_time: datetime | None
    end_time: datetime | None
    cost_bps: float
    trade_count: int
    win_rate_pct: float
    avg_return_pct: float
    avg_r: float
    profit_factor: float | None
    net_return_pct: float
    max_drawdown_pct: float
    trades: tuple[BacktestTrade, ...]
    sensitivity: tuple[CostSensitivityRow, ...]


@dataclass(frozen=True)
class _RawTrade:
    entry_time: datetime
    exit_time: datetime
    raw_entry: float
    raw_exit: float
    initial_stop: float
    exit_reason: ExitReason


def run_preset_backtest(
    symbol: str,
    bars: Sequence[Bar],
    preset: BacktestPreset,
    *,
    cost_bps: float = 5.0,
    sensitivity_bps: Sequence[float] = (0.0, 5.0, 10.0),
) -> BacktestSummary:
    """Evaluate `preset` on `bars` with next-bar-open fills and conservative stops."""
    if not math.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError(f"cost_bps must be finite and >= 0, got {cost_bps}")
    for bps in sensitivity_bps:
        if not math.isfinite(bps) or bps < 0:
            raise ValueError(f"sensitivity cost_bps must be finite and >= 0, got {bps}")

    interval = preset_interval(preset)
    clean_bars = _prepare_bars(symbol, bars, interval)
    raw_trades = _simulate_preset(clean_bars, preset)

    trades, net_ret, avg_r, max_dd, win_rate, avg_ret, pf = _score_trades(raw_trades, cost_bps)
    sens_rows = tuple(
        _build_sensitivity_row(raw_trades, bps) for bps in dict.fromkeys(sensitivity_bps)
    )
    return BacktestSummary(
        symbol=symbol,
        preset=preset,
        interval=interval,
        bar_count=len(clean_bars),
        start_time=clean_bars[0].end if clean_bars else None,
        end_time=clean_bars[-1].end if clean_bars else None,
        cost_bps=cost_bps,
        trade_count=len(trades),
        win_rate_pct=win_rate,
        avg_return_pct=avg_ret,
        avg_r=avg_r,
        profit_factor=pf,
        net_return_pct=net_ret,
        max_drawdown_pct=max_dd,
        trades=trades,
        sensitivity=sens_rows,
    )


def _prepare_bars(symbol: str, bars: Sequence[Bar], interval: BarInterval) -> list[Bar]:
    by_end: dict[datetime, Bar] = {}
    for bar in bars:
        if bar.symbol != symbol:
            raise ValueError(f"bar symbol {bar.symbol!r} does not match expected {symbol!r}")
        if bar.interval is not interval:
            raise ValueError(
                f"bar interval {bar.interval.value!r} does not match preset interval "
                f"{interval.value!r}"
            )
        by_end[bar.end] = bar
    return [by_end[ts] for ts in sorted(by_end)]


def _simulate_preset(bars: Sequence[Bar], preset: BacktestPreset) -> list[_RawTrade]:
    if not bars:
        return []
    if preset is BacktestPreset.MOMENTUM_SWING:
        return _simulate_momentum_swing(bars)
    return _simulate_intraday_preset(bars, preset)


def _is_valid_opening_session(session: Sequence[Bar]) -> bool:
    return (
        len(session) >= _MIN_SESSION_BARS
        and session[0].end.astimezone(NEW_YORK).time() == _FIRST_RTH_CLOSE
    )


def _group_regular_sessions(bars: Sequence[Bar]) -> tuple[list[Bar], list[tuple[int, list[Bar]]]]:
    regular = [
        bar for bar in bars if _RTH_AFTER_OPEN < bar.end.astimezone(NEW_YORK).time() <= _RTH_CLOSE
    ]
    sessions: list[tuple[int, list[Bar]]] = []
    current_date: date | None = None
    current_start = 0
    current_bars: list[Bar] = []
    for idx, bar in enumerate(regular):
        ny_date = bar.end.astimezone(NEW_YORK).date()
        if ny_date != current_date:
            if _is_valid_opening_session(current_bars):
                sessions.append((current_start, current_bars))
            current_date = ny_date
            current_start = idx
            current_bars = [bar]
        else:
            current_bars.append(bar)
    if _is_valid_opening_session(current_bars):
        sessions.append((current_start, current_bars))
    return regular, sessions


def _simulate_intraday_preset(bars: Sequence[Bar], preset: BacktestPreset) -> list[_RawTrade]:
    regular, sessions = _group_regular_sessions(bars)
    trades: list[_RawTrade] = []
    for global_start, session in sessions:
        trade = (
            _run_orb_session(regular, global_start, session)
            if preset is BacktestPreset.ORB_BREAKOUT
            else _run_vwap_session(session)
        )
        if trade is not None:
            trades.append(trade)
    return trades


def _run_orb_session(
    regular: Sequence[Bar], global_start: int, session: Sequence[Bar]
) -> _RawTrade | None:
    orb_high = session[0].high
    orb_low = session[0].low
    if orb_low <= 0 or orb_high <= orb_low:
        return None
    if (orb_high - orb_low) / orb_low > _MAX_ORB_RANGE_FRAC:
        return None

    for i in range(1, len(session) - 1):
        bar = session[i]
        bar_t = bar.end.astimezone(NEW_YORK).time()
        if bar_t < _ORB_ENTRY_START or bar_t > _INTRADAY_ENTRY_CUTOFF:
            continue
        global_idx = global_start + i
        vol_window = regular[max(0, global_idx - 20) : global_idx]
        avg_vol = sum(b.volume for b in vol_window) / len(vol_window) if vol_window else 0.0
        if bar.close <= orb_high:
            continue
        if avg_vol > 0 and bar.volume < 1.2 * avg_vol:
            continue
        raw_entry = session[i + 1].open
        if raw_entry <= orb_low:
            return None
        stop = max(orb_low, raw_entry * 0.96)
        target = raw_entry + 2.0 * (raw_entry - stop)
        return _simulate_intraday_position(
            session, entry_idx=i + 1, stop_price=stop, take_profit_price=target
        )
    return None


def _session_vwap(session: Sequence[Bar]) -> list[float]:
    values: list[float] = []
    cum_pv = 0.0
    cum_v = 0.0
    for bar in session:
        vol = float(max(bar.volume, 1))
        typical = (bar.high + bar.low + bar.close) / 3.0
        cum_pv += typical * vol
        cum_v += vol
        values.append(cum_pv / cum_v)
    return values


def _run_vwap_session(session: Sequence[Bar]) -> _RawTrade | None:
    vwap = _session_vwap(session)
    for i in range(2, len(session) - 1):
        bar = session[i]
        bar_t = bar.end.astimezone(NEW_YORK).time()
        if bar_t < _VWAP_ENTRY_START or bar_t > _INTRADAY_ENTRY_CUTOFF:
            continue
        pullback_low = min(session[i - 1].low, bar.low)
        bullish_reclaim = (
            bar.close > session[0].open
            and vwap[i] > vwap[1]
            and pullback_low <= vwap[i] * 1.003
            and bar.close > vwap[i]
            and bar.close > bar.open
        )
        if not bullish_reclaim:
            continue
        raw_entry = session[i + 1].open
        stop_ref = pullback_low * 0.998
        if raw_entry <= 0 or stop_ref >= raw_entry:
            continue
        stop = max(stop_ref, raw_entry * 0.965)
        target = raw_entry + 2.0 * (raw_entry - stop)
        return _simulate_intraday_position(
            session, entry_idx=i + 1, stop_price=stop, take_profit_price=target
        )
    return None


def _check_intrabar_exit(
    bar: Bar,
    *,
    stop_price: float,
    take_profit_price: float | None,
    check_open: bool,
) -> tuple[float, Literal["stop", "target"]] | None:
    if check_open:
        if bar.open <= stop_price:
            return bar.open, "stop"
        if take_profit_price is not None and bar.open >= take_profit_price:
            return bar.open, "target"
    # Always resolve stops before profit targets on bars spanning both levels.
    if bar.low <= stop_price:
        return stop_price, "stop"
    if take_profit_price is not None and bar.high >= take_profit_price:
        return take_profit_price, "target"
    return None


def _simulate_intraday_position(
    session: Sequence[Bar],
    *,
    entry_idx: int,
    stop_price: float,
    take_profit_price: float,
) -> _RawTrade:
    entry_bar = session[entry_idx]
    for j in range(entry_idx, len(session)):
        bar = session[j]
        hit = _check_intrabar_exit(
            bar,
            stop_price=stop_price,
            take_profit_price=take_profit_price,
            check_open=(j > entry_idx),
        )
        if hit is not None:
            return _RawTrade(
                entry_time=entry_bar.end,
                exit_time=bar.end,
                raw_entry=entry_bar.open,
                raw_exit=hit[0],
                initial_stop=stop_price,
                exit_reason=hit[1],
            )
        bar_time = bar.end.astimezone(NEW_YORK).time()
        if bar_time >= _PRE_CLOSE_TIME:
            exit_bar = session[j + 1] if j + 1 < len(session) else bar
            exit_px = exit_bar.open if j + 1 < len(session) else bar.close
            return _RawTrade(
                entry_time=entry_bar.end,
                exit_time=exit_bar.end,
                raw_entry=entry_bar.open,
                raw_exit=exit_px,
                initial_stop=stop_price,
                exit_reason="session_close",
            )
        if j == len(session) - 1:
            return _RawTrade(
                entry_time=entry_bar.end,
                exit_time=bar.end,
                raw_entry=entry_bar.open,
                raw_exit=bar.close,
                initial_stop=stop_price,
                exit_reason="end_of_sample",
            )
    raise AssertionError("unreachable")  # pragma: no cover


def _simulate_momentum_swing(bars: Sequence[Bar]) -> list[_RawTrade]:
    if len(bars) < 22:
        return []
    trades: list[_RawTrade] = []
    i = 20
    while i < len(bars) - 1:
        window = bars[i - 20 : i]
        high_20 = max(b.high for b in window)
        vol_20 = sum(b.volume for b in window) / 20.0
        sig_bar = bars[i]
        if sig_bar.close <= high_20 or (vol_20 > 0 and sig_bar.volume < 1.15 * vol_20):
            i += 1
            continue
        raw_entry = bars[i + 1].open
        if raw_entry <= 0:
            i += 1
            continue
        stop_ref = min(b.low for b in bars[i - 4 : i + 1])
        initial_stop = max(stop_ref, raw_entry * 0.93) if stop_ref < raw_entry else raw_entry * 0.95
        trade, exit_bar_idx = _step_swing_trade(bars, entry_idx=i + 1, initial_stop=initial_stop)
        trades.append(trade)
        i = exit_bar_idx + 1
    return trades


def _step_swing_trade(
    bars: Sequence[Bar], *, entry_idx: int, initial_stop: float
) -> tuple[_RawTrade, int]:
    entry_bar = bars[entry_idx]
    stop = initial_stop
    for j in range(entry_idx, len(bars)):
        bar = bars[j]
        hit = _check_intrabar_exit(
            bar, stop_price=stop, take_profit_price=None, check_open=(j > entry_idx)
        )
        if hit is not None:
            return (
                _RawTrade(
                    entry_time=entry_bar.end,
                    exit_time=bar.end,
                    raw_entry=entry_bar.open,
                    raw_exit=hit[0],
                    initial_stop=initial_stop,
                    exit_reason=hit[1],
                ),
                j,
            )
        if (j - entry_idx + 1) >= 10 and j + 1 < len(bars):
            exit_bar = bars[j + 1]
            return (
                _RawTrade(
                    entry_time=entry_bar.end,
                    exit_time=exit_bar.end,
                    raw_entry=entry_bar.open,
                    raw_exit=exit_bar.open,
                    initial_stop=initial_stop,
                    exit_reason="time_exit",
                ),
                j + 1,
            )
        if j == len(bars) - 1:
            return (
                _RawTrade(
                    entry_time=entry_bar.end,
                    exit_time=bar.end,
                    raw_entry=entry_bar.open,
                    raw_exit=bar.close,
                    initial_stop=initial_stop,
                    exit_reason="end_of_sample",
                ),
                j,
            )
        # Ratchet trailing stop only after bar `j` closes so bar `j` cannot trigger on itself.
        stop = max(stop, bar.close * 0.95)
    raise AssertionError("unreachable")  # pragma: no cover


def _build_sensitivity_row(raw_trades: Sequence[_RawTrade], bps: float) -> CostSensitivityRow:
    _, net_ret, avg_r, max_dd, _, _, _ = _score_trades(raw_trades, bps)
    return CostSensitivityRow(
        cost_bps=bps,
        net_return_pct=net_ret,
        avg_r=avg_r,
        max_drawdown_pct=max_dd,
    )


def _score_trades(
    raw_trades: Sequence[_RawTrade], cost_bps: float
) -> tuple[tuple[BacktestTrade, ...], float, float, float, float, float, float | None]:
    if not raw_trades:
        return (), 0.0, 0.0, 0.0, 0.0, 0.0, None

    fee = cost_bps / 10_000.0
    scored: list[BacktestTrade] = []
    equity = 1.0
    peak = 1.0
    max_dd = 0.0
    gross_wins = 0.0
    gross_losses = 0.0
    wins = 0
    total_ret = 0.0
    total_r = 0.0

    for raw in raw_trades:
        eff_entry = raw.raw_entry * (1.0 + fee)
        eff_exit = raw.raw_exit * (1.0 - fee)
        ret_frac = (eff_exit / eff_entry) - 1.0
        ret_pct = ret_frac * 100.0
        planned_risk = max(raw.raw_entry - raw.initial_stop, raw.raw_entry * 1e-4)
        r_mult = (eff_exit - eff_entry) / planned_risk
        scored.append(
            BacktestTrade(
                entry_time=raw.entry_time,
                exit_time=raw.exit_time,
                entry_price=round(eff_entry, 4),
                exit_price=round(eff_exit, 4),
                return_pct=round(ret_pct, 4),
                r_multiple=round(r_mult, 4),
                exit_reason=raw.exit_reason,
            )
        )
        equity *= 1.0 + ret_frac
        peak = max(peak, equity)
        max_dd = max(max_dd, ((peak - equity) / peak) * 100.0)
        total_ret += ret_pct
        total_r += r_mult
        if ret_frac > 0:
            wins += 1
            gross_wins += ret_frac
        elif ret_frac < 0:
            gross_losses += -ret_frac

    n = len(scored)
    pf = round(gross_wins / gross_losses, 4) if gross_losses > 0 else None
    return (
        tuple(scored),
        round((equity - 1.0) * 100.0, 4),
        round(total_r / n, 4),
        round(max_dd, 4),
        round((wins / n) * 100.0, 2),
        round(total_ret / n, 4),
        pf,
    )
