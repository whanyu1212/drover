"""Research backtesting, zero-lookahead replay and evaluation tools."""

from drover.research.backtest import (
    BacktestPreset,
    BacktestSummary,
    BacktestTrade,
    CostSensitivityRow,
    preset_default_days,
    preset_interval,
    run_preset_backtest,
)

__all__ = [
    "BacktestPreset",
    "BacktestSummary",
    "BacktestTrade",
    "CostSensitivityRow",
    "preset_default_days",
    "preset_interval",
    "run_preset_backtest",
]
