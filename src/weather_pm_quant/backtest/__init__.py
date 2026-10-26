"""Causal replay, fills, Kelly sizing, and the edge-detection machinery."""

from weather_pm_quant.backtest.fills import (
    FillModel,
    TradeConfig,
    execution_price,
    plan_trades,
    settle_pnl,
)
from weather_pm_quant.backtest.kelly import kelly_fraction
from weather_pm_quant.backtest.replay import (
    DayResult,
    ForecastFeed,
    ReplayConfig,
    ReplayResult,
    replay,
)
from weather_pm_quant.backtest.revisions import late_revisions

__all__ = [
    "DayResult",
    "FillModel",
    "ForecastFeed",
    "ReplayConfig",
    "ReplayResult",
    "TradeConfig",
    "execution_price",
    "kelly_fraction",
    "late_revisions",
    "plan_trades",
    "replay",
    "settle_pnl",
]
