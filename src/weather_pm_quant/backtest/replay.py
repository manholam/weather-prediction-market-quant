"""Causal event replay with a switchable visibility rule.

Forecast rows, book snapshots and observations are merged into one stream ordered by ``known_at``
(ties: forecast, then snapshot, then observation, so a row known at the decision instant is
visible). Each snapshot is a decision point: the strategy asks the feed for the latest forecast
of the snapshot's target date, plans fills against the book, and the position settles when the
observation event arrives.

The two modes differ only in what the forecast feed holds when the strategy asks:

* ``guarded``: the feed is filled event by event, so only rows with ``known_at`` at or before the
  decision are present;
* ``leaky``: the feed is pre-loaded with every row, the way a join on the target date alone
  behaves, so a row published after the decision can be returned.

The strategy code is identical in both modes.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from weather_pm_quant.backtest.fills import TradeConfig, plan_trades, settle_pnl
from weather_pm_quant.markets import implied_distribution, normal_bucket_probs
from weather_pm_quant.schemas import Fill, Forecast, MarketSnapshot, Observation

Mode = Literal["guarded", "leaky"]

_FORECAST, _SNAPSHOT, _OBSERVATION = 0, 1, 2


@dataclass(frozen=True)
class ReplayConfig:
    """Replay settings: visibility ``mode``, forecast ``sigma`` (deg C) and the trade rules."""

    mode: Mode = "guarded"
    sigma: float = 2.0
    trade: TradeConfig = field(default_factory=TradeConfig)

    def __post_init__(self) -> None:
        if self.mode not in ("guarded", "leaky"):
            raise ValueError("mode must be 'guarded' or 'leaky'")
        if self.sigma <= 0.0:
            raise ValueError("sigma must be positive")


class ForecastFeed:
    """Forecast rows by target date; ``latest`` returns the most recently known row."""

    def __init__(self) -> None:
        self._rows: dict[date, list[Forecast]] = {}

    def add(self, forecast: Forecast) -> None:
        self._rows.setdefault(forecast.target_local_date, []).append(forecast)

    def latest(self, target: date) -> Forecast | None:
        rows = self._rows.get(target)
        if not rows:
            return None
        return max(rows, key=lambda f: f.known_at)


@dataclass(frozen=True)
class DayResult:
    """One settled decision day. ``forecast_known_at`` is ``None`` if no forecast was available."""

    target: date
    decision_at: datetime
    forecast_known_at: datetime | None
    forecast_c: float | None
    fills: tuple[Fill, ...]
    pnl: float
    implied_mean: float
    outcome_c: float


@dataclass(frozen=True)
class ReplayResult:
    config: ReplayConfig
    days: tuple[DayResult, ...]

    @property
    def pnl(self) -> NDArray[np.float64]:
        return np.array([d.pnl for d in self.days], dtype=np.float64)

    @property
    def cumulative_pnl(self) -> NDArray[np.float64]:
        return np.cumsum(self.pnl)

    @property
    def n_fills(self) -> int:
        return sum(len(d.fills) for d in self.days)


@dataclass(frozen=True)
class _Pending:
    snapshot: MarketSnapshot
    fills: tuple[Fill, ...]
    forecast: Forecast | None
    implied_mean: float


def replay(
    forecasts: Iterable[Forecast],
    snapshots: Iterable[MarketSnapshot],
    observations: Iterable[Observation],
    cfg: ReplayConfig,
) -> ReplayResult:
    """Replay the event stream and return one :class:`DayResult` per settled day."""
    forecast_rows = tuple(forecasts)
    events: list[tuple[datetime, int, int, Forecast | MarketSnapshot | Observation]] = []
    for i, f in enumerate(forecast_rows):
        events.append((f.known_at, _FORECAST, i, f))
    for j, s in enumerate(snapshots):
        events.append((s.known_at, _SNAPSHOT, j, s))
    for k, o in enumerate(observations):
        events.append((o.known_at, _OBSERVATION, k, o))
    events.sort(key=lambda e: (e[0], e[1], e[2]))

    feed = ForecastFeed()
    if cfg.mode == "leaky":
        for f in forecast_rows:
            feed.add(f)

    pending: dict[date, _Pending] = {}
    days: list[DayResult] = []
    for _, _, _, payload in events:
        if isinstance(payload, Forecast):
            if cfg.mode == "guarded":
                feed.add(payload)
        elif isinstance(payload, MarketSnapshot):
            fc = feed.latest(payload.target_local_date)
            fills: tuple[Fill, ...] = ()
            if fc is not None:
                buckets = [q.bucket for q in payload.quotes]
                probs = normal_bucket_probs(buckets, fc.tmax_c, cfg.sigma)
                fills = plan_trades(payload, probs, cfg.trade)
            implied = implied_distribution(payload).mean
            pending[payload.target_local_date] = _Pending(payload, fills, fc, implied)
        else:
            entry = pending.pop(payload.local_date, None)
            if entry is None:
                continue
            winner = entry.snapshot.settle_index(payload.tmax_c)
            pnl = sum(settle_pnl(f, f.bucket_index == winner) for f in entry.fills)
            fc = entry.forecast
            days.append(
                DayResult(
                    payload.local_date,
                    entry.snapshot.known_at,
                    None if fc is None else fc.known_at,
                    None if fc is None else fc.tmax_c,
                    entry.fills,
                    float(pnl),
                    entry.implied_mean,
                    payload.tmax_c,
                )
            )
    days.sort(key=lambda d: d.target)
    return ReplayResult(cfg, tuple(days))
