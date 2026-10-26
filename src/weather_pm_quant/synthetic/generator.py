"""Synthetic data generator: forecasts, outcomes and market books with a planted edge.

All data here are simulated. All numeric defaults are **hand-picked
round numbers, illustrative only**; none is estimated from, or claimed to match, a real venue
or a real forecast system. There is a single fixed lead (day-ahead) and no lead
dimension.

Generative model, for each target day ``t`` (one synthetic city):

1. Seasonal climatology ``c_t = clim_mean_c + clim_amp_c * sin(2*pi*(doy_t - 110)/365)`` and an
   i.i.d. anomaly ``a_t ~ N(0, anomaly_sd_c^2)`` give the forecast mean ``m_t = c_t + a_t``.
   The forecast is the point forecast ``Forecast.tmax_c = m_t``.
2. The outcome is ``Y_t = m_t + e_t`` with ``e_t ~ N(0, sigma_c^2)``: the forecast is
   calibrated, and ``sigma_c`` is the forecast sigma.
3. The market's implied distribution is ``N(m_t + delta * sigma_c, sigma_c^2)``. ``delta`` is the
   **planted edge**: a constant additive shift of the market-implied mean in units of forecast
   sigma. ``delta = 0`` is an efficient market; ``delta > 0`` means the market is
   too warm by ``delta`` sigma, so the true edge is to fade it. Nothing else varies with time,
   location or price level.
4. Bucket probabilities ``p_b`` of the market distribution over a bucket grid (``n_inner``
   buckets of ``bucket_width_c`` between ``n_inner + 1`` edges centred on ``round(m_t)``, plus
   two open tails) are inflated multiplicatively, ``mid_b = p_b * (1 + overround)``, so the
   mids sum to ``1 + overround``. Quotes are ``mid +/- half_spread`` (the half-spread shrinks
   near 0 and 1 so quotes stay centred on the mid) rounded to ``tick`` and clipped to
   ``[0, 1]``, each with ``depth`` contracts on both sides.

Timestamps (module constants, all illustrative): the day-ahead cycle is 00:00 UTC on
``t - 1``, the forecast is known ``PUBLICATION_LAG`` later, the book snapshot is taken at 12:00
UTC on ``t - 1``, and the observation is published at 12:00 UTC on ``t + 1``. Hence
forecast.known_at <= snapshot.known_at < observation.known_at.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from weather_pm_quant.schemas import (
    Bucket,
    BucketQuote,
    Forecast,
    MarketSnapshot,
    Observation,
)

CITY = "Synthetic"
STATION_ID = "SYNTH0001"
MODEL = "synthetic"
PUBLICATION_LAG = timedelta(hours=6)  # illustrative: forecast known 6h after the nominal cycle
_SNAPSHOT_HOUR_UTC = 12  # book snapshot on day t-1
_OBSERVATION_LAG = timedelta(days=1, hours=12)  # observation known at 12:00 UTC on t+1


@dataclass(frozen=True)
class SyntheticConfig:
    """Generator parameters. Defaults are illustrative round numbers, not estimates.

    delta:          planted edge, constant shift of the market-implied mean in forecast-sigma units.
    sigma_c:        forecast sigma (standard deviation of outcome around the forecast), deg C.
    clim_mean_c:    annual mean of the seasonal climatology, deg C.
    clim_amp_c:     amplitude of the seasonal cycle, deg C.
    anomaly_sd_c:   day-to-day standard deviation of the forecast anomaly, deg C.
    overround:      sum of bucket mids minus one, before tick rounding.
    half_spread:    half the bid-ask spread around each mid, in probability units.
    tick:           price tick of the venue.
    depth:          contracts quoted on each side of each bucket.
    bucket_width_c: width of each finite bucket, deg C.
    n_inner:        number of finite buckets (there are two more, open-ended tail buckets).
    fee_rate:       proportional fee on traded notional; carried for the backtest, unused here.
    """

    n_days: int = 365
    start_date: date = date(2024, 1, 1)
    seed: int = 0
    delta: float = 0.0
    sigma_c: float = 2.0
    clim_mean_c: float = 15.0
    clim_amp_c: float = 10.0
    anomaly_sd_c: float = 4.0
    overround: float = 0.05
    half_spread: float = 0.01
    tick: float = 0.01
    depth: float = 100.0
    bucket_width_c: float = 1.0
    n_inner: int = 10
    fee_rate: float = 0.02

    def __post_init__(self) -> None:
        if self.n_days < 1:
            raise ValueError("n_days must be >= 1")
        if self.sigma_c <= 0.0 or self.anomaly_sd_c < 0.0 or self.clim_amp_c < 0.0:
            raise ValueError("sigma_c must be positive; anomaly_sd_c and clim_amp_c non-negative")
        if self.overround < 0.0 or self.half_spread < 0.0 or self.fee_rate < 0.0:
            raise ValueError("overround, half_spread and fee_rate must be non-negative")
        if self.tick <= 0.0 or self.depth <= 0.0 or self.bucket_width_c <= 0.0:
            raise ValueError("tick, depth and bucket_width_c must be positive")
        if self.n_inner < 1:
            raise ValueError("n_inner must be >= 1")


@dataclass(frozen=True)
class SyntheticData:
    """Generator output; all tuples are aligned by day.

    ``market_means[i]`` is the exact mean of the market-implied distribution on day ``i``
    (forecast mean + delta * sigma), kept so tests and studies can check against ground truth.
    """

    config: SyntheticConfig
    forecasts: tuple[Forecast, ...]
    observations: tuple[Observation, ...]
    snapshots: tuple[MarketSnapshot, ...]
    market_means: tuple[float, ...]


def _round_to_tick(price: NDArray[np.float64], tick: float) -> NDArray[np.float64]:
    return np.round(price / tick) * tick


def _snapshot(
    cfg: SyntheticConfig, target: date, forecast_mean: float, market_mean: float, known_at: datetime
) -> MarketSnapshot:
    centre = math.floor(forecast_mean + 0.5)
    offset = cfg.n_inner / 2
    edges = np.array([centre + (k - offset) * cfg.bucket_width_c for k in range(cfg.n_inner + 1)])
    cdf = norm.cdf(edges, loc=market_mean, scale=cfg.sigma_c)
    probs = np.diff(np.concatenate(([0.0], cdf, [1.0])))
    mids = probs * (1.0 + cfg.overround)
    # Shrink the half-spread near 0 and 1 so the quote stays centred on the mid; clipping a
    # bid at 0 instead would inflate tail mids and bias the book's overround and implied mean.
    half = np.minimum(cfg.half_spread, np.minimum(mids, 1.0 - mids))
    bids = np.clip(_round_to_tick(mids - half, cfg.tick), 0.0, 1.0)
    asks = np.clip(_round_to_tick(mids + half, cfg.tick), 0.0, 1.0)
    asks = np.maximum(asks, bids)
    lowers: list[float | None] = [None, *(float(e) for e in edges)]
    uppers: list[float | None] = [*(float(e) for e in edges), None]
    quotes = tuple(
        BucketQuote(Bucket(lo, up), float(b), float(a), cfg.depth, cfg.depth)
        for lo, up, b, a in zip(lowers, uppers, bids, asks, strict=True)
    )
    return MarketSnapshot(f"synthetic-{target.isoformat()}", CITY, target, known_at, quotes)


def generate(cfg: SyntheticConfig) -> SyntheticData:
    """Generate ``cfg.n_days`` of aligned forecasts, outcomes and market snapshots."""
    rng = np.random.default_rng(cfg.seed)
    anomalies = rng.normal(0.0, cfg.anomaly_sd_c, cfg.n_days)
    noise = rng.normal(0.0, cfg.sigma_c, cfg.n_days)

    forecasts: list[Forecast] = []
    observations: list[Observation] = []
    snapshots: list[MarketSnapshot] = []
    market_means: list[float] = []
    for i in range(cfg.n_days):
        target = cfg.start_date + timedelta(days=i)
        doy = target.timetuple().tm_yday
        clim = cfg.clim_mean_c + cfg.clim_amp_c * math.sin(2.0 * math.pi * (doy - 110) / 365.0)
        mean = clim + float(anomalies[i])
        outcome = mean + float(noise[i])
        market_mean = mean + cfg.delta * cfg.sigma_c

        day_before = datetime.combine(target - timedelta(days=1), time(0), tzinfo=UTC)
        cycle = day_before
        forecasts.append(Forecast(CITY, MODEL, target, cycle, cycle + PUBLICATION_LAG, mean))
        snap_at = day_before.replace(hour=_SNAPSHOT_HOUR_UTC)
        snapshots.append(_snapshot(cfg, target, mean, market_mean, snap_at))
        obs_at = datetime.combine(target, time(0), tzinfo=UTC) + _OBSERVATION_LAG
        observations.append(Observation(STATION_ID, CITY, target, outcome, "", obs_at))
        market_means.append(market_mean)

    return SyntheticData(
        cfg, tuple(forecasts), tuple(observations), tuple(snapshots), tuple(market_means)
    )
