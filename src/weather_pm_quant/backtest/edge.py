"""Edge detection: recovery of the planted shift, null false-positive rate, power curve.

Statistic. For each day the book implies a mean (multiplicative de-vig, then the probability-
weighted bucket points). The daily shift against the realised outcome, in forecast-sigma units, is

    z_t = (implied_mean_t - outcome_t) / sigma.

A planted edge ``delta`` moves the market mean to ``forecast + delta * sigma`` while outcomes are
centred on the forecast, so ``E[z_t] = delta`` and ``sd(z_t) = 1`` (it is zero-mean under the null
because the forecast is calibrated). The test is a one-sided one-sample t-test of
``H0: E[z] <= 0`` against ``H1: E[z] > 0`` at level ``alpha = 0.05`` on the days seen so far.
Because ``sd(z)`` is about one and ``z`` is close to normal, the days needed for power
``1 - beta`` are close to ``((z_alpha + z_beta) / delta)^2``.

The book-level shift ``(implied_mean_t - forecast_t) / sigma`` is a second, nearly noise-free
estimate of ``delta`` that does not use outcomes; it is reported next to the outcome-based one.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from weather_pm_quant.evaluation import BootstrapResult, date_cluster_bootstrap
from weather_pm_quant.markets import implied_distribution
from weather_pm_quant.synthetic import SyntheticConfig, SyntheticData, generate

Floats = NDArray[np.float64]

ALPHA = 0.05


@dataclass(frozen=True)
class ShiftStats:
    """Per-day shifts in sigma units: against the outcome and against the forecast."""

    z_outcome: Floats
    z_forecast: Floats


def shift_statistics(data: SyntheticData) -> ShiftStats:
    """Daily implied-mean shifts of the market books in ``data``."""
    sigma = data.config.sigma_c
    implied = np.array([implied_distribution(s).mean for s in data.snapshots], dtype=np.float64)
    outcome = np.array([o.tmax_c for o in data.observations], dtype=np.float64)
    forecast = np.array([f.tmax_c for f in data.forecasts], dtype=np.float64)
    return ShiftStats((implied - outcome) / sigma, (implied - forecast) / sigma)


@dataclass(frozen=True)
class EdgeTest:
    """One-sided t-test of ``E[z] <= 0`` against ``E[z] > 0``."""

    n: int
    mean: float
    std_error: float
    t_stat: float
    p_value: float
    alpha: float
    reject: bool


def edge_test(z: Floats, alpha: float = ALPHA) -> EdgeTest:
    """One-sided one-sample t-test on daily shifts ``z``."""
    n = int(z.size)
    if n < 2:
        raise ValueError("need at least two days")
    mean = float(z.mean())
    se = float(z.std(ddof=1) / np.sqrt(n))
    t = mean / se
    p = float(stats.t.sf(t, n - 1))
    return EdgeTest(n, mean, se, t, p, alpha, p < alpha)


def recover_delta(
    z: Floats, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05
) -> BootstrapResult:
    """Point estimate and percentile bootstrap interval of the planted edge from daily shifts."""
    days = np.arange(z.size)
    return date_cluster_bootstrap(days, z, n_boot=n_boot, alpha=alpha, seed=seed)


@dataclass(frozen=True)
class FalsePositiveRate:
    """Monte Carlo rejection rate with an exact (Clopper-Pearson) interval."""

    rate: float
    ci_low: float
    ci_high: float
    n_seeds: int
    n_days: int
    alpha: float
    delta: float


def _clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf((1 - level) / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - (1 - level) / 2, k + 1, n - k))
    return lo, hi


def _z_matrix(base: SyntheticConfig, delta: float, n_seeds: int, n_days: int, seed0: int) -> Floats:
    rows = []
    for s in range(n_seeds):
        cfg = replace(base, n_days=n_days, seed=seed0 + s, delta=delta)
        rows.append(shift_statistics(generate(cfg)).z_outcome)
    return np.vstack(rows)


def false_positive_rate(
    n_seeds: int = 200,
    n_days: int = 250,
    alpha: float = ALPHA,
    seed0: int = 1000,
    base: SyntheticConfig | None = None,
) -> FalsePositiveRate:
    """Share of null (``delta = 0``) simulations in which the edge test rejects at level alpha."""
    z = _z_matrix(base or SyntheticConfig(), 0.0, n_seeds, n_days, seed0)
    t = z.mean(axis=1) / (z.std(axis=1, ddof=1) / np.sqrt(n_days))
    k = int(np.sum(stats.t.sf(t, n_days - 1) < alpha))
    lo, hi = _clopper_pearson(k, n_seeds)
    return FalsePositiveRate(k / n_seeds, lo, hi, n_seeds, n_days, alpha, 0.0)


@dataclass(frozen=True)
class PowerCurve:
    """Rejection rate versus days observed, for each planted edge.

    ``power[i, j]`` is the rejection rate at ``days[j]`` days for ``deltas[i]``;
    ``days_to_target[i]`` is the first day count at which power reaches ``target`` (linear
    interpolation, ``nan`` if never), ``analytic_days[i]`` the normal-approximation value and
    ``exact_days[i]`` the exact noncentral-t requirement of the one-sided t-test (smallest whole
    number of days). ``power_se`` is the binomial Monte Carlo standard error of a simulated power
    of ``target`` and ``days_se[i]`` that error converted to days through the slope of the exact
    power curve at ``exact_days[i]``.
    """

    deltas: Floats
    days: NDArray[np.int64]
    power: Floats
    target: float
    days_to_target: Floats
    analytic_days: Floats
    exact_days: Floats
    power_se: float
    days_se: Floats
    n_seeds: int
    alpha: float


def analytic_days(delta: float, alpha: float = ALPHA, target: float = 0.8) -> float:
    """Days for a one-sided z-test of mean ``delta`` and unit sd to reach ``target`` power."""
    if delta <= 0.0:
        raise ValueError("delta must be positive")
    return float(((stats.norm.isf(alpha) + stats.norm.ppf(target)) / delta) ** 2)


def exact_power(n: int, delta: float, alpha: float = ALPHA) -> float:
    """Exact power of the one-sided one-sample t-test at ``n`` days and mean ``delta`` (unit sd)."""
    crit = float(stats.t.isf(alpha, n - 1))
    return float(stats.nct.sf(crit, n - 1, delta * np.sqrt(n)))


def exact_days(delta: float, alpha: float = ALPHA, target: float = 0.8) -> int:
    """Smallest whole number of days at which the one-sided t-test reaches ``target`` power.

    Uses the noncentral t distribution, so unlike :func:`analytic_days` it accounts for
    estimating the standard deviation.
    """
    if delta <= 0.0:
        raise ValueError("delta must be positive")
    lo, hi = 2, 4
    while exact_power(hi, delta, alpha) < target:
        hi *= 2
    while lo < hi:  # power is increasing in n
        mid = (lo + hi) // 2
        if exact_power(mid, delta, alpha) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def power_curve(
    deltas: tuple[float, ...] = (0.15, 0.25, 0.35, 0.5),
    max_days: int = 400,
    day_step: int = 5,
    n_seeds: int = 300,
    alpha: float = ALPHA,
    target: float = 0.8,
    seed0: int = 5000,
    base: SyntheticConfig | None = None,
) -> PowerCurve:
    """Power of the edge test as the sample grows, from nested windows of one long simulation.

    For each ``delta`` and seed, ``max_days`` days are simulated once; the test is evaluated on
    the first ``n`` days for every ``n`` in ``day_step, 2 * day_step, ...``.
    """
    days = np.arange(max(day_step, 2), max_days + 1, day_step, dtype=np.int64)
    power = np.empty((len(deltas), days.size), dtype=np.float64)
    first = np.full(len(deltas), np.nan)
    cfg = base or SyntheticConfig()
    for i, delta in enumerate(deltas):
        z = _z_matrix(cfg, delta, n_seeds, max_days, seed0)
        c1 = np.cumsum(z, axis=1)[:, days - 1]
        c2 = np.cumsum(z**2, axis=1)[:, days - 1]
        mean = c1 / days
        var = (c2 - days * mean**2) / (days - 1)
        t = mean / np.sqrt(var / days)
        power[i] = np.mean(stats.t.sf(t, days - 1) < alpha, axis=0)
        above = np.nonzero(power[i] >= target)[0]
        if above.size:
            j = int(above[0])
            if j == 0:
                first[i] = float(days[0])
            else:
                x0, x1 = float(days[j - 1]), float(days[j])
                y0, y1 = power[i, j - 1], power[i, j]
                first[i] = x0 + (target - y0) * (x1 - x0) / (y1 - y0)
    analytic = np.array([analytic_days(d, alpha, target) for d in deltas], dtype=np.float64)
    exact = np.array([exact_days(d, alpha, target) for d in deltas], dtype=np.float64)
    se = float(np.sqrt(target * (1.0 - target) / n_seeds))
    slope = np.array(
        [
            (exact_power(int(n) + 1, d, alpha) - exact_power(int(n) - 1, d, alpha)) / 2.0
            for n, d in zip(exact, deltas, strict=True)
        ]
    )
    return PowerCurve(
        np.array(deltas, dtype=np.float64),
        days,
        power,
        target,
        first,
        analytic,
        exact,
        se,
        se / slope,
        n_seeds,
        alpha,
    )
