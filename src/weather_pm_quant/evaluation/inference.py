"""Forecast-comparison inference: Newey-West variance, Diebold-Mariano test, cluster bootstrap."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

Floats = NDArray[np.float64]


def newey_west_variance(x: ArrayLike, lags: int) -> float:
    """Newey-West (1987) long-run variance of a series: the variance of ``sqrt(n) * mean(x)``.

    ``gamma_0 + 2 * sum_{k=1}^{lags} (1 - k / (lags + 1)) * gamma_k`` with Bartlett weights and
    ``gamma_k = (1/n) sum_{t=k}^{n-1} (x_t - xbar)(x_{t-k} - xbar)``. The Bartlett weights keep the
    estimate non-negative. ``lags = 0`` gives the plain (biased, 1/n) sample variance.
    """
    xa = np.asarray(x, dtype=np.float64).ravel()
    n = xa.size
    if lags < 0 or lags >= n:
        raise ValueError("lags must satisfy 0 <= lags < len(x)")
    xc = xa - xa.mean()
    total = float(xc @ xc) / n
    for k in range(1, lags + 1):
        gamma_k = float(xc[k:] @ xc[:-k]) / n
        total += 2.0 * (1.0 - k / (lags + 1.0)) * gamma_k
    return total


def hln_factor(n: int, horizon: int = 1) -> float:
    """Harvey-Leybourne-Newbold (1997) small-sample factor ``sqrt((n + 1 - 2h + h(h-1)/n) / n)``."""
    if n < 2 or horizon < 1:
        raise ValueError("need n >= 2 and horizon >= 1")
    value = (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
    if value <= 0.0:
        raise ValueError("series too short for this horizon")
    return float(np.sqrt(value))


@dataclass(frozen=True)
class DMResult:
    """Result of :func:`diebold_mariano`.

    statistic:  DM statistic; positive means forecast A has the larger mean loss (B is better).
    p_value:    two-sided p-value (Student t with ``n - 1`` df if ``hln`` else standard normal).
    mean_diff:  mean of ``loss_a - loss_b``.
    long_run_variance: Newey-West variance estimate of the loss differential.
    n, horizon, lags, hln: sample size and the settings used.
    """

    statistic: float
    p_value: float
    mean_diff: float
    long_run_variance: float
    n: int
    horizon: int
    lags: int
    hln: bool


def diebold_mariano(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    horizon: int = 1,
    lags: int | None = None,
    hln: bool = True,
) -> DMResult:
    """Diebold-Mariano (1995) test of equal expected loss, two-sided, with HAC variance.

    The loss differential is ``d_t = loss_a_t - loss_b_t``; the statistic is
    ``mean(d) / sqrt(V / n)`` with ``V`` the Newey-West long-run variance of ``d`` using ``lags``
    lags (default ``horizon - 1``, the order of autocorrelation an ``horizon``-step forecast
    error can have). With ``hln=True`` the statistic is multiplied by the Harvey-Leybourne-Newbold
    factor and compared with a t distribution with ``n - 1`` degrees of freedom.

    Inputs must be one value per time period (for several cities, average per date first, see
    ``mean_by_group``).
    """
    a = np.asarray(loss_a, dtype=np.float64).ravel()
    b = np.asarray(loss_b, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size < 3:
        raise ValueError("loss_a and loss_b must have equal length >= 3")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    used_lags = horizon - 1 if lags is None else lags
    d = a - b
    n = d.size
    v = newey_west_variance(d, used_lags)
    if v <= 0.0:
        raise ValueError("loss differential has zero variance")
    stat = float(d.mean() / np.sqrt(v / n))
    if hln:
        stat *= hln_factor(n, horizon)
        p = float(2.0 * stats.t.sf(abs(stat), df=n - 1))
    else:
        p = float(2.0 * stats.norm.sf(abs(stat)))
    return DMResult(stat, p, float(d.mean()), v, n, horizon, used_lags, hln)


@dataclass(frozen=True)
class BootstrapResult:
    """Percentile-bootstrap result: point ``estimate``, ``(ci_low, ci_high)``, ``std_error``."""

    estimate: float
    ci_low: float
    ci_high: float
    std_error: float
    n_clusters: int
    replicates: Floats


def _mean(x: Floats) -> float:
    return float(np.mean(x))


def date_cluster_bootstrap(
    dates: ArrayLike,
    values: ArrayLike,
    statistic: Callable[[Floats], float] | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapResult:
    """Date-clustered bootstrap with a percentile ``1 - alpha`` interval.

    Observations that share a date (several cities, several buckets, several fills) are
    correlated, so whole dates are resampled with replacement and all rows of a drawn date are
    kept. ``values`` has shape ``(n,)`` or ``(n, k)`` (rows are observations, e.g. one column per
    competing model so paired statistics are resampled together); ``statistic`` maps a resampled
    array of the same layout to a float (default: the mean of a 1-D array). Deterministic given
    ``seed``.
    """
    d = np.asarray(dates)
    v = np.asarray(values, dtype=np.float64)
    if d.ndim != 1 or v.ndim not in (1, 2) or v.shape[0] != d.shape[0] or d.size == 0:
        raise ValueError("dates must be 1-D and match the first axis of values")
    if n_boot < 2 or not 0.0 < alpha < 1.0:
        raise ValueError("need n_boot >= 2 and 0 < alpha < 1")
    if statistic is None and v.ndim != 1:
        raise ValueError("a statistic is required for 2-D values")
    stat: Callable[[Floats], float] = _mean if statistic is None else statistic

    order = np.argsort(d, kind="stable")
    v_sorted = v[order]
    _, starts, counts = np.unique(d[order], return_index=True, return_counts=True)
    g = starts.size
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        draw = rng.integers(0, g, size=g)
        lens = counts[draw]
        offsets = np.repeat(starts[draw] - (np.cumsum(lens) - lens), lens)
        idx = offsets + np.arange(int(lens.sum()))
        reps[i] = stat(v_sorted[idx])
    lo, hi = np.quantile(reps, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapResult(
        estimate=float(stat(v)),
        ci_low=float(lo),
        ci_high=float(hi),
        std_error=float(reps.std(ddof=1)),
        n_clusters=int(g),
        replicates=reps,
    )
