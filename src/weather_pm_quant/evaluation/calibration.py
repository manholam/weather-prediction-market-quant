"""Probability calibration: reliability curve, Murphy decomposition of the Brier score, PIT."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

Floats = NDArray[np.float64]


@dataclass(frozen=True)
class ReliabilityCurve:
    """Binned reliability data. Empty bins have count 0 and ``nan`` in the mean arrays.

    bin_edges:     ``n_bins + 1`` equal-width edges on [0, 1].
    counts:        forecasts per bin.
    mean_forecast: mean forecast probability per bin (x axis of the diagram).
    obs_frequency: observed event frequency per bin (y axis of the diagram).
    """

    bin_edges: Floats
    counts: NDArray[np.int64]
    mean_forecast: Floats
    obs_frequency: Floats


@dataclass(frozen=True)
class MurphyDecomposition:
    """Murphy (1973) decomposition ``BS = reliability - resolution + uncertainty (+ within_bin)``.

    With N forecasts in K equal-width bins (``n_k``, bin-mean forecast ``f_k``, observed
    frequency ``o_k``, overall frequency ``o``)::

        reliability = sum_k n_k (f_k - o_k)^2 / N   (calibration error; lower is better)
        resolution  = sum_k n_k (o_k - o)^2 / N     (outcome separation; higher is better)
        uncertainty = o (1 - o)                      (forecast-independent)

    The identity is exact for the Brier score of the *binned* forecasts (each forecast replaced
    by its bin mean). ``brier`` is the score of the unbinned forecasts and
    ``within_bin = brier - (reliability - resolution + uncertainty)`` is the remainder due to
    forecast variation inside bins; it is zero when forecasts are constant within each bin.
    """

    reliability: float
    resolution: float
    uncertainty: float
    brier: float
    within_bin: float


def _validated(p: ArrayLike, y: ArrayLike, n_bins: int) -> tuple[Floats, Floats]:
    pa = np.asarray(p, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    if pa.shape != ya.shape or pa.size == 0:
        raise ValueError("p and y must be non-empty and of equal length")
    if np.any(np.isnan(pa)) or np.any((pa < 0.0) | (pa > 1.0)):
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.all((ya == 0.0) | (ya == 1.0)):
        raise ValueError("binary outcomes must be 0 or 1")
    return pa, ya


def _bin_index(p: Floats, n_bins: int) -> NDArray[np.intp]:
    return np.minimum((p * n_bins).astype(np.intp), n_bins - 1)


def reliability_curve(p: ArrayLike, y: ArrayLike, n_bins: int = 10) -> ReliabilityCurve:
    """Bin probability forecasts ``p`` (equal-width bins on [0, 1]) against binary ``y``."""
    pa, ya = _validated(p, y, n_bins)
    idx = _bin_index(pa, n_bins)
    counts = np.bincount(idx, minlength=n_bins).astype(np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_f = np.bincount(idx, weights=pa, minlength=n_bins) / counts
        obs_f = np.bincount(idx, weights=ya, minlength=n_bins) / counts
    return ReliabilityCurve(np.linspace(0.0, 1.0, n_bins + 1), counts, mean_f, obs_f)


def murphy_decomposition(p: ArrayLike, y: ArrayLike, n_bins: int = 10) -> MurphyDecomposition:
    """Murphy decomposition of the Brier score of ``p`` against binary ``y``; see the dataclass."""
    pa, ya = _validated(p, y, n_bins)
    curve = reliability_curve(pa, ya, n_bins)
    n = pa.size
    filled = curve.counts > 0
    w = curve.counts[filled] / n
    f_k = curve.mean_forecast[filled]
    o_k = curve.obs_frequency[filled]
    o = float(ya.mean())
    rel = float(np.sum(w * (f_k - o_k) ** 2))
    res = float(np.sum(w * (o_k - o) ** 2))
    unc = o * (1.0 - o)
    brier = float(np.mean((pa - ya) ** 2))
    return MurphyDecomposition(rel, res, unc, brier, brier - (rel - res + unc))


def pit_gaussian(mu: ArrayLike, sigma: ArrayLike, y: ArrayLike) -> Floats:
    """Probability integral transform ``F(y)`` of ``y`` under the forecast ``N(mu, sigma^2)``.

    Uniform on [0, 1] when the forecast is probabilistically calibrated.
    """
    s = np.asarray(sigma, dtype=np.float64)
    if np.any(s <= 0.0) or np.any(np.isnan(s)):
        raise ValueError("sigma must be positive")
    z = (np.asarray(y, dtype=np.float64) - np.asarray(mu, dtype=np.float64)) / s
    return np.asarray(ndtr(z), dtype=np.float64)


def pit_histogram(pit: ArrayLike, n_bins: int = 10) -> tuple[NDArray[np.int64], Floats]:
    """Histogram of PIT values on [0, 1].

    Returns ``(counts, density)``; ``density`` is normalised so a calibrated forecast has
    density 1 in every bin. A U shape signals over-confidence (spread too small), a hump
    signals under-confidence, a slope signals bias.
    """
    pa = np.asarray(pit, dtype=np.float64).ravel()
    if n_bins < 1 or pa.size == 0:
        raise ValueError("need n_bins >= 1 and at least one PIT value")
    if np.any(np.isnan(pa)) or np.any((pa < 0.0) | (pa > 1.0)):
        raise ValueError("PIT values must lie in [0, 1]")
    counts = np.bincount(_bin_index(pa, n_bins), minlength=n_bins).astype(np.int64)
    return counts, counts * n_bins / pa.size
