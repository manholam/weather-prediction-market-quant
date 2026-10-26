"""Proper scoring rules. All scores are losses: lower is better.

Every function is numpy-in/numpy-out and returns one score per observation (never an average),
so callers can pool, difference, cluster-bootstrap or average them as they need.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

_SQRT_PI = float(np.sqrt(np.pi))
_INV_SQRT_2PI = float(1.0 / np.sqrt(2.0 * np.pi))

Floats = NDArray[np.float64]


def _binary(p: ArrayLike, y: ArrayLike) -> tuple[Floats, Floats]:
    pa = np.asarray(p, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if np.any(np.isnan(pa)) or np.any((pa < 0.0) | (pa > 1.0)):
        raise ValueError("probabilities must lie in [0, 1]")
    if not np.all((ya == 0.0) | (ya == 1.0)):
        raise ValueError("binary outcomes must be 0 or 1")
    pb, yb = np.broadcast_arrays(pa, ya)
    return np.asarray(pb), np.asarray(yb)


def brier_score(p: ArrayLike, y: ArrayLike) -> Floats:
    """Brier score ``(p - y)^2`` of event probability ``p`` against outcome ``y`` in {0, 1}."""
    pa, ya = _binary(p, y)
    return (pa - ya) ** 2


def log_score(p: ArrayLike, y: ArrayLike, eps: float = 1e-12) -> Floats:
    """Binary logarithmic score: ``-ln(p)`` if ``y == 1`` else ``-ln(1 - p)``.

    This is the negative log-likelihood. ``p`` is clipped to ``[eps, 1 - eps]`` so a confident
    miss costs ``-ln(eps)`` instead of infinity.
    """
    if not 0.0 < eps < 0.5:
        raise ValueError("eps must lie in (0, 0.5)")
    pa, ya = _binary(p, y)
    pc = np.clip(pa, eps, 1.0 - eps)
    return -np.where(ya == 1.0, np.log(pc), np.log1p(-pc))


def log_score_categorical(probs: ArrayLike, outcome: ArrayLike, eps: float = 1e-12) -> Floats:
    """Logarithmic score ``-ln p[outcome]`` of a categorical forecast.

    ``probs`` has shape ``(..., k)`` with non-negative rows summing to one; ``outcome`` holds
    the realised category index with shape ``probs.shape[:-1]``. Probabilities are floored at
    ``eps`` and are not renormalised afterwards, so a floored row no longer sums exactly to one.
    """
    pa = np.asarray(probs, dtype=np.float64)
    idx = np.asarray(outcome)
    if pa.ndim < 1 or np.any(pa < 0.0) or not np.allclose(pa.sum(axis=-1), 1.0, atol=1e-8):
        raise ValueError("probs must be non-negative and sum to one along the last axis")
    if idx.shape != pa.shape[:-1] or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError("outcome must be integer indices with shape probs.shape[:-1]")
    if np.any((idx < 0) | (idx >= pa.shape[-1])):
        raise ValueError("outcome index out of range")
    chosen = np.take_along_axis(pa, idx[..., None], axis=-1)[..., 0]
    return -np.log(np.maximum(chosen, eps))


def crps_gaussian(mu: ArrayLike, sigma: ArrayLike, y: ArrayLike) -> Floats:
    """Closed-form CRPS of the forecast ``N(mu, sigma^2)`` against observation ``y``.

    With ``z = (y - mu) / sigma``::

        CRPS = sigma * (z * (2 * Phi(z) - 1) + 2 * phi(z) - 1 / sqrt(pi))

    (Gneiting et al. 2005). It is in the units of ``y``; ``sigma`` must be positive.
    """
    m = np.asarray(mu, dtype=np.float64)
    s = np.asarray(sigma, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if np.any(s <= 0.0) or np.any(np.isnan(s)):
        raise ValueError("sigma must be positive")
    z = (ya - m) / s
    pdf = _INV_SQRT_2PI * np.exp(-0.5 * z * z)
    return np.asarray(
        s * (z * (2.0 * ndtr(z) - 1.0) + 2.0 * pdf - 1.0 / _SQRT_PI), dtype=np.float64
    )


def standardise(score: ArrayLike, sigma_clim: ArrayLike) -> Floats:
    """Divide a score in the units of the observation by the climatological standard deviation.

    ``CRPS(a*X + b) = |a| * CRPS(X)``, so ``CRPS / sigma_clim`` is unit-free: the same
    forecast expressed in degrees C or F gives the same value, which lets cities with
    different units and spreads share one scale. ``sigma_clim`` is a scalar or an array that
    broadcasts against ``score`` (e.g. one value per city).
    """
    sc = np.asarray(sigma_clim, dtype=np.float64)
    if np.any(sc <= 0.0) or np.any(np.isnan(sc)):
        raise ValueError("sigma_clim must be positive")
    return np.asarray(score, dtype=np.float64) / sc


def standardised_crps_gaussian(
    mu: ArrayLike, sigma: ArrayLike, y: ArrayLike, sigma_clim: ArrayLike
) -> Floats:
    """``crps_gaussian(mu, sigma, y) / sigma_clim``: the unit-free score used for pooling."""
    return standardise(crps_gaussian(mu, sigma, y), sigma_clim)


def mean_by_group(keys: ArrayLike, values: ArrayLike) -> tuple[NDArray[np.generic], Floats]:
    """Average ``values`` within each distinct key (e.g. over cities for each date).

    Returns ``(unique_keys, means)`` with keys sorted ascending. Pooling a per-city score into
    one value per date gives the time series that the Diebold-Mariano test should see.
    """
    k = np.asarray(keys)
    v = np.asarray(values, dtype=np.float64)
    if k.shape != v.shape or k.ndim != 1:
        raise ValueError("keys and values must be 1-D arrays of the same length")
    uniq, inverse = np.unique(k, return_inverse=True)
    sums = np.bincount(inverse, weights=v, minlength=len(uniq))
    counts = np.bincount(inverse, minlength=len(uniq))
    return uniq, sums / counts
