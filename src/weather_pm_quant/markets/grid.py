"""Bucket grid: a partition of the temperature line into half-open intervals plus two open tails."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from weather_pm_quant.schemas import Bucket


def bucket_grid(centre: float, width: float, n_inner: int) -> tuple[Bucket, ...]:
    """Grid of ``n_inner`` finite buckets of ``width`` degrees centred on ``centre``, plus tails.

    The ``n_inner + 1`` interior edges are ``centre + (k - n_inner / 2) * width``; the first
    bucket is ``(-inf, e_0)`` and the last ``[e_n, +inf)``, so every temperature falls in exactly
    one bucket.
    """
    if width <= 0.0:
        raise ValueError("width must be positive")
    if n_inner < 1:
        raise ValueError("n_inner must be >= 1")
    edges = [float(centre + (k - n_inner / 2) * width) for k in range(n_inner + 1)]
    lowers: list[float | None] = [None, *edges]
    uppers: list[float | None] = [*edges, None]
    return tuple(Bucket(lo, up) for lo, up in zip(lowers, uppers, strict=True))


def normal_bucket_probs(buckets: Sequence[Bucket], mean: float, sd: float) -> NDArray[np.float64]:
    """Probability of each bucket under ``N(mean, sd^2)``; sums to one for a tiling grid."""
    if sd <= 0.0:
        raise ValueError("sd must be positive")
    lo = np.array([-np.inf if b.lower is None else b.lower for b in buckets], dtype=np.float64)
    up = np.array([np.inf if b.upper is None else b.upper for b in buckets], dtype=np.float64)
    out: NDArray[np.float64] = norm.cdf(up, loc=mean, scale=sd) - norm.cdf(lo, loc=mean, scale=sd)
    return out
