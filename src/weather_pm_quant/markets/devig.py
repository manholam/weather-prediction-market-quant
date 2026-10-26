"""De-vig: turn quoted bucket prices (which sum to more or less than one) into probabilities.

Two methods, each judged only by round-trip recovery of known probabilities on textbook books:

* multiplicative: ``p_i = q_i / sum(q)``, exact when the book is ``q = p * (1 + overround)``;
* power: ``p_i = q_i ** k`` with the exponent ``k`` solving ``sum(q_i ** k) = 1``, exact when the
  book is ``q = p ** (1 / k)``.

Zero prices (far tails) stay exactly zero and are excluded from the root search, so no logarithm
of zero is ever taken.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

Floats = NDArray[np.float64]


def _validate(prices: ArrayLike) -> Floats:
    q = np.asarray(prices, dtype=np.float64)
    if q.ndim != 1 or q.size < 2:
        raise ValueError("prices must be a 1-D array with at least two buckets")
    if not np.all(np.isfinite(q)) or np.any(q < 0.0) or np.any(q > 1.0):
        raise ValueError("prices must lie in [0, 1]")
    if q.sum() <= 0.0:
        raise ValueError("at least one bucket must have a positive price")
    return q


def devig_multiplicative(prices: ArrayLike) -> Floats:
    """Normalise prices by their sum."""
    q = _validate(prices)
    return q / q.sum()


def power_exponent(prices: ArrayLike) -> float:
    """Exponent ``k`` with ``sum(q_i ** k) = 1`` over the positively priced buckets."""
    q = _validate(prices)
    pos = q[q > 0.0]
    if pos.size < 2:
        raise ValueError("power de-vig needs at least two positively priced buckets")
    if np.any(pos >= 1.0):
        raise ValueError("a price of 1 alongside other positive prices has no power solution")

    def excess(k: float) -> float:
        return float(np.sum(pos**k)) - 1.0

    f1 = excess(1.0)
    if abs(f1) < 1e-14:
        return 1.0
    if f1 > 0.0:  # over-round: root above one
        lo, hi = 1.0, 2.0
        while excess(hi) > 0.0:
            lo, hi = hi, hi * 2.0
    else:  # under-round: root below one (excess -> pos.size - 1 > 0 as k -> 0)
        lo, hi = 0.5, 1.0
        while excess(lo) < 0.0:
            lo, hi = lo / 2.0, lo
    return float(brentq(excess, lo, hi, xtol=1e-14, rtol=1e-14))


def devig_power(prices: ArrayLike) -> Floats:
    """Power-method probabilities ``q_i ** k``; zero prices map to zero."""
    q = _validate(prices)
    k = power_exponent(q)
    out = np.zeros_like(q)
    mask = q > 0.0
    out[mask] = q[mask] ** k
    return out
