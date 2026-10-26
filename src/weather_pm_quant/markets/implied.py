"""Distribution implied by a snapshot's bucket prices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from weather_pm_quant.markets.devig import devig_multiplicative, devig_power
from weather_pm_quant.schemas import Bucket, MarketSnapshot

Method = Literal["multiplicative", "power"]


@dataclass(frozen=True)
class ImpliedDistribution:
    """De-vigged bucket probabilities with the mean and sd of the point-mass distribution."""

    probs: NDArray[np.float64]
    points: NDArray[np.float64]
    mean: float
    sd: float


def representative_points(buckets: tuple[Bucket, ...]) -> NDArray[np.float64]:
    """Bucket midpoints; an open tail is represented as a bucket of its neighbour's width."""
    if len(buckets) < 3 or buckets[0].lower is not None or buckets[-1].upper is not None:
        raise ValueError("expected a grid with two open tails and at least one finite bucket")
    pts = np.empty(len(buckets), dtype=np.float64)
    for i, b in enumerate(buckets[1:-1], start=1):
        assert b.lower is not None and b.upper is not None
        pts[i] = 0.5 * (b.lower + b.upper)
    first, last = buckets[1], buckets[-2]
    assert first.lower is not None and first.upper is not None
    assert last.lower is not None and last.upper is not None
    pts[0] = first.lower - 0.5 * (first.upper - first.lower)
    pts[-1] = last.upper + 0.5 * (last.upper - last.lower)
    return pts


def implied_distribution(
    snapshot: MarketSnapshot, method: Method = "multiplicative"
) -> ImpliedDistribution:
    """De-vig the bucket mids and summarise the implied distribution.

    The mean is the probability-weighted bucket representative point; for unit-wide buckets and
    a sigma of 2 degrees C this is unbiased to about 1e-4 sigma.
    """
    mids = np.array([q.mid for q in snapshot.quotes], dtype=np.float64)
    if method == "multiplicative":
        probs = devig_multiplicative(mids)
    elif method == "power":
        probs = devig_power(mids)
    else:
        raise ValueError(f"unknown de-vig method {method!r}")
    pts = representative_points(tuple(q.bucket for q in snapshot.quotes))
    mean = float(probs @ pts)
    sd = float(np.sqrt(probs @ (pts - mean) ** 2))
    return ImpliedDistribution(probs, pts, mean, sd)
