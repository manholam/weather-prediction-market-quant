"""Day-of-year climatology: a Gaussian whose mean and spread come from nearby calendar days."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
from numpy.typing import ArrayLike, NDArray

Floats = NDArray[np.float64]

_YEAR_DAYS = 366


def day_of_year(dates: Sequence[date]) -> NDArray[np.int64]:
    """Calendar day of year (1-366) of each date."""
    return np.array([d.timetuple().tm_yday for d in dates], dtype=np.int64)


def climatology(
    train_dates: Sequence[date],
    train_values: ArrayLike,
    target_dates: Sequence[date],
    half_window: int = 15,
    min_obs: int = 10,
) -> tuple[Floats, Floats]:
    """Climatological ``(mean, sd)`` for each target date from the training sample only.

    For a target date, the sample is every training observation whose day of year lies within
    ``half_window`` days of the target's (circularly across New Year); the mean and the sample
    standard deviation (``ddof=1``) of that set are returned. Nothing but ``train_*`` is read, so
    callers get a causal climatology by passing only observations that precede the target.
    """
    values = np.asarray(train_values, dtype=np.float64)
    if values.shape != (len(train_dates),):
        raise ValueError("train_values must match train_dates")
    if half_window < 1 or min_obs < 2:
        raise ValueError("need half_window >= 1 and min_obs >= 2")
    train_doy = day_of_year(train_dates)
    target_doy = day_of_year(target_dates)
    mean = np.empty(len(target_doy), dtype=np.float64)
    sd = np.empty(len(target_doy), dtype=np.float64)
    for i, doy in enumerate(target_doy):
        gap = np.abs(train_doy - doy)
        near = np.minimum(gap, _YEAR_DAYS - gap) <= half_window
        if int(near.sum()) < min_obs:
            raise ValueError(f"fewer than {min_obs} training observations near day {doy}")
        sample = values[near]
        mean[i] = sample.mean()
        sd[i] = sample.std(ddof=1)
    return mean, sd
