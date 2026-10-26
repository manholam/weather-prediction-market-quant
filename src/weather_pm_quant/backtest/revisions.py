"""A late forecast revision: the outcome-informed row that a look-ahead join picks up by mistake."""

from __future__ import annotations

from datetime import UTC, datetime, time

from weather_pm_quant.schemas import Forecast
from weather_pm_quant.synthetic import SyntheticData

REVISION_MODEL = "synthetic-nowcast"
_CYCLE_HOUR_UTC = 6  # revision cycle on the target day
_KNOWN_HOUR_UTC = 12  # published six hours later, still before the observation is released


def late_revisions(data: SyntheticData, weight: float = 0.75) -> tuple[Forecast, ...]:
    """One same-day revision per target: ``forecast + weight * (outcome - forecast)``.

    On the target day the temperature is partly realised, so a nowcast moves toward the outcome;
    ``weight`` (illustrative) is the share of the forecast error already visible. The row is known
    at 12:00 UTC on the target day: after the day-ahead book snapshot and before the observation.
    A strategy that picks "the latest forecast for the date" without checking ``known_at`` reads
    this row and profits from information it could not have had.
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    rows: list[Forecast] = []
    for f, o in zip(data.forecasts, data.observations, strict=True):
        day = f.target_local_date
        cycle = datetime.combine(day, time(_CYCLE_HOUR_UTC), tzinfo=UTC)
        known = datetime.combine(day, time(_KNOWN_HOUR_UTC), tzinfo=UTC)
        revised = f.tmax_c + weight * (o.tmax_c - f.tmax_c)
        rows.append(Forecast(f.city, REVISION_MODEL, day, cycle, known, revised))
    return tuple(rows)
