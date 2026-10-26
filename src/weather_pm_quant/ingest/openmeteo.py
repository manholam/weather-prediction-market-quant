"""Open-Meteo Previous-Runs API, GFS: one fixed day-ahead lead of the local-day maximum.

Variable: hourly ``temperature_2m_previous_day1`` with ``models=gfs_global``, the value that
was predicted 24 hours before each valid hour. Hourly values are requested in UTC
(``timezone=GMT``) and grouped into the station's local calendar days here: the API applies a
single fixed UTC offset to a whole request (the zone's *current* offset), so asking it for
local time mislabels hours across daylight-saving changes.

Data attribution: Open-Meteo.com, CC BY 4.0 (https://open-meteo.com/en/licence); upstream is
NOAA NCEP GFS. The daily maximum is derived from hourly values (a change to the data).

``known_at`` (ASSUMED, not observed)
------------------------------------
The archive does not record when a forecast was published, so ``known_at_utc`` is derived:

* Each hourly value comes from the latest 6-hourly GFS cycle at or before ``valid time - 24 h``.
  A local-day maximum therefore mixes up to four cycles. ``cycle_time_utc`` is the *latest*
  cycle that can contribute: the cycle at or before ``last valid hour of the day - 24 h``.
* ``known_at_utc = cycle_time_utc + PUBLICATION_LAG`` (6 h, a conservative round number for the
  time a GFS cycle takes to be produced and served). All cycles that feed the daily maximum
  are then available at ``known_at_utc``, so using the row at or after that instant is causal
  under this assumption.

A day is kept only if every expected hour of the local calendar day (23, 24 or 25 on daylight-
saving changes) is present and non-null; days with any missing hour are dropped, because a
maximum over a partial day is biased.
"""

from __future__ import annotations

import json
import time as _time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from weather_pm_quant.ingest.http import Getter, default_get

API_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
MODEL = "gfs_global"
VARIABLE = "temperature_2m_previous_day1"
LEAD = timedelta(hours=24)
CYCLE_HOURS = 6
PUBLICATION_LAG = timedelta(hours=6)
REQUEST_PAUSE_S = 1.0  # stay far below the free tier's call limits


@dataclass(frozen=True)
class City:
    """A forecast location: the truth station's coordinates and zone."""

    name: str
    lat: float
    lon: float
    tz: str


def utc_hours_of_local_day(day: date, tz: str) -> list[datetime]:
    """The UTC hours that fall in local calendar ``day`` (23, 24 or 25 of them)."""
    zone = ZoneInfo(tz)
    start = datetime(day.year, day.month, day.day, tzinfo=zone).astimezone(UTC)
    nxt = day + timedelta(days=1)
    end = datetime(nxt.year, nxt.month, nxt.day, tzinfo=zone).astimezone(UTC)
    n = int((end - start).total_seconds() // 3600)
    return [start + timedelta(hours=i) for i in range(n)]


def cycle_for_day(last_valid_utc: datetime) -> datetime:
    """Latest 6-hourly cycle at or before ``last_valid_utc - 24 h``."""
    t = last_valid_utc - LEAD
    return t.replace(hour=t.hour - t.hour % CYCLE_HOURS, minute=0, second=0, microsecond=0)


def parse_hourly(payload: Mapping[str, Any]) -> dict[datetime, float | None]:
    """Map UTC hour -> value (``None`` for null) from an API JSON payload."""
    hourly = payload["hourly"]
    return {
        datetime.fromisoformat(t).replace(tzinfo=UTC): (None if v is None else float(v))
        for t, v in zip(hourly["time"], hourly[VARIABLE], strict=True)
    }


@dataclass(frozen=True)
class DailyResult:
    """Output of ``build_forecasts``: kept forecasts and the dropped local dates."""

    forecasts: pd.DataFrame
    dropped_dates: list[date]


def build_forecasts(
    city: City, hourly: Mapping[datetime, float | None], start: date, end: date
) -> DailyResult:
    """Daily-maximum forecasts for local dates in ``[start, end]``; incomplete days dropped."""
    rows: list[dict[str, Any]] = []
    dropped: list[date] = []
    day = start
    while day <= end:
        hours = utc_hours_of_local_day(day, city.tz)
        values = [hourly.get(h) for h in hours]
        if any(v is None for v in values):
            dropped.append(day)
        else:
            cycle = cycle_for_day(hours[-1])
            rows.append(
                {
                    "city": city.name,
                    "lat": city.lat,
                    "lon": city.lon,
                    "model": MODEL,
                    "target_local_date": day,
                    "cycle_time_utc": cycle,
                    "known_at_utc": cycle + PUBLICATION_LAG,
                    "tmax_c": max(v for v in values if v is not None),
                }
            )
        day += timedelta(days=1)
    columns = [
        "city",
        "lat",
        "lon",
        "model",
        "target_local_date",
        "cycle_time_utc",
        "known_at_utc",
        "tmax_c",
    ]
    df = pd.DataFrame(rows, columns=columns)
    for col in ("cycle_time_utc", "known_at_utc"):
        df[col] = pd.to_datetime(df[col], utc=True)
    return DailyResult(df, dropped)


def year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Split ``[start, end]`` into calendar-year chunks."""
    chunks: list[tuple[date, date]] = []
    lo = start
    while lo <= end:
        hi = min(date(lo.year, 12, 31), end)
        chunks.append((lo, hi))
        lo = hi + timedelta(days=1)
    return chunks


def fetch_hourly(
    city: City,
    start: date,
    end: date,
    *,
    get: Getter = default_get,
    cache_dir: Path | None = None,
    refresh: bool = False,
    pause_s: float = REQUEST_PAUSE_S,
) -> dict[datetime, float | None]:
    """Fetch UTC hourly values for the UTC dates ``[start, end]`` (cached per year chunk)."""
    out: dict[datetime, float | None] = {}
    for lo, hi in year_chunks(start, end):
        slug = city.name.lower().replace(" ", "_")
        cached = cache_dir / f"{slug}_{lo}_{hi}.json" if cache_dir else None
        if cached is not None and cached.exists() and not refresh:
            payload = json.loads(cached.read_text())
        else:
            params = {
                "latitude": city.lat,
                "longitude": city.lon,
                "hourly": VARIABLE,
                "models": MODEL,
                "timezone": "GMT",
                "start_date": lo.isoformat(),
                "end_date": hi.isoformat(),
            }
            payload = get(API_URL, params).json()
            if cached is not None:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_text(json.dumps(payload))
            _time.sleep(pause_s)
        out.update(parse_hourly(payload))
    return out
