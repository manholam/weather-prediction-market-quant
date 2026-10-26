"""NOAA GHCN-Daily TMAX: the observed daily maximum used as truth.

Source: ``https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/<station>.dly`` (fixed-width,
one line per station-year-month-element, 31 day slots of value/mflag/qflag/sflag).

Station choices
---------------
New York (LaGuardia, ``USW00014732``) and Chicago (O'Hare, ``USW00094846``) are each city's
principal airport station. London City Airport has no GHCN-D record;
the nearest London-area station with a complete record through the sample window is the
ECA&D-sourced Heathrow series ``UKE00107650``, about 25 km west. That series is dated one day
early against both reanalysis and the WMO Heathrow record (see ``docs/sources.md``), so it is
re-dated by ``date_shift_days = 1``. The shift is an empirical correction whose mechanism is
unverified.

Observation ``known_at`` is *assumed*: 12:00 UTC on the day after the local date, a stated
conservative publication lag (``observation_known_at``).
"""

from __future__ import annotations

import io
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

from weather_pm_quant.ingest.http import Getter, default_get

DLY_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/{station_id}.dly"
MISSING = -9999
OBSERVATION_LAG_HOURS = 12  # known_at = 12:00 UTC on local_date + 1 day (assumed)


@dataclass(frozen=True)
class Station:
    """A GHCN-D station used as the truth source for one city."""

    station_id: str
    city: str
    lat: float
    lon: float
    tz: str
    date_shift_days: int = 0  # local_date = GHCN-D date + date_shift_days
    note: str = ""


STATIONS: tuple[Station, ...] = (
    Station("USW00014732", "New York", 40.7794, -73.8803, "America/New_York", note="LaGuardia"),
    Station("USW00094846", "Chicago", 41.9603, -87.9317, "America/Chicago", note="O'Hare"),
    Station(
        "UKE00107650",
        "London",
        51.478,
        -0.461,
        "Europe/London",
        date_shift_days=1,
        note="Heathrow (nearest complete GHCN-D record to London City; dated one day early)",
    ),
)


def parse_dly(text: str, element: str = "TMAX") -> pd.DataFrame:
    """Parse ``.dly`` text into ``station_id, ghcn_date, tmax_c, qflag`` (missing values dropped).

    Values are stored in tenths of a degree Celsius; ``qflag`` is empty when unflagged.
    """
    rows: list[tuple[str, date, float, str]] = []
    for line in io.StringIO(text):
        line = line.rstrip("\n")
        if len(line) < 21 or line[17:21] != element:
            continue
        station_id, year, month = line[0:11], int(line[11:15]), int(line[15:17])
        for i in range(31):
            start = 21 + 8 * i
            slot = line[start : start + 8]
            if len(slot) < 8:
                break
            value = int(slot[0:5])
            if value == MISSING:
                continue
            try:
                d = date(year, month, i + 1)
            except ValueError:  # day slot beyond the month's length
                continue
            rows.append((station_id, d, value / 10.0, slot[6].strip()))
    return pd.DataFrame(rows, columns=["station_id", "ghcn_date", "tmax_c", "qflag"])


def build_observations(
    stations: Iterable[Station], texts: Mapping[str, str], start: date, end: date
) -> pd.DataFrame:
    """Truth table ``station_id, city, local_date, tmax_c, qflag`` within ``[start, end]``."""
    frames: list[pd.DataFrame] = []
    for st in stations:
        raw = parse_dly(texts[st.station_id])
        raw = raw[raw["station_id"] == st.station_id].copy()
        shift = timedelta(days=st.date_shift_days)
        raw["local_date"] = [d + shift for d in raw["ghcn_date"]]
        raw["city"] = st.city
        keep = (raw["local_date"] >= start) & (raw["local_date"] <= end)
        frames.append(raw.loc[keep, ["station_id", "city", "local_date", "tmax_c", "qflag"]])
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["city", "local_date"]).reset_index(drop=True)


def observation_known_at(local_date: date) -> datetime:
    """Assumed publication time: 12:00 UTC on the day after ``local_date``."""
    return datetime.combine(local_date + timedelta(days=1), time(OBSERVATION_LAG_HOURS), UTC)


def with_known_at(observations: pd.DataFrame) -> pd.DataFrame:
    """Add the ``known_at_utc`` column the store requires."""
    out = observations.copy()
    out["known_at_utc"] = pd.to_datetime(
        [observation_known_at(d) for d in out["local_date"]], utc=True
    )
    return out


def fetch_dly(
    station_id: str,
    *,
    get: Getter = default_get,
    cache_dir: Path | None = None,
    refresh: bool = False,
) -> str:
    """Download one station's ``.dly`` text, using ``cache_dir/<station>.dly`` when present."""
    cached = cache_dir / f"{station_id}.dly" if cache_dir else None
    if cached is not None and cached.exists() and not refresh:
        return cached.read_text()
    text = get(DLY_URL.format(station_id=station_id), None).text
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(text)
    return text
