"""Live-network smoke tests; skipped unless ``WPMQ_LIVE=1`` (``pytest -m live`` after export)."""

from __future__ import annotations

import os
from datetime import date

import pytest

from weather_pm_quant.ingest.noaa import STATIONS, fetch_dly, parse_dly
from weather_pm_quant.ingest.openmeteo import City, build_forecasts, fetch_hourly

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("WPMQ_LIVE") != "1", reason="set WPMQ_LIVE=1 to run"),
]


def test_live_ghcnd_station_parses() -> None:
    df = parse_dly(fetch_dly(STATIONS[0].station_id))
    assert len(df) > 10_000
    assert df["tmax_c"].between(-50, 55).all()


def test_live_open_meteo_week_is_complete() -> None:
    city = City("New York", 40.7794, -73.8803, "America/New_York")
    hourly = fetch_hourly(city, date(2025, 7, 1), date(2025, 7, 9), pause_s=0)
    res = build_forecasts(city, hourly, date(2025, 7, 2), date(2025, 7, 8))
    assert len(res.forecasts) == 7
