"""Tests for the Open-Meteo hourly -> local-day-maximum forecast builder (offline)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from weather_pm_quant.ingest.openmeteo import (
    PUBLICATION_LAG,
    VARIABLE,
    City,
    build_forecasts,
    cycle_for_day,
    fetch_hourly,
    parse_hourly,
    utc_hours_of_local_day,
    year_chunks,
)

NYC = City("New York", 40.78, -73.88, "America/New_York")
LON = City("London", 51.48, -0.46, "Europe/London")
CHI = City("Chicago", 41.96, -87.93, "America/Chicago")


def _hourly(
    city: City, start: date, end: date, value: float = 10.0
) -> dict[datetime, float | None]:
    """Hourly series, value = ``value`` plus the local hour of day / 10 (peaks at 23:00 local)."""
    zone = ZoneInfo(city.tz)
    t = datetime(start.year, start.month, start.day, tzinfo=UTC) - timedelta(days=1)
    stop = datetime(end.year, end.month, end.day, tzinfo=UTC) + timedelta(days=2)
    out: dict[datetime, float | None] = {}
    while t < stop:
        out[t] = value + t.astimezone(zone).hour / 10.0
        t += timedelta(hours=1)
    return out


class TestLocalDay:
    @pytest.mark.parametrize(
        ("city", "day", "n"),
        [
            (NYC, date(2024, 3, 10), 23),
            (NYC, date(2024, 11, 3), 25),
            (NYC, date(2024, 6, 1), 24),
            (LON, date(2024, 3, 31), 23),
            (LON, date(2024, 10, 27), 25),
        ],
    )
    def test_hour_counts_on_dst_days(self, city: City, day: date, n: int) -> None:
        hours = utc_hours_of_local_day(day, city.tz)
        assert len(hours) == n
        assert all(h.astimezone(ZoneInfo(city.tz)).date() == day for h in hours)

    def test_cycle_is_latest_six_hourly_at_or_before_valid_minus_24h(self) -> None:
        assert cycle_for_day(datetime(2024, 6, 2, 3, tzinfo=UTC)) == datetime(
            2024, 6, 1, 0, tzinfo=UTC
        )
        assert cycle_for_day(datetime(2024, 6, 1, 23, tzinfo=UTC)) == datetime(
            2024, 5, 31, 18, tzinfo=UTC
        )
        assert cycle_for_day(datetime(2024, 6, 1, 6, tzinfo=UTC)) == datetime(
            2024, 5, 31, 6, tzinfo=UTC
        )


class TestBuildForecasts:
    def test_daily_max_over_local_day(self) -> None:
        h = _hourly(NYC, date(2024, 6, 1), date(2024, 6, 3))
        res = build_forecasts(NYC, h, date(2024, 6, 1), date(2024, 6, 3))
        assert res.dropped_dates == []
        assert res.forecasts["tmax_c"].round(3).tolist() == [12.3, 12.3, 12.3]
        assert (res.forecasts["model"] == "gfs_global").all()

    def test_dst_day_uses_utc_alignment(self) -> None:
        h = _hourly(NYC, date(2024, 3, 9), date(2024, 3, 11))
        res = build_forecasts(NYC, h, date(2024, 3, 10), date(2024, 3, 10))
        assert len(res.forecasts) == 1

    def test_drops_days_with_null_or_missing_hours(self) -> None:
        h = _hourly(LON, date(2024, 1, 1), date(2024, 1, 5))
        for hour in utc_hours_of_local_day(date(2024, 1, 2), "Europe/London"):
            h[hour] = None  # all-null day
        h[utc_hours_of_local_day(date(2024, 1, 3), "Europe/London")[5]] = None  # partial day
        del h[utc_hours_of_local_day(date(2024, 1, 4), "Europe/London")[0]]  # missing key
        res = build_forecasts(LON, h, date(2024, 1, 1), date(2024, 1, 5))
        assert res.dropped_dates == [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
        assert res.forecasts["target_local_date"].tolist() == [date(2024, 1, 1), date(2024, 1, 5)]

    def test_empty_result_keeps_schema(self) -> None:
        res = build_forecasts(LON, {}, date(2024, 1, 1), date(2024, 1, 1))
        assert res.forecasts.empty
        assert "known_at_utc" in res.forecasts.columns

    @pytest.mark.parametrize("city", [NYC, CHI, LON])
    @pytest.mark.parametrize(
        "day", [date(2024, 1, 15), date(2024, 3, 10), date(2024, 7, 1), date(2024, 11, 3)]
    )
    def test_known_at_assumption_precedes_target_daytime(self, city: City, day: date) -> None:
        h = _hourly(city, day, day)
        row = build_forecasts(city, h, day, day).forecasts.iloc[0]
        cycle, known = row["cycle_time_utc"], row["known_at_utc"]
        assert known - cycle == PUBLICATION_LAG
        local_6am = datetime(day.year, day.month, day.day, 6, tzinfo=ZoneInfo(city.tz))
        assert known.to_pydatetime() <= local_6am
        # Every contributing run was issued at or before the stated cycle.
        hours = utc_hours_of_local_day(day, city.tz)
        assert all(cycle_for_day(x) <= cycle.to_pydatetime() for x in hours)


class TestParseAndFetch:
    def _payload(self) -> dict[str, Any]:
        return {
            "hourly": {
                "time": ["2024-01-01T00:00", "2024-01-01T01:00"],
                VARIABLE: [1.5, None],
            }
        }

    def test_parse_hourly(self) -> None:
        got = parse_hourly(self._payload())
        assert got == {
            datetime(2024, 1, 1, 0, tzinfo=UTC): 1.5,
            datetime(2024, 1, 1, 1, tzinfo=UTC): None,
        }

    def test_year_chunks(self) -> None:
        assert year_chunks(date(2023, 10, 1), date(2024, 2, 1)) == [
            (date(2023, 10, 1), date(2023, 12, 31)),
            (date(2024, 1, 1), date(2024, 2, 1)),
        ]

    def test_fetch_chunks_caches_and_requests_utc(self, tmp_path: Path) -> None:
        calls: list[dict[str, Any]] = []

        class Resp:
            def json(self) -> dict[str, Any]:
                return TestParseAndFetch()._payload()

        def fake_get(url: str, params: Any) -> Resp:
            calls.append(dict(params))
            return Resp()

        got = fetch_hourly(
            LON, date(2023, 12, 30), date(2024, 1, 2), get=fake_get, cache_dir=tmp_path, pause_s=0
        )
        assert len(calls) == 2
        assert {c["timezone"] for c in calls} == {"GMT"}
        assert calls[0]["models"] == "gfs_global"
        assert calls[0]["hourly"] == VARIABLE
        assert len(got) == 2
        fetch_hourly(
            LON, date(2023, 12, 30), date(2024, 1, 2), get=fake_get, cache_dir=tmp_path, pause_s=0
        )
        assert len(calls) == 2  # served from cache
        fetch_hourly(LON, date(2023, 12, 30), date(2023, 12, 31), get=fake_get, pause_s=0)
        assert len(calls) == 3
