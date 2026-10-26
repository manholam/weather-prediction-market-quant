"""Tests for the GHCN-Daily parser and truth-table builder (offline)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from weather_pm_quant.ingest.noaa import (
    STATIONS,
    Station,
    build_observations,
    fetch_dly,
    observation_known_at,
    parse_dly,
    with_known_at,
)


def dly_line(
    station: str, year: int, month: int, element: str, slots: dict[int, tuple[int, str]]
) -> str:
    """Build one fixed-width ``.dly`` line; ``slots`` maps day -> (tenths, qflag)."""
    out = f"{station:<11}{year:04d}{month:02d}{element}"
    for day in range(1, 32):
        value, q = slots.get(day, (-9999, ""))
        out += f"{value:5d}" + " " + (q or " ") + "S"
    return out + "\n"


JAN = dly_line("USW00014732", 2024, 1, "TMAX", {1: (56, ""), 2: (-11, "I"), 3: (0, "")})
FEB = dly_line("USW00014732", 2024, 2, "TMAX", {29: (100, ""), 30: (999, "")})
PRCP = dly_line("USW00014732", 2024, 1, "PRCP", {1: (5, "")})
LON = dly_line("UKE00107650", 2024, 1, "TMAX", {9: (80, ""), 10: (90, ""), 11: (70, "")})


class TestParseDly:
    def test_values_flags_and_missing(self) -> None:
        df = parse_dly(JAN + PRCP)
        assert df["ghcn_date"].tolist() == [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)]
        assert df["tmax_c"].tolist() == [5.6, -1.1, 0.0]
        assert df["qflag"].tolist() == ["", "I", ""]
        assert set(df["station_id"]) == {"USW00014732"}

    def test_ignores_other_elements(self) -> None:
        assert parse_dly(PRCP).empty

    def test_ignores_invalid_day_slots(self) -> None:
        # Feb 30 does not exist: only the leap day survives.
        assert parse_dly(FEB)["ghcn_date"].tolist() == [date(2024, 2, 29)]

    def test_tolerates_short_lines(self) -> None:
        assert parse_dly("\n  \nshort\n").empty
        truncated = JAN.rstrip("\n")[: 21 + 8 * 3 + 3] + "\n"
        assert len(parse_dly(truncated)) == 3


class TestBuildObservations:
    def test_window_and_date_shift(self) -> None:
        ny = Station("USW00014732", "New York", 0, 0, "America/New_York")
        london = Station("UKE00107650", "London", 0, 0, "Europe/London", date_shift_days=1)
        obs = build_observations(
            [ny, london],
            {ny.station_id: JAN, london.station_id: LON},
            date(2024, 1, 2),
            date(2024, 1, 11),
        )
        by_city = {c: g for c, g in obs.groupby("city")}
        assert by_city["New York"]["local_date"].tolist() == [date(2024, 1, 2), date(2024, 1, 3)]
        # GHCN-D labels 9, 10, 11 January are local days 10, 11, 12; 12 January is out of window.
        assert by_city["London"]["local_date"].tolist() == [date(2024, 1, 10), date(2024, 1, 11)]
        assert by_city["London"]["tmax_c"].tolist() == [8.0, 9.0]
        assert list(obs.columns) == ["station_id", "city", "local_date", "tmax_c", "qflag"]

    def test_stations_cover_three_cities(self) -> None:
        assert {s.city for s in STATIONS} == {"New York", "Chicago", "London"}
        assert {s.station_id: s.date_shift_days for s in STATIONS}["UKE00107650"] == 1


class TestKnownAt:
    def test_rule_is_noon_utc_next_day(self) -> None:
        assert observation_known_at(date(2024, 3, 31)) == datetime(2024, 4, 1, 12, tzinfo=UTC)

    def test_with_known_at_adds_utc_column(self) -> None:
        obs = pd.DataFrame({"local_date": [date(2024, 1, 2)]})
        out = with_known_at(obs)
        assert str(out["known_at_utc"].dtype) == "datetime64[ns, UTC]" or "UTC" in str(
            out["known_at_utc"].dtype
        )
        assert out["known_at_utc"].iloc[0] == pd.Timestamp("2024-01-03T12:00Z")


class TestFetchDly:
    def test_downloads_once_then_uses_cache(self, tmp_path: Path) -> None:
        calls: list[str] = []

        class Resp:
            text = JAN

        def fake_get(url: str, params: object) -> Resp:
            calls.append(url)
            return Resp()

        a = fetch_dly("USW00014732", get=fake_get, cache_dir=tmp_path)  # type: ignore[arg-type]
        b = fetch_dly("USW00014732", get=fake_get, cache_dir=tmp_path)  # type: ignore[arg-type]
        assert a == b == JAN
        assert calls == ["https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/USW00014732.dly"]
        fetch_dly("USW00014732", get=fake_get, cache_dir=tmp_path, refresh=True)  # type: ignore[arg-type]
        assert len(calls) == 2

    def test_without_cache_dir(self) -> None:
        class Resp:
            text = LON

        assert fetch_dly("UKE00107650", get=lambda u, p: Resp()) == LON  # type: ignore[arg-type,return-value]
        with pytest.raises(KeyError):
            build_observations([STATIONS[0]], {}, date(2024, 1, 1), date(2024, 1, 2))
