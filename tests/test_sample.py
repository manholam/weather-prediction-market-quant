"""Tests for the committed sample, its MANIFEST, and the offline sample/fetch builders."""

from __future__ import annotations

import json
import json as jsonlib
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from weather_pm_quant.ingest import fetch, sample
from weather_pm_quant.ingest.noaa import STATIONS
from weather_pm_quant.ingest.openmeteo import PUBLICATION_LAG, VARIABLE
from weather_pm_quant.store import KNOWN_AT, Store

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample"
CITIES = {"New York", "Chicago", "London"}
N_DAYS = (sample.WINDOW_END - sample.WINDOW_START).days + 1


def _manifest() -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads((SAMPLE / "MANIFEST.json").read_text())
    return manifest


class TestCommittedSample:
    def test_manifest_hashes_and_rows_match_files(self) -> None:
        manifest = _manifest()
        assert manifest["window"] == {"start": "2023-10-01", "end": "2026-09-30"}
        paths = {f["path"] for f in manifest["files"]}
        assert {sample.NOAA_FILE, sample.OPENMETEO_FILE} <= paths
        for f in manifest["files"]:
            assert f["url"] and f["licence"] and f["fetched_at"]
            assert sample.sha256_file(SAMPLE / f["path"]) == f["sha256"]
        rows = {f["path"]: f["rows"] for f in manifest["files"]}
        assert len(pd.read_parquet(SAMPLE / sample.NOAA_FILE)) == rows[sample.NOAA_FILE]
        assert len(pd.read_parquet(SAMPLE / sample.OPENMETEO_FILE)) == rows[sample.OPENMETEO_FILE]

    def test_truth_file_columns_and_window(self) -> None:
        obs = pd.read_parquet(SAMPLE / sample.NOAA_FILE)
        assert list(obs.columns) == ["station_id", "city", "local_date", "tmax_c", "qflag"]
        assert set(obs["city"]) == CITIES
        assert obs["local_date"].min() == sample.WINDOW_START
        assert obs["local_date"].max() == sample.WINDOW_END
        assert not obs.duplicated(["city", "local_date"]).any()
        assert obs["tmax_c"].between(-40, 50).all()
        by_city = obs.groupby("city").size()
        assert (by_city >= N_DAYS - 5).all()  # at most a handful of missing observations

    def test_forecast_file_columns_and_known_at_rule(self) -> None:
        fc = pd.read_parquet(SAMPLE / sample.OPENMETEO_FILE)
        assert list(fc.columns) == [
            "city",
            "lat",
            "lon",
            "model",
            "target_local_date",
            "cycle_time_utc",
            "known_at_utc",
            "tmax_c",
        ]
        assert set(fc["model"]) == {"gfs_global"}
        assert (fc["known_at_utc"] - fc["cycle_time_utc"] == PUBLICATION_LAG).all()
        tz = {s.city: ZoneInfo(s.tz) for s in STATIONS}
        for row in fc.itertuples():
            d: date = row.target_local_date
            local_6am = datetime(d.year, d.month, d.day, 6, tzinfo=tz[row.city])
            assert row.known_at_utc.to_pydatetime() <= local_6am

    def test_dropped_days_are_accounted_for(self) -> None:
        fc = pd.read_parquet(SAMPLE / sample.OPENMETEO_FILE)
        entry = next(f for f in _manifest()["files"] if f["path"] == sample.OPENMETEO_FILE)
        for city, n_dropped in entry["dropped_days"].items():
            kept = int((fc["city"] == city).sum())
            assert kept + n_dropped == N_DAYS
            assert len(entry["dropped_dates"][city]) == n_dropped
        # The documented GFS gap (null hours 2023-12-30..2024-01-18) is what was dropped.
        assert n_dropped > 0
        assert all("2023-12-29" <= d <= "2024-01-19" for d in entry["dropped_dates"]["New York"])

    def test_forecast_tracks_truth_for_every_city(self) -> None:
        """Alignment check: a one-day misdating (e.g. London before re-dating) would roughly
        double the day-ahead error spread."""
        obs = pd.read_parquet(SAMPLE / sample.NOAA_FILE)
        fc = pd.read_parquet(SAMPLE / sample.OPENMETEO_FILE)
        j = obs.merge(
            fc, left_on=["city", "local_date"], right_on=["city", "target_local_date"]
        ).assign(err=lambda d: d["tmax_c_y"] - d["tmax_c_x"])
        assert j.groupby("city")["err"].std().max() < 2.5
        assert j.groupby("city")["err"].apply(lambda s: s.abs().mean()).max() < 2.5

    def test_sample_loads_into_store_and_as_of_is_causal(self, tmp_path: Path) -> None:
        store = Store(tmp_path)
        counts = sample.load_sample(store, SAMPLE)
        assert counts["observations"] > 3000
        as_of = datetime(2025, 1, 1, tzinfo=UTC)
        for table in ("observations", "forecasts"):
            out = store.as_of(table, as_of)
            assert 0 < len(out) < counts[table]
            assert (out[KNOWN_AT] <= pd.Timestamp(as_of)).all()
        # Join each observation date to the forecast known by noon UTC the day before.
        obs = store.as_of("observations", datetime(2026, 12, 31, tzinfo=UTC))[
            ["city", "local_date"]
        ].head(50)
        events = obs.rename(columns={"local_date": "target_local_date"}).assign(
            t=pd.Timestamp("2024-06-01T12:00Z")
        )
        events["t"] = pd.to_datetime(events["t"], utc=True)
        joined = store.asof_join(events, "forecasts", ["city", "target_local_date"], "t")
        assert (joined[KNOWN_AT].dropna() <= pd.Timestamp("2024-06-01T12:00Z")).all()


def _dly(station: str, offset: float) -> str:
    """A ``.dly`` text with one value per day of every month of 2023-2026."""
    lines = []
    for year in range(2023, 2027):
        for month in range(1, 13):
            slots = "".join(f"{int(10 * (10 + offset)):5d}   " for _ in range(31))
            lines.append(f"{station:<11}{year:04d}{month:02d}TMAX" + slots)
    return "\n".join(lines) + "\n"


class TestBuilders:
    def test_build_sample_offline(self, tmp_path: Path) -> None:
        class Resp:
            def __init__(self, text: str = "", payload: Any = None) -> None:
                self.text = text
                self._payload = payload

            def json(self) -> Any:
                return self._payload

        def fake_get(url: str, params: Any) -> Resp:
            if url.endswith(".dly"):
                return Resp(text=_dly(url.rsplit("/", 1)[1][:-4], 1.0))
            lo = datetime.fromisoformat(params["start_date"]).replace(tzinfo=UTC)
            hi = datetime.fromisoformat(params["end_date"]).replace(tzinfo=UTC) + timedelta(days=1)
            times, vals = [], []
            t = lo
            while t < hi:
                times.append(t.strftime("%Y-%m-%dT%H:%M"))
                vals.append(None if t.date() == date(2024, 1, 5) else 11.0)
                t += timedelta(hours=1)
            return Resp(payload={"hourly": {"time": times, VARIABLE: vals}})

        manifest = sample.build_sample(
            tmp_path / "sample",
            tmp_path / "raw",
            get=fake_get,
            pause_s=0,  # type: ignore[arg-type]
        )
        assert manifest["files"][0]["rows"] > 3000
        entry = manifest["files"][1]
        assert entry["dropped_days"]["New York"] >= 1
        assert "2024-01-05" in entry["dropped_dates"]["New York"]
        for f in manifest["files"]:
            assert sample.sha256_file(tmp_path / "sample" / f["path"]) == f["sha256"]
        assert (tmp_path / "raw" / "noaa" / "UKE00107650.dly").exists()
        # Second run is served from the cache and is byte-identical for the truth file.
        again = sample.build_sample(
            tmp_path / "sample",
            tmp_path / "raw",
            get=None,
            pause_s=0,  # type: ignore[arg-type]
        )
        assert again["files"][0]["sha256"] == manifest["files"][0]["sha256"]

    def test_fetch_snapshots_offline(self, tmp_path: Path) -> None:
        fixtures = SAMPLE / "polymarket_fixtures"
        events = {
            "nyc": json.loads((fixtures / "gamma_event_nyc.json").read_text())[0],
            "london": json.loads((fixtures / "gamma_event_london.json").read_text())[0],
        }
        books = {
            "nyc": json.loads((fixtures / "clob_books_nyc.json").read_text()),
            "london": json.loads((fixtures / "clob_books_london.json").read_text()),
        }

        class Resp:
            def __init__(self, payload: Any) -> None:
                self.payload = payload

            def json(self) -> Any:
                return self.payload

            def raise_for_status(self) -> None:
                return None

        def fake_get(url: str, params: Any) -> Resp:
            slug: str = params["slug"]
            for key, ev in events.items():
                if f"-in-{key}-on-january-14-2026" in slug:
                    return Resp([ev])
            return Resp([])

        def fake_post(url: str, json: Any, timeout: int) -> Resp:
            first = json[0]["token_id"]
            for key, ev in events.items():
                if first == jsonlib.loads(ev["markets"][0]["clobTokenIds"])[0]:
                    return Resp(books[key])
            raise AssertionError("unknown token")

        stored = fetch.fetch_snapshots(
            tmp_path,
            today=date(2026, 1, 14),
            get=fake_get,
            post=fake_post,
            pause_s=0,  # type: ignore[arg-type]
        )
        assert stored == [
            "highest-temperature-in-nyc-on-january-14-2026",
            "highest-temperature-in-london-on-january-14-2026",
        ]
        snaps = Store(tmp_path / "store").as_of(
            "market_snapshots", datetime(2030, 1, 1, tzinfo=UTC)
        )
        assert snaps["city"].nunique() == 2
        assert list(tmp_path.glob("polymarket/*/*.event.json"))

    def test_sample_main_and_fetch_main_are_wired(self, monkeypatch: pytest.MonkeyPatch) -> None:
        called: list[str] = []
        monkeypatch.setattr(
            sample,
            "build_sample",
            lambda *a, **k: (
                called.append("sample") or {"files": [{"path": "x", "rows": 1, "sha256": "0" * 64}]}
            ),
        )
        monkeypatch.setattr(fetch, "fetch_snapshots", lambda *a, **k: called.append("fetch") or [])
        sample.main()
        fetch.main()
        assert called == ["sample", "fetch"]
