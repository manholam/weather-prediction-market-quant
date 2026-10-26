"""Tests for the append-only store, as-of reads and the look-ahead property."""

from __future__ import annotations

import hashlib
import tempfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from weather_pm_quant.store import KNOWN_AT, Store, StoreError

T0 = datetime(2024, 1, 1, tzinfo=UTC)
SENTINEL = 9999.0
Row = tuple[str, date, float, datetime]


def _frame(rows: list[Row]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "city": [r[0] for r in rows],
            "target_local_date": [r[1] for r in rows],
            "tmax_c": [r[2] for r in rows],
            KNOWN_AT: pd.to_datetime([r[3] for r in rows], utc=True),
        }
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestAppend:
    def test_append_only_never_touches_old_parts(self, tmp_path: Path) -> None:
        store = Store(tmp_path)
        p1 = store.append("fc", _frame([("A", date(2024, 1, 2), 1.0, T0)]))
        before = _sha(p1)
        p2 = store.append("fc", _frame([("A", date(2024, 1, 2), 2.0, T0 + timedelta(hours=1))]))
        assert p1 != p2
        assert _sha(p1) == before
        assert store.parts("fc") == [p1, p2]
        assert store.tables() == ["fc"]

    def test_rejects_bad_batches(self, tmp_path: Path) -> None:
        store = Store(tmp_path)
        good = _frame([("A", date(2024, 1, 2), 1.0, T0)])
        with pytest.raises(StoreError, match="empty"):
            store.append("fc", good.iloc[0:0])
        with pytest.raises(StoreError, match="no known_at_utc"):
            store.append("fc", good.drop(columns=[KNOWN_AT]))
        naive = good.assign(**{KNOWN_AT: pd.Timestamp("2024-01-01")})
        with pytest.raises(StoreError, match="UTC"):
            store.append("fc", naive)
        local = good.assign(**{KNOWN_AT: pd.Timestamp("2024-01-01", tz="America/New_York")})
        with pytest.raises(StoreError, match="UTC"):
            store.append("fc", local)
        nulls = good.assign(**{KNOWN_AT: pd.Series([pd.NaT], dtype="datetime64[ns, UTC]")})
        with pytest.raises(StoreError, match="nulls"):
            store.append("fc", nulls)
        with pytest.raises(StoreError, match="identifier"):
            store.append("bad name;", good)
        assert store.tables() == []

    def test_empty_store_has_no_tables(self, tmp_path: Path) -> None:
        assert Store(tmp_path / "missing").tables() == []
        assert Store(tmp_path).parts("nothing") == []


class TestAsOf:
    def test_filters_by_known_at(self, tmp_path: Path) -> None:
        store = Store(tmp_path)
        store.append(
            "fc",
            _frame(
                [
                    ("A", date(2024, 1, 2), 1.0, T0),
                    ("A", date(2024, 1, 3), 2.0, T0 + timedelta(hours=5)),
                ]
            ),
        )
        out = store.as_of("fc", T0 + timedelta(hours=1))
        assert out["tmax_c"].tolist() == [1.0]
        assert store.as_of("fc", T0 - timedelta(seconds=1)).empty

    def test_boundary_is_inclusive(self, tmp_path: Path) -> None:
        store = Store(tmp_path)
        store.append("fc", _frame([("A", date(2024, 1, 2), 1.0, T0)]))
        assert len(store.as_of("fc", T0)) == 1

    def test_latest_revision_per_key(self, tmp_path: Path) -> None:
        store = Store(tmp_path)
        key = ["city", "target_local_date"]
        store.append("fc", _frame([("A", date(2024, 1, 2), 1.0, T0)]))
        store.append("fc", _frame([("A", date(2024, 1, 2), 2.0, T0 + timedelta(hours=6))]))
        assert store.as_of("fc", T0 + timedelta(hours=1), key)["tmax_c"].tolist() == [1.0]
        assert store.as_of("fc", T0 + timedelta(hours=7), key)["tmax_c"].tolist() == [2.0]
        assert len(store.as_of("fc", T0 + timedelta(hours=7))) == 2  # no key: every version

    def test_tie_goes_to_later_part(self, tmp_path: Path) -> None:
        store = Store(tmp_path)
        key = ["city", "target_local_date"]
        store.append("fc", _frame([("A", date(2024, 1, 2), 1.0, T0)]))
        store.append("fc", _frame([("A", date(2024, 1, 2), 2.0, T0)]))
        assert store.as_of("fc", T0, key)["tmax_c"].tolist() == [2.0]

    def test_requires_utc_as_of(self, tmp_path: Path) -> None:
        store = Store(tmp_path)
        store.append("fc", _frame([("A", date(2024, 1, 2), 1.0, T0)]))
        with pytest.raises(StoreError, match="UTC"):
            store.as_of("fc", datetime(2024, 1, 1))


class TestAsofJoin:
    def test_picks_latest_known_version(self, tmp_path: Path) -> None:
        store = Store(tmp_path)
        d = date(2024, 1, 2)
        store.append("fc", _frame([("A", d, 1.0, T0), ("B", d, 10.0, T0)]))
        store.append("fc", _frame([("A", d, 2.0, T0 + timedelta(hours=6))]))
        events = pd.DataFrame(
            {
                "city": ["A", "A", "A", "B"],
                "target_local_date": [d, d, d, d],
                "decision_time": pd.to_datetime(
                    [
                        T0 - timedelta(hours=1),
                        T0 + timedelta(hours=1),
                        T0 + timedelta(hours=7),
                        T0 + timedelta(hours=7),
                    ],
                    utc=True,
                ),
            }
        )
        out = store.asof_join(
            events, "fc", ["city", "target_local_date"], "decision_time", right_prefix="fc_"
        )
        assert out["fc_tmax_c"].isna().tolist() == [True, False, False, False]
        assert out["fc_tmax_c"].dropna().tolist() == [1.0, 2.0, 10.0]
        assert (out["fc_known_at_utc"].dropna() <= out["decision_time"].iloc[1:]).all()

    def test_requires_utc_event_time(self, tmp_path: Path) -> None:
        store = Store(tmp_path)
        store.append("fc", _frame([("A", date(2024, 1, 2), 1.0, T0)]))
        events = pd.DataFrame({"city": ["A"], "t": [pd.Timestamp("2024-01-02")]})
        with pytest.raises(StoreError, match="UTC"):
            store.asof_join(events, "fc", ["city"], "t")


_CITIES = st.sampled_from(["A", "B"])
_DAYS = st.integers(0, 3)
_MINUTES = st.integers(0, 600)


def _row(city: str, day: int, value: float, minute: int) -> Row:
    return (city, date(2024, 1, 1) + timedelta(days=day), value, T0 + timedelta(minutes=minute))


_base_rows = st.lists(
    st.builds(_row, _CITIES, _DAYS, st.floats(-30, 40), _MINUTES), min_size=1, max_size=15
)


class TestNoLookAhead:
    """Property: a row injected with known_at after the query time is never visible."""

    @settings(max_examples=60, deadline=None)
    @given(
        base=_base_rows,
        injected=st.lists(
            st.builds(_row, _CITIES, _DAYS, st.just(SENTINEL), _MINUTES), min_size=1, max_size=5
        ),
        query_minute=_MINUTES,
        separate_batch=st.booleans(),
    )
    def test_future_row_never_visible(
        self,
        base: list[Row],
        injected: list[Row],
        query_minute: int,
        separate_batch: bool,
    ) -> None:
        as_of = T0 + timedelta(minutes=query_minute)
        future = [r for r in injected if r[3] > as_of]
        visible = [r for r in base if r[3] <= as_of]
        if not future:
            return
        key = ["city", "target_local_date"]
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(tmp)
            if separate_batch:
                store.append("fc", _frame(base))
                store.append("fc", _frame(future))
            else:
                store.append("fc", _frame(base + future))
            for k in (None, key):
                out = store.as_of("fc", as_of, k)
                assert (out["tmax_c"] != SENTINEL).all()
                assert (out[KNOWN_AT] <= pd.Timestamp(as_of)).all()
            events = pd.DataFrame(
                {
                    "city": [r[0] for r in base],
                    "target_local_date": [r[1] for r in base],
                    "t": pd.to_datetime([as_of] * len(base), utc=True),
                }
            )
            joined = store.asof_join(events, "fc", key, "t")
            assert (joined["tmax_c"].dropna() != SENTINEL).all()
            assert (joined[KNOWN_AT].dropna() <= pd.Timestamp(as_of)).all()
            # The join agrees with a pure-Python oracle over the visible base rows.
            for _, r in joined.iterrows():
                cands = [b for b in visible if b[0] == r["city"] and b[1] == r["target_local_date"]]
                if not cands:
                    assert pd.isna(r["tmax_c"])
                else:
                    assert r[KNOWN_AT] == pd.Timestamp(max(c[3] for c in cands))
