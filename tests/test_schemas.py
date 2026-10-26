"""Tests for the boundary dataclasses in ``weather_pm_quant.schemas``."""

from __future__ import annotations

import dataclasses
from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from weather_pm_quant.schemas import (
    Bucket,
    BucketQuote,
    Fill,
    Forecast,
    MarketSnapshot,
    Observation,
)

T0 = datetime(2024, 1, 1, 12, tzinfo=UTC)


def _quote(
    lower: float | None, upper: float | None, bid: float = 0.2, ask: float = 0.3
) -> BucketQuote:
    return BucketQuote(Bucket(lower, upper), bid=bid, ask=ask, bid_size=50.0, ask_size=40.0)


class TestBucket:
    def test_half_open_interval(self) -> None:
        b = Bucket(10.0, 11.0)
        assert b.contains(10.0)
        assert b.contains(10.999)
        assert not b.contains(11.0)
        assert not b.contains(9.999)

    def test_open_tails(self) -> None:
        assert Bucket(None, 5.0).contains(-100.0)
        assert not Bucket(None, 5.0).contains(5.0)
        assert Bucket(30.0, None).contains(1e6)
        assert not Bucket(30.0, None).contains(29.9)

    def test_rejects_empty_or_inverted(self) -> None:
        with pytest.raises(ValueError):
            Bucket(5.0, 5.0)
        with pytest.raises(ValueError):
            Bucket(6.0, 5.0)


class TestBucketQuote:
    def test_mid_and_spread(self) -> None:
        q = _quote(0.0, 1.0, bid=0.20, ask=0.30)
        assert q.mid == pytest.approx(0.25)
        assert q.spread == pytest.approx(0.10)

    @pytest.mark.parametrize(("bid", "ask"), [(0.4, 0.3), (-0.1, 0.3), (0.2, 1.1)])
    def test_rejects_bad_prices(self, bid: float, ask: float) -> None:
        with pytest.raises(ValueError):
            _quote(0.0, 1.0, bid=bid, ask=ask)

    def test_rejects_negative_size(self) -> None:
        with pytest.raises(ValueError):
            BucketQuote(Bucket(0.0, 1.0), 0.1, 0.2, bid_size=-1.0, ask_size=1.0)


class TestMarketSnapshot:
    def _snap(self) -> MarketSnapshot:
        return MarketSnapshot(
            market_id="m1",
            city="X",
            target_local_date=date(2024, 1, 2),
            known_at=T0,
            quotes=(_quote(None, 10.0), _quote(10.0, 12.0), _quote(12.0, None)),
        )

    def test_settle_index(self) -> None:
        s = self._snap()
        assert s.settle_index(5.0) == 0
        assert s.settle_index(10.0) == 1
        assert s.settle_index(12.0) == 2

    def test_overround(self) -> None:
        s = self._snap()
        assert s.overround == pytest.approx(3 * 0.25 - 1.0)

    def test_settle_index_outside_grid_raises(self) -> None:
        s = MarketSnapshot("m", "X", date(2024, 1, 2), T0, (_quote(10.0, 11.0),))
        with pytest.raises(ValueError):
            s.settle_index(50.0)

    def test_requires_quotes(self) -> None:
        with pytest.raises(ValueError):
            MarketSnapshot("m", "X", date(2024, 1, 2), T0, ())


class TestKnownAt:
    """known_at must be timezone-aware UTC on every schema that carries it."""

    def test_naive_rejected(self) -> None:
        naive = datetime(2024, 1, 1, 12)
        with pytest.raises(ValueError):
            Observation("S", "X", date(2024, 1, 1), 1.0, "", naive)

    def test_non_utc_rejected(self) -> None:
        est = timezone(timedelta(hours=-5))
        with pytest.raises(ValueError):
            Observation("S", "X", date(2024, 1, 1), 1.0, "", datetime(2024, 1, 1, tzinfo=est))

    def test_forecast_known_after_cycle(self) -> None:
        with pytest.raises(ValueError):
            Forecast(
                "X",
                "gfs",
                date(2024, 1, 2),
                cycle_time_utc=T0,
                known_at=T0 - timedelta(hours=1),
                tmax_c=1.0,
            )

    def test_forecast_ok(self) -> None:
        f = Forecast("X", "gfs", date(2024, 1, 2), T0, T0 + timedelta(hours=5), 3.5)
        assert f.tmax_c == 3.5


class TestFill:
    def test_notional_and_frozen(self) -> None:
        f = Fill("m1", 2, "buy", price=0.4, size=10.0, fee=0.04, known_at=T0)
        assert f.notional == pytest.approx(4.0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            f.price = 0.5  # type: ignore[misc]

    def test_rejects_bad_side_and_price(self) -> None:
        with pytest.raises(ValueError):
            Fill("m1", 0, "hold", 0.4, 1.0, 0.0, T0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Fill("m1", 0, "buy", 1.2, 1.0, 0.0, T0)
        with pytest.raises(ValueError):
            Fill("m1", 0, "buy", 0.4, 0.0, 0.0, T0)


def test_all_schemas_are_frozen() -> None:
    for cls in (Bucket, BucketQuote, MarketSnapshot, Forecast, Observation, Fill):
        assert dataclasses.is_dataclass(cls)
        assert cls.__dataclass_params__.frozen  # type: ignore[attr-defined]
