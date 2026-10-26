"""Tests for the bucket grid, de-vig methods and implied distribution."""

from __future__ import annotations

import itertools
from datetime import UTC, date, datetime

import numpy as np
import pytest
from scipy.stats import norm

from weather_pm_quant.markets import (
    bucket_grid,
    devig_multiplicative,
    devig_power,
    implied_distribution,
    normal_bucket_probs,
    power_exponent,
)
from weather_pm_quant.schemas import BucketQuote, MarketSnapshot
from weather_pm_quant.synthetic import SyntheticConfig, generate


class TestBucketGrid:
    def test_structure(self) -> None:
        grid = bucket_grid(centre=10.0, width=1.0, n_inner=4)
        assert len(grid) == 6
        assert grid[0].lower is None and grid[0].upper == 8.0
        assert grid[-1].upper is None and grid[-1].lower == 12.0
        for a, b in itertools.pairwise(grid):
            assert a.upper == b.lower

    def test_tiles_the_line_exactly_once(self) -> None:
        grid = bucket_grid(centre=3.0, width=2.0, n_inner=5)
        for x in (-50.0, -2.0, -1.9999, 0.0, 3.0, 4.0, 7.9999, 8.0, 100.0):
            assert sum(b.contains(x) for b in grid) == 1

    def test_matches_generator(self) -> None:
        snap = generate(SyntheticConfig(n_days=1, seed=2)).snapshots[0]
        fc = generate(SyntheticConfig(n_days=1, seed=2)).forecasts[0]
        grid = bucket_grid(centre=np.floor(fc.tmax_c + 0.5), width=1.0, n_inner=10)
        assert tuple(q.bucket for q in snap.quotes) == grid

    def test_rejects_bad_arguments(self) -> None:
        with pytest.raises(ValueError):
            bucket_grid(0.0, 0.0, 3)
        with pytest.raises(ValueError):
            bucket_grid(0.0, 1.0, 0)

    def test_normal_bucket_probs_sum_to_one_and_match_cdf(self) -> None:
        grid = bucket_grid(10.0, 1.0, 4)
        p = normal_bucket_probs(grid, mean=10.3, sd=1.5)
        assert p.sum() == pytest.approx(1.0, abs=1e-12)
        assert p[0] == pytest.approx(norm.cdf(8.0, 10.3, 1.5))
        assert p[2] == pytest.approx(norm.cdf(10.0, 10.3, 1.5) - norm.cdf(9.0, 10.3, 1.5))
        assert p[-1] == pytest.approx(norm.sf(12.0, 10.3, 1.5))


TRUE_P = np.array([0.05, 0.20, 0.50, 0.20, 0.05])


class TestDevig:
    """Judged only by round-trip recovery of known probabilities on textbook books."""

    def test_multiplicative_round_trip(self) -> None:
        for overround in (0.0, 0.03, 0.10, 0.25):
            book = TRUE_P * (1.0 + overround)
            assert np.allclose(devig_multiplicative(book), TRUE_P, atol=1e-12)

    def test_power_round_trip(self) -> None:
        # a book distorted as q = p**(1/k) with k > 1 is over-round; k is recovered exactly
        for k in (1.0, 1.1, 1.3, 2.0):
            book = TRUE_P ** (1.0 / k)
            assert book.sum() >= 1.0 - 1e-12
            assert np.allclose(devig_power(book), TRUE_P, atol=1e-9)
            assert power_exponent(book) == pytest.approx(k, rel=1e-9)

    def test_power_handles_underround(self) -> None:
        book = TRUE_P**1.2
        assert book.sum() < 1.0
        assert np.allclose(devig_power(book), TRUE_P, atol=1e-9)

    def test_outputs_are_distributions(self) -> None:
        book = np.array([0.0, 0.02, 0.31, 0.44, 0.31, 0.02, 0.0])
        for fn in (devig_multiplicative, devig_power):
            p = fn(book)
            assert p.sum() == pytest.approx(1.0, abs=1e-9)
            assert np.all(p >= 0.0)

    def test_zero_prices_stay_zero_and_never_hit_a_log(self) -> None:
        book = np.array([0.0, 0.1, 0.5, 0.5, 0.0])
        with np.errstate(all="raise"):
            for fn in (devig_multiplicative, devig_power):
                p = fn(book)
                assert p[0] == 0.0 and p[-1] == 0.0

    def test_methods_differ_when_the_distortion_is_not_multiplicative(self) -> None:
        book = TRUE_P ** (1.0 / 1.3)
        err_mult = np.abs(devig_multiplicative(book) - TRUE_P).max()
        err_pow = np.abs(devig_power(book) - TRUE_P).max()
        assert err_pow < 1e-9 < err_mult

    @pytest.mark.parametrize("fn", [devig_multiplicative, devig_power])
    def test_rejects_invalid_books(self, fn) -> None:  # type: ignore[no-untyped-def]
        with pytest.raises(ValueError):
            fn(np.array([0.0, 0.0, 0.0]))
        with pytest.raises(ValueError):
            fn(np.array([0.5, -0.1, 0.6]))
        with pytest.raises(ValueError):
            fn(np.array([0.5, 1.2]))

    def test_power_rejects_single_priced_bucket(self) -> None:
        with pytest.raises(ValueError):
            devig_power(np.array([0.0, 0.7, 0.0]))


def _snapshot_from_mids(mids: list[float], grid_centre: float = 10.0) -> MarketSnapshot:
    grid = bucket_grid(grid_centre, 1.0, len(mids) - 2)
    quotes = tuple(
        BucketQuote(b, m - min(0.005, m, 1.0 - m), m + min(0.005, m, 1.0 - m), 100.0, 100.0)
        for b, m in zip(grid, mids, strict=True)
    )
    return MarketSnapshot(
        "m", "X", date(2025, 1, 1), datetime(2024, 12, 31, 12, tzinfo=UTC), quotes
    )


class TestImplied:
    def test_distribution_from_a_known_gaussian_book(self) -> None:
        grid = bucket_grid(10.0, 1.0, 10)
        p = normal_bucket_probs(grid, mean=10.37, sd=2.0)
        snap = _snapshot_from_mids(list(p * 1.08))
        dist = implied_distribution(snap, "multiplicative")
        assert dist.probs.sum() == pytest.approx(1.0)
        assert dist.mean == pytest.approx(10.37, abs=0.01)
        assert dist.sd == pytest.approx(2.0, abs=0.02)

    def test_power_and_multiplicative_agree_on_a_fair_book(self) -> None:
        grid = bucket_grid(10.0, 1.0, 10)
        p = normal_bucket_probs(grid, mean=9.8, sd=2.0)
        snap = _snapshot_from_mids(list(p))
        a = implied_distribution(snap, "multiplicative")
        b = implied_distribution(snap, "power")
        assert a.mean == pytest.approx(b.mean, abs=1e-9)

    def test_unknown_method_rejected(self) -> None:
        snap = _snapshot_from_mids([0.1, 0.8, 0.1])
        with pytest.raises(ValueError):
            implied_distribution(snap, "shin")  # type: ignore[arg-type]

    def test_far_tail_with_zero_quotes_is_ok(self) -> None:
        snap = _snapshot_from_mids([0.0, 0.1, 0.4, 0.4, 0.1, 0.0])
        dist = implied_distribution(snap, "multiplicative")
        assert dist.probs[0] == 0.0 and dist.probs[-1] == 0.0
        assert dist.mean == pytest.approx(10.0, abs=1e-9)

    def test_implied_mean_is_unbiased_on_generator_books(self) -> None:
        # delta = 0.3: the implied mean sits 0.3 sigma above the forecast mean (to 0.005 sigma)
        data = generate(SyntheticConfig(n_days=400, seed=11, delta=0.3))
        shift = [
            (implied_distribution(s).mean - f.tmax_c) / 2.0
            for s, f in zip(data.snapshots, data.forecasts, strict=True)
        ]
        assert np.mean(shift) == pytest.approx(0.3, abs=0.005)
