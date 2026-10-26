"""Tests for the synthetic generator."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from weather_pm_quant.schemas import MarketSnapshot
from weather_pm_quant.synthetic import SyntheticConfig, SyntheticData, generate

N_DAYS = 3000
SIGMA = 2.0


def _data(delta: float, seed: int = 7, **kw: float) -> SyntheticData:
    return generate(SyntheticConfig(n_days=N_DAYS, seed=seed, delta=delta, **kw))


def _implied_mean(snap: MarketSnapshot, sigma: float) -> float:
    """Market-implied Gaussian mean by CDF inversion at the interior bucket edges.

    Mids are normalised to sum to one (multiplicative de-vig, exact for the generator's
    multiplicative overround up to tick rounding). At each finite edge e with cumulative
    probability c, mu = e - sigma * Phi^-1(c); average over edges with 0.02 < c < 0.98.
    """
    mids = np.array([q.mid for q in snap.quotes])
    cum = np.cumsum(mids / mids.sum())
    edges = [q.bucket.upper for q in snap.quotes[:-1]]
    est = [e - sigma * norm.ppf(c) for e, c in zip(edges, cum[:-1], strict=True) if 0.02 < c < 0.98]  # type: ignore[operator]
    return float(np.mean(est))


class TestShape:
    def test_lengths_and_alignment(self) -> None:
        d = generate(SyntheticConfig(n_days=30, seed=1))
        assert (
            len(d.forecasts) == len(d.observations) == len(d.snapshots) == len(d.market_means) == 30
        )
        for f, o, s in zip(d.forecasts, d.observations, d.snapshots, strict=True):
            assert f.target_local_date == o.local_date == s.target_local_date

    def test_deterministic_given_seed(self) -> None:
        a = generate(SyntheticConfig(n_days=20, seed=3, delta=0.5))
        b = generate(SyntheticConfig(n_days=20, seed=3, delta=0.5))
        c = generate(SyntheticConfig(n_days=20, seed=4, delta=0.5))
        assert a == b
        assert a != c

    def test_causal_timestamps(self) -> None:
        d = generate(SyntheticConfig(n_days=10, seed=1))
        for f, o, s in zip(d.forecasts, d.observations, d.snapshots, strict=True):
            assert f.known_at <= s.known_at < o.known_at

    def test_book_structure(self) -> None:
        d = generate(SyntheticConfig(n_days=10, seed=1))
        for s in d.snapshots:
            assert s.quotes[0].bucket.lower is None
            assert s.quotes[-1].bucket.upper is None
            for a, b in zip(s.quotes[:-1], s.quotes[1:], strict=True):
                assert a.bucket.upper == b.bucket.lower  # tiles without gaps
            for q in s.quotes:
                assert q.bid <= q.ask

    def test_every_outcome_settles_in_the_grid(self) -> None:
        d = generate(SyntheticConfig(n_days=200, seed=2))
        for o, s in zip(d.observations, d.snapshots, strict=True):
            assert 0 <= s.settle_index(o.tmax_c) < len(s.quotes)

    def test_config_validation(self) -> None:
        with pytest.raises(ValueError):
            SyntheticConfig(n_days=0)
        with pytest.raises(ValueError):
            SyntheticConfig(sigma_c=0.0)
        with pytest.raises(ValueError):
            SyntheticConfig(overround=-0.1)


class TestPlantedEdge:
    """The edge is a constant additive shift of the market-implied mean, in sigma."""

    @pytest.mark.parametrize("delta", [0.0, 0.25, 0.5, 1.0, -0.5])
    def test_market_mean_shift_is_exactly_delta_sigma(self, delta: float) -> None:
        d = generate(SyntheticConfig(n_days=500, seed=5, delta=delta))
        shifts = [m - f.tmax_c for m, f in zip(d.market_means, d.forecasts, strict=True)]
        assert shifts == pytest.approx([delta * SIGMA] * 500, abs=1e-12)

    def test_outcomes_do_not_depend_on_delta(self) -> None:
        a = generate(SyntheticConfig(n_days=300, seed=9, delta=0.0))
        b = generate(SyntheticConfig(n_days=300, seed=9, delta=1.0))
        assert [o.tmax_c for o in a.observations] == [o.tmax_c for o in b.observations]
        assert [f.tmax_c for f in a.forecasts] == [f.tmax_c for f in b.forecasts]

    def test_truth_is_forecast_plus_gaussian_noise(self) -> None:
        d = _data(0.0)
        err = np.array(
            [o.tmax_c - f.tmax_c for o, f in zip(d.observations, d.forecasts, strict=True)]
        )
        assert abs(err.mean()) < 4 * SIGMA / np.sqrt(N_DAYS)
        assert err.std(ddof=1) == pytest.approx(SIGMA, rel=0.05)

    @pytest.mark.parametrize("delta", [0.0, 0.5, 1.0])
    def test_book_implied_mean_recovers_shift(self, delta: float) -> None:
        d = _data(delta)
        gap = np.array(
            [
                _implied_mean(s, SIGMA) - f.tmax_c
                for s, f in zip(d.snapshots, d.forecasts, strict=True)
            ]
        )
        # Tick rounding adds a little noise per day; the average gap must sit on delta * sigma.
        assert gap.mean() == pytest.approx(delta * SIGMA, abs=0.05)

    def test_null_market_is_unbiased_against_outcomes(self) -> None:
        """delta = 0: on average the market-implied mean equals the realised outcome."""
        d = _data(0.0)
        resid = np.array(
            [o.tmax_c - m for o, m in zip(d.observations, d.market_means, strict=True)]
        )
        assert abs(resid.mean()) < 4 * SIGMA / np.sqrt(N_DAYS)

    def test_planted_edge_shows_as_outcome_bias(self) -> None:
        """delta > 0: the realised outcome sits delta * sigma below the market-implied mean."""
        d = _data(1.0)
        resid = np.array(
            [o.tmax_c - m for o, m in zip(d.observations, d.market_means, strict=True)]
        )
        assert resid.mean() == pytest.approx(-SIGMA, abs=4 * SIGMA / np.sqrt(N_DAYS))


class TestBooks:
    def test_average_overround_near_configured(self) -> None:
        d = generate(SyntheticConfig(n_days=500, seed=11, overround=0.05))
        avg = float(np.mean([s.overround for s in d.snapshots]))
        # Tick rounding to 0.01 moves it a little; the config value is the target.
        assert avg == pytest.approx(0.05, abs=0.005)

    def test_prices_on_tick_grid(self) -> None:
        d = generate(SyntheticConfig(n_days=20, seed=1, tick=0.01))
        for s in d.snapshots:
            for q in s.quotes:
                assert q.bid * 100 == pytest.approx(round(q.bid * 100), abs=1e-9)
                assert q.ask * 100 == pytest.approx(round(q.ask * 100), abs=1e-9)

    def test_fixed_lead_only(self) -> None:
        d = generate(SyntheticConfig(n_days=5, seed=1))
        for f in d.forecasts:
            assert (f.target_local_date - f.cycle_time_utc.date()).days == 1  # day-ahead
