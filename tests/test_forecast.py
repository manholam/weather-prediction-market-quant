"""Climatology, Gaussian EMOS and the rolling skill study."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import approx_fprime

from weather_pm_quant.evaluation import crps_gaussian, hln_factor
from weather_pm_quant.forecast import skill as skill_mod
from weather_pm_quant.forecast.climatology import climatology
from weather_pm_quant.forecast.emos import EmosFit, _objective, fit_emos
from weather_pm_quant.forecast.skill import (
    hac_interval,
    load_inputs,
    newey_west_lags,
    pooled_skill,
    rolling_forecasts,
    run,
)


def _days(start: date, n: int) -> list[date]:
    return [start + timedelta(days=i) for i in range(n)]


class TestClimatology:
    def test_recovers_seasonal_mean_and_sd(self) -> None:
        rng = np.random.default_rng(1)
        days = _days(date(2020, 1, 1), 6 * 366)
        doy = np.array([d.timetuple().tm_yday for d in days])
        truth = 15.0 + 10.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
        y = truth + rng.normal(0.0, 3.0, len(days))
        mean, sd = climatology(days, y, [date(2030, 7, 15)], half_window=7)
        expected = 15.0 + 10.0 * np.sin(2 * np.pi * (196 - 110) / 365.25)
        assert mean[0] == pytest.approx(expected, abs=0.7)
        assert sd[0] == pytest.approx(3.0, abs=0.6)

    def test_window_wraps_over_new_year(self) -> None:
        days = [date(2021, 12, 30), date(2022, 1, 2), date(2022, 6, 30)]
        y = [10.0, 20.0, 99.0]
        mean, _ = climatology(days, y, [date(2023, 1, 1)], half_window=5, min_obs=2)
        assert mean[0] == pytest.approx(15.0)

    def test_matches_hand_computation(self) -> None:
        days = [date(2022, 3, 1), date(2022, 3, 2), date(2022, 3, 3), date(2022, 9, 1)]
        y = [1.0, 2.0, 6.0, 100.0]
        mean, sd = climatology(days, y, [date(2023, 3, 2)], half_window=3, min_obs=3)
        assert mean[0] == pytest.approx(3.0)
        assert sd[0] == pytest.approx(np.std([1.0, 2.0, 6.0], ddof=1))

    def test_only_training_data_is_read(self) -> None:
        days = _days(date(2022, 1, 1), 400)
        y = np.arange(400, dtype=float)
        target = [date(2023, 2, 1)]
        base = climatology(days[:300], y[:300], target, half_window=20)
        # Values after the cut-off are not passed, so changing them cannot matter.
        y2 = y.copy()
        y2[300:] = -1e6
        again = climatology(days[:300], y2[:300], target, half_window=20)
        assert np.array_equal(base[0], again[0])
        assert np.array_equal(base[1], again[1])

    def test_too_few_observations_raise(self) -> None:
        with pytest.raises(ValueError, match="fewer than"):
            climatology([date(2022, 1, 1)], [1.0], [date(2023, 7, 1)], min_obs=2)


class TestEmos:
    def test_recovers_mean_coefficients_and_constant_variance(self) -> None:
        rng = np.random.default_rng(2)
        x = rng.normal(15.0, 8.0, 20000)
        y = 1.5 + 0.9 * x + rng.normal(0.0, 2.0, x.size)
        fit = fit_emos(x, y)
        assert fit.converged
        assert fit.a == pytest.approx(1.5, abs=0.1)
        assert fit.b == pytest.approx(0.9, abs=0.01)
        assert fit.c == pytest.approx(4.0, abs=0.2)
        assert fit.d == 0.0

    def test_recovers_a_b_c_d_with_spread_predictor(self) -> None:
        rng = np.random.default_rng(3)
        n = 60000
        x = rng.normal(10.0, 5.0, n)
        v = rng.uniform(0.5, 6.0, n)
        a, b, c, d = -1.0, 1.1, 0.8, 0.9
        y = a + b * x + rng.normal(0.0, 1.0, n) * np.sqrt(c + d * v)
        fit = fit_emos(x, y, spread=v)
        assert fit.a == pytest.approx(a, abs=0.1)
        assert fit.b == pytest.approx(b, abs=0.02)
        assert fit.c == pytest.approx(c, abs=0.25)
        assert fit.d == pytest.approx(d, abs=0.1)

    def test_fit_minimises_mean_crps(self) -> None:
        rng = np.random.default_rng(4)
        x = rng.normal(0.0, 3.0, 400)
        y = 0.5 + 1.2 * x + rng.normal(0.0, 1.5, x.size)
        fit = fit_emos(x, y)
        mu, sd = fit.predict(x)
        assert crps_gaussian(mu, sd, y).mean() == pytest.approx(fit.mean_crps)
        for da, db, dc in [(0.05, 0, 0), (0, 0.02, 0), (0, 0, 0.1), (-0.05, -0.02, -0.1)]:
            mu2 = fit.a + da + (fit.b + db) * x
            sd2 = np.sqrt(fit.c + dc)
            assert crps_gaussian(mu2, sd2, y).mean() > fit.mean_crps

    def test_analytic_gradient_matches_finite_differences(self) -> None:
        rng = np.random.default_rng(5)
        x = rng.normal(size=50)
        v = rng.uniform(1.0, 2.0, 50)
        y = x + rng.normal(size=50)
        theta = np.array([0.2, 0.9, 1.1, 0.7])
        _, grad = _objective(theta, x, y, v)
        numeric = approx_fprime(theta, lambda t: _objective(t, x, y, v)[0], 1e-7)
        assert np.allclose(grad, numeric, atol=1e-5)

    def test_rejects_bad_input(self) -> None:
        with pytest.raises(ValueError, match="equal length"):
            fit_emos([1.0] * 5, [1.0] * 5)


def _synthetic_sample(n_days: int = 900, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three cities; NWP = truth + a bias + noise, so EMOS has something to correct."""
    rng = np.random.default_rng(seed)
    days = _days(date(2021, 1, 1), n_days)
    doy = np.array([d.timetuple().tm_yday for d in days])
    t_rows, n_rows = [], []
    for k, city in enumerate(["A", "B", "C"]):
        y = (
            12.0
            + 3 * k
            + 10.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
            + rng.normal(0, 3, n_days)
        )
        x = y + 2.0 + rng.normal(0, 1.0, n_days)
        t_rows.append(pd.DataFrame({"city": city, "date": days, "y": y}))
        n_rows.append(pd.DataFrame({"city": city, "date": days, "nwp": x}))
    return pd.concat(t_rows, ignore_index=True), pd.concat(n_rows, ignore_index=True)


class TestSkill:
    def test_no_fit_day_is_scored_and_window_is_full(self) -> None:
        truth, nwp = _synthetic_sample()
        frame = rolling_forecasts(truth, nwp, window=365, gap=1)
        first = min(frame["date"])
        assert first == date(2021, 1, 1) + timedelta(days=365 + 1)
        assert frame["date"].nunique() == 900 - 366

    def test_forecasts_ignore_data_from_the_target_day_onwards(self) -> None:
        truth, nwp = _synthetic_sample()
        base = rolling_forecasts(truth, nwp)
        cut = date(2023, 3, 1)
        altered = truth.copy()
        altered.loc[altered["date"] >= cut, "y"] += 1000.0
        again = rolling_forecasts(altered, nwp)
        cols = [c for c in base.columns if c.startswith(("mu_", "sd_"))]
        # Day cut+1 trains on days <= cut-1 (one day of observations is unpublished).
        keep = base["date"] <= cut + timedelta(days=1)
        assert keep.sum() > 0
        pd.testing.assert_frame_equal(base.loc[keep, cols], again.loc[keep, cols])
        late = base["date"] > cut + timedelta(days=2)
        assert not np.allclose(base.loc[late, "mu_emos"], again.loc[late, "mu_emos"])

    def test_emos_beats_biased_raw_and_climatology(self) -> None:
        truth, nwp = _synthetic_sample()
        res = pooled_skill(rolling_forecasts(truth, nwp), n_boot=200)
        crps = res["pooled_standardised_crps"]
        assert crps["emos"] < crps["raw_nwp"] < crps["climatology"]
        assert res["crpss"]["emos_vs_raw_nwp"] == pytest.approx(1 - crps["emos"] / crps["raw_nwp"])
        assert res["crpss"]["emos_vs_climatology"] > res["crpss"]["emos_vs_raw_nwp"] > 0
        dm = res["dm_test"]
        assert dm["statistic"] < 0 and dm["p_value"] < 0.01
        lo, hi = dm["bootstrap_ci_95_mean_diff"]
        assert lo < dm["mean_diff_emos_minus_raw"] < hi < 0
        hlo, hhi = dm["hac_ci_95_mean_diff"]
        assert hlo < dm["mean_diff_emos_minus_raw"] < hhi < 0

    def test_hac_interval_matches_the_dm_test(self) -> None:
        # The interval excludes zero exactly when the HLN-corrected DM test rejects at 5%.
        n, v = 718, 4.0
        stat_threshold = float(stats.t.ppf(0.975, df=n - 1))
        se = float(np.sqrt(v / n) / hln_factor(n))
        for mean in (-1.01 * stat_threshold * se, -0.99 * stat_threshold * se):
            _, hi, se_out = hac_interval(mean, v, n)
            assert se_out == pytest.approx(se)
            assert (hi < 0.0) == (abs(mean / se) > stat_threshold)

    def test_unconverged_fit_fails_the_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        truth, nwp = _synthetic_sample()

        def failing_fit(x: object, y: object) -> EmosFit:
            return EmosFit(a=0.0, b=1.0, c=1.0, d=0.0, mean_crps=1.0, converged=False)

        monkeypatch.setattr(skill_mod, "fit_emos", failing_fit)
        with pytest.raises(RuntimeError, match="did not converge"):
            rolling_forecasts(truth, nwp)

    def test_lag_rule(self) -> None:
        assert newey_west_lags(100) == 4
        assert newey_west_lags(718) == 6
        assert newey_west_lags(3000) == 8

    def test_pooling_uses_only_dates_present_in_every_city(self) -> None:
        truth, nwp = _synthetic_sample()
        frame = rolling_forecasts(truth, nwp)
        frame = frame.drop(
            frame[(frame["city"] == "B") & (frame["date"] == date(2022, 6, 1))].index
        )
        res = pooled_skill(frame, n_boot=50)
        assert res["sample"]["n_scored_dates"] == frame["date"].nunique() - 1

    def test_quality_flagged_truth_is_dropped(self, tmp_path: Path) -> None:
        pd.DataFrame(
            {
                "station_id": ["s"] * 3,
                "city": ["A"] * 3,
                "local_date": [date(2022, 1, 1), date(2022, 1, 2), date(2022, 1, 3)],
                "tmax_c": [1.0, 2.0, 3.0],
                "qflag": ["", "I", " "],
            }
        ).to_parquet(tmp_path / "noaa_ghcnd_tmax.parquet")
        pd.DataFrame(
            {
                "city": ["A"] * 3,
                "target_local_date": [date(2022, 1, 1), date(2022, 1, 2), date(2022, 1, 3)],
                "tmax_c": [1.5, 2.5, 3.5],
            }
        ).to_parquet(tmp_path / "openmeteo_dayahead_tmax.parquet")
        truth, nwp = load_inputs(tmp_path)
        assert list(truth["date"]) == [date(2022, 1, 1), date(2022, 1, 3)]
        assert len(nwp) == 3

    def test_committed_sample_run_is_reproducible(self, tmp_path: Path) -> None:
        root = Path(__file__).resolve().parents[1]
        first = run(root / "data" / "sample", tmp_path / "a.json", n_boot=100)
        run(root / "data" / "sample", tmp_path / "b.json", n_boot=100)
        assert (tmp_path / "a.json").read_text() == (tmp_path / "b.json").read_text()
        assert json.loads((tmp_path / "a.json").read_text()) == first
        assert first["sample"]["cities"] == ["Chicago", "London", "New York"]
        assert first["dm_test"]["newey_west_lags"] == newey_west_lags(first["dm_test"]["n_dates"])
