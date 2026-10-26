"""Known-value and analytic tests for the evaluation module."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
from scipy import stats
from scipy.integrate import quad

from weather_pm_quant.evaluation import (
    brier_score,
    crps_gaussian,
    date_cluster_bootstrap,
    diebold_mariano,
    hln_factor,
    lmsr_cost,
    lmsr_prices,
    log_score,
    log_score_categorical,
    mean_by_group,
    murphy_decomposition,
    newey_west_variance,
    pit_gaussian,
    pit_histogram,
    reliability_curve,
    simulate_lmsr,
    standardise,
    standardised_crps_gaussian,
)


def _crps_by_integration(mu: float, sigma: float, y: float) -> float:
    """CRPS = integral of (F(x) - 1{x >= y})^2 dx, split at the step."""
    lo, hi = mu - 14 * sigma, mu + 14 * sigma
    lo, hi = min(lo, y - 1.0), max(hi, y + 1.0)
    left = quad(lambda x: stats.norm.cdf(x, mu, sigma) ** 2, lo, y, points=[mu])[0]
    right = quad(lambda x: (stats.norm.cdf(x, mu, sigma) - 1.0) ** 2, y, hi, points=[mu])[0]
    return left + right


class TestScores:
    def test_brier_values(self) -> None:
        np.testing.assert_allclose(brier_score([0.2, 0.9, 0.5], [0, 1, 1]), [0.04, 0.01, 0.25])

    def test_log_score_values(self) -> None:
        np.testing.assert_allclose(log_score([0.8, 0.8], [1, 0]), [-math.log(0.8), -math.log(0.2)])

    def test_log_score_clipped_not_infinite(self) -> None:
        s = log_score([0.0, 1.0], [1, 0], eps=1e-9)
        np.testing.assert_allclose(s, -math.log(1e-9))

    def test_binary_scores_are_proper(self) -> None:
        # E[score] under truth q is minimised by reporting p = q.
        q = 0.3
        grid = np.linspace(0.01, 0.99, 99)
        for rule in (brier_score, log_score):
            expected = q * rule(grid, 1) + (1 - q) * rule(grid, 0)
            assert grid[np.argmin(expected)] == pytest.approx(q, abs=0.011)

    def test_categorical_log_score(self) -> None:
        probs = np.array([[0.5, 0.25, 0.25], [0.1, 0.2, 0.7]])
        np.testing.assert_allclose(
            log_score_categorical(probs, np.array([0, 2])), [-math.log(0.5), -math.log(0.7)]
        )

    def test_binary_log_score_matches_categorical(self) -> None:
        p = np.array([0.3, 0.6])
        y = np.array([1, 0])
        probs = np.column_stack([1 - p, p])
        np.testing.assert_allclose(log_score(p, y), log_score_categorical(probs, y))

    @pytest.mark.parametrize(
        "call",
        [
            lambda: brier_score([1.2], [1]),
            lambda: brier_score([0.5], [2]),
            lambda: log_score([0.5], [1], eps=0.0),
            lambda: log_score_categorical([[0.5, 0.4]], [0]),
            lambda: log_score_categorical([[0.5, 0.5]], [2]),
            lambda: log_score_categorical([[0.5, 0.5]], [0.0]),
            lambda: crps_gaussian(0.0, 0.0, 1.0),
            lambda: standardise(1.0, -1.0),
        ],
    )
    def test_invalid_inputs_raise(self, call: Callable[[], object]) -> None:
        with pytest.raises(ValueError):
            call()

    def test_crps_known_value_at_mean(self) -> None:
        # CRPS(N(0,1), 0) = (sqrt(2) - 1) / sqrt(pi)
        assert crps_gaussian(0.0, 1.0, 0.0) == pytest.approx(
            (math.sqrt(2) - 1) / math.sqrt(math.pi)
        )

    @pytest.mark.parametrize(
        ("mu", "sigma", "y"),
        [(0.0, 1.0, 0.7), (3.0, 2.5, -1.0), (-4.0, 0.5, -3.2), (10.0, 3.0, 25.0)],
    )
    def test_crps_matches_numerical_integration(self, mu: float, sigma: float, y: float) -> None:
        assert float(crps_gaussian(mu, sigma, y)) == pytest.approx(
            _crps_by_integration(mu, sigma, y), rel=1e-6
        )

    def test_crps_is_proper_under_simulation(self) -> None:
        y = np.random.default_rng(1).normal(0.0, 1.0, 200_000)
        truth = crps_gaussian(0.0, 1.0, y).mean()
        for mu, sigma in [(0.3, 1.0), (0.0, 1.5), (0.0, 0.7)]:
            assert crps_gaussian(mu, sigma, y).mean() > truth

    def test_crps_broadcasts(self) -> None:
        out = crps_gaussian(np.zeros((2, 3)), 1.0, np.arange(3.0))
        assert out.shape == (2, 3)

    def test_standardised_crps_is_unit_free(self) -> None:
        # The same forecast in deg C and deg F must give the same standardised value.
        mu_c, sig_c, y_c, clim_c = 12.0, 2.0, 15.0, 7.0
        mu_f, sig_f, y_f, clim_f = 1.8 * mu_c + 32.0, 1.8 * sig_c, 1.8 * y_c + 32.0, 1.8 * clim_c
        c = standardised_crps_gaussian(mu_c, sig_c, y_c, clim_c)
        f = standardised_crps_gaussian(mu_f, sig_f, y_f, clim_f)
        assert float(c) == pytest.approx(float(f), rel=1e-12)
        # ... while the raw CRPS differs by the factor 1.8.
        assert float(crps_gaussian(mu_f, sig_f, y_f)) == pytest.approx(
            1.8 * float(crps_gaussian(mu_c, sig_c, y_c))
        )

    def test_standardise_broadcasts_per_city(self) -> None:
        out = standardise(np.array([[2.0, 4.0], [6.0, 8.0]]), np.array([2.0, 4.0]))
        np.testing.assert_allclose(out, [[1.0, 1.0], [3.0, 2.0]])

    def test_mean_by_group(self) -> None:
        keys, means = mean_by_group(["b", "a", "b", "a", "c"], [1.0, 2.0, 3.0, 6.0, 5.0])
        assert list(keys) == ["a", "b", "c"]
        np.testing.assert_allclose(means, [4.0, 2.0, 5.0])
        with pytest.raises(ValueError):
            mean_by_group([1, 2], [1.0])


class TestCalibration:
    def test_hand_computed_murphy(self) -> None:
        p = [0.2, 0.2, 0.8, 0.8]
        y = [0, 1, 1, 1]
        m = murphy_decomposition(p, y, n_bins=2)
        assert m.reliability == pytest.approx(0.065)
        assert m.resolution == pytest.approx(0.0625)
        assert m.uncertainty == pytest.approx(0.1875)
        assert m.brier == pytest.approx(0.19)
        assert m.within_bin == pytest.approx(0.0, abs=1e-12)

    def test_identity_exact_for_binned_forecasts(self) -> None:
        rng = np.random.default_rng(3)
        p = rng.uniform(size=5000)
        y = (rng.uniform(size=5000) < p).astype(float)
        m = murphy_decomposition(p, y, n_bins=10)
        curve = reliability_curve(p, y, n_bins=10)
        # Independent route: Brier score of each forecast replaced by its bin mean.
        idx = np.minimum((p * 10).astype(int), 9)
        binned = float(np.mean((curve.mean_forecast[idx] - y) ** 2))
        assert binned == pytest.approx(m.reliability - m.resolution + m.uncertainty, abs=1e-12)
        # And the unbinned score differs only by the within-bin term.
        assert m.brier == pytest.approx(
            m.reliability - m.resolution + m.uncertainty + m.within_bin, abs=1e-12
        )
        assert m.brier == pytest.approx(float(brier_score(p, y).mean()))

    def test_calibrated_forecasts_have_small_reliability(self) -> None:
        rng = np.random.default_rng(4)
        p = rng.uniform(size=50_000)
        y = (rng.uniform(size=50_000) < p).astype(float)
        assert murphy_decomposition(p, y).reliability < 5e-4

    def test_miscalibrated_forecasts_have_large_reliability(self) -> None:
        rng = np.random.default_rng(5)
        q = rng.uniform(0.2, 0.8, size=20_000)
        y = (rng.uniform(size=q.size) < q).astype(float)
        over = np.clip(0.5 + 2.0 * (q - 0.5), 0.0, 1.0)  # overconfident
        assert murphy_decomposition(over, y).reliability > 0.02

    def test_reliability_curve_values(self) -> None:
        c = reliability_curve([0.05, 0.15, 0.95, 1.0], [0, 1, 1, 1], n_bins=10)
        assert list(c.counts) == [1, 1, 0, 0, 0, 0, 0, 0, 0, 2]
        assert c.obs_frequency[0] == 0.0 and c.obs_frequency[1] == 1.0
        assert math.isnan(c.mean_forecast[4])
        assert c.mean_forecast[9] == pytest.approx(0.975)
        np.testing.assert_allclose(c.bin_edges, np.linspace(0, 1, 11))

    def test_pit_gaussian_values(self) -> None:
        np.testing.assert_allclose(pit_gaussian(5.0, 2.0, [5.0, 7.0]), [0.5, stats.norm.cdf(1.0)])

    def test_pit_flat_for_calibrated_forecast(self) -> None:
        rng = np.random.default_rng(6)
        mu = rng.normal(size=20_000)
        y = mu + rng.normal(size=mu.size)
        counts, density = pit_histogram(pit_gaussian(mu, 1.0, y))
        assert counts.sum() == y.size
        assert stats.chisquare(counts).pvalue > 0.001
        assert density.mean() == pytest.approx(1.0)

    def test_pit_shapes_diagnose_spread(self) -> None:
        rng = np.random.default_rng(7)
        y = rng.normal(size=20_000)
        over_confident, _ = pit_histogram(pit_gaussian(0.0, 0.5, y))  # sigma too small: U shape
        under_confident, _ = pit_histogram(pit_gaussian(0.0, 2.0, y))  # sigma too large: hump
        assert over_confident[0] > 3 * over_confident[5]
        assert over_confident[9] > 3 * over_confident[5]
        assert under_confident[5] > 3 * under_confident[0]

    def test_pit_histogram_includes_one(self) -> None:
        counts, _ = pit_histogram([0.0, 1.0], n_bins=4)
        assert list(counts) == [1, 0, 0, 1]

    @pytest.mark.parametrize(
        "call",
        [
            lambda: reliability_curve([0.5], [1], n_bins=0),
            lambda: reliability_curve([0.5, 0.2], [1], n_bins=2),
            lambda: murphy_decomposition([1.5], [1]),
            lambda: murphy_decomposition([0.5], [0.5]),
            lambda: pit_histogram([1.5]),
            lambda: pit_gaussian(0.0, -1.0, 0.0),
        ],
    )
    def test_invalid_inputs_raise(self, call: Callable[[], object]) -> None:
        with pytest.raises(ValueError):
            call()


class TestDieboldMariano:
    D = np.array([1.0, -1.0, 2.0, 0.0, 1.0])  # mean 0.6, deviations .4 -1.6 1.4 -.6 .4

    def test_hln_factor_known_values(self) -> None:
        assert hln_factor(100, 1) == pytest.approx(math.sqrt(0.99))
        assert hln_factor(100, 5) == pytest.approx(math.sqrt((100 + 1 - 10 + 20 / 100) / 100))
        assert hln_factor(5, 2) == pytest.approx(math.sqrt(0.48))
        with pytest.raises(ValueError):
            hln_factor(2, 2)

    def test_newey_west_hand_computed(self) -> None:
        assert newey_west_variance(self.D, 0) == pytest.approx(1.04)
        # gamma_1 = -0.792; Bartlett weight 1/2 -> 1.04 + 2 * 0.5 * (-0.792)
        assert newey_west_variance(self.D, 1) == pytest.approx(0.248)

    def test_dm_hand_computed_no_correction(self) -> None:
        r = diebold_mariano(self.D, np.zeros(5), hln=False)
        stat = 0.6 / math.sqrt(1.04 / 5)
        assert r.statistic == pytest.approx(stat)
        assert r.p_value == pytest.approx(2 * stats.norm.sf(stat))
        assert (r.n, r.lags, r.horizon, r.mean_diff) == (5, 0, 1, pytest.approx(0.6))

    def test_dm_hand_computed_with_hln(self) -> None:
        r = diebold_mariano(self.D, np.zeros(5))
        stat = 0.6 / math.sqrt(1.04 / 5) * math.sqrt(0.8)
        assert r.statistic == pytest.approx(stat)
        assert r.p_value == pytest.approx(2 * stats.t.sf(stat, df=4))

    def test_dm_horizon_two_uses_one_lag(self) -> None:
        r = diebold_mariano(self.D, np.zeros(5), horizon=2)
        stat = 0.6 / math.sqrt(0.248 / 5) * math.sqrt(0.48)
        assert r.lags == 1
        assert r.statistic == pytest.approx(stat)

    def test_dm_sign_and_symmetry(self) -> None:
        a = np.array([2.0, 3.0, 2.5, 3.5, 2.0, 3.0])
        b = a - np.array([0.5, 0.4, 0.6, 0.3, 0.5, 0.4])
        r_ab, r_ba = diebold_mariano(a, b), diebold_mariano(b, a)
        assert r_ab.statistic > 0  # A has the larger loss
        assert r_ab.statistic == pytest.approx(-r_ba.statistic)
        assert r_ab.p_value == pytest.approx(r_ba.p_value)

    def test_dm_matches_one_sample_t_test_without_lags(self) -> None:
        rng = np.random.default_rng(8)
        d = rng.normal(0.2, 1.0, 40)
        r = diebold_mariano(d, np.zeros(40), hln=False)
        # t statistic uses ddof=1; DM uses 1/n, so DM = t * sqrt(n/(n-1)).
        t = stats.ttest_1samp(d, 0.0).statistic
        assert r.statistic == pytest.approx(t * math.sqrt(40 / 39))

    def test_dm_size_close_to_nominal_under_null(self) -> None:
        rng = np.random.default_rng(9)
        rejections = sum(
            diebold_mariano(rng.normal(size=50), np.zeros(50)).p_value < 0.05 for _ in range(3000)
        )
        assert 0.035 < rejections / 3000 < 0.065

    def test_dm_detects_a_real_difference(self) -> None:
        rng = np.random.default_rng(10)
        base = rng.normal(size=300)
        assert diebold_mariano(base + 0.5 + rng.normal(0, 0.5, 300), base).p_value < 1e-6

    def test_dm_invalid_inputs(self) -> None:
        with pytest.raises(ValueError):
            diebold_mariano([1.0, 2.0], [1.0, 2.0])
        with pytest.raises(ValueError):
            diebold_mariano([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])  # zero-variance differential
        with pytest.raises(ValueError):
            diebold_mariano([1.0, 2.0, 4.0], [0.0, 0.0, 0.0], horizon=0)
        with pytest.raises(ValueError):
            newey_west_variance([1.0, 2.0], 2)

    def test_pooled_standardised_workflow(self) -> None:
        # Per-city losses averaged per date, then tested: the intended call pattern.
        rng = np.random.default_rng(11)
        dates = np.repeat(np.arange(120), 3)
        y = rng.normal(size=360)
        la = standardised_crps_gaussian(0.3, 1.0, y, 1.0)
        lb = standardised_crps_gaussian(0.0, 1.0, y, 1.0)
        _, da = mean_by_group(dates, la)
        _, db = mean_by_group(dates, lb)
        assert len(da) == 120
        assert diebold_mariano(da, db).statistic > 0  # biased forecast A scores worse


class TestClusterBootstrap:
    @staticmethod
    def _clustered(g: int = 200, per: int = 3, seed: int = 12) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        effect = rng.normal(0.0, 1.0, g)
        values = np.repeat(effect, per) + rng.normal(0.0, 0.1, g * per)
        return np.repeat(np.arange(g), per), values

    def test_standard_error_matches_cluster_means_formula(self) -> None:
        dates, values = self._clustered()
        res = date_cluster_bootstrap(dates, values, n_boot=4000, seed=1)
        cluster_means = values.reshape(-1, 3).mean(axis=1)
        analytic = cluster_means.std(ddof=0) / math.sqrt(len(cluster_means))
        assert res.std_error == pytest.approx(analytic, rel=0.06)
        # Treating the 600 rows as independent would understate the error by about sqrt(3).
        naive = values.std(ddof=1) / math.sqrt(values.size)
        assert res.std_error > 1.5 * naive

    def test_estimate_interval_and_determinism(self) -> None:
        dates, values = self._clustered()
        a = date_cluster_bootstrap(dates, values, seed=5)
        b = date_cluster_bootstrap(dates, values, seed=5)
        assert a.estimate == pytest.approx(values.mean())
        assert a.ci_low < a.estimate < a.ci_high
        assert a.n_clusters == 200
        np.testing.assert_array_equal(a.replicates, b.replicates)

    def test_row_order_does_not_matter(self) -> None:
        dates, values = self._clustered()
        perm = np.random.default_rng(0).permutation(values.size)
        a = date_cluster_bootstrap(dates, values, n_boot=200, seed=2)
        b = date_cluster_bootstrap(dates[perm], values[perm], n_boot=200, seed=2)
        assert a.estimate == pytest.approx(b.estimate)
        assert a.ci_low == pytest.approx(b.ci_low, abs=0.03)

    def test_resampled_rows_keep_whole_dates(self) -> None:
        dates = np.array([0, 0, 1, 1, 1, 2])
        values = np.array([10.0, 10.0, 20.0, 20.0, 20.0, 30.0])
        seen: list[np.ndarray] = []

        def spy(x: np.ndarray) -> float:
            seen.append(x.copy())
            return float(x.sum())

        date_cluster_bootstrap(dates, values, spy, n_boot=50, seed=3)
        for sample in seen[:-1]:  # the last call evaluates the full-sample estimate
            u, c = np.unique(sample, return_counts=True)
            for value, count in zip(u, c, strict=True):
                assert count % {10.0: 2, 20.0: 3, 30.0: 1}[value] == 0

    def test_paired_statistic_on_two_columns(self) -> None:
        dates = np.repeat(np.arange(100), 2)
        rng = np.random.default_rng(13)
        a = rng.normal(1.0, 1.0, 200)
        values = np.column_stack([a, a - 0.5])
        res = date_cluster_bootstrap(
            dates, values, lambda x: float(np.mean(x[:, 0] - x[:, 1])), n_boot=200
        )
        assert res.estimate == pytest.approx(0.5)
        assert res.ci_low == pytest.approx(0.5) and res.ci_high == pytest.approx(0.5)

    def test_interval_coverage(self) -> None:
        # 95% intervals for the mean should cover the true mean roughly 95% of the time.
        hits = 0
        trials = 150
        for s in range(trials):
            rng = np.random.default_rng(100 + s)
            dates = np.repeat(np.arange(60), 2)
            values = np.repeat(rng.normal(0.0, 1.0, 60), 2) + rng.normal(0.0, 0.3, 120)
            r = date_cluster_bootstrap(dates, values, n_boot=300, seed=s)
            hits += r.ci_low <= 0.0 <= r.ci_high
        assert 0.88 <= hits / trials <= 0.99

    def test_invalid_inputs(self) -> None:
        with pytest.raises(ValueError):
            date_cluster_bootstrap([1, 2], [1.0])
        with pytest.raises(ValueError):
            date_cluster_bootstrap([1, 2], [[1.0, 2.0], [3.0, 4.0]])
        with pytest.raises(ValueError):
            date_cluster_bootstrap([1, 2], [1.0, 2.0], alpha=1.5)


class TestLmsr:
    def test_cost_and_prices_known_values(self) -> None:
        assert lmsr_cost([0.0, 0.0], 10.0) == pytest.approx(10.0 * math.log(2))
        np.testing.assert_allclose(lmsr_prices([0.0, 0.0, 0.0, 0.0], 5.0), 0.25)
        np.testing.assert_allclose(
            lmsr_prices([10.0, 0.0], 10.0), [math.e / (1 + math.e), 1 / (1 + math.e)]
        )

    def test_cost_stable_for_large_quantities(self) -> None:
        assert lmsr_cost([1e5, 0.0], 10.0) == pytest.approx(1e5)

    def test_prices_are_cost_gradient(self) -> None:
        q = np.array([3.0, -1.0, 2.0])
        eps = 1e-6
        grad = [
            (lmsr_cost(q + eps * np.eye(3)[i], 4.0) - lmsr_cost(q - eps * np.eye(3)[i], 4.0))
            / (2 * eps)
            for i in range(3)
        ]
        np.testing.assert_allclose(grad, lmsr_prices(q, 4.0), atol=1e-7)

    @pytest.mark.parametrize("seed", range(5))
    def test_trade_payoff_equals_log_score_difference(self, seed: int) -> None:
        sim = simulate_lmsr(b=20.0, n_outcomes=5, n_trades=40, seed=seed)
        np.testing.assert_allclose(sim.trade_payoffs, sim.log_score_gains, atol=1e-9)
        manual = 20.0 * (np.log(sim.prices[1:, sim.outcome]) - np.log(sim.prices[:-1, sim.outcome]))
        np.testing.assert_allclose(sim.trade_payoffs, manual, atol=1e-9)

    @pytest.mark.parametrize("seed", range(5))
    def test_maker_loss_telescopes_and_is_bounded(self, seed: int) -> None:
        b, n = 20.0, 5
        sim = simulate_lmsr(b=b, n_outcomes=n, n_trades=40, seed=seed)
        final = sim.prices[-1, sim.outcome]
        assert sim.maker_loss == pytest.approx(sim.trade_payoffs.sum(), abs=1e-8)
        assert sim.maker_loss == pytest.approx(b * math.log(n * final), abs=1e-8)
        assert sim.maker_loss <= b * math.log(n) + 1e-12

    def test_trading_to_belief_maximises_expected_payoff(self) -> None:
        # Propriety: a trader with belief r who moves prices p -> p' earns
        # E_r[b (ln p'_j - ln p_j)], maximised exactly at p' = r.
        b = 7.0
        p = np.array([0.5, 0.3, 0.2])
        r = np.array([0.2, 0.5, 0.3])

        def expected(p_new: np.ndarray) -> float:
            return float(b * np.sum(r * (np.log(p_new) - np.log(p))))

        best = expected(r)
        rng = np.random.default_rng(14)
        for _ in range(200):
            assert expected(rng.dirichlet(np.ones(3))) <= best + 1e-12
        # and the cost-function route agrees: payoff of the actual trade, averaged under r
        q = b * np.log(p)
        q_new = b * np.log(r)
        cost = lmsr_cost(q_new, b) - lmsr_cost(q, b)
        direct = float(np.sum(r * ((q_new - q) - cost)))
        assert direct == pytest.approx(best)

    def test_invalid_inputs(self) -> None:
        with pytest.raises(ValueError):
            lmsr_cost([0.0], 0.0)
        with pytest.raises(ValueError):
            lmsr_prices([0.0], -1.0)
        with pytest.raises(ValueError):
            simulate_lmsr(1.0, 1, 3)


class TestPlots:
    def test_diagrams_render(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from weather_pm_quant.evaluation.plots import plot_pit_histogram, plot_reliability

        rng = np.random.default_rng(15)
        p = rng.uniform(size=500)
        y = (rng.uniform(size=500) < p).astype(float)
        ax = plot_reliability(reliability_curve(p, y))
        assert len(ax.get_lines()) >= 2
        counts, _ = pit_histogram(rng.uniform(size=500))
        ax2 = plot_pit_histogram(counts)
        assert len(ax2.patches) == 10
        plt.close("all")
