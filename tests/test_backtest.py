"""Tests for Kelly sizing, fills, causal replay, and the edge-detection machinery."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from weather_pm_quant.backtest import (
    ForecastFeed,
    ReplayConfig,
    TradeConfig,
    execution_price,
    kelly_fraction,
    late_revisions,
    plan_trades,
    replay,
    settle_pnl,
)
from weather_pm_quant.backtest.edge import (
    analytic_days,
    edge_test,
    exact_days,
    exact_power,
    false_positive_rate,
    power_curve,
    recover_delta,
    shift_statistics,
)
from weather_pm_quant.backtest.report import BacktestSettings, run_backtest, write_backtest
from weather_pm_quant.schemas import Bucket, BucketQuote, Fill, Forecast, MarketSnapshot
from weather_pm_quant.synthetic import SyntheticConfig, generate

T0 = datetime(2025, 1, 1, 12, tzinfo=UTC)


def _quote(bid: float, ask: float, size: float = 100.0) -> BucketQuote:
    return BucketQuote(Bucket(10.0, 11.0), bid, ask, size, size)


def _snap(quotes: list[BucketQuote]) -> MarketSnapshot:
    return MarketSnapshot("m1", "X", date(2025, 1, 2), T0, tuple(quotes))


class TestKelly:
    def test_closed_form(self) -> None:
        # p = 0.6 at price 0.5: f* = (0.6 - 0.5) / (1 - 0.5) = 0.2
        assert kelly_fraction(0.6, 0.5) == pytest.approx(0.2)
        assert kelly_fraction(0.6, 0.5, fraction=0.25) == pytest.approx(0.05)

    def test_zero_without_edge(self) -> None:
        assert kelly_fraction(0.4, 0.5) == 0.0
        assert kelly_fraction(0.5, 0.5) == 0.0

    def test_maximises_expected_log_growth(self) -> None:
        p, c = 0.35, 0.25
        fs = np.linspace(0.0, 0.99, 9901)
        growth = p * np.log1p(fs * (1.0 - c) / c) + (1.0 - p) * np.log1p(-fs)
        assert fs[np.argmax(growth)] == pytest.approx(kelly_fraction(p, c), abs=2e-4)

    @pytest.mark.parametrize(
        ("p", "price", "frac"), [(0.5, 0.0, 1.0), (0.5, 1.0, 1.0), (1.2, 0.5, 1.0), (0.5, 0.4, 0.0)]
    )
    def test_rejects_invalid_arguments(self, p: float, price: float, frac: float) -> None:
        with pytest.raises(ValueError):
            kelly_fraction(p, price, frac)


class TestFills:
    def test_execution_prices(self) -> None:
        q = _quote(0.30, 0.34)
        assert execution_price(q, "buy", "cross") == 0.34
        assert execution_price(q, "sell", "cross") == 0.30
        assert execution_price(q, "buy", "mid") == pytest.approx(0.32)
        assert execution_price(q, "sell", "mid") == pytest.approx(0.32)

    def test_settlement_pnl_by_hand(self) -> None:
        buy = Fill("m", 0, "buy", 0.30, 10.0, 0.06, T0)
        sell = Fill("m", 0, "sell", 0.30, 10.0, 0.06, T0)
        assert settle_pnl(buy, True) == pytest.approx(10 * 0.70 - 0.06)
        assert settle_pnl(buy, False) == pytest.approx(-10 * 0.30 - 0.06)
        assert settle_pnl(sell, True) == pytest.approx(-10 * 0.70 - 0.06)
        assert settle_pnl(sell, False) == pytest.approx(10 * 0.30 - 0.06)

    def test_buys_underpriced_and_sells_overpriced(self) -> None:
        snap = _snap([_quote(0.28, 0.32), _quote(0.58, 0.62)])
        fills = plan_trades(snap, np.array([0.60, 0.20]), TradeConfig())
        assert [(f.bucket_index, f.side) for f in fills] == [(0, "buy"), (1, "sell")]
        assert fills[0].price == 0.32 and fills[1].price == 0.58

    def test_fee_is_rate_times_notional(self) -> None:
        snap = _snap([_quote(0.28, 0.32)])
        (fill,) = plan_trades(snap, np.array([0.60]), TradeConfig(fee_rate=0.02))
        assert fill.fee == pytest.approx(0.02 * fill.price * fill.size)

    def test_kelly_size_and_depth_cap(self) -> None:
        cfg = TradeConfig(fill_model="mid", kelly_fraction=0.25, bankroll=1000.0, fee_rate=0.0)
        (fill,) = plan_trades(_snap([_quote(0.28, 0.32, size=1e9)]), np.array([0.5]), cfg)
        # stake = 0.25 * (0.5 - 0.3) / 0.7 * 1000 dollars, contracts = stake / price
        assert fill.size == pytest.approx(0.25 * 0.2 / 0.7 * 1000.0 / 0.3)
        (capped,) = plan_trades(_snap([_quote(0.28, 0.32, size=5.0)]), np.array([0.5]), cfg)
        assert capped.size == 5.0

    def test_no_trade_below_min_edge_or_at_zero_price(self) -> None:
        # fair price: net edge is negative after the fee
        assert plan_trades(_snap([_quote(0.28, 0.32)]), np.array([0.30]), TradeConfig()) == ()
        # far-tail bucket quoted at zero: never bought, even with a large model probability
        zero = _snap([_quote(0.0, 0.0)])
        for model in ("mid", "cross"):
            cfg = TradeConfig(fill_model=model)  # type: ignore[arg-type]
            assert plan_trades(zero, np.array([0.5]), cfg) == ()
        # bid at zero: cannot sell at zero, and an ask of 0.01 is not underpriced vs p = 0.0
        assert plan_trades(_snap([_quote(0.0, 0.01)]), np.array([0.0]), TradeConfig()) == ()

    def test_total_stake_is_capped_at_bankroll(self) -> None:
        quotes = [_quote(0.05, 0.06) for _ in range(10)]
        cfg = TradeConfig(kelly_fraction=1.0, bankroll=1000.0, fee_rate=0.0, min_edge=0.0)
        fills = plan_trades(_snap(quotes), np.full(10, 0.5), cfg)
        assert sum(f.size * f.price for f in fills) <= 1000.0 + 1e-9

    def test_invalid_config_rejected(self) -> None:
        with pytest.raises(ValueError):
            TradeConfig(kelly_fraction=0.0)
        with pytest.raises(ValueError):
            TradeConfig(bankroll=-1.0)
        with pytest.raises(ValueError):
            plan_trades(_snap([_quote(0.1, 0.2)]), np.array([0.1, 0.2]), TradeConfig())


def _null_run(mode: str, fill: str, n_days: int = 400, seed: int = 5, delta: float = 0.0):  # type: ignore[no-untyped-def]
    data = generate(SyntheticConfig(n_days=n_days, seed=seed, delta=delta))
    rows = [*data.forecasts, *late_revisions(data)]
    cfg = ReplayConfig(mode, data.config.sigma_c, TradeConfig(fill_model=fill))  # type: ignore[arg-type]
    return replay(rows, data.snapshots, data.observations, cfg)


def _t(x: np.ndarray) -> float:  # type: ignore[type-arg]
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(x.size)))


class TestReplay:
    def test_feed_returns_latest_known_row(self) -> None:
        feed = ForecastFeed()
        day = date(2025, 1, 2)

        def mk(h: int, v: float) -> Forecast:
            return Forecast("X", "m", day, T0 - timedelta(hours=h + 6), T0 - timedelta(hours=h), v)

        feed.add(mk(5, 1.0))
        feed.add(mk(1, 2.0))
        feed.add(mk(3, 3.0))
        latest = feed.latest(day)
        assert latest is not None and latest.tmax_c == 2.0
        assert feed.latest(date(2030, 1, 1)) is None

    def test_one_result_per_settled_day_in_order(self) -> None:
        res = _null_run("guarded", "cross", n_days=30)
        assert len(res.days) == 30
        targets = [d.target for d in res.days]
        assert targets == sorted(targets)

    def test_guarded_uses_the_day_ahead_row_only(self) -> None:
        for d in _null_run("guarded", "cross", n_days=60).days:
            assert d.forecast_known_at is not None and d.forecast_known_at <= d.decision_at

    def test_leaky_reads_the_row_published_after_the_decision(self) -> None:
        days = _null_run("leaky", "cross", n_days=60).days
        assert all(
            d.forecast_known_at is not None and d.forecast_known_at > d.decision_at for d in days
        )

    def test_guarded_mode_without_any_visible_forecast_does_not_trade(self) -> None:
        data = generate(SyntheticConfig(n_days=20, seed=2, delta=0.5))
        late = late_revisions(data)  # only rows known after every decision
        res = replay(late, data.snapshots, data.observations, ReplayConfig("guarded"))
        assert res.n_fills == 0 and all(d.forecast_c is None for d in res.days)

    def test_deterministic(self) -> None:
        a = _null_run("leaky", "cross", n_days=40)
        b = _null_run("leaky", "cross", n_days=40)
        assert a == b

    def test_invalid_mode_rejected(self) -> None:
        with pytest.raises(ValueError):
            ReplayConfig(mode="oracle")  # type: ignore[arg-type]

    @settings(max_examples=25, deadline=None)
    @given(
        offsets=st.lists(st.integers(min_value=-48, max_value=48), min_size=1, max_size=6),
        seed=st.integers(min_value=0, max_value=50),
    )
    def test_property_guarded_never_reads_a_row_before_its_known_at(
        self, offsets: list[int], seed: int
    ) -> None:
        data = generate(SyntheticConfig(n_days=8, seed=seed))
        rows: list[Forecast] = []
        for f, s in zip(data.forecasts, data.snapshots, strict=True):
            for k, hours in enumerate(offsets):
                known = s.known_at + timedelta(hours=hours)
                cycle = known - timedelta(hours=6)
                rows.append(
                    Forecast(f.city, f"m{k}", f.target_local_date, cycle, known, f.tmax_c + k)
                )
        res = replay(rows, data.snapshots, data.observations, ReplayConfig("guarded"))
        for d in res.days:
            if d.forecast_known_at is not None:
                assert d.forecast_known_at <= d.decision_at


class TestLeakVsGuard:
    def test_null_data_leaky_replay_shows_fake_profit(self) -> None:
        for fill in ("cross", "mid"):
            pnl = _null_run("leaky", fill).pnl
            assert pnl.mean() > 20.0 and _t(pnl) > 10.0

    def test_null_data_guarded_replay_shows_none(self) -> None:
        cross = _null_run("guarded", "cross")
        assert cross.n_fills == 0 and cross.pnl.sum() == 0.0  # the book is fair net of spread + fee
        mid = _null_run("guarded", "mid").pnl
        assert abs(_t(mid)) < 2.0 and abs(mid.mean()) < 1.0

    def test_planted_edge_is_profitable_when_guarded(self) -> None:
        for fill in ("cross", "mid"):
            pnl = _null_run("guarded", fill, delta=0.5).pnl
            assert pnl.mean() > 5.0 and _t(pnl) > 4.0

    def test_mid_fills_beat_touch_fills(self) -> None:
        cross = _null_run("guarded", "cross", delta=0.5).pnl.sum()
        mid = _null_run("guarded", "mid", delta=0.5).pnl.sum()
        assert mid > cross

    def test_revision_weight_bounds(self) -> None:
        with pytest.raises(ValueError):
            late_revisions(generate(SyntheticConfig(n_days=2)), weight=1.5)


class TestEdgeRecovery:
    def test_book_level_shift_equals_planted_delta(self) -> None:
        # second, outcome-free estimate: implied mean minus forecast, in sigma units
        for delta in (0.0, 0.25, 0.5):
            s = shift_statistics(generate(SyntheticConfig(n_days=300, seed=4, delta=delta)))
            assert s.z_forecast.mean() == pytest.approx(delta, abs=0.005)

    @pytest.mark.parametrize("delta", [0.0, 0.3, 0.5])
    def test_outcome_based_estimate_recovers_delta(self, delta: float) -> None:
        s = shift_statistics(generate(SyntheticConfig(n_days=1500, seed=21, delta=delta)))
        res = recover_delta(s.z_outcome, n_boot=300)
        assert res.ci_low < res.estimate < res.ci_high
        assert abs(res.estimate - delta) < 3.0 * res.std_error  # sd(z) = 1: se ~ 1/sqrt(1500)
        assert res.std_error == pytest.approx(1.0 / np.sqrt(1500), rel=0.15)

    def test_test_rejects_with_a_planted_edge_and_not_without(self) -> None:
        planted = edge_test(
            shift_statistics(generate(SyntheticConfig(n_days=500, seed=3, delta=0.4))).z_outcome
        )
        assert planted.reject and planted.p_value < 1e-6 and planted.alpha == 0.05
        null = edge_test(shift_statistics(generate(SyntheticConfig(n_days=500, seed=3))).z_outcome)
        assert not null.reject

    def test_t_test_matches_scipy(self) -> None:
        from scipy import stats

        z = np.random.default_rng(0).normal(0.1, 1.0, 80)
        ref = stats.ttest_1samp(z, 0.0, alternative="greater")
        got = edge_test(z)
        assert got.t_stat == pytest.approx(ref.statistic)
        assert got.p_value == pytest.approx(ref.pvalue)

    def test_needs_two_days(self) -> None:
        with pytest.raises(ValueError):
            edge_test(np.array([1.0]))


class TestNullFalsePositiveRate:
    def test_nominal_alpha_lies_in_the_interval(self) -> None:
        res = false_positive_rate(n_seeds=500, n_days=250, seed0=9000)
        assert res.alpha == 0.05 and res.delta == 0.0
        assert res.ci_low <= 0.05 <= res.ci_high
        assert res.rate == pytest.approx(0.05, abs=0.03)

    def test_different_alpha_is_respected(self) -> None:
        res = false_positive_rate(n_seeds=300, n_days=200, alpha=0.2, seed0=100)
        assert res.ci_low <= 0.2 <= res.ci_high


class TestPowerCurve:
    def test_matches_analytic_days_and_rises_with_n(self) -> None:
        pc = power_curve(deltas=(0.3, 0.5), max_days=200, day_step=10, n_seeds=200, seed0=777)
        for i, delta in enumerate(pc.deltas):
            assert np.all(np.diff(pc.power[i]) > -0.12)  # monotone up to Monte Carlo noise
            assert pc.power[i, -1] > pc.power[i, 0]
            assert pc.days_to_target[i] == pytest.approx(pc.analytic_days[i], rel=0.25)
            assert pc.analytic_days[i] == pytest.approx(analytic_days(float(delta)))

    def test_larger_edges_need_fewer_days(self) -> None:
        pc = power_curve(deltas=(0.3, 0.5), max_days=150, day_step=10, n_seeds=100, seed0=5)
        assert pc.days_to_target[1] < pc.days_to_target[0]

    def test_unreached_target_is_nan(self) -> None:
        pc = power_curve(deltas=(0.05,), max_days=40, day_step=10, n_seeds=50, seed0=1)
        assert np.isnan(pc.days_to_target[0])

    def test_exact_days_noncentral_t(self) -> None:
        # Known requirements of the one-sided t-test at alpha = 0.05 and 80% power.
        assert [exact_days(d) for d in (0.15, 0.25, 0.35, 0.5)] == [277, 101, 52, 27]
        for delta in (0.25, 0.5):
            n = exact_days(delta)
            assert exact_power(n, delta) >= 0.8 > exact_power(n - 1, delta)
            assert n >= analytic_days(delta)  # estimating the sd costs power
        with pytest.raises(ValueError):
            exact_days(0.0)

    def test_monte_carlo_se_fields(self) -> None:
        pc = power_curve(deltas=(0.5,), max_days=60, day_step=10, n_seeds=100, seed0=3)
        assert pc.power_se == pytest.approx((0.8 * 0.2 / 100) ** 0.5)
        assert pc.exact_days[0] == 27 and pc.days_se[0] > 0

    def test_analytic_days_closed_form(self) -> None:
        # (1.6449 + 0.8416)^2 / 0.3^2 = 68.7
        assert analytic_days(0.3) == pytest.approx(68.7, abs=0.1)
        with pytest.raises(ValueError):
            analytic_days(0.0)


class TestReport:
    SMALL = BacktestSettings(
        replay_days=60,
        n_boot=50,
        fpr_seeds=20,
        fpr_days=50,
        power_deltas=(0.5,),
        power_max_days=60,
        power_seeds=20,
    )

    def test_results_structure_and_json_safety(self) -> None:
        res = run_backtest(self.SMALL)
        assert set(res) == {"settings", "leak_vs_guard", "recovery", "null_fpr", "power_curve"}
        lg = res["leak_vs_guard"]["null"]
        assert lg["leaky"]["cross"]["mean_daily_pnl"] > lg["guarded"]["cross"]["mean_daily_pnl"]
        assert len(lg["leaky"]["cross"]["cumulative_pnl"]) == 60
        assert json.loads(json.dumps(res)) == res

    def test_write_creates_json_and_figures(self, tmp_path: Path) -> None:
        path = write_backtest(tmp_path, self.SMALL)
        assert path == tmp_path / "backtest.json" and json.loads(path.read_text())["settings"]
        for name in ("leak_vs_guard.png", "power_curve.png"):
            assert (tmp_path / "figures" / name).stat().st_size > 1000

    def test_deterministic(self) -> None:
        assert run_backtest(self.SMALL) == run_backtest(replace(self.SMALL))
