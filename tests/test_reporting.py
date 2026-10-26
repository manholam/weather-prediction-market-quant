"""Golden metrics, report rendering, interactive-page grids, Pages build and timing budget."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from weather_pm_quant.reporting import golden
from weather_pm_quant.reporting.bench import DEMO_BUDGET_S, STEP_BUDGET_S, run_benchmark
from weather_pm_quant.reporting.render import render, values
from weather_pm_quant.reporting.site import build_pages, pnl_grid, power_grid, write_grids

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
Results = tuple[dict[str, Any], dict[str, Any]]


@pytest.fixture(scope="module")
def results() -> Results:
    return golden.load_reports(REPORTS)


class TestGolden:
    def test_committed_results_match_the_golden_file(self) -> None:
        assert golden.check(REPORTS) == []

    def test_deviation_beyond_tolerance_is_reported(self, results: Results) -> None:
        gold = json.loads((REPORTS / "golden_metrics.json").read_text())
        actual = golden.extract_metrics(*results)
        actual["skill.crps.emos"] += 0.01  # tolerance is 1e-3
        problems = golden.compare(actual, gold)
        assert len(problems) == 1 and problems[0].startswith("skill.crps.emos")

    def test_deviation_within_tolerance_passes(self, results: Results) -> None:
        gold = json.loads((REPORTS / "golden_metrics.json").read_text())
        actual = golden.extract_metrics(*results)
        actual["skill.crps.emos"] += 5e-4
        actual["backtest.null.leaky.cross.mean_daily_pnl"] *= 1.01
        assert golden.compare(actual, gold) == []

    def test_missing_metric_is_reported(self, results: Results) -> None:
        gold = json.loads((REPORTS / "golden_metrics.json").read_text())
        actual = golden.extract_metrics(*results)
        del actual["skill.dm.statistic"]
        assert any("missing" in p for p in golden.compare(actual, gold))

    def test_golden_is_a_small_curated_subset(self) -> None:
        gold = json.loads((REPORTS / "golden_metrics.json").read_text())
        assert 20 <= len(gold["metrics"]) <= 60
        assert (REPORTS / "golden_metrics.json").stat().st_size < 10_000


class TestReport:
    def test_committed_report_is_the_rendering_of_the_committed_results(
        self,
        results: Results,
    ) -> None:
        assert (REPORTS / "REPORT.md").read_text() == render(*results)

    def test_unfilled_placeholder_is_an_error(self, results: Results) -> None:
        with pytest.raises(KeyError):
            render(*results, template="x <<no_such_value>>")

    def test_numbers_come_from_the_results(self, results: Results) -> None:
        v = values(*results)
        assert v["crps_emos"] == f"{results[0]['pooled_standardised_crps']['emos']:.3f}"
        assert v["fpr_pct"] == f"{100 * results[1]['null_fpr']['rate']:.1f}"

    def test_figures_referenced_by_the_report_exist(self) -> None:
        text = (REPORTS / "REPORT.md").read_text()
        for rel in re.findall(r"\]\((figures/[^)]+)\)", text):
            assert (REPORTS / rel).is_file(), rel


class TestSite:
    def test_committed_grids_match_the_backtest_results(
        self,
        results: Results,
    ) -> None:
        data = ROOT / "site" / "data"
        assert json.loads((data / "power_curve.json").read_text()) == json.loads(
            json.dumps(power_grid(results[1]))
        )
        assert json.loads((data / "leak_vs_guard.json").read_text()) == json.loads(
            json.dumps(pnl_grid(results[1]))
        )

    def test_write_grids_is_deterministic(self, tmp_path: Path) -> None:
        a = write_grids(REPORTS / "backtest.json", tmp_path / "a")
        b = write_grids(REPORTS / "backtest.json", tmp_path / "b")
        assert [p.read_bytes() for p in a] == [p.read_bytes() for p in b]

    def test_pages_artifact_has_the_page_and_every_file_it_fetches(self, tmp_path: Path) -> None:
        out = build_pages(tmp_path / "site")
        html = (out / "index.html").read_text()
        fetched = re.findall(r'getJSON\("([^"]+)"\)', html)
        assert fetched and all((out / rel).is_file() for rel in fetched)
        cdn = re.findall(r'<script src="(https://[^"]+)"', html)
        assert len(cdn) == 1
        assert re.search(r"plotly\.js-dist-min@\d+\.\d+\.\d+/", cdn[0])  # exact pinned version

    def test_pnl_grid_series_have_one_value_per_day(self, results: Results) -> None:
        grid = pnl_grid(results[1])
        n = results[1]["settings"]["replay_days"]
        for edge in grid.values():
            assert len(edge["series"]) == 4
            assert all(len(s["cumulative_pnl"]) == n for s in edge["series"].values())


class TestBenchmark:
    def test_scaled_steps_run_within_their_budget(self) -> None:
        # A tenth of the demo Monte Carlo sizes against a third of the budgets (slow runners).
        timings = run_benchmark(scale=0.1)
        assert [t.name.split(" (")[0] for t in timings] == [
            "skill bootstrap",
            "backtest cell bootstrap",
            "false-positive study",
            "power curve",
        ]
        assert all(t.seconds < STEP_BUDGET_S / 3 for t in timings)
        assert sum(t.seconds for t in timings) < DEMO_BUDGET_S / 3


class TestFigures:
    def test_forecast_skill_figure_is_written(self, results: Results, tmp_path: Path) -> None:
        from weather_pm_quant.reporting.figures import plot_forecast_skill

        path = tmp_path / "f" / "skill.png"
        plot_forecast_skill(results[0], path)
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
