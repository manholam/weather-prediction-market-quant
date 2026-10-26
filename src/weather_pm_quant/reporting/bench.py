"""Wall-clock timing of the expensive steps against the three-minute demo budget.

``python -m weather_pm_quant.reporting.bench`` times, at their demo sizes, the date-clustered
bootstrap of the skill study, the bootstrap inside the backtest cells, and the power curve (plus the
false-positive study), and exits non-zero if any step or the total exceeds its budget.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from weather_pm_quant.backtest.edge import false_positive_rate, power_curve
from weather_pm_quant.backtest.report import BacktestSettings
from weather_pm_quant.evaluation import date_cluster_bootstrap

DEMO_BUDGET_S = 180.0
STEP_BUDGET_S = 90.0


@dataclass(frozen=True)
class Timing:
    name: str
    seconds: float


def _time(name: str, fn: Callable[[], object]) -> Timing:
    t0 = time.perf_counter()
    fn()
    return Timing(name, time.perf_counter() - t0)


def run_benchmark(scale: float = 1.0) -> list[Timing]:
    """Time each step; ``scale`` shrinks the Monte Carlo sizes (1.0 is the demo size)."""
    s = BacktestSettings()
    rng = np.random.default_rng(0)
    n_skill = max(2, round(2000 * scale))
    n_cell = max(2, round(s.n_boot * scale))
    dates = np.repeat(np.arange(718), 3)
    paired = rng.normal(size=(dates.size, 2))
    daily = rng.normal(size=s.replay_days)
    return [
        _time(
            f"skill bootstrap ({n_skill} resamples, 718 dates x 3 cities)",
            lambda: date_cluster_bootstrap(
                dates,
                paired,
                statistic=lambda v: float(np.mean(v[:, 0] - v[:, 1])),
                n_boot=n_skill,
            ),
        ),
        _time(
            f"backtest cell bootstrap ({n_cell} resamples x 8 cells)",
            lambda: [
                date_cluster_bootstrap(np.arange(daily.size), daily, n_boot=n_cell, seed=k)
                for k in range(8)
            ],
        ),
        _time(
            "false-positive study",
            lambda: false_positive_rate(max(2, round(s.fpr_seeds * scale)), s.fpr_days, s.alpha),
        ),
        _time(
            "power curve",
            lambda: power_curve(
                s.power_deltas,
                s.power_max_days,
                n_seeds=max(2, round(s.power_seeds * scale)),
                alpha=s.alpha,
            ),
        ),
    ]


def main() -> int:
    timings = run_benchmark()
    total = sum(t.seconds for t in timings)
    for t in timings:
        print(f"{t.seconds:7.2f} s  {t.name}")
    print(f"{total:7.2f} s  total (budget {DEMO_BUDGET_S:.0f} s for the whole demo)")
    slow = [t.name for t in timings if t.seconds > STEP_BUDGET_S]
    if slow or total > DEMO_BUDGET_S:
        print(f"over budget: {slow or 'total'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
