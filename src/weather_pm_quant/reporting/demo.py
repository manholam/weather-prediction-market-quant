"""Offline end-to-end run: ``make demo``.

Runs the forecast skill study on the committed sample, the backtest studies, the figures, the
interactive-page grids and the report, then checks a curated metric subset against the golden file.
Each step is timed; the run fails if the total exceeds the three-minute budget or any golden metric
deviates. Timings are written to ``build/demo_timings.json`` (untracked).
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

from weather_pm_quant.backtest.report import write_backtest
from weather_pm_quant.forecast.skill import run as run_skill
from weather_pm_quant.reporting import golden
from weather_pm_quant.reporting.bench import DEMO_BUDGET_S
from weather_pm_quant.reporting.figures import plot_forecast_skill
from weather_pm_quant.reporting.render import write_report
from weather_pm_quant.reporting.site import write_grids

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports"


def main() -> int:
    steps: list[tuple[str, Callable[[], object]]] = [
        (
            "forecast skill",
            lambda: run_skill(ROOT / "data" / "sample", REPORTS / "forecast_skill.json"),
        ),
        ("backtest studies and figures", lambda: write_backtest(REPORTS)),
        (
            "skill figure",
            lambda: plot_forecast_skill(
                json.loads((REPORTS / "forecast_skill.json").read_text()),
                REPORTS / "figures" / "forecast_skill.png",
            ),
        ),
        ("interactive-page grids", write_grids),
        ("report", write_report),
    ]
    timings: dict[str, float] = {}
    t_start = time.perf_counter()
    for name, fn in steps:
        t0 = time.perf_counter()
        fn()
        timings[name] = time.perf_counter() - t0
        print(f"{timings[name]:7.1f} s  {name}", flush=True)
    problems = golden.check()
    total = time.perf_counter() - t_start
    timings["total"] = total
    out = ROOT / "build"
    out.mkdir(exist_ok=True)
    (out / "demo_timings.json").write_text(json.dumps(timings, indent=1) + "\n")
    for p in problems:
        print(f"golden mismatch: {p}", file=sys.stderr)
    print(f"golden check: {'FAILED' if problems else 'ok'}")
    print(f"{total:7.1f} s  total (budget {DEMO_BUDGET_S:.0f} s)")
    return 1 if problems or total > DEMO_BUDGET_S else 0


if __name__ == "__main__":
    raise SystemExit(main())
