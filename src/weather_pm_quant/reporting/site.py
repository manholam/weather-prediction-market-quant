"""Precomputed JSON grids for the interactive page, and the static Pages build.

``site/index.html`` is a static page that draws two Plotly.js figures from ``site/data/*.json``:
the power of the edge test against days observed for each planted edge size, and the cumulative
PnL of the leaky and guarded replays. The grids are derived from ``reports/backtest.json``;
nothing is computed in the browser beyond reading them.

``python -m weather_pm_quant.reporting.site grids`` rewrites ``site/data``;
``... build [dir]`` copies the page and its data to ``dir`` (default ``build/site``).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

from weather_pm_quant.backtest.edge import analytic_days, exact_days, exact_power

ROOT = Path(__file__).resolve().parents[3]
SITE = ROOT / "site"
REPORTS = ROOT / "reports"
FILLS = {"cross": "touch", "mid": "mid"}


def power_grid(backtest: dict[str, Any]) -> dict[str, Any]:
    """Power against days per simulated edge size, with exact and normal-approximation values."""
    pc = backtest["power_curve"]
    alpha, target = float(pc["alpha"]), float(pc["target"])
    deltas = np.round(np.arange(0.10, 0.801, 0.01), 2)
    exact_grid_days = list(range(2, int(max(pc["days"])) + 1))
    return {
        "alpha": alpha,
        "target": target,
        "n_seeds": pc["n_seeds"],
        "deltas": pc["deltas"],
        "days": pc["days"],
        "power": pc["power"],
        "days_to_target": pc["days_to_target"],
        "analytic_days": pc["analytic_days"],
        "exact_days": pc["exact_days"],
        "power_se": pc["power_se"],
        "days_se": pc["days_se"],
        "analytic_curve": {
            "deltas": deltas.tolist(),
            "days": [round(analytic_days(float(d), alpha, target), 2) for d in deltas],
        },
        "exact_curve": {
            "deltas": deltas.tolist(),
            "days": [exact_days(float(d), alpha, target) for d in deltas],
        },
        "exact_power": {
            "days": exact_grid_days,
            "power": [
                [round(exact_power(n, float(d), alpha), 4) for n in exact_grid_days]
                for d in pc["deltas"]
            ],
        },
    }


def pnl_grid(backtest: dict[str, Any]) -> dict[str, Any]:
    """Cumulative PnL series of the leaky and guarded replays, no edge and planted edge."""
    out: dict[str, Any] = {}
    for edge in ("null", "planted"):
        block = backtest["leak_vs_guard"][edge]
        series = {
            f"{mode}_{FILLS[fill]}": {
                "cumulative_pnl": block[mode][fill]["cumulative_pnl"],
                "mean_daily_pnl": block[mode][fill]["mean_daily_pnl"],
                "n_fills": block[mode][fill]["n_fills"],
            }
            for mode in ("leaky", "guarded")
            for fill in ("cross", "mid")
        }
        out[edge] = {"delta": block["delta"], "series": series}
    return out


def write_grids(backtest_path: Path = REPORTS / "backtest.json", site: Path = SITE) -> list[Path]:
    """Write ``power_curve.json`` and ``leak_vs_guard.json`` under ``site/data``."""
    backtest = json.loads(backtest_path.read_text())
    data = site / "data"
    data.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, grid in (
        ("power_curve", power_grid(backtest)),
        ("leak_vs_guard", pnl_grid(backtest)),
    ):
        path = data / f"{name}.json"
        path.write_text(json.dumps(grid, separators=(",", ":")) + "\n")
        paths.append(path)
    return paths


def build_pages(out: Path = ROOT / "build" / "site", site: Path = SITE) -> Path:
    """Copy the static page and its JSON grids into ``out`` (the Pages artifact)."""
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(site, out)
    (out / ".nojekyll").write_text("")
    return out


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    cmd = args[0] if args else "grids"
    if cmd == "grids":
        for p in write_grids():
            print(f"wrote {p}")
    elif cmd == "build":
        print(f"built {build_pages(Path(args[1]) if len(args) > 1 else ROOT / 'build' / 'site')}")
    else:
        print(f"unknown command {cmd!r}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
