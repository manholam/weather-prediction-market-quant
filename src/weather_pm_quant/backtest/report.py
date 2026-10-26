"""Run the backtest studies and write ``backtest.json`` plus the two figures.

``python -m weather_pm_quant.backtest.report [out_dir]`` writes ``backtest.json`` and
``figures/leak_vs_guard.png`` and ``figures/power_curve.png`` under ``out_dir`` (default
``reports``). Every Monte Carlo size is a field of :class:`BacktestSettings`.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from weather_pm_quant.backtest.edge import (
    edge_test,
    false_positive_rate,
    power_curve,
    recover_delta,
    shift_statistics,
)
from weather_pm_quant.backtest.fills import FillModel, TradeConfig
from weather_pm_quant.backtest.plots import plot_leak_vs_guard, plot_power_curve
from weather_pm_quant.backtest.replay import Mode, ReplayConfig, replay
from weather_pm_quant.backtest.revisions import late_revisions
from weather_pm_quant.evaluation import date_cluster_bootstrap
from weather_pm_quant.synthetic import SyntheticConfig, SyntheticData, generate


@dataclass(frozen=True)
class BacktestSettings:
    """Sizes and seeds of every study (defaults keep the whole run to under a minute)."""

    replay_days: int = 730
    replay_seed: int = 5
    planted_delta: float = 0.5
    revision_weight: float = 0.75
    n_boot: int = 1000
    fpr_seeds: int = 1000
    fpr_days: int = 250
    power_deltas: tuple[float, ...] = (0.15, 0.25, 0.35, 0.5)
    power_max_days: int = 400
    power_seeds: int = 300
    alpha: float = 0.05


def _clean(x: Any) -> Any:
    """Make a nested structure JSON-safe: numpy to Python, NaN to None, floats rounded."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, np.generic):
        return _clean(x.item())
    if isinstance(x, float):
        return None if math.isnan(x) or math.isinf(x) else round(x, 6)
    return x


def _cell(data: SyntheticData, mode: Mode, fill: FillModel, s: BacktestSettings) -> dict[str, Any]:
    forecasts = [*data.forecasts, *late_revisions(data, s.revision_weight)]
    cfg = ReplayConfig(mode, data.config.sigma_c, TradeConfig(fill_model=fill))
    res = replay(forecasts, data.snapshots, data.observations, cfg)
    pnl = res.pnl
    dates = np.array([d.target.toordinal() for d in res.days])
    boot = date_cluster_bootstrap(dates, pnl, n_boot=s.n_boot, seed=0)
    sd = float(pnl.std(ddof=1))
    t = float(pnl.mean() / (sd / math.sqrt(pnl.size))) if sd > 0.0 else float("nan")
    return {
        "n_days": int(pnl.size),
        "n_fills": res.n_fills,
        "total_pnl": float(pnl.sum()),
        "mean_daily_pnl": float(pnl.mean()),
        "mean_ci": [boot.ci_low, boot.ci_high],
        "t_stat": t,
        "cumulative_pnl": np.round(res.cumulative_pnl, 2),
    }


def _leak_vs_guard(delta: float, s: BacktestSettings) -> dict[str, Any]:
    data = generate(SyntheticConfig(n_days=s.replay_days, seed=s.replay_seed, delta=delta))
    block: dict[str, Any] = {"delta": delta}
    for mode in ("leaky", "guarded"):
        block[mode] = {fill: _cell(data, mode, fill, s) for fill in ("cross", "mid")}
    return block


def _recovery(delta: float, s: BacktestSettings) -> dict[str, Any]:
    data = generate(SyntheticConfig(n_days=s.replay_days, seed=s.replay_seed + 1, delta=delta))
    stats = shift_statistics(data)
    boot = recover_delta(stats.z_outcome, n_boot=s.n_boot)
    test = edge_test(stats.z_outcome, s.alpha)
    return {
        "delta": delta,
        "n_days": s.replay_days,
        "estimate_from_outcomes": boot.estimate,
        "ci": [boot.ci_low, boot.ci_high],
        "estimate_from_books": float(stats.z_forecast.mean()),
        "test": asdict(test),
    }


def run_backtest(settings: BacktestSettings | None = None) -> dict[str, Any]:
    """Run every study and return the JSON-safe results dictionary."""
    s = settings or BacktestSettings()
    fpr = false_positive_rate(s.fpr_seeds, s.fpr_days, s.alpha)
    pc = power_curve(s.power_deltas, s.power_max_days, n_seeds=s.power_seeds, alpha=s.alpha)
    results: dict[str, Any] = {
        "settings": asdict(s),
        "leak_vs_guard": {
            "null": _leak_vs_guard(0.0, s),
            "planted": _leak_vs_guard(s.planted_delta, s),
        },
        "recovery": {"null": _recovery(0.0, s), "planted": _recovery(s.planted_delta, s)},
        "null_fpr": asdict(fpr),
        "power_curve": asdict(pc),
    }
    return _clean(results)  # type: ignore[no-any-return]


def write_backtest(
    out_dir: Path | str = "reports", settings: BacktestSettings | None = None
) -> Path:
    """Run the studies, write ``backtest.json`` and the figures under ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = run_backtest(settings)
    path = out / "backtest.json"
    path.write_text(json.dumps(results, indent=1) + "\n")
    plot_leak_vs_guard(results, out / "figures" / "leak_vs_guard.png")
    plot_power_curve(results, out / "figures" / "power_curve.png")
    return path


if __name__ == "__main__":
    print(write_backtest(sys.argv[1] if len(sys.argv) > 1 else "reports"))
