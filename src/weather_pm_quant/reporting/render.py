"""Render ``reports/REPORT.md`` from ``report_template.md`` and the two results files.

Every number in the report is substituted from ``forecast_skill.json`` and ``backtest.json``
(placeholders look like ``<<name>>``), so the text cannot drift from the results.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from weather_pm_quant.backtest.fills import TradeConfig

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports"
TEMPLATE = Path(__file__).with_name("report_template.md")
_PLACEHOLDER = re.compile(r"<<([a-z0-9_]+)>>")


def _p_text(x: float) -> str:
    """A p-value to one order of magnitude, e.g. ``p < 1e-10`` (three places if >= 0.001)."""
    if x >= 1e-3:
        return f"p = {x:.3f}"
    return f"p < 1e-{min(10, math.ceil(-math.log10(x)) - 1)}"


def _pct(x: float, bankroll: float) -> str:
    """A PnL in contract payout units as a percentage of the daily bankroll."""
    v = 100.0 * x / bankroll
    return f"{v:.2f}" if abs(v) >= 0.1 else f"{v:.3f}"


def _narrower_pct(dm: dict[str, Any]) -> str:
    return f"{100 * (1 - dm['bootstrap_se_mean_diff'] / dm['hac_se_mean_diff']):.0f}"


def values(skill: dict[str, Any], bt: dict[str, Any]) -> dict[str, str]:
    """Placeholder name to display string."""
    crps = skill["pooled_standardised_crps"]
    dm = skill["dm_test"]
    smp = skill["sample"]
    out: dict[str, str] = {
        "crps_clim": f"{crps['climatology']:.3f}",
        "crps_raw": f"{crps['raw_nwp']:.3f}",
        "crps_emos": f"{crps['emos']:.3f}",
        "crpss_raw": f"{100 * skill['crpss']['emos_vs_raw_nwp']:.1f}",
        "crpss_clim": f"{100 * skill['crpss']['emos_vs_climatology']:.1f}",
        "dm_stat": f"{dm['statistic']:.2f}",
        "dm_p": _p_text(dm["p_value"]),
        "dm_diff": f"{dm['mean_diff_emos_minus_raw']:.3f}",
        "dm_diff_abs": f"{abs(dm['mean_diff_emos_minus_raw']):.3f}",
        "dm_ci_lo": f"{dm['hac_ci_95_mean_diff'][0]:.3f}",
        "dm_ci_hi": f"{dm['hac_ci_95_mean_diff'][1]:.3f}",
        "dm_boot_lo": f"{dm['bootstrap_ci_95_mean_diff'][0]:.3f}",
        "dm_boot_hi": f"{dm['bootstrap_ci_95_mean_diff'][1]:.3f}",
        "dm_boot_narrower_pct": _narrower_pct(dm),
        "dm_lags": str(dm["newey_west_lags"]),
        "n_boot_skill": f"{dm['bootstrap_replicates']:,}",
        "n_dates": f"{smp['n_scored_dates']:,}",
        "n_city_days": f"{smp['n_city_days']:,}",
        "first_date": smp["first_scored_date"],
        "last_date": smp["last_scored_date"],
    }
    lvg = bt["leak_vs_guard"]
    bankroll = TradeConfig().bankroll
    for edge in ("null", "planted"):
        for mode in ("leaky", "guarded"):
            for fill in ("cross", "mid"):
                cell = lvg[edge][mode][fill]
                key = f"{edge}_{mode}_{fill}"
                out[f"pnl_{key}"] = f"{cell['mean_daily_pnl']:.2f}"
                out[f"pct_{key}"] = _pct(cell["mean_daily_pnl"], bankroll)
                out[f"pct_ci_lo_{key}"] = _pct(cell["mean_ci"][0], bankroll)
                out[f"pct_ci_hi_{key}"] = _pct(cell["mean_ci"][1], bankroll)
                out[f"fills_{key}"] = f"{cell['n_fills']:,}"
                out[f"ci_lo_{key}"] = f"{cell['mean_ci'][0]:.2f}"
                out[f"ci_hi_{key}"] = f"{cell['mean_ci'][1]:.2f}"
                t = cell["t_stat"]
                out[f"t_{key}"] = "undefined" if t is None else f"{t:.1f}"
    s = bt["settings"]
    out["replay_days"] = str(s["replay_days"])
    out["planted_delta"] = f"{s['planted_delta']:g}"
    out["revision_weight"] = f"{s['revision_weight']:g}"
    out["bankroll_note"] = f"{bankroll:g}"
    for edge in ("null", "planted"):
        r = bt["recovery"][edge]
        out[f"rec_{edge}"] = f"{r['estimate_from_outcomes']:.3f}"
        out[f"rec_{edge}_lo"] = f"{r['ci'][0]:.3f}"
        out[f"rec_{edge}_hi"] = f"{r['ci'][1]:.3f}"
        out[f"book_{edge}"] = f"{r['estimate_from_books']:.3f}"
    f = bt["null_fpr"]
    out["fpr_pct"] = f"{100 * f['rate']:.1f}"
    out["fpr_lo"] = f"{100 * f['ci_low']:.1f}"
    out["fpr_hi"] = f"{100 * f['ci_high']:.1f}"
    out["fpr_seeds"] = f"{f['n_seeds']:,}"
    out["fpr_days"] = str(f["n_days"])
    pc = bt["power_curve"]
    out["power_seeds"] = str(pc["n_seeds"])
    rows = [
        "| delta (sigma) | simulated (first crossing) | exact (noncentral t) "
        "| Monte Carlo SE (days) | normal approximation |",
        "|---|---|---|---|---|",
    ]
    for d, mc, ex, se, an in zip(
        pc["deltas"],
        pc["days_to_target"],
        pc["exact_days"],
        pc["days_se"],
        pc["analytic_days"],
        strict=True,
    ):
        rows.append(f"| {d:g} | {mc:.0f} | {ex:.0f} | {se:.0f} | {an:.0f} |")
    out["power_table"] = "\n".join(rows)
    out["power_se_pp"] = f"{100 * pc['power_se']:.1f}"
    for i, d in enumerate(pc["deltas"]):
        out[f"power_mc_{i}"] = f"{pc['days_to_target'][i]:.0f}"
        out[f"power_an_{i}"] = f"{pc['analytic_days'][i]:.0f}"
        out[f"power_ex_{i}"] = f"{pc['exact_days'][i]:.0f}"
        out[f"power_se_{i}"] = f"{pc['days_se'][i]:.0f}"
        out[f"power_gap_{i}"] = f"{pc['exact_days'][i] - pc['days_to_target'][i]:.0f}"
        out[f"power_d_{i}"] = f"{d:g}"
    return out


def render(skill: dict[str, Any], bt: dict[str, Any], template: str | None = None) -> str:
    """The report text for the given results."""
    text = TEMPLATE.read_text() if template is None else template
    vals = values(skill, bt)
    missing = sorted(set(_PLACEHOLDER.findall(text)) - set(vals))
    if missing:
        raise KeyError(f"template placeholders without a value: {missing}")
    return _PLACEHOLDER.sub(lambda m: vals[m[1]], text)


def write_report(reports: Path = REPORTS) -> Path:
    skill = json.loads((reports / "forecast_skill.json").read_text())
    bt = json.loads((reports / "backtest.json").read_text())
    path = reports / "REPORT.md"
    path.write_text(render(skill, bt))
    return path


if __name__ == "__main__":
    print(write_report(Path(sys.argv[1]) if len(sys.argv) > 1 else REPORTS))
