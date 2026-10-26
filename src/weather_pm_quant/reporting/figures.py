"""Figures for the report that are not produced by the backtest module."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"climatology": "Climatology", "raw_nwp": "Raw NWP", "emos": "Gaussian EMOS"}


_ORACLE_CLIM = 1.0 / math.sqrt(math.pi)


def plot_forecast_skill(skill: dict[str, Any], path: Path) -> None:
    """Pooled standardised CRPS of the three models (left) and the EMOS minus raw difference."""
    crps = skill["pooled_standardised_crps"]
    dm = skill["dm_test"]
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(8.6, 3.8), gridspec_kw={"width_ratios": [1.9, 1.0]}
    )
    names = list(LABELS)
    bars = ax.bar([LABELS[m] for m in names], [crps[m] for m in names], color=["C7", "C1", "C0"])
    for bar, m in zip(bars, names, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, crps[m] + 0.01, f"{crps[m]:.3f}", ha="center")
    ax.axhline(_ORACLE_CLIM, color="0.35", linestyle="--", linewidth=0.9)
    ax.text(
        2.45,
        _ORACLE_CLIM + 0.012,
        "calibrated Gaussian climatology: 1/\u221a\u03c0 = 0.564",
        ha="right",
        fontsize=7.5,
        color="0.25",
    )
    ax.set_ylabel("pooled standardised CRPS")
    ax.set_ylim(0, max(crps.values()) * 1.15)
    ax.set_title("Day-ahead skill, out of sample")

    diff = dm["mean_diff_emos_minus_raw"]
    lo, hi = dm["hac_ci_95_mean_diff"]
    ax2.errorbar(
        [0], [diff], yerr=[[diff - lo], [hi - diff]], fmt="o", color="C0", capsize=6, linewidth=1.6
    )
    ax2.axhline(0.0, color="0.5", linewidth=0.8)
    ax2.set_xlim(-1, 1)
    ax2.set_xticks([0], ["EMOS minus raw NWP"])
    ax2.set_ylim(min(lo, -0.01) * 1.25, 0.01)
    ax2.set_ylabel("difference in mean standardised CRPS")
    ax2.set_title("Paired difference, 95% HAC interval", fontsize=10)
    ax2.text(
        0.12,
        diff,
        f"{diff:.3f}\n({lo:.3f}, {hi:.3f})",
        va="center",
        fontsize=8,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
