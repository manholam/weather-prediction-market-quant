"""Matplotlib diagrams for calibration results (reliability diagram, PIT histogram)."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from weather_pm_quant.evaluation.calibration import ReliabilityCurve


def plot_reliability(curve: ReliabilityCurve, ax: Any = None) -> Any:
    """Reliability diagram: observed frequency against mean forecast per bin, with the diagonal.

    Marker area is proportional to the bin count. Draws on ``ax`` if given and returns the axes.
    """
    ax = plt.subplots()[1] if ax is None else ax
    ax.plot([0, 1], [0, 1], color="0.6", linestyle="--", label="perfect calibration")
    filled = curve.counts > 0
    sizes = 400.0 * curve.counts[filled] / curve.counts.sum()
    ax.plot(curve.mean_forecast[filled], curve.obs_frequency[filled], color="C0", linewidth=1)
    ax.scatter(curve.mean_forecast[filled], curve.obs_frequency[filled], s=sizes, color="C0")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("forecast probability")
    ax.set_ylabel("observed frequency")
    ax.legend(loc="upper left")
    return ax


def plot_pit_histogram(counts: NDArray[np.int64], ax: Any = None) -> Any:
    """PIT histogram as bars of density (a calibrated forecast is flat at 1)."""
    ax = plt.subplots()[1] if ax is None else ax
    n_bins = len(counts)
    density = counts * n_bins / counts.sum()
    ax.bar(
        (np.arange(n_bins) + 0.5) / n_bins, density, width=1.0 / n_bins, color="C0", edgecolor="w"
    )
    ax.axhline(1.0, color="0.4", linestyle="--")
    ax.set_xlim(0, 1)
    ax.set_xlabel("PIT value")
    ax.set_ylabel("density")
    return ax
