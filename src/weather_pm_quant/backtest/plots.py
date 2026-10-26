"""Figures rendered from the backtest results dictionary (the same content as the JSON)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from weather_pm_quant.backtest.edge import exact_power
from weather_pm_quant.backtest.fills import TradeConfig


def plot_leak_vs_guard(results: dict[str, Any], path: Path) -> None:
    """Cumulative PnL of leaky and guarded replays, in percent of the daily bankroll.

    Top row: both replays on a common scale, no edge (left) and a planted edge (right). Bottom
    row: the guarded replays alone on their own scale, since they are small next to the leak.
    """
    scale = 100.0 / TradeConfig().bankroll
    panels = [("null", "No edge: delta = 0"), ("planted", None)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    for col, (key, title) in enumerate(panels):
        block = results["leak_vs_guard"][key]
        if title is None:
            title = f"Planted edge: delta = {block['delta']:g} sigma"
        for row, modes in enumerate((("leaky", "guarded"), ("guarded",))):
            ax = axes[row, col]
            for mode in modes:
                colour = "C3" if mode == "leaky" else "C0"
                for fill, style in (("cross", "-"), ("mid", ":")):
                    cell = block[mode][fill]
                    cum = np.asarray(cell["cumulative_pnl"], dtype=float) * scale
                    ax.plot(
                        np.arange(1, cum.size + 1),
                        cum,
                        color=colour,
                        linestyle=style,
                        label=(
                            f"{mode}, fills at {'touch' if fill == 'cross' else 'mid'}"
                            f" ({cell['n_fills']:,} fills)"
                        ),
                    )
            ax.axhline(0.0, color="0.5", linewidth=0.8)
            ax.legend(loc="upper left", fontsize=8)
            ax.set_ylabel("cumulative PnL (% of daily bankroll)")
        axes[0, col].set_title(title)
        axes[1, col].set_title("guarded replays alone (own scale)", fontsize=9)
        axes[1, col].set_xlabel("day")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_power_curve(results: dict[str, Any], path: Path) -> None:
    """Simulated power of the one-sided edge test against days observed, one curve per planted
    edge, with the exact noncentral-t power as a thin dashed line of the same colour."""
    pc = results["power_curve"]
    days = np.asarray(pc["days"], dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (delta, power) in enumerate(zip(pc["deltas"], pc["power"], strict=True)):
        ax.plot(days, power, color=f"C{i}", label=f"delta = {delta:g} sigma")
        exact = [exact_power(int(n), float(delta), pc["alpha"]) for n in days]
        ax.plot(days, exact, color=f"C{i}", linestyle="--", linewidth=0.8)
        needed = pc["days_to_target"][i]
        if needed is not None:
            ax.plot([needed], [pc["target"]], marker="o", color=f"C{i}")
    ax.axhline(pc["target"], color="0.5", linestyle="--", linewidth=0.8)
    ax.axhline(pc["alpha"], color="0.5", linestyle=":", linewidth=0.8)
    ax.text(days[-1], pc["target"] + 0.015, "80% power", ha="right", fontsize=8, color="0.3")
    ax.text(
        days[-1] * 0.4,
        pc["alpha"] + 0.015,
        f"alpha = {pc['alpha']:g} (false-positive rate)",
        ha="center",
        fontsize=8,
        color="0.3",
    )
    ax.set_xlabel("days observed")
    ax.set_ylabel("power (one-sided test, alpha = 0.05)")
    ax.set_ylim(0, 1.02)
    ax.plot([], [], color="0.3", linestyle="--", linewidth=0.8, label="exact (noncentral t)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
