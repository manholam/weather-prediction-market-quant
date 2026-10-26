"""Execution prices and trade planning against level-1 quotes.

Two fill models: ``mid`` executes at the quote midpoint (a frictionless benchmark) and ``cross``
executes at the touch (buy at the ask, sell at the bid). Both are capped by the level-1 size on
the side taken. Trades are planned independently per bucket with fractional Kelly; the fee is
``fee_rate`` times the traded notional. A fixed bankroll is used for every day, so the PnL of
different days is not path-dependent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from weather_pm_quant.backtest.kelly import kelly_fraction
from weather_pm_quant.schemas import BucketQuote, Fill, MarketSnapshot, Side

FillModel = Literal["mid", "cross"]


@dataclass(frozen=True)
class TradeConfig:
    """Sizing and execution parameters (illustrative round numbers).

    fill_model:      ``mid`` or ``cross``.
    kelly_fraction:  fraction of full Kelly staked per bucket.
    bankroll:        capital available each day; total stake per day is capped at it.
    fee_rate:        proportional fee on traded notional.
    min_edge:        minimum net-of-fee edge (model probability minus effective cost) to trade.
    """

    fill_model: FillModel = "cross"
    kelly_fraction: float = 0.25
    bankroll: float = 1000.0
    fee_rate: float = 0.02
    min_edge: float = 0.01

    def __post_init__(self) -> None:
        if self.fill_model not in ("mid", "cross"):
            raise ValueError("fill_model must be 'mid' or 'cross'")
        if not 0.0 < self.kelly_fraction <= 1.0:
            raise ValueError("kelly_fraction must be in (0, 1]")
        if self.bankroll <= 0.0 or self.fee_rate < 0.0 or self.min_edge < 0.0:
            raise ValueError("bankroll must be positive; fee_rate and min_edge non-negative")


def execution_price(quote: BucketQuote, side: Side, model: FillModel) -> float:
    """Price at which a YES contract trades: mid, or the ask (buy) / bid (sell)."""
    if model == "mid":
        return quote.mid
    return quote.ask if side == "buy" else quote.bid


def available_size(quote: BucketQuote, side: Side) -> float:
    """Level-1 size a taker hits: the ask size when buying, the bid size when selling."""
    return quote.ask_size if side == "buy" else quote.bid_size


def settle_pnl(fill: Fill, yes_won: bool) -> float:
    """Profit of a fill after the bucket settles, net of the fee.

    A YES buyer pays ``price`` and receives 1 if the bucket won; a YES seller receives ``price``
    and pays 1 if it won.
    """
    payoff = 1.0 if yes_won else 0.0
    if fill.side == "buy":
        gross = fill.size * (payoff - fill.price)
    else:
        gross = fill.size * (fill.price - payoff)
    return gross - fill.fee


def _unit_cost(side: Side, price: float, fee_rate: float) -> float:
    """Cost of one unit of the position that wins with probability ``p`` (buy) or ``1 - p`` (sell).

    A buy costs ``price * (1 + fee_rate)`` and pays 1; a sell is a bet on NO costing
    ``1 - price * (1 - fee_rate)`` (collateral less the net premium) and paying 1.
    """
    if side == "buy":
        return price * (1.0 + fee_rate)
    return 1.0 - price * (1.0 - fee_rate)


def plan_trades(
    snapshot: MarketSnapshot, model_probs: NDArray[np.float64], cfg: TradeConfig
) -> tuple[Fill, ...]:
    """Fills for one snapshot, given the model's bucket probabilities.

    For each bucket the better of buying and selling YES is considered. A trade needs a quote that
    can be hit (price strictly inside ``(0, 1)``, positive size) and a net-of-fee edge of at least
    ``min_edge``; buckets quoted at zero are never traded. Kelly stakes are scaled down together
    if their total exceeds the bankroll.
    """
    if len(model_probs) != len(snapshot.quotes):
        raise ValueError("model_probs must have one entry per bucket")
    plans: list[tuple[int, Side, float, float]] = []  # (bucket, side, price, stake)
    for i, (quote, p) in enumerate(zip(snapshot.quotes, model_probs, strict=True)):
        best: tuple[float, Side, float, float] | None = None
        for side in ("buy", "sell"):
            price = execution_price(quote, side, cfg.fill_model)
            if not 0.0 < price < 1.0 or available_size(quote, side) <= 0.0:
                continue
            cost = _unit_cost(side, price, cfg.fee_rate)
            win = float(p) if side == "buy" else 1.0 - float(p)
            edge = win - cost
            if edge < cfg.min_edge or edge <= 0.0 or not 0.0 < cost < 1.0:
                continue
            stake = kelly_fraction(win, cost, cfg.kelly_fraction) * cfg.bankroll
            if best is None or edge > best[0]:
                best = (edge, side, price, stake)
        if best is not None:
            plans.append((i, best[1], best[2], best[3]))

    total = sum(stake for *_, stake in plans)
    scale = min(1.0, cfg.bankroll / total) if total > 0.0 else 1.0
    fills: list[Fill] = []
    for i, side, price, stake in plans:
        quote = snapshot.quotes[i]
        size = min(
            stake * scale / _unit_cost(side, price, cfg.fee_rate), available_size(quote, side)
        )
        if size <= 0.0:
            continue
        fee = cfg.fee_rate * price * size
        fills.append(Fill(snapshot.market_id, i, side, price, size, fee, snapshot.known_at))
    return tuple(fills)
