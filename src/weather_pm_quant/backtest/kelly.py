"""Kelly sizing for a binary contract."""

from __future__ import annotations


def kelly_fraction(p: float, price: float, fraction: float = 1.0) -> float:
    """Fraction of bankroll to stake on a binary contract, scaled by ``fraction``.

    The contract costs ``price`` and pays 1 if the event occurs, which has probability ``p``.
    Maximising ``p * log(1 + f * (1 - price) / price) + (1 - p) * log(1 - f)`` over the staked
    fraction ``f`` gives the full-Kelly stake ``f* = (p - price) / (1 - price)`` (zero without a
    positive edge). ``fraction`` in ``(0, 1]`` gives fractional Kelly.
    """
    if not 0.0 < price < 1.0:
        raise ValueError("price must be strictly between 0 and 1")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be a probability")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    if p <= price:
        return 0.0
    return fraction * (p - price) / (1.0 - price)
