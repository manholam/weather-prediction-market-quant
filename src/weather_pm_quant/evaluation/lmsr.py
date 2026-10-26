"""LMSR cost function and its identity with the sequential logarithmic scoring rule.

Hanson (2003): a market maker that quotes prices from the cost function
``C(q) = b * ln(sum_i exp(q_i / b))`` is a sequential logarithmic scoring rule. Buying the
share vector ``dq`` (moving ``q`` to ``q' = q + dq`` and prices ``p`` to ``p'``) costs
``C(q') - C(q)``, and if outcome ``j`` occurs the trader's net payoff is exactly

    dq_j - (C(q') - C(q)) = b * (ln p'_j - ln p_j),

the difference of the log scores of the new and old price vectors, scaled by ``b``. See
``docs/theory/lmsr_log_score.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import logsumexp

Floats = NDArray[np.float64]


def lmsr_cost(q: ArrayLike, b: float) -> float:
    """LMSR cost function ``C(q) = b * ln(sum_i exp(q_i / b))`` (numerically stable)."""
    if b <= 0.0:
        raise ValueError("b must be positive")
    qa = np.asarray(q, dtype=np.float64)
    return float(b * logsumexp(qa / b))


def lmsr_prices(q: ArrayLike, b: float) -> Floats:
    """Instantaneous prices ``p_i = exp(q_i / b) / sum_j exp(q_j / b)``; the gradient of ``C``."""
    if b <= 0.0:
        raise ValueError("b must be positive")
    qa = np.asarray(q, dtype=np.float64) / b
    return np.asarray(np.exp(qa - logsumexp(qa)), dtype=np.float64)


@dataclass(frozen=True)
class LmsrSimulation:
    """Output of :func:`simulate_lmsr`.

    prices:           ``(n_trades + 1, k)`` price vectors, row 0 the initial prices.
    trade_payoffs:    realised net payoff of each trade (shares received at the realised
                      outcome minus the cost paid).
    log_score_gains:  ``b * (ln p'_j - ln p_j)`` per trade, the scoring-rule side of the identity.
    maker_loss:       market maker's total loss ``q_final[j] - (C(q_final) - C(q_0))``.
    outcome:          realised outcome index ``j``.
    """

    prices: Floats
    trade_payoffs: Floats
    log_score_gains: Floats
    maker_loss: float
    outcome: int


def simulate_lmsr(b: float, n_outcomes: int, n_trades: int, seed: int = 0) -> LmsrSimulation:
    """Simulate random trades on a fresh LMSR (``q = 0``) and record both sides of the identity.

    Each trade buys (or sells, if negative) random share quantities in every outcome; an
    outcome is then drawn uniformly. Illustrative round parameters, no empirical content.
    """
    if n_outcomes < 2 or n_trades < 1:
        raise ValueError("need n_outcomes >= 2 and n_trades >= 1")
    rng = np.random.default_rng(seed)
    q = np.zeros(n_outcomes)
    j = int(rng.integers(0, n_outcomes))
    prices = [lmsr_prices(q, b)]
    pay: list[float] = []
    gain: list[float] = []
    cost0 = lmsr_cost(q, b)
    for _ in range(n_trades):
        dq = rng.normal(0.0, b, size=n_outcomes)
        q_new = q + dq
        paid = lmsr_cost(q_new, b) - lmsr_cost(q, b)
        pay.append(float(dq[j] - paid))
        p_new = lmsr_prices(q_new, b)
        gain.append(float(b * (np.log(p_new[j]) - np.log(prices[-1][j]))))
        prices.append(p_new)
        q = q_new
    loss = float(q[j] - (lmsr_cost(q, b) - cost0))
    return LmsrSimulation(np.array(prices), np.array(pay), np.array(gain), loss, j)
