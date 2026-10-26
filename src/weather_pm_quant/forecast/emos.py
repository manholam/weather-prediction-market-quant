"""Gaussian EMOS (Gneiting et al. 2005) fitted by minimum CRPS.

The predictive distribution is ``N(a + b * x, c + d * v)`` for a forecast ``x`` and an optional
spread predictor ``v`` (an ensemble variance, say). With a single deterministic forecast there is
no spread predictor, ``d`` is fixed at zero and the variance is the constant ``c``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.special import ndtr

Floats = NDArray[np.float64]

_INV_SQRT_2PI = float(1.0 / np.sqrt(2.0 * np.pi))
_INV_SQRT_PI = float(1.0 / np.sqrt(np.pi))
_MIN_VARIANCE = 1e-6


@dataclass(frozen=True)
class EmosFit:
    """Coefficients of mean ``a + b * x`` and variance ``c + d * v``, and the fitted mean CRPS."""

    a: float
    b: float
    c: float
    d: float
    mean_crps: float
    converged: bool

    def predict(self, x: ArrayLike, spread: ArrayLike | None = None) -> tuple[Floats, Floats]:
        """Predictive ``(mean, sd)`` for forecasts ``x`` (and spread predictor ``spread``)."""
        xa = np.asarray(x, dtype=np.float64)
        var = np.full_like(xa, self.c)
        if spread is not None:
            var = var + self.d * np.asarray(spread, dtype=np.float64)
        return self.a + self.b * xa, np.sqrt(var)


def _objective(theta: Floats, x: Floats, y: Floats, v: Floats | None) -> tuple[float, Floats]:
    """Mean CRPS of ``N(a + b x, c + d v)`` and its analytic gradient in ``(a, b, c[, d])``."""
    a, b, c = theta[0], theta[1], theta[2]
    var = np.full_like(x, c)
    if v is not None:
        var = var + theta[3] * v
    sigma = np.sqrt(var)
    z = (y - (a + b * x)) / sigma
    pdf = _INV_SQRT_2PI * np.exp(-0.5 * z * z)
    crps = sigma * (z * (2.0 * ndtr(z) - 1.0) + 2.0 * pdf - _INV_SQRT_PI)
    d_mu = -(2.0 * ndtr(z) - 1.0)
    d_sigma = 2.0 * pdf - _INV_SQRT_PI
    d_var = d_sigma / (2.0 * sigma)
    grad = [d_mu.mean(), (d_mu * x).mean(), d_var.mean()]
    if v is not None:
        grad.append((d_var * v).mean())
    return float(crps.mean()), np.array(grad, dtype=np.float64)


def fit_emos(x: ArrayLike, y: ArrayLike, spread: ArrayLike | None = None) -> EmosFit:
    """Fit ``N(a + b x, c + d v)`` to ``(x, y)`` by minimising the mean closed-form CRPS.

    Starts from the least-squares line and the residual variance; ``c >= 1e-6`` and ``d >= 0``
    keep the variance positive. Without ``spread`` the variance is the constant ``c`` (``d = 0``).
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.ndim != 1 or xa.size < 10:
        raise ValueError("x and y must be 1-D arrays of equal length >= 10")
    va = None if spread is None else np.asarray(spread, dtype=np.float64)
    if va is not None and (va.shape != xa.shape or np.any(va < 0.0)):
        raise ValueError("spread must match x and be non-negative")

    b0, a0 = np.polyfit(xa, ya, 1)
    resid_var = max(float(np.var(ya - (a0 + b0 * xa))), 10 * _MIN_VARIANCE)
    theta0 = [a0, b0, resid_var]
    bounds: list[tuple[float | None, float | None]] = [
        (None, None),
        (None, None),
        (_MIN_VARIANCE, None),
    ]
    if va is not None:
        theta0 = [a0, b0, 0.5 * resid_var, 0.5 * resid_var / max(float(va.mean()), 1e-12)]
        bounds.append((0.0, None))
    res = minimize(
        _objective, np.array(theta0), args=(xa, ya, va), jac=True, method="L-BFGS-B", bounds=bounds
    )
    d = float(res.x[3]) if va is not None else 0.0
    return EmosFit(
        a=float(res.x[0]),
        b=float(res.x[1]),
        c=float(res.x[2]),
        d=d,
        mean_crps=float(res.fun),
        converged=bool(res.success),
    )
