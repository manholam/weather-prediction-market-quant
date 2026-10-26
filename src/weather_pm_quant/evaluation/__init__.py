"""Forecast and probability evaluation: scoring rules, calibration, inference, LMSR identity."""

from weather_pm_quant.evaluation.calibration import (
    MurphyDecomposition,
    ReliabilityCurve,
    murphy_decomposition,
    pit_gaussian,
    pit_histogram,
    reliability_curve,
)
from weather_pm_quant.evaluation.inference import (
    BootstrapResult,
    DMResult,
    date_cluster_bootstrap,
    diebold_mariano,
    hln_factor,
    newey_west_variance,
)
from weather_pm_quant.evaluation.lmsr import (
    LmsrSimulation,
    lmsr_cost,
    lmsr_prices,
    simulate_lmsr,
)
from weather_pm_quant.evaluation.scores import (
    brier_score,
    crps_gaussian,
    log_score,
    log_score_categorical,
    mean_by_group,
    standardise,
    standardised_crps_gaussian,
)

__all__ = [
    "BootstrapResult",
    "DMResult",
    "LmsrSimulation",
    "MurphyDecomposition",
    "ReliabilityCurve",
    "brier_score",
    "crps_gaussian",
    "date_cluster_bootstrap",
    "diebold_mariano",
    "hln_factor",
    "lmsr_cost",
    "lmsr_prices",
    "log_score",
    "log_score_categorical",
    "mean_by_group",
    "murphy_decomposition",
    "newey_west_variance",
    "pit_gaussian",
    "pit_histogram",
    "reliability_curve",
    "simulate_lmsr",
    "standardise",
    "standardised_crps_gaussian",
]
