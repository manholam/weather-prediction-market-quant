"""Rolling out-of-sample forecast skill of three Gaussian models, pooled across cities.

Models, all day-ahead and predicting the daily maximum temperature:

* ``climatology``: day-of-year mean and sd from the training window;
* ``raw_nwp``: the NWP value as the mean, with ``sigma`` the root-mean-square error of the raw NWP
  over the training window (the maximum-likelihood constant spread);
* ``emos``: Gaussian EMOS, ``N(a + b * nwp, c)``, fitted by minimum CRPS on the training window.

For each city and target day ``t`` every model is fitted on the ``window`` days that end ``gap + 1``
days before ``t`` (one day of observations is not yet published when the day-ahead forecast is
issued), then scores day ``t`` only. Scores are CRPS divided by the climatological sd for the same
day and window, averaged over cities per date, and compared with one Diebold-Mariano test.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from weather_pm_quant.evaluation import (
    date_cluster_bootstrap,
    diebold_mariano,
    hln_factor,
    mean_by_group,
    standardised_crps_gaussian,
)
from weather_pm_quant.forecast.climatology import climatology
from weather_pm_quant.forecast.emos import fit_emos

WINDOW_DAYS = 365
GAP_DAYS = 1
CLIM_HALF_WINDOW = 15
MIN_TRAIN = 300
N_BOOT = 2000
SEED = 20261026
MODELS = ("climatology", "raw_nwp", "emos")

_NOAA = "noaa_ghcnd_tmax.parquet"
_NWP = "openmeteo_dayahead_tmax.parquet"


def load_inputs(sample_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Truth ``(city, date, y)`` without quality-flagged rows, and NWP ``(city, date, nwp)``."""
    noaa = pd.read_parquet(sample_dir / _NOAA)
    flagged = noaa["qflag"].fillna("").astype(str).str.strip() != ""
    truth = noaa.loc[~flagged, ["city", "local_date", "tmax_c"]]
    truth = truth.rename(columns={"local_date": "date", "tmax_c": "y"}).dropna()
    nwp = pd.read_parquet(sample_dir / _NWP)[["city", "target_local_date", "tmax_c"]]
    nwp = nwp.rename(columns={"target_local_date": "date", "tmax_c": "nwp"}).dropna()
    return truth.reset_index(drop=True), nwp.reset_index(drop=True)


def rolling_forecasts(
    truth: pd.DataFrame,
    nwp: pd.DataFrame,
    window: int = WINDOW_DAYS,
    gap: int = GAP_DAYS,
    half_window: int = CLIM_HALF_WINDOW,
    min_train: int = MIN_TRAIN,
) -> pd.DataFrame:
    """Out-of-sample Gaussian forecasts of every model for every scorable city-day.

    A target day is scored when it has both a truth value and an NWP value and its training
    window lies fully inside the available truth record (so no fit day is ever scored) and holds
    at least ``min_train`` days with both truth and NWP. Returns one row per city and day with the
    observation ``y``, the NWP ``nwp`` and ``mu_*`` / ``sd_*`` for each model.
    """
    rows: list[pd.DataFrame] = []
    for city in sorted(truth["city"].unique()):
        t_city = truth[truth["city"] == city].sort_values("date")
        both = t_city.merge(nwp[nwp["city"] == city], on=["city", "date"]).sort_values("date")
        first_truth = t_city["date"].iloc[0]
        t_dates = list(t_city["date"])
        t_y = t_city["y"].to_numpy()
        b_dates = both["date"].to_numpy()
        b_y = both["y"].to_numpy()
        b_x = both["nwp"].to_numpy()
        out = []
        for t, y_t, x_t in zip(both["date"], b_y, b_x, strict=True):
            last = t - timedelta(days=1 + gap)
            first = last - timedelta(days=window - 1)
            if first < first_truth:
                continue
            m = (b_dates >= first) & (b_dates <= last)
            if int(m.sum()) < min_train:
                continue
            c_idx = [i for i, d in enumerate(t_dates) if first <= d <= last]
            c_mean, c_sd = climatology(
                [t_dates[i] for i in c_idx], t_y[c_idx], [t], half_window=half_window
            )
            fit = fit_emos(b_x[m], b_y[m])
            if not fit.converged:
                raise RuntimeError(f"EMOS fit did not converge for {city} on {t}")
            mu_e, sd_e = fit.predict(np.array([x_t]))
            rmse = float(np.sqrt(np.mean((b_y[m] - b_x[m]) ** 2)))
            out.append((city, t, y_t, x_t, c_mean[0], c_sd[0], x_t, rmse, mu_e[0], sd_e[0]))
        rows.append(
            pd.DataFrame(
                out,
                columns=[
                    "city",
                    "date",
                    "y",
                    "nwp",
                    "mu_climatology",
                    "sd_climatology",
                    "mu_raw_nwp",
                    "sd_raw_nwp",
                    "mu_emos",
                    "sd_emos",
                ],
            )
        )
    return pd.concat(rows, ignore_index=True)


def standardised_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Per city-day CRPS of each model divided by that day's climatological sd."""
    out = frame[["city", "date"]].copy()
    sig = frame["sd_climatology"].to_numpy()
    for m in MODELS:
        out[m] = standardised_crps_gaussian(
            frame[f"mu_{m}"].to_numpy(), frame[f"sd_{m}"].to_numpy(), frame["y"].to_numpy(), sig
        )
    return out


def newey_west_lags(n: int) -> int:
    """Newey-West rule-of-thumb bandwidth ``floor(4 * (n / 100) ** (2 / 9))``."""
    return math.floor(float(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def hac_interval(
    mean_diff: float, long_run_variance: float, n: int, level: float = 0.95
) -> tuple[float, float, float]:
    """Newey-West interval for a mean loss difference, consistent with the DM test.

    The standard error is ``sqrt(V / n) / h`` with ``V`` the long-run variance and ``h`` the
    Harvey-Leybourne-Newbold factor, so the interval excludes zero exactly when the HLN-corrected
    Diebold-Mariano test rejects at ``1 - level``; the multiplier is a Student-t quantile with
    ``n - 1`` degrees of freedom. Returns ``(low, high, standard_error)``.
    """
    se = float(np.sqrt(long_run_variance / n) / hln_factor(n))
    q = float(stats.t.ppf(0.5 + level / 2.0, df=n - 1))
    return mean_diff - q * se, mean_diff + q * se, se


def pooled_skill(frame: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Pooled standardised CRPS of the three models and the single EMOS-vs-raw DM test."""
    scores = standardised_scores(frame)
    n_cities = scores["city"].nunique()
    complete = scores.groupby("date")["city"].transform("nunique") == n_cities
    scores = scores[complete].sort_values(["date", "city"]).reset_index(drop=True)
    dates = scores["date"].to_numpy()
    per_date = {m: mean_by_group(dates, scores[m].to_numpy()) for m in MODELS}
    n = len(per_date["emos"][0])
    lags = newey_west_lags(n)
    dm = diebold_mariano(
        per_date["emos"][1], per_date["raw_nwp"][1], horizon=1, lags=lags, hln=True
    )
    diff_rows = scores[["emos", "raw_nwp"]].to_numpy()
    boot = date_cluster_bootstrap(
        dates,
        diff_rows,
        statistic=lambda v: float(np.mean(v[:, 0] - v[:, 1])),
        n_boot=n_boot,
        seed=seed,
    )
    hac_lo, hac_hi, hac_se = hac_interval(dm.mean_diff, dm.long_run_variance, n)
    d0, d1 = min(dates), max(dates)
    pooled = {m: float(per_date[m][1].mean()) for m in MODELS}
    return {
        "pooled_standardised_crps": pooled,
        "crpss": {
            "definition": "1 - CRPS_EMOS / CRPS_reference, ratio of pooled standardised means",
            "emos_vs_raw_nwp": 1.0 - pooled["emos"] / pooled["raw_nwp"],
            "emos_vs_climatology": 1.0 - pooled["emos"] / pooled["climatology"],
        },
        "dm_test": {
            "comparison": "emos_vs_raw_nwp",
            "loss": "pooled standardised CRPS, mean over cities per date",
            "statistic": dm.statistic,
            "p_value": dm.p_value,
            "two_sided": True,
            "mean_diff_emos_minus_raw": dm.mean_diff,
            "n_dates": dm.n,
            "horizon": dm.horizon,
            "newey_west_lags": dm.lags,
            "lag_rule": "floor(4 * (n / 100) ** (2 / 9))",
            "hln_correction": dm.hln,
            "hac_se_mean_diff": hac_se,
            "hac_ci_95_mean_diff": [hac_lo, hac_hi],
            "hac_ci": "Newey-West (same lags as the test), HLN-scaled, Student-t quantile",
            "bootstrap_ci_95_mean_diff": [boot.ci_low, boot.ci_high],
            "bootstrap_se_mean_diff": boot.std_error,
            "bootstrap": "date-clustered percentile (independent dates, no serial correlation)",
            "bootstrap_replicates": n_boot,
            "bootstrap_seed": seed,
        },
        "sample": {
            "cities": sorted(scores["city"].unique()),
            "first_scored_date": str(d0),
            "last_scored_date": str(d1),
            "n_scored_dates": n,
            "n_city_days": len(scores),
        },
        "design": {
            "training_window_days": WINDOW_DAYS,
            "training_gap_days": GAP_DAYS,
            "climatology": f"day-of-year mean and sd, +/-{CLIM_HALF_WINDOW} days, training window",
            "raw_nwp": "N(nwp, rmse^2), rmse of the raw error over the training window",
            "emos": "N(a + b * nwp, c), minimum mean CRPS over the training window",
            "standardisation": "CRPS / climatological sd of the same day and training window",
            "quality_flagged_observations": "dropped",
        },
    }


def run(sample_dir: Path, out_path: Path, n_boot: int = N_BOOT) -> dict[str, Any]:
    """Compute the pooled skill from the committed sample and write it as JSON."""
    truth, nwp = load_inputs(sample_dir)
    result = pooled_skill(rolling_forecasts(truth, nwp), n_boot=n_boot)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description="Pooled out-of-sample forecast skill.")
    ap.add_argument("--sample-dir", type=Path, default=root / "data" / "sample")
    ap.add_argument("--out", type=Path, default=root / "reports" / "forecast_skill.json")
    args = ap.parse_args(argv)
    res = run(args.sample_dir, args.out)
    print(json.dumps(res["pooled_standardised_crps"], indent=2))
    print(json.dumps({k: res["dm_test"][k] for k in ("statistic", "p_value")}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
