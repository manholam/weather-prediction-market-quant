# weather-prediction-market-quant

[![ci](https://github.com/manholam/weather-prediction-market-quant/actions/workflows/ci.yml/badge.svg)](https://github.com/manholam/weather-prediction-market-quant/actions/workflows/ci.yml)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/manholam/weather-prediction-market-quant)
![python 3.12](https://img.shields.io/badge/python-3.12-blue)
![licence MIT](https://img.shields.io/badge/licence-MIT-green)

Thesis: *validate the machinery on known truth before trusting it on real data.*

## About this project

A compact, end-to-end reference implementation of a probabilistic forecasting and evaluation workflow for temperature prediction markets, built to show how each component can be verified against known ground truth. It is designed for clarity and reproducibility rather than live trading.

![Pooled standardised CRPS of climatology, raw GFS and Gaussian EMOS out of sample on real data, and the paired EMOS minus raw difference with its Newey-West interval](reports/figures/forecast_skill.png)

## Results

- **Forecast skill (real data).** Out of sample over 718 dates and three cities (New York, Chicago,
  London proxied by Heathrow), Gaussian EMOS reaches a pooled standardised CRPS of 0.215, against
  0.255 for the raw GFS day-ahead forecast (uncorrected: no bias or spread calibration) and 0.630
  for climatology (a perfectly calibrated Gaussian climatology would score about 0.564). That is a
  relative skill CRPSS = 1 - CRPS_EMOS / CRPS_raw of 15.8% against raw GFS and 65.9% against
  climatology. The one pre-specified Diebold-Mariano test of EMOS against raw NWP gives a
  statistic of -7.79 (p < 1e-10); the 95% Newey-West interval for the difference in mean CRPS is
  -0.050 to -0.030.
- **The as-of guard removes a planted look-ahead leak.** The negative control: on simulated order
  books with no edge, the guarded replay does not trade at the touch and earns 0.004% of the daily
  bankroll per day at the midpoint (64 fills, t = 0.7). For illustration only, a replay that joins
  on the target date alone and so reads a same-day revision earns a spurious profit on the same
  books; its size depends on the weight given to the leak.
- **The harness recovers a planted edge.** With an edge of 0.5 forecast sigmas the estimate is 0.47
  (95% interval 0.40 to 0.54); with no edge the test rejects in 5.6% of simulations at a nominal 5%,
  and 80% power takes about 95 simulated days at 0.25 sigma (exact noncentral-t requirement: 101,
  Monte Carlo SE about 7 days) and 26 days at 0.5 sigma (exact: 27).

![Cumulative PnL of the look-ahead-contaminated replay (red) and the as-of-guarded replay (blue), with no edge in the books (left) and a planted edge (right), as a percentage of the daily bankroll](reports/figures/leak_vs_guard.png)

Method, tables, limitations and next steps: [`reports/REPORT.md`](reports/REPORT.md), regenerated
from the result files by `make demo`. An interactive version of the power curve and the leak-versus-
guard PnL is the static page in [`site/`](site/) (Plotly.js over precomputed JSON, loaded from a CDN,
so the charts need an internet connection).

## Architecture

```mermaid
flowchart LR
    noaa["NOAA GHCN-D<br/>daily TMAX (truth)"] --> ingest
    om["Open-Meteo Previous-Runs<br/>GFS day-ahead"] --> ingest
    ingest --> store[("append-only Parquet<br/>+ DuckDB as-of reads")]
    store --> forecast["forecast<br/>climatology, raw NWP, EMOS"]
    forecast --> evaluation["evaluation<br/>CRPS, Murphy, PIT, DM, bootstrap"]
    evaluation --> skill[/"reports/forecast_skill.json"/]
    gen["synthetic<br/>simulated books, planted edge"] --> markets["markets<br/>grid, de-vig, implied distribution"]
    markets --> backtest["backtest<br/>causal replay, fills, Kelly,<br/>edge detection, power"]
    evaluation --> backtest
    backtest --> bt[/"reports/backtest.json"/]
    skill --> reporting["reporting<br/>golden check, REPORT.md, page grids"]
    bt --> reporting
    reporting --> out["reports/REPORT.md<br/>site/ (interactive page)"]
```

## Design choices

- **Look-ahead is prevented in the data layer.** Every row carries a `known_at` time and all reads go
  through an as-of store; the leaky and guarded replays run the same strategy and differ only in
  what the feed holds.
- **Proper scoring, one pre-specified test.** Forecasts are scored with closed-form Gaussian CRPS,
  pooled across cities on a unit-free standardised scale, and compared with a single
  Diebold-Mariano test (Newey-West variance, Harvey-Leybourne-Newbold correction), so no result
  comes from a search over comparisons.
- **Market logic is tested where the truth is known.** Simulated order books with a planted edge are
  the experimental design: de-vig methods are judged by round-trip recovery on hand-built books, and
  the edge test by its false-positive rate and power curve.
- **Data hygiene.** A one-day date shift in the London station series and an API daylight-saving
  labelling error were found and corrected; the evidence is in [`docs/sources.md`](docs/sources.md).
- **Reproducible and guarded.** Frozen dataclasses at module boundaries, fixed seeds, strict typing,
  and a tolerance-based golden check on curated metrics; everything reruns offline from the
  committed sample.

## Quickstart

Prerequisites: [`uv`](https://docs.astral.sh/uv/), `make` and `git`; uv installs Python 3.12.

```
uv sync
make test    # ruff, mypy --strict, pytest with coverage (about 2 minutes)
make demo    # offline end-to-end run (about 1 minute): skill, backtest, figures, page grids, report
make site    # build the static Pages artifact into build/site
make bench   # timing of the bootstrap and power-curve steps
make fetch   # optional: live Polymarket snapshot into the gitignored data/raw/
```

The repository also opens in GitHub Codespaces through the badge above. The repository layout and
the evaluation library are described at the end of the report.

## Data and attribution

Forecast skill is measured on the real data below; market studies run on simulated order books with
known ground truth. Sources, stations, window, the `known_at` assumption and licences are in
[`docs/sources.md`](docs/sources.md); the venue's contract structure and the parser's data-quality
checks are in [`docs/POLYMARKET.md`](docs/POLYMARKET.md).

- **Observations:** NOAA GHCN-Daily daily maximum temperature, public domain. Menne et al. (2012),
  J. Atmos. Oceanic Technol. 29, 897-910, doi:10.1175/JTECH-D-11-00103.1. Stations are each city's
  principal airport station; for London the Heathrow series from ECA&D (Klein Tank et al. 2002,
  Int. J. Climatol. 22, 1441-1453) is used as a proxy.
- **Forecasts:** Open-Meteo.com Previous-Runs API (GFS), [CC BY 4.0](https://open-meteo.com/en/licence);
  daily maxima are derived from hourly values. Zippenfenig (2023), doi:10.5281/ZENODO.7970649.
- **Sample:** `data/sample/` holds the committed series and seeded Polymarket-shaped fixtures, with url,
  licence, fetch time and SHA-256 per file in `data/sample/MANIFEST.json`.

## Licence

Code: MIT, see [`LICENSE`](LICENSE). The licence covers the code; the data under `data/sample/` keeps
its sources' terms above.
