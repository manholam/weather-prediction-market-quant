# Validating a temperature-market backtest against known truth

This report walks through the machinery in the repository and the numbers it produces. Every figure
in the text is filled in from `reports/forecast_skill.json` and `reports/backtest.json` when
`make demo` regenerates this file.

The thesis is that a research pipeline should be validated where the answer is known before it is
trusted where it is not. Two parts follow from that:

1. **Forecast skill** is measured on real data: NOAA station observations against a public numerical
   weather prediction (NWP) product, out of sample, with one pre-specified significance test.
2. **Market logic** (de-vigging, implied distributions, causal replay, fills, sizing, edge
   detection) is measured on simulated order books in which the true probabilities and the size of
   any planted edge are known, so each component has an answer to be checked against.

## Summary

- Out of sample over <<n_dates>> dates and three cities (London proxied by Heathrow), Gaussian EMOS
  lowers the pooled standardised CRPS to <<crps_emos>> from <<crps_raw>> for the uncorrected raw
  NWP forecast (no bias or spread calibration) and <<crps_clim>> for climatology: a relative skill
  (CRPSS) of <<crpss_raw>>% against raw NWP and <<crpss_clim>>% against climatology. The
  pre-specified Diebold-Mariano test gives a statistic of <<dm_stat>> (<<dm_p>>); the 95%
  Newey-West interval for the difference is <<dm_ci_lo>> to <<dm_ci_hi>>.
- The as-of guard removes a planted look-ahead leak. The negative control comes first: on null
  data (no edge in the books) the guarded replay earns <<pct_null_guarded_mid>>% of the daily
  bankroll per day at the midpoint (<<fills_null_guarded_mid>> fills, t = <<t_null_guarded_mid>>)
  and does not trade at the touch. As an illustration only, a replay that reads a same-day
  revision through a date-only join earns a spurious profit on the same books; its size depends on
  the weight given to the leak.
- With an edge of <<planted_delta>> forecast sigmas the harness recovers <<rec_planted>>
  (95% interval <<rec_planted_lo>> to <<rec_planted_hi>>). On null data the test rejects in
  <<fpr_pct>>% of simulations at a nominal 5%, and 80% power takes about <<power_mc_1>> simulated
  days at <<power_d_1>> sigma against <<power_ex_1>> from the exact noncentral-t calculation.

![Cumulative PnL, leaky versus guarded replay](figures/leak_vs_guard.png)

## 1. Data

Truth is the NOAA GHCN-Daily maximum temperature (TMAX) for New York (LaGuardia), Chicago
(O'Hare) and London (Heathrow as a proxy, see Limitations). Stations are each city's principal
airport station where GHCN-D has a record. Forecasts are the GFS day-ahead value from the
Open-Meteo Previous-Runs API: hourly `temperature_2m_previous_day1` reduced to the maximum over the
station's local calendar day, one fixed lead. The committed sample covers 2023-10-01 to 2026-09-30.
Every row carries a `known_at` time, and the store answers as-of queries with a DuckDB
`ASOF JOIN`, so a query at time $T$ cannot return a row published after $T$. A Hypothesis property
test injects rows with future `known_at` and checks that they never appear. Sources, stations and
licences are in `docs/sources.md`.

## 2. Forecast skill

Three Gaussian models predict the daily maximum $Y$:

| Model | Predictive distribution |
|---|---|
| Climatology | $N(\mu_{\text{clim}}, \sigma_{\text{clim}}^2)$ from the days within 15 days (circular) of the target date in the training window |
| Raw NWP | $N(x, s^2)$, with $x$ the GFS value and $s$ the root-mean-square error of $x$ over the training window |
| Gaussian EMOS | $N(a + b\,x,\ c)$ with $a, b, c$ fitted by minimum mean CRPS (Gneiting et al. 2005) |

For a normal forecast the CRPS has a closed form, with $z = (y - \mu)/\sigma$:

$$\mathrm{CRPS}\bigl(N(\mu,\sigma^2), y\bigr) = \sigma\Bigl[z\bigl(2\Phi(z) - 1\bigr) + 2\varphi(z) - \tfrac{1}{\sqrt{\pi}}\Bigr],$$

which the tests check against numerical integration of the definition, and the EMOS fit uses it
with an analytic gradient. Each model is refitted for every target day on the trailing 365 days that
end two days before it (the previous day's observation is not yet published when the day-ahead
forecast is issued), and only the target day is scored. The run fails if any EMOS fit does not
converge. Scores are divided by the climatological standard deviation of the same day and window,
so the cities share one unit-free scale (the same forecast in degrees C or F scores identically),
and are averaged over cities for each date.

![Pooled standardised CRPS, and the paired EMOS minus raw difference with its Newey-West interval](figures/forecast_skill.png)

| Model | Pooled standardised CRPS (lower is better) |
|---|---|
| Climatology | <<crps_clim>> |
| Raw NWP | <<crps_raw>> |
| Gaussian EMOS | <<crps_emos>> |

The raw NWP baseline is uncorrected: it has no bias or spread calibration beyond the scale $s$.
Relative skill is $\mathrm{CRPSS} = 1 - \mathrm{CRPS}_{\text{EMOS}} / \mathrm{CRPS}_{\text{raw}}$,
<<crpss_raw>>% against raw NWP and <<crpss_clim>>% against climatology.

Scored period: <<first_date>> to <<last_date>>, <<n_dates>> dates and <<n_city_days>> city-days.

For scale: a perfectly calibrated Gaussian climatology has expected CRPS $\sigma/\sqrt{\pi}$, which
is $1/\sqrt{\pi} \approx 0.564$ in this standardised unit, so the trailing-window climatology
(<<crps_clim>>) is a reasonable baseline rather than a straw man.

The one pre-specified test compares EMOS with raw NWP on the per-date pooled series. With
$d_t$ the daily loss difference (EMOS minus raw), the Diebold-Mariano statistic is
$\bar d / \sqrt{\widehat{V}(\bar d)}$ with a Newey-West long-run variance (<<dm_lags>> lags,
$\lfloor 4 (n/100)^{2/9} \rfloor$) and the Harvey-Leybourne-Newbold small-sample correction,
compared with a Student-$t$ distribution. EMOS lowers the mean loss by <<dm_diff_abs>>; the
statistic is <<dm_stat>> and <<dm_p>>. The 95% interval for the difference is the matching
Newey-West interval (same <<dm_lags>> lags and small-sample scaling, Student-$t$ quantile):
<<dm_ci_lo>> to <<dm_ci_hi>>. A date-clustered bootstrap (<<n_boot_skill>> resamples) resamples
dates independently and so ignores serial correlation of the daily differences; its interval
(<<dm_boot_lo>> to <<dm_boot_hi>>) is about <<dm_boot_narrower_pct>>% narrower, and is kept in
`reports/forecast_skill.json` only as a comparison.

## 3. Market machinery

**Bucket grid.** A market splits the temperature line into half-open buckets with an open tail at
each end, so every outcome falls in exactly one bucket. The simulated books use ten 1 degree C
buckets plus two tails.

**De-vig.** Quoted bucket prices $q_i$ sum to more than one. Two methods turn them into
probabilities: multiplicative, $p_i = q_i / \sum_j q_j$, and power, $p_i = q_i^k$ with $k$ solving
$\sum_i q_i^k = 1$. Each is judged only by round-trip recovery of known probabilities on
hand-built textbook books (a book inflated multiplicatively for the first, $q = p^{1/k}$ for the
second); both recover the truth to 1e-9. No claim is made about which method fits a real venue.

**Implied distribution.** The de-vigged probabilities give an implied mean and standard
deviation. On the simulated books the implied mean sits at the planted shift above the forecast
to within 0.005 sigma.

**Simulated books.** The generator draws a forecast, a calibrated outcome ($Y = m + \varepsilon$,
$\varepsilon \sim N(0, \sigma^2)$, $\sigma = 2$ degrees C) and a market distribution
$N(m + \delta\sigma, \sigma^2)$, so the planted edge $\delta$ is a constant additive shift of the
market mean in forecast sigmas and nothing else varies with time or price. Bucket mids are inflated
by an overround of 0.05; quotes are the mid plus and minus a 0.01 half-spread, rounded to a 0.01
tick, with 100 contracts at each touch. These parameters are hand-picked round numbers.

## 4. Backtest: how a naive replay is fooled

The replay merges forecast rows, book snapshots and observations into one stream ordered by
`known_at`. The strategy is identical in both modes; they differ only in what the forecast feed
holds when a snapshot arrives.

- **Guarded:** the feed is filled event by event, so no row is visible before its `known_at`.
- **Leaky:** the feed is pre-loaded with every row, as a join on the target date alone would be. It
  then reads a same-day nowcast (known at 12:00 UTC on the target day, after the day-ahead book
  snapshot) that is partly informed by the outcome:
  $\text{revised} = \text{forecast} + w\,(\text{outcome} - \text{forecast})$ with $w = <<revision_weight>>$.

For each bucket the strategy buys or sells YES, whichever has the larger edge, if the model
probability beats the effective cost by at least 0.01 after a 2% fee on notional. The size is
quarter Kelly for a binary contract; buying at cost $c$ with probability $p$,

$$f^{*} = \frac{p - c}{1 - c},$$

capped by the level-1 size and by a fixed daily bankroll of <<bankroll_note>> (not compounded, so
days are independent). Fills are at the midpoint or at the touch. Mean daily PnL over
<<replay_days>> days, in percent of the daily bankroll:

| Replay | Fills | No edge, mean daily PnL (95% date-bootstrap interval) | Planted edge, mean daily PnL |
|---|---|---|---|
| Leaky, at the touch | <<fills_null_leaky_cross>> | <<pct_null_leaky_cross>> (<<pct_ci_lo_null_leaky_cross>> to <<pct_ci_hi_null_leaky_cross>>) | <<pct_planted_leaky_cross>> |
| Leaky, at the midpoint | <<fills_null_leaky_mid>> | <<pct_null_leaky_mid>> (<<pct_ci_lo_null_leaky_mid>> to <<pct_ci_hi_null_leaky_mid>>) | <<pct_planted_leaky_mid>> |
| Guarded, at the touch | <<fills_null_guarded_cross>> | <<pct_null_guarded_cross>> | <<pct_planted_guarded_cross>> |
| Guarded, at the midpoint | <<fills_null_guarded_mid>> | <<pct_null_guarded_mid>> (<<pct_ci_lo_null_guarded_mid>> to <<pct_ci_hi_null_guarded_mid>>) | <<pct_planted_guarded_mid>> |

With no edge the guarded replay at the touch does not trade: the model equals the un-inflated
book, so its disagreement with the quotes never exceeds spread plus fee, and its PnL is exactly
zero. At the midpoint it makes <<fills_null_guarded_mid>> small trades with a mean of
<<pct_null_guarded_mid>>% per day (t = <<t_null_guarded_mid>>), indistinguishable from zero: this
negative control is the result. The leaky replay earns a steady profit from information it could
not have had, but the leak is constructed and the profit is an illustration only; its size is a
function of the nowcast weight $w$ and of the simulated books, not an estimate of anything real. What
the comparison shows is that the as-of guard removes the planted leak. With a planted edge the guarded replay earns a genuine but smaller profit on the
simulated books (<<pct_planted_guarded_cross>>% per day at the touch, t = <<t_planted_guarded_cross>>).

## 5. Edge recovery, false positives and power

Per day, $z_t = (\text{implied mean}_t - Y_t)/\sigma$ has mean $\delta$ and unit standard
deviation when the forecast is calibrated. The detection test is a one-sided one-sample $t$-test
of $E[z] \le 0$ at $\alpha = 0.05$. This statistic is used rather than strategy PnL because the
guarded strategy's PnL under the null is identically zero, which leaves a PnL test with nothing to
reject.

- **Recovery.** With $\delta = <<planted_delta>>$ over <<replay_days>> days the estimate is
  <<rec_planted>> (bootstrap 95% interval <<rec_planted_lo>> to <<rec_planted_hi>>); with
  $\delta = 0$ it is <<rec_null>> (<<rec_null_lo>> to <<rec_null_hi>>). The outcome-free book-level
  shift (implied mean minus forecast) is <<book_planted>> and <<book_null>>.
- **False-positive rate.** In <<fpr_seeds>> null simulations of <<fpr_days>> days the test rejects
  in <<fpr_pct>>% (exact 95% interval <<fpr_lo>>% to <<fpr_hi>>%), consistent with the nominal 5%.
- **Power curve.** From <<power_seeds>> simulated histories per edge size, nested windows give the
  power at every sample length. The test is a one-sided $t$-test, so the comparator is the exact
  noncentral-$t$ power with $n - 1$ degrees of freedom and non-centrality $\delta\sqrt{n}$
  (smallest whole number of days reaching 80%); the normal approximation
  $\bigl((z_{\alpha} + z_{0.8})/\delta\bigr)^2$ ignores the estimated standard deviation and is
  shown for reference. Days to 80% power:

<<power_table>>

![Power of the edge test against days observed](figures/power_curve.png)

The simulated power at 80% has a binomial Monte Carlo standard error of
$\sqrt{0.8 \cdot 0.2 / <<power_seeds>>}$ = <<power_se_pp>> percentage points, which converts to the
days shown in the table through the slope of the power curve (<<power_se_0>> days at
<<power_d_0>> sigma, <<power_se_1>> at <<power_d_1>>, <<power_se_2>> at <<power_d_2>>,
<<power_se_3>> at <<power_d_3>>). The simulated values sit
below the exact requirement in every row (by <<power_gap_0>>, <<power_gap_1>>, <<power_gap_2>>
and <<power_gap_3>> days). Each gap is within about two Monte Carlo standard errors, so noise
alone could produce it; that all four lie on the same side fits a known mechanism: the first-crossing
rule reports the first sample length at which a noisy, nested-window curve reaches 0.80, which is
biased early because the curve can touch 0.80 on an upward fluctuation, and the 300 nested windows
within a history are strongly correlated, so wiggles in the curve are not independent features.
The simulation is a check on the size and power of the implemented test; agreement with the
exact calculation is the point, not new information. The interactive version of these grids is
`site/index.html`.

## 6. LMSR and the logarithmic score

`docs/theory/lmsr_log_score.md` shows that the LMSR cost function of Hanson (2003) is a sequential
logarithmic scoring rule, and a simulation reproduces the cost identity to numerical precision.

## 7. Reproducing

`make demo` runs offline from the committed sample: the forecast skill study, the backtest studies,
the figures, the interactive-page grids, this report and a check of a curated metric subset
(`reports/golden_metrics.json`) against its tolerances. It completes in about a minute on a laptop;
the bootstrap and power-curve steps are timed separately by `make bench`. All seeds are fixed, so
reruns reproduce the committed outputs.

## 8. Limitations

- **Archive fidelity.** The Previous-Runs archive is reconstructed by Open-Meteo. Its day-ahead
  values were not compared with forecasts fetched live, so their fidelity to what a live fetch
  would have shown is unverified.
- **Publication times.** The archive records no publication time. `known_at` is derived from the
  nominal 6-hourly cycle plus a stated 6 hour lag, and observations are assumed known at 12:00 UTC
  on the following day. Neither is measured.
- **London truth.** The London market's principal airport station (London City Airport) is not in
  GHCN-D. The
  series used is the Heathrow record from ECA&D, about 25 km away, and its dates are shifted
  forward by one day (the value labelled day $d$ matches the observed maximum of day $d + 1$;
  evidence in `docs/sources.md`, mechanism unverified). London results describe Heathrow.
- **Truth versus settlement.** Contracts settle on an official station observation as defined in
  each market's rules. The truth here is the GHCN-D daily maximum, a related but different
  quantity.
- **Baselines.** Climatology uses the trailing one-year window, so each day-of-year estimate rests
  on about 31 serially correlated observations and its standard deviation is noisy; a calibrated
  Gaussian climatology would score 0.564, against <<crps_clim>> here. The raw NWP baseline is
  uncorrected (no bias or spread calibration), so part of the EMOS gain over it plausibly reflects
  correcting a systematic bias and a mis-scaled spread of a single deterministic GFS value; this
  study does not decompose the gain, and a bias-corrected baseline would narrow it.
- **Scope of the skill study.** One public NWP source, one fixed day-ahead lead, three cities
  pooled, 2024-10 onward. GFS hourly values are null from 2023-12-30 to 2024-01-18; days with a
  missing hour are dropped (21 to 22 per city).
- **Skill interval.** The Newey-West interval relies on the asymptotic approximation with a
  rule-of-thumb bandwidth; the daily score differences are autocorrelated, which an
  independent-date bootstrap ignores.
- **Simulated books.** The generator parameters (sigma, overround, spread, fee, depth) and the
  nowcast weight $w$ are round numbers, not estimates from a venue. The leak is one specific
  mechanism: a same-day revision picked up by a date-only join. The strategy sees only level-1
  quotes and its fills do not move the book.
- **Edge detection.** The detection statistic uses realised outcomes. The $\delta$ = 0.15 power
  estimate is limited by the grid and by Monte Carlo noise (about <<power_se_0>> days at one
  standard error).

### Next steps with live fills

- Record order-book snapshots and order and fill logs with exchange timestamps, then replay
  against those instead of simulated books.
- Fill against depth (volume-weighted across levels) and estimate fill probability, queue position
  and adverse selection from the fill log, rather than assuming full level-1 execution.
- Measure the publication lag by fetching forecasts live for several weeks and comparing them with
  the archive values, then replace the assumed `known_at` with the observed one.
- Score against the contract's own settlement value and use a London station that matches the
  market's airport station.
- Fix the evaluation protocol and the number of strategy variants before examining fills, and
  report all of them.

## Appendix: library notes and layout

`weather_pm_quant.evaluation` is a numpy-in/numpy-out library; scores are losses (lower is better)
returned per observation so they can be pooled, differenced or resampled.

- **Scores:** `brier_score`, `log_score`, `log_score_categorical` and `crps_gaussian` (closed form,
  checked against numerical integration). `standardised_crps_gaussian` divides by the
  climatological standard deviation, which makes it unit-free.
- **Calibration:** `reliability_curve`, `murphy_decomposition`, `pit_gaussian`, `pit_histogram`.
- **Inference:** `diebold_mariano` (Newey-West, Harvey-Leybourne-Newbold, Student-$t$),
  `newey_west_variance`, `hln_factor`, and `date_cluster_bootstrap`, which resamples whole dates.
- **LMSR:** `lmsr_cost`, `lmsr_prices`, `simulate_lmsr`; the derivation is in
  `docs/theory/lmsr_log_score.md`.

The tests use closed forms, hand-computed cases and simulations: CRPS against quadrature, the
Diebold-Mariano statistic and HLN factors by hand, the Murphy identity recomputed independently,
Kelly sizing against a numerical maximiser, settlement PnL by hand, the leaky and guarded
visibility rules, the recovered edge within three standard errors, the null rejection rate against
its exact interval, and the power curve against the closed form.

```
src/weather_pm_quant/
  schemas.py     frozen dataclasses at module boundaries: Forecast, Observation, MarketSnapshot, Fill
  store/         append-only Parquet tables, DuckDB views, as-of reads and ASOF JOIN
  ingest/        NOAA GHCN-D, Open-Meteo Previous-Runs, Polymarket parsers, sample builder
  synthetic/     generator of forecasts, outcomes and market books with an optional planted edge
  forecast/      climatology, raw NWP and Gaussian EMOS; rolling out-of-sample skill study
  evaluation/    scoring rules, calibration diagnostics, Diebold-Mariano test, cluster bootstrap, LMSR
  markets/       bucket grid, de-vig methods, implied distribution
  backtest/      causal replay, fills, Kelly sizing, edge recovery, false-positive rate, power curve
  reporting/     golden metrics check, report rendering, page grids, timing benchmark, demo run
tests/           pytest suite (analytic and known-value cases)
data/sample/     committed sample (NOAA TMAX, Open-Meteo day-ahead), seeded Polymarket-shaped fixtures
reports/         REPORT.md, forecast_skill.json, backtest.json, golden_metrics.json, figures/
site/            static interactive page (Plotly.js) and its JSON grids
docs/            sources.md, POLYMARKET.md, theory/
```

## References

Gneiting, Raftery, Westveld and Goldman (2005), *Calibrated probabilistic forecasting using
ensemble model output statistics and minimum CRPS estimation*. Gneiting and Raftery (2007), *Strictly
proper scoring rules, prediction, and estimation*. Diebold and Mariano (1995). Harvey, Leybourne and
Newbold (1997). Newey and West (1987). Hanson (2003), *Combinatorial information market design*.
Kelly (1956). Thorp (2006).

Forecast data: Open-Meteo.com (CC BY 4.0, https://open-meteo.com/); daily maxima derived from
hourly values. Observations: NOAA GHCN-Daily (public domain); London series from ECA&D (see
`docs/sources.md`).
