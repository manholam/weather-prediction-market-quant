# Data sources

Forecast skill is measured on the real data described here; market studies run on simulated order
books with known ground truth (see the README).

## Forecasts: Open-Meteo Previous-Runs API, GFS

- Endpoint: `https://previous-runs-api.open-meteo.com/v1/forecast`.
- Pinned model: `models=gfs_global` (NOAA NCEP GFS). `gfs_seamless` is not used: it blends in
  HRRR over the US, which would mix models across cities.
- Variable: hourly `temperature_2m_previous_day1`, "the value predicted 24 hours before valid
  time" (Open-Meteo documentation). The daily maximum is taken over the station's local calendar
  day, giving one fixed day-ahead lead. Other lead variables exist but are not used.
- Requests use `timezone=GMT` and the hours are grouped into local days here. Reason (verified
  by a live probe against a UTC request): for a request with `timezone=America/New_York` the API
  returned a single fixed offset (-04:00, today's) for hours in March 2024 that were really at
  -05:00, so API-side local days are mislabelled by one hour across daylight-saving changes.
- A local day is kept only if every one of its 23/24/25 UTC hours is present and non-null; any
  day with a missing hour is dropped (a maximum over a partial day is biased).
- Forecast coordinates are the truth station's (requested, not API-resolved). The API snaps to
  its model grid (a LaGuardia request at 40.7794, -73.8803 resolved to 40.827, -73.828; the
  Heathrow request resolved to 51.487, -0.469), so the forecast is for the surrounding grid cell.

### The `known_at` assumption

The archive records no publication time, so `known_at_utc` is **assumed**:

1. Each hourly value comes from the latest 6-hourly GFS cycle at or before `valid time - 24 h`.
   A local-day maximum therefore mixes up to four cycles.
2. `cycle_time_utc` is the latest cycle that can contribute: the latest 6-hourly cycle at or
   before `(last valid hour of the local day) - 24 h`.
3. `known_at_utc = cycle_time_utc + 6 h`. The 6 h publication lag is a conservative round
   number, not a measurement.

Under this assumption every cycle feeding the daily maximum is available at `known_at_utc`, and
the tests assert it falls before 06:00 local time on the target day in all three zones. The
archive is reconstructed by Open-Meteo rather than a verbatim copy of what a live forecast
showed, and its fidelity against live fetches is **unverified**.

Observation `known_at_utc` is also assumed: 12:00 UTC on the day after the local date.

### History depth (live probe, 2026-10-26)

- First non-null GFS day: 2021-03-23 (Open-Meteo: "GFS 2 m temperature extends back to March
  2021"; other models from January 2024). About 5.6 years, above the 3 years used.
- Sample window: 2023-10-01 to 2026-09-30 (1096 days per city).
- **Gap:** every hour from 2023-12-30 to 2024-01-18 is null for New York, Chicago and London
  (2023-12-29 and 2024-01-19 are partly filled). Dropped days: New York 22, Chicago 22,
  London 21 (2023-12-29 is complete in London local time). The dates are listed per city in
  `data/sample/MANIFEST.json`.

### Licence and attribution

- Open-Meteo data are **CC BY 4.0** (https://open-meteo.com/en/licence): attribution with a link
  to https://open-meteo.com/ is required and changes must be indicated (daily maxima are derived
  from hourly values).
- The free API is for non-commercial use with fewer than 10,000 calls per day
  (https://open-meteo.com/en/terms); the fetch code makes about a dozen requests and pauses
  between them.
- Upstream: NOAA NCEP GFS, a US federal product (public domain).
- Citation: Zippenfenig, P. (2023). Open-Meteo.com Weather API [Computer software]. Zenodo.
  https://doi.org/10.5281/ZENODO.7970649

## Truth: NOAA GHCN-Daily TMAX

Source: `https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/<station>.dly` (values in tenths of
a degree C; the quality flag is kept in `qflag`, empty when unflagged; consumers should drop
flagged rows). NOAA data are public domain; GHCN-D asks to be cited: Menne et al. (2012),
doi:10.7289/V5D21VHZ, and Menne et al. (2012), J. Atmos. Oceanic Technol. 29, 897-910.

| City | Station | GHCN-D id | Notes |
|---|---|---|---|
| New York | LaGuardia | `USW00014732` | principal airport station |
| Chicago | O'Hare | `USW00094846` | principal airport station |
| London | Heathrow (ECA&D series) | `UKE00107650` | nearest complete record; see below |

### London

The principal airport station for the London market is London City Airport; GHCN-D has no record for it.
Candidates within the London area with TMAX data: Hampstead `UKE00105915` (ends 2016), Heathrow
`UKM00003772` (WMO series; ends 2025-08-24 with 437 days in the sample window) and Heathrow
`UKE00107650` (1094 of 1096 window days). Only the last covers the window, so it is used; it is
about 25 km west of the airport, so London results describe Heathrow, not the airport
station. Its GHCN-D metadata longitude is +0.4489, which looks sign-flipped against Heathrow's
actual -0.461 (unverified); forecasts are requested at 51.478, -0.461.

**One-day re-dating.** `UKE00107650` values are dated one day early: the value labelled day *d*
matches the observed maximum of day *d + 1*. Evidence (Pearson r of daily maxima; lag 0 = same
label, lag -1 = label *d - 1* paired with day *d*):

| Comparison (2023-10 on) | lag 0 | lag -1 |
|---|---|---|
| `UKE00107650` vs `UKM00003772` (437 overlapping days) | 0.895 | **0.986** |
| `UKE00107650` vs ERA5 at Heathrow (690 days) | 0.910 | **0.985** |
| `UKM00003772` vs ERA5 at Heathrow (433 days) | **0.985** | 0.904 |
| New York `USW00014732` vs ERA5 (1096 days, control) | **0.992** | 0.925 |
| Chicago `USW00094846` vs ERA5 (1096 days, control) | **0.995** | 0.924 |

The offset is stable in every 120-day block from 2021 to 2026 (lag -1 r between 0.96 and 0.99,
lag 0 between 0.75 and 0.90). Ingest therefore sets `local_date = GHCN-D date + 1 day` for this
station (`Station.date_shift_days`). The mechanism is **unverified**; the correction is
empirical. After re-dating, the day-ahead forecast error spread for London matches the other
cities (standard deviation 1.5 C versus 1.7 and 1.8), and a test asserts this.

ERA5 here is Open-Meteo's historical API (`archive-api.open-meteo.com`), whose local-day
aggregation has the fixed-offset limitation described above (at most one hour), too small to
explain a day-long shift.

### Licence

NOAA states no use restriction for GHCN-D in its `readme.txt` and requests citation. The
`UKE` records are credited there to the European Climate Assessment & Dataset (Klein Tank et
al., 2002, Int. J. Climatol. 22, 1441-1453). ECA&D's own redistribution terms were not
verified; the London rows of the sample are 1095 daily maxima.

### Sample rows and flags

`data/sample/noaa_ghcnd_tmax.parquet`: New York 1096 rows, Chicago 1096, London 1095 (16 of them
carry quality flag `I`, failed internal-consistency check). Days without a value are absent.

## Polymarket

No Polymarket data is committed. `data/sample/polymarket_fixtures/` holds synthetic JSON
generated from a seed that mirrors the public Gamma event / CLOB book shape; `make fetch`
writes live snapshots to the gitignored `data/raw/`. Observed shape notes: market fields
`outcomes`, `outcomePrices` and `clobTokenIds` are JSON-encoded strings; book `bids`/`asks`
arrive unsorted (asks descending), so best prices are taken by price, never by position;
`bestBid` can be null; tick size varies by market (0.001 or 0.01); US grids are labelled in
degrees F in two-degree ranges, London's in single degrees C.
