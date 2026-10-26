# Polymarket daily-temperature markets

What the repository assumes about the venue's contracts, and the checks it applies to the public
API responses. No Polymarket data is committed: the parser is tested on synthetic fixtures in
`data/sample/polymarket_fixtures/`, and `make fetch` writes live snapshots to the gitignored
`data/raw/`.

## Grid and tick structure

A daily "highest temperature in <city>" event is a set of mutually exclusive binary markets, one per
temperature bucket (the event is a negative-risk group, so exactly one bucket resolves YES). The
bucket grid is the same generic shape everywhere:

- ordered by `groupItemThreshold`, a lower open tail ("`x` or below"), `n` finite buckets of equal
  width, and an upper open tail ("`y` or higher"), so the buckets tile the temperature line;
- labels name whole degrees: a US market states two-degree ranges in degrees F (`60-61` is the
  half-open interval `[60, 62)` after the conversion the parser applies), a London market states
  single degrees C (`12` is `[12, 13)`);
- each market has a YES and a NO outcome token; the YES price is the market's probability of the
  bucket, in `[0, 1]`, and a winning contract pays 1.

Prices move on a tick of `0.001` or `0.01` (`orderPriceMinTickSize` on the market, `tick_size` on its
book), and the minimum order size is 5 contracts.

## Contract fields the parser reads

Gamma `GET /events?slug=<slug>` (slug pattern `highest-temperature-in-<city>-on-<month>-<d>-<yyyy>`):

| Level | Fields |
|---|---|
| event | `slug`, `eventDate` (the target local date), `markets`, `resolutionSource`, `negRisk` |
| market | `groupItemTitle` (bucket label), `groupItemThreshold` (bucket order), `outcomes`, `outcomePrices`, `clobTokenIds`, `orderPriceMinTickSize`, `orderMinSize` |

`outcomes`, `outcomePrices` and `clobTokenIds` are JSON-encoded strings. CLOB `POST /books` with
`[{"token_id": ...}]` returns one book per token: `asset_id`, `bids` and `asks` (lists of
`{price, size}` strings in no guaranteed order), `timestamp` (epoch milliseconds), `tick_size`,
`min_order_size`.

A contract settles on an official station observation for the local date, as defined in each
market's rules. The repository's truth series is the GHCN-D daily maximum at a nearby station,
which is a related but different quantity (see the limitations in `reports/REPORT.md`).

## Data-quality checks

`weather_pm_quant.ingest.polymarket` raises `ValueError`, and the snapshot is skipped, when:

- a book is crossed (best bid above best ask);
- a price lies outside `[0, 1]` or a size is negative;
- the bucket grid does not tile the line: no open tail at an end, or a gap or overlap between
  neighbouring buckets;
- a market has no YES token, or an event has no book for a YES token, or no markets;
- a bucket label cannot be parsed.

The parser takes the best bid and ask by price, never by list position (asks arrive in descending
order), treats an empty bid side as bid 0 with size 0 and an empty ask side as ask 1 with size 0, and
dates a snapshot at its latest book timestamp.

## Overround

The overround of a snapshot is the sum of the bucket mid prices minus one. In one snapshot taken
with `make fetch`, the median overround was about 2%.
