"""Polymarket public Gamma / CLOB endpoints: parsers and live fetch.

Shapes handled (public, unauthenticated):

* Gamma ``GET /events?slug=<slug>`` returns a list of events; each event has ``markets``, one per
  temperature bucket. In a market, ``outcomes``, ``outcomePrices`` and ``clobTokenIds`` are
  *JSON-encoded strings*, ``groupItemTitle`` is the bucket label (``"60-61°F"``,
  ``"59°F or below"``, ``"16°C"``) and ``groupItemThreshold`` orders the buckets.
* CLOB ``POST /books`` with ``[{"token_id": ...}]`` returns one order book per token:
  ``bids`` / ``asks`` are lists of ``{"price", "size"}`` strings **in no guaranteed order**
  (asks arrive descending), ``timestamp`` is epoch milliseconds.

Parsing rules: the quote of a bucket is its YES token's best bid (highest price) and best ask
(lowest price) with the size at that price; an empty bid side gives bid 0 with size 0 and an
empty ask side gives ask 1 with size 0. Bucket labels name whole degrees: ``"60-61°F"`` is
``[60, 62)`` degrees F and ``"59°F or below"`` is ``(-inf, 60)``. Edges are converted to
degrees Celsius. Snapshot ``known_at`` is the latest book timestamp (the snapshot is complete
only once every book has been read).

Data-quality checks (raise ``ValueError``): crossed book, price outside [0, 1], a bucket grid
that does not tile the line (gaps or overlaps), duplicate or missing YES tokens.

Only the parser is exercised by the tests, on synthetic fixtures (``fixtures.py``). Live
fetching runs only through ``make fetch`` and writes under ``data/raw/``.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
import requests

from weather_pm_quant.ingest.http import Getter, default_get
from weather_pm_quant.schemas import Bucket, BucketQuote, MarketSnapshot

GAMMA_URL = "https://gamma-api.polymarket.com/events"
CLOB_BOOKS_URL = "https://clob.polymarket.com/books"

_RANGE = re.compile(r"^(-?\d+)\s*-\s*(-?\d+)\s*°\s*([CF])$")
_BELOW = re.compile(r"^(-?\d+)\s*°\s*([CF])\s+or\s+below$", re.IGNORECASE)
_ABOVE = re.compile(r"^(-?\d+)\s*°\s*([CF])\s+or\s+(?:higher|above)$", re.IGNORECASE)
_SINGLE = re.compile(r"^(-?\d+)\s*°\s*([CF])$")


def _to_c(value: float, unit: str) -> float:
    return (value - 32.0) * 5.0 / 9.0 if unit == "F" else value


def parse_bucket_label(label: str) -> tuple[Bucket, str]:
    """Parse a bucket label into a half-open Bucket in degrees C and the label's unit."""
    s = label.strip()
    if m := _RANGE.match(s):
        lo, hi, unit = int(m[1]), int(m[2]), m[3]
        if hi < lo:
            raise ValueError(f"bad bucket label {label!r}")
        return Bucket(_to_c(lo, unit), _to_c(hi + 1, unit)), unit
    if m := _BELOW.match(s):
        return Bucket(None, _to_c(int(m[1]) + 1, m[2])), m[2]
    if m := _ABOVE.match(s):
        return Bucket(_to_c(int(m[1]), m[2]), None), m[2]
    if m := _SINGLE.match(s):
        v = int(m[1])
        return Bucket(_to_c(v, m[2]), _to_c(v + 1, m[2])), m[2]
    raise ValueError(f"unrecognised bucket label {label!r}")


def _json_list(value: Any) -> list[Any]:
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, list):
        raise ValueError(f"expected a JSON list, got {value!r}")
    return parsed


def yes_token_id(market: Mapping[str, Any]) -> str:
    """CLOB token id of the market's YES outcome."""
    outcomes = _json_list(market["outcomes"])
    tokens = _json_list(market["clobTokenIds"])
    if "Yes" not in outcomes or len(outcomes) != len(tokens):
        raise ValueError(f"market {market.get('id')!r} has no YES token")
    return str(tokens[outcomes.index("Yes")])


@dataclass(frozen=True)
class BookTop:
    """Best bid / ask of one order book, with sizes and the book timestamp."""

    bid: float
    bid_size: float
    ask: float
    ask_size: float
    timestamp: datetime
    tick_size: float


def parse_book(book: Mapping[str, Any]) -> BookTop:
    """Best bid (max price) and best ask (min price) of a CLOB book, whatever the order."""
    bids = [(float(x["price"]), float(x["size"])) for x in book.get("bids", [])]
    asks = [(float(x["price"]), float(x["size"])) for x in book.get("asks", [])]
    for price, size in bids + asks:
        if not 0.0 <= price <= 1.0 or size < 0.0:
            raise ValueError(f"book {book.get('asset_id')!r} has price/size out of range")
    bid, bid_size = max(bids) if bids else (0.0, 0.0)
    ask, ask_size = min(asks) if asks else (1.0, 0.0)
    if bid > ask:
        raise ValueError(f"crossed book {book.get('asset_id')!r}: bid {bid} > ask {ask}")
    ts = datetime.fromtimestamp(int(book["timestamp"]) / 1000.0, UTC)
    return BookTop(bid, bid_size, ask, ask_size, ts, float(book.get("tick_size", 0.0)))


def parse_event(
    event: Mapping[str, Any], books: Sequence[Mapping[str, Any]], city: str
) -> MarketSnapshot:
    """Build a ``MarketSnapshot`` (degrees C) from a Gamma event and its YES-token books."""
    by_token = {str(b["asset_id"]): b for b in books}
    parsed: list[tuple[float, Bucket, BookTop]] = []
    for market in event["markets"]:
        token = yes_token_id(market)
        if token not in by_token:
            raise ValueError(f"no book for YES token of market {market.get('id')!r}")
        bucket, _unit = parse_bucket_label(market["groupItemTitle"])
        parsed.append((float(market["groupItemThreshold"]), bucket, parse_book(by_token[token])))
    if not parsed:
        raise ValueError("event has no markets")
    parsed.sort(key=lambda p: p[0])
    _check_grid([p[1] for p in parsed])
    quotes = tuple(
        BucketQuote(b, bid=t.bid, ask=t.ask, bid_size=t.bid_size, ask_size=t.ask_size)
        for _, b, t in parsed
    )
    return MarketSnapshot(
        market_id=str(event["slug"]),
        city=city,
        target_local_date=date.fromisoformat(str(event["eventDate"])),
        known_at=max(t.timestamp for _, _, t in parsed),
        quotes=quotes,
    )


def _check_grid(buckets: Sequence[Bucket]) -> None:
    """Buckets must tile the line: open tails at both ends and no gap or overlap between."""
    if buckets[0].lower is not None or buckets[-1].upper is not None:
        raise ValueError("bucket grid must start and end with an open tail")
    for a, b in itertools.pairwise(buckets):
        if a.upper is None or b.lower is None or abs(a.upper - b.lower) > 1e-9:
            raise ValueError(f"bucket grid does not tile: {a} then {b}")


def snapshot_rows(snapshot: MarketSnapshot) -> pd.DataFrame:
    """Flatten a snapshot to one row per bucket quote, with ``known_at_utc`` on every row."""
    rows = [
        {
            "market_id": snapshot.market_id,
            "city": snapshot.city,
            "target_local_date": snapshot.target_local_date,
            "bucket_index": i,
            "lower_c": q.bucket.lower,
            "upper_c": q.bucket.upper,
            "bid": q.bid,
            "ask": q.ask,
            "bid_size": q.bid_size,
            "ask_size": q.ask_size,
            "known_at_utc": snapshot.known_at,
        }
        for i, q in enumerate(snapshot.quotes)
    ]
    df = pd.DataFrame(rows)
    df["known_at_utc"] = pd.to_datetime(df["known_at_utc"], utc=True)
    return df


def event_slug(slug_city: str, day: date) -> str:
    """Gamma slug of the daily highest-temperature event, e.g. ``...-in-nyc-on-october-26-2026``."""
    return (
        f"highest-temperature-in-{slug_city}-on-{day.strftime('%B').lower()}-{day.day}-{day.year}"
    )


def fetch_event(slug: str, *, get: Getter = default_get) -> dict[str, Any] | None:
    """Gamma event by slug, or ``None`` if there is none."""
    events = get(GAMMA_URL, {"slug": slug}).json()
    return events[0] if events else None


def fetch_books(
    event: Mapping[str, Any], *, post: Callable[..., requests.Response] = requests.post
) -> list[dict[str, Any]]:
    """YES-token order books for every market of ``event`` (one batched CLOB request)."""
    body = [{"token_id": yes_token_id(m)} for m in event["markets"]]
    resp = post(CLOB_BOOKS_URL, json=body, timeout=60)
    resp.raise_for_status()
    books: list[dict[str, Any]] = resp.json()
    return books
