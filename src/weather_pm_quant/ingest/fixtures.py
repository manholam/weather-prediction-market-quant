"""Synthetic Polymarket-shaped fixtures, generated from a seed.

No Polymarket data is used or committed. The generator mirrors only the *shape* of the public
Gamma event / CLOB book JSON (see ``polymarket.py``) so the parser can be tested offline:
identifiers, slugs, token ids, prices and sizes are all random draws from ``seed``.

Per city the grid is eleven buckets: two open tails and nine finite buckets (2 degrees F wide
for the Fahrenheit cities, 1 degree C wide for the Celsius city). Bucket probabilities come
from a normal density around a random centre; each YES book has a few levels per side, bids
ascending and asks descending (the order the live endpoint uses), and the tail buckets have
no bids, so the parser's empty-side handling is exercised.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

SEED = 20240115
EVENT_DATE = "2026-01-15"
SNAPSHOT_MS = int(datetime(2026, 1, 14, 12, tzinfo=UTC).timestamp() * 1000)
N_FINITE = 9


@dataclass(frozen=True)
class FixtureCity:
    """A fixture city: display name, slug fragment, unit and bucket width in label units."""

    name: str
    slug: str
    unit: str
    width: int
    centre: int
    sd: float


FIXTURE_CITIES: tuple[FixtureCity, ...] = (
    FixtureCity("NYC", "nyc", "F", 2, 40, 4.0),
    FixtureCity("Chicago", "chicago", "F", 2, 28, 5.0),
    FixtureCity("London", "london", "C", 1, 9, 2.0),
)


def _labels(c: FixtureCity) -> list[tuple[str, float, float]]:
    """(label, lower, upper) of each bucket in label units; tails use +-inf."""
    first = c.centre - (N_FINITE // 2) * c.width
    out: list[tuple[str, float, float]] = [(f"{first - 1}°{c.unit} or below", -np.inf, first)]
    for k in range(N_FINITE):
        lo = first + k * c.width
        hi = lo + c.width
        label = f"{lo}°{c.unit}" if c.width == 1 else f"{lo}-{hi - 1}°{c.unit}"
        out.append((label, lo, hi))
    last = first + N_FINITE * c.width
    out.append((f"{last}°{c.unit} or higher", last, np.inf))
    return out


def _hex(rng: np.random.Generator, n: int) -> str:
    return "".join(f"{int(x):x}" for x in rng.integers(0, 16, size=n))


def _levels(
    rng: np.random.Generator, best: float, tick: float, side: str, n: int
) -> list[dict[str, str]]:
    sign = -1.0 if side == "bid" else 1.0
    rows = []
    for k in range(n):
        price = round(best + sign * k * tick, 4)
        if not 0.0 < price < 1.0:
            break
        size = round(float(rng.uniform(5, 500)), 2)
        rows.append({"price": f"{price:g}", "size": f"{size:g}"})
    # Live order: bids ascending, asks descending (best level last).
    return rows[::-1]


def generate_event(
    c: FixtureCity, rng: np.random.Generator
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One synthetic Gamma event and the YES-token books of its markets."""
    labels = _labels(c)
    probs = np.array(
        [norm.cdf(hi, c.centre, c.sd) - norm.cdf(lo, c.centre, c.sd) for _, lo, hi in labels]
    )
    probs = np.clip(probs * 1.04, 0.0005, 0.97)  # 4% illustrative overround
    markets: list[dict[str, Any]] = []
    books: list[dict[str, Any]] = []
    condition_base = _hex(rng, 64)
    for i, ((label, _, _), p) in enumerate(zip(labels, probs, strict=True)):
        tick = 0.01 if p >= 0.02 else 0.001
        yes, no = (str(int(rng.integers(10**17, 10**18))) for _ in range(2))
        condition = "0x" + condition_base[:60] + f"{i:04x}"
        is_tail = i in (0, len(labels) - 1)
        bid_ticks = max(round(p / tick) - 1, 1)
        bid = None if is_tail else round(bid_ticks * tick, 4)
        ask = round(min((bid_ticks + 2) * tick, 1 - tick), 4)
        markets.append(
            {
                "id": str(int(rng.integers(10**6, 10**7))),
                "question": f"Synthetic: highest temperature bucket {label}?",
                "conditionId": condition,
                "outcomes": json.dumps(["Yes", "No"]),
                "outcomePrices": json.dumps([f"{p:.4f}", f"{1 - p:.4f}"]),
                "clobTokenIds": json.dumps([yes, no]),
                "groupItemTitle": label,
                "groupItemThreshold": str(i),
                "orderPriceMinTickSize": tick,
                "bestBid": bid,
                "bestAsk": ask,
                "active": True,
                "closed": False,
            }
        )
        bid_px = bid if bid is not None else 0.0
        books.append(
            {
                "market": condition,
                "asset_id": yes,
                "timestamp": str(SNAPSHOT_MS + int(rng.integers(0, 3000))),
                "hash": _hex(rng, 40),
                "bids": _levels(rng, bid_px, tick, "bid", int(rng.integers(2, 6)))
                if bid is not None
                else [],
                "asks": _levels(rng, ask, tick, "ask", int(rng.integers(2, 6))),
                "min_order_size": "5",
                "tick_size": f"{tick:g}",
                "neg_risk": True,
            }
        )
    event = {
        "id": str(int(rng.integers(10**6, 10**7))),
        "slug": f"synthetic-highest-temperature-{c.slug}-{EVENT_DATE}",
        "title": f"Synthetic highest temperature in {c.name}",
        "eventDate": EVENT_DATE,
        "resolutionSource": "synthetic fixture",
        "active": True,
        "closed": False,
        "negRisk": True,
        "markets": markets,
    }
    return event, books


def write_fixtures(out_dir: Path, seed: int = SEED) -> list[Path]:
    """Write ``gamma_event_<city>.json`` and ``clob_books_<city>.json`` for every city."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths: list[Path] = []
    for c in FIXTURE_CITIES:
        event, books = generate_event(c, rng)
        for name, obj in (
            (f"gamma_event_{c.slug}.json", [event]),
            (f"clob_books_{c.slug}.json", books),
        ):
            path = out_dir / name
            path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
            paths.append(path)
    return paths
