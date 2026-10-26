"""Live Polymarket snapshot (``make fetch``): raw JSON plus parsed quotes under ``data/raw/``.

For each city, fetches today's and the next two days' highest-temperature events from the
public Gamma API and their YES-token books from the public CLOB API, saves the raw responses
and appends the parsed quotes to a ``market_snapshots`` table in ``data/raw/store``. Nothing
is written outside the gitignored ``data/raw/`` directory.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import requests

from weather_pm_quant.ingest.http import Getter, default_get
from weather_pm_quant.ingest.polymarket import (
    event_slug,
    fetch_books,
    fetch_event,
    parse_event,
    snapshot_rows,
)
from weather_pm_quant.store import Store

CITY_SLUGS: dict[str, str] = {"New York": "nyc", "Chicago": "chicago", "London": "london"}
DAYS_AHEAD = 3


def fetch_snapshots(
    raw_dir: Path,
    today: date | None = None,
    *,
    get: Getter = default_get,
    post: Callable[..., requests.Response] = requests.post,
    pause_s: float = 1.0,
) -> list[str]:
    """Fetch and store snapshots; return the slugs that were stored."""
    day0 = today or datetime.now(UTC).date()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = raw_dir / "polymarket" / stamp
    store = Store(raw_dir / "store")
    stored: list[str] = []
    for city, slug_city in CITY_SLUGS.items():
        for k in range(DAYS_AHEAD):
            slug = event_slug(slug_city, day0 + timedelta(days=k))
            event = fetch_event(slug, get=get)
            time.sleep(pause_s)
            if event is None:
                print(f"no event: {slug}")
                continue
            books = fetch_books(event, post=post)
            time.sleep(pause_s)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{slug}.event.json").write_text(json.dumps(event))
            (out_dir / f"{slug}.books.json").write_text(json.dumps(books))
            try:
                snap = parse_event(event, books, city=city)
            except ValueError as exc:
                print(f"skipped {slug}: {exc}")
                continue
            store.append("market_snapshots", snapshot_rows(snap))
            stored.append(slug)
            print(f"stored {slug}: {len(snap.quotes)} buckets, overround {snap.overround:+.3f}")
    return stored


def main() -> None:
    """CLI entry point: ``python -m weather_pm_quant.ingest.fetch``."""
    root = Path(__file__).resolve().parents[3]
    stored = fetch_snapshots(root / "data" / "raw")
    print(f"{len(stored)} snapshots stored under data/raw/")


if __name__ == "__main__":
    main()
