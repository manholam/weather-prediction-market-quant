"""Frozen dataclasses at the module boundaries.

Conventions shared by every schema:

* ``known_at`` is the instant a row becomes visible to a decision maker. It is always a
  timezone-aware UTC ``datetime``; backtests and as-of reads must never use a row before it.
* ``*_local_date`` is a calendar date in the *station's* local time zone (the settlement day).
* Temperatures are degrees Celsius.
* Prices are probabilities of a binary YES contract, in ``[0, 1]``.

Validation lives in ``__post_init__`` so a malformed row fails at construction, not downstream.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

Side = Literal["buy", "sell"]


def _require_utc(name: str, value: datetime) -> None:
    """Reject naive or non-UTC datetimes."""
    offset = value.utcoffset()
    if offset is None or offset.total_seconds() != 0:
        raise ValueError(f"{name} must be a timezone-aware UTC datetime, got {value!r}")


@dataclass(frozen=True)
class Forecast:
    """One day-ahead point forecast of the local-day maximum temperature.

    ``cycle_time_utc`` is the nominal NWP model cycle; ``known_at`` is when the forecast is
    assumed available (cycle time plus a stated publication lag).
    """

    city: str
    model: str
    target_local_date: date
    cycle_time_utc: datetime
    known_at: datetime
    tmax_c: float

    def __post_init__(self) -> None:
        _require_utc("cycle_time_utc", self.cycle_time_utc)
        _require_utc("known_at", self.known_at)
        if self.known_at < self.cycle_time_utc:
            raise ValueError("known_at cannot precede the model cycle time")


@dataclass(frozen=True)
class Observation:
    """The realised local-day maximum temperature at a station (the settlement truth).

    ``qflag`` is the source quality flag; the empty string means no flag. ``known_at`` is when
    the value would have been published.
    """

    station_id: str
    city: str
    local_date: date
    tmax_c: float
    qflag: str
    known_at: datetime

    def __post_init__(self) -> None:
        _require_utc("known_at", self.known_at)


@dataclass(frozen=True)
class Bucket:
    """Half-open temperature interval ``[lower, upper)``; ``None`` marks an open tail."""

    lower: float | None
    upper: float | None

    def __post_init__(self) -> None:
        if self.lower is not None and self.upper is not None and not self.lower < self.upper:
            raise ValueError(f"empty bucket: lower={self.lower} upper={self.upper}")

    def contains(self, tmax_c: float) -> bool:
        """True if ``tmax_c`` falls in ``[lower, upper)``."""
        above = self.lower is None or tmax_c >= self.lower
        below = self.upper is None or tmax_c < self.upper
        return above and below


@dataclass(frozen=True)
class BucketQuote:
    """Level-1 order book of one bucket's YES contract. Sizes are in contracts."""

    bucket: Bucket
    bid: float
    ask: float
    bid_size: float
    ask_size: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.bid <= self.ask <= 1.0:
            raise ValueError(f"need 0 <= bid <= ask <= 1, got bid={self.bid} ask={self.ask}")
        if self.bid_size < 0.0 or self.ask_size < 0.0:
            raise ValueError("sizes must be non-negative")

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def spread(self) -> float:
        return self.ask - self.bid


@dataclass(frozen=True)
class MarketSnapshot:
    """A partition of the temperature line into buckets with one L1 quote each, at ``known_at``.

    ``quotes`` are ordered by bucket position and must tile the line without overlap (that
    is the venue's job; only non-emptiness is checked here).
    """

    market_id: str
    city: str
    target_local_date: date
    known_at: datetime
    quotes: tuple[BucketQuote, ...]

    def __post_init__(self) -> None:
        _require_utc("known_at", self.known_at)
        if not self.quotes:
            raise ValueError("a snapshot needs at least one quote")

    @property
    def overround(self) -> float:
        """Sum of bucket mids minus one (zero for a fair book)."""
        return sum(q.mid for q in self.quotes) - 1.0

    def settle_index(self, tmax_c: float) -> int:
        """Index of the bucket that contains the realised maximum temperature."""
        for i, q in enumerate(self.quotes):
            if q.bucket.contains(tmax_c):
                return i
        raise ValueError(f"{tmax_c} is outside the bucket grid")


@dataclass(frozen=True)
class Fill:
    """An executed trade in one bucket's YES contract.

    ``side`` is relative to the YES contract; ``fee`` is the absolute fee paid in the
    contract currency; ``known_at`` is the execution time.
    """

    market_id: str
    bucket_index: int
    side: Side
    price: float
    size: float
    fee: float
    known_at: datetime

    def __post_init__(self) -> None:
        _require_utc("known_at", self.known_at)
        if self.side not in ("buy", "sell"):
            raise ValueError(f"side must be 'buy' or 'sell', got {self.side!r}")
        if not 0.0 <= self.price <= 1.0:
            raise ValueError("price must be in [0, 1]")
        if self.size <= 0.0:
            raise ValueError("size must be positive")
        if self.fee < 0.0:
            raise ValueError("fee must be non-negative")

    @property
    def notional(self) -> float:
        return self.price * self.size


__all__ = [
    "Bucket",
    "BucketQuote",
    "Fill",
    "Forecast",
    "MarketSnapshot",
    "Observation",
    "Side",
]
