"""Append-only raw Parquet store with DuckDB views and as-of reads.

Layout: ``<root>/<table>/part-<seq>-<hash>.parquet``. Every ingest batch is written as a new
part file and existing files are never modified or deleted, so the store is an immutable log.
A later batch may carry a *revision* of an earlier row (same key, later ``known_at_utc``); the
as-of read picks the latest version known at the query time.

Every row carries ``known_at_utc``, the instant it became visible to a decision maker. Reads
are causal: ``Store.as_of`` and ``Store.asof_join`` never return a row whose ``known_at_utc``
is later than the query time.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

KNOWN_AT = "known_at_utc"
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_PART = re.compile(r"^part-(\d{6})-[0-9a-f]{8}\.parquet$")


class StoreError(ValueError):
    """Raised when a batch violates the store's invariants."""


def _ident(name: str) -> str:
    """Quote a validated SQL identifier."""
    if not _NAME.match(name):
        raise StoreError(f"invalid identifier {name!r}")
    return f'"{name}"'


def _require_utc(as_of: datetime, name: str = "as_of") -> None:
    off = as_of.utcoffset()
    if off is None or off.total_seconds() != 0:
        raise StoreError(f"{name} must be a timezone-aware UTC datetime, got {as_of!r}")


class Store:
    """Append-only Parquet tables under ``root`` queried through DuckDB."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    # ------------------------------------------------------------------ writes
    def parts(self, table: str) -> list[Path]:
        """Part files of ``table`` in append order."""
        _ident(table)
        d = self.root / table
        if not d.is_dir():
            return []
        return sorted(p for p in d.iterdir() if _PART.match(p.name))

    def tables(self) -> list[str]:
        """Names of tables that have at least one part file."""
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and self.parts(p.name))

    def append(self, table: str, df: pd.DataFrame) -> Path:
        """Write ``df`` as a new part file of ``table`` and return its path.

        ``df`` must be non-empty and carry a non-null, timezone-aware UTC ``known_at_utc``.
        """
        _ident(table)
        if df.empty:
            raise StoreError("refusing to append an empty batch")
        if KNOWN_AT not in df.columns:
            raise StoreError(f"batch has no {KNOWN_AT} column")
        col = df[KNOWN_AT]
        if not isinstance(col.dtype, pd.DatetimeTZDtype) or str(col.dtype.tz) != "UTC":
            raise StoreError(f"{KNOWN_AT} must be a timezone-aware UTC datetime column")
        if col.isna().any():
            raise StoreError(f"{KNOWN_AT} must not contain nulls")
        batch = df.reset_index(drop=True)
        arrow = pa.Table.from_pandas(batch, preserve_index=False)
        digest = hashlib.sha256(batch.to_csv(index=False).encode("utf-8")).hexdigest()[:8]
        d = self.root / table
        d.mkdir(parents=True, exist_ok=True)
        seq = len(self.parts(table)) + 1
        path = d / f"part-{seq:06d}-{digest}.parquet"
        if path.exists():
            raise StoreError(f"part file already exists: {path}")
        pq.write_table(arrow, path)
        return path

    # ------------------------------------------------------------------- reads
    def connect(self) -> duckdb.DuckDBPyConnection:
        """In-memory DuckDB connection with one view per table over its part files.

        Each view exposes the table columns plus ``_part`` (file path) and ``_row`` (row number
        in the file), which order versions that share the same ``known_at_utc``.
        """
        con = duckdb.connect()
        con.execute("SET TimeZone = 'UTC'")
        for table in self.tables():
            files = ", ".join("'" + str(p).replace("'", "''") + "'" for p in self.parts(table))
            con.execute(
                f"CREATE VIEW {_ident(table)} AS SELECT * EXCLUDE (filename, file_row_number), "
                f"filename AS _part, file_row_number AS _row FROM read_parquet([{files}], "
                "union_by_name = true, filename = true, file_row_number = true)"
            )
        return con

    def as_of(self, table: str, as_of: datetime, key: Sequence[str] | None = None) -> pd.DataFrame:
        """Rows of ``table`` visible at ``as_of`` (``known_at_utc <= as_of``).

        With ``key``, only the latest visible version of each key is returned.
        """
        _require_utc(as_of)
        con = self.connect()
        t = _ident(table)
        sql = f"SELECT * EXCLUDE (_part, _row) FROM {t} WHERE {KNOWN_AT} <= ?"
        if key:
            cols = ", ".join(_ident(k) for k in key)
            sql = (
                f"SELECT * EXCLUDE (_part, _row) FROM {t} WHERE {KNOWN_AT} <= ? "
                f"QUALIFY row_number() OVER (PARTITION BY {cols} "
                f"ORDER BY {KNOWN_AT} DESC, _part DESC, _row DESC) = 1"
            )
        return _frame(con, sql, [as_of])

    def asof_join(
        self,
        events: pd.DataFrame,
        table: str,
        on: Sequence[str],
        event_time: str,
        right_prefix: str = "",
    ) -> pd.DataFrame:
        """For each event, attach the latest ``table`` row with equal ``on`` keys that was
        known at or before the event's ``event_time`` (DuckDB ``ASOF LEFT JOIN``).

        Events with no visible row get nulls. ``right_prefix`` prefixes the joined columns
        (the ``on`` keys and ``known_at_utc`` are returned once, with the right side's
        ``known_at_utc`` kept as ``<prefix>known_at_utc``).
        """
        et = events[event_time]
        if not isinstance(et.dtype, pd.DatetimeTZDtype) or str(et.dtype.tz) != "UTC":
            raise StoreError(f"{event_time} must be a timezone-aware UTC datetime column")
        con = self.connect()
        con.register("events", events.assign(_ev=range(len(events))))
        t = _ident(table)
        keys = list(on)
        cond = " AND ".join(f"e.{_ident(k)} = r.{_ident(k)}" for k in keys)
        cond += f" AND e.{_ident(event_time)} >= r.{KNOWN_AT}"
        partition = ", ".join([*(_ident(k) for k in keys), KNOWN_AT])
        right_cols = [
            str(c)
            for c in con.sql(f"SELECT * EXCLUDE (_part, _row) FROM {t} LIMIT 0").columns
            if str(c) not in keys
        ]
        select_right = ", ".join(f"r.{_ident(c)} AS {_ident(right_prefix + c)}" for c in right_cols)
        sql = (
            f"SELECT e.*, {select_right} FROM events e ASOF LEFT JOIN ("
            f"SELECT * FROM {t} QUALIFY row_number() OVER (PARTITION BY {partition} "
            f"ORDER BY _part DESC, _row DESC) = 1) r ON {cond} ORDER BY e._ev"
        )
        return _frame(con, sql, []).drop(columns="_ev")


def _frame(con: duckdb.DuckDBPyConnection, sql: str, params: list[Any]) -> pd.DataFrame:
    df: pd.DataFrame = con.sql(sql, params=params).to_arrow_table().to_pandas()
    return df
