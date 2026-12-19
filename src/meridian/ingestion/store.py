"""Partitioned Parquet storage for candles.

Layout (Hive-style, so DuckDB exposes partitions as columns)::

    <root>/ohlcv/exchange=<id>/timeframe=<tf>/symbol=<BASE-QUOTE>/month=<YYYY-MM>/part.parquet

Guarantees:

* **Idempotent upserts** - rows are keyed by ``timestamp``. Re-writing identical candles
  changes nothing on disk (the file is not even rewritten), so repeated or overlapping
  downloads are safe.
* **Conflict detection** - if an already-stored candle comes back with different values,
  the new values win and the difference is reported to the caller for auditing.
* **Atomic writes** - each file is written to a temporary sibling and swapped in with
  ``os.replace``, so readers and crashes never observe a half-written file.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from meridian.ingestion.schema import (
    PROCESSED_COLUMNS,
    RAW_COLUMNS,
    VALUE_COLUMNS,
    coerce_frame,
    empty_frame,
    key_to_symbol,
    month_key,
    symbol_to_key,
    to_utc_timestamp,
)

logger = logging.getLogger(__name__)

PART_FILE = "part.parquet"
MAX_CONFLICT_SAMPLES = 20


def atomic_write_parquet(path: Path, df: pd.DataFrame, *, attempts: int = 10) -> None:
    """Write ``df`` to ``path`` atomically (temp file + ``os.replace``).

    On Windows ``os.replace`` fails while another process holds the target open, so the
    swap is retried briefly before giving up.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False, engine="pyarrow", compression="zstd")
    for attempt in range(1, attempts + 1):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == attempts:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.1 * attempt)


@dataclass
class UpsertResult:
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    conflict_count: int = 0
    conflicts: list[dict] = field(default_factory=list)
    months_written: set[str] = field(default_factory=set)

    def merge(self, other: UpsertResult) -> None:
        self.inserted += other.inserted
        self.updated += other.updated
        self.unchanged += other.unchanged
        self.conflict_count += other.conflict_count
        room = MAX_CONFLICT_SAMPLES - len(self.conflicts)
        if room > 0:
            self.conflicts.extend(other.conflicts[:room])
        self.months_written |= other.months_written


def _clean(value: float) -> float | None:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else value


def merge_frames(
    existing: pd.DataFrame, incoming: pd.DataFrame, columns: Sequence[str]
) -> tuple[pd.DataFrame, UpsertResult]:
    """Merge ``incoming`` into ``existing`` keyed by timestamp (incoming wins on conflict)."""
    result = UpsertResult()
    if existing.empty:
        merged = incoming.sort_values("timestamp").reset_index(drop=True)
        result.inserted = len(merged)
        return merged[list(columns)], result

    compare_cols = [c for c in VALUE_COLUMNS if c in columns]
    old = existing.set_index("timestamp")
    new = incoming.set_index("timestamp")
    common = new.index.intersection(old.index)

    a = old.loc[common, compare_cols].to_numpy(dtype="float64")
    b = new.loc[common, compare_cols].to_numpy(dtype="float64")
    same = ((a == b) | (np.isnan(a) & np.isnan(b))).all(axis=1)
    changed = common[~same]
    new_only = new.index.difference(old.index)

    result.inserted = len(new_only)
    result.updated = len(changed)
    result.unchanged = int(same.sum())
    result.conflict_count = len(changed)
    for ts in changed[:MAX_CONFLICT_SAMPLES]:
        result.conflicts.append({
            "timestamp": ts.isoformat(),
            "old": {c: _clean(float(old.at[ts, c])) for c in compare_cols},
            "new": {c: _clean(float(new.at[ts, c])) for c in compare_cols},
        })

    if len(changed):
        old.loc[changed, :] = new.loc[changed, old.columns]
    merged = pd.concat([old, new.loc[new_only, old.columns]]).sort_index().reset_index()
    return merged[list(columns)], result


class OhlcvStore:
    """One storage layer (raw or processed) for one exchange."""

    def __init__(self, root: Path, exchange: str, columns: Sequence[str]) -> None:
        self.root = Path(root)
        self.exchange = exchange
        self.columns = tuple(columns)

    @classmethod
    def raw(cls, raw_dir: Path, exchange: str) -> OhlcvStore:
        return cls(raw_dir, exchange, RAW_COLUMNS)

    @classmethod
    def processed(cls, processed_dir: Path, exchange: str) -> OhlcvStore:
        return cls(processed_dir, exchange, PROCESSED_COLUMNS)

    # ----------------------------------------------------------------- layout
    @property
    def base_dir(self) -> Path:
        return self.root / "ohlcv" / f"exchange={self.exchange}"

    def series_dir(self, timeframe: str, symbol: str) -> Path:
        return self.base_dir / f"timeframe={timeframe}" / f"symbol={symbol_to_key(symbol)}"

    def month_path(self, timeframe: str, symbol: str, month: str) -> Path:
        return self.series_dir(timeframe, symbol) / f"month={month}" / PART_FILE

    def list_series(self) -> list[tuple[str, str]]:
        """All (timeframe, symbol) pairs that have at least one stored month."""
        found = []
        for sym_dir in sorted(self.base_dir.glob("timeframe=*/symbol=*")):
            if any(sym_dir.glob(f"month=*/{PART_FILE}")):
                tf = sym_dir.parent.name.removeprefix("timeframe=")
                found.append((tf, key_to_symbol(sym_dir.name.removeprefix("symbol="))))
        return found

    def months(self, timeframe: str, symbol: str) -> list[str]:
        directory = self.series_dir(timeframe, symbol)
        return sorted(p.parent.name.removeprefix("month=")
                      for p in directory.glob(f"month=*/{PART_FILE}"))

    # ------------------------------------------------------------------ reads
    def read_month(self, timeframe: str, symbol: str, month: str) -> pd.DataFrame:
        path = self.month_path(timeframe, symbol, month)
        if not path.exists():
            return empty_frame(self.columns)
        return coerce_frame(pd.read_parquet(path, engine="pyarrow"), self.columns)

    def read(
        self,
        timeframe: str,
        symbol: str,
        start: pd.Timestamp | None = None,
        end: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Candles with ``start <= timestamp < end`` (either bound optional), sorted."""
        months = self.months(timeframe, symbol)
        if start is not None:
            months = [m for m in months if m >= start.strftime("%Y-%m")]
        if end is not None:
            months = [m for m in months if m <= end.strftime("%Y-%m")]
        frames = [self.read_month(timeframe, symbol, m) for m in months]
        if not frames:
            return empty_frame(self.columns)
        df = pd.concat(frames, ignore_index=True)
        if start is not None:
            df = df[df["timestamp"] >= start]
        if end is not None:
            df = df[df["timestamp"] < end]
        return df.sort_values("timestamp").reset_index(drop=True)

    def _edge_timestamp(self, path: Path, *, newest: bool) -> pd.Timestamp:
        ts = pq.read_table(path, columns=["timestamp"]).column("timestamp").to_pandas()
        return to_utc_timestamp(ts.max() if newest else ts.min())

    def bounds(
        self, timeframe: str, symbol: str
    ) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
        """(first, last) stored candle open times, or (None, None) if empty."""
        months = self.months(timeframe, symbol)
        if not months:
            return None, None
        first = self._edge_timestamp(self.month_path(timeframe, symbol, months[0]), newest=False)
        last = self._edge_timestamp(self.month_path(timeframe, symbol, months[-1]), newest=True)
        return first, last

    def row_count(self, timeframe: str, symbol: str) -> int:
        return sum(pq.ParquetFile(self.month_path(timeframe, symbol, m)).metadata.num_rows
                   for m in self.months(timeframe, symbol))

    # ----------------------------------------------------------------- writes
    def upsert(self, timeframe: str, symbol: str, df: pd.DataFrame) -> UpsertResult:
        """Insert new candles and overwrite changed ones; identical candles are left alone."""
        total = UpsertResult()
        if df.empty:
            return total
        df = coerce_frame(df, self.columns)
        if df["timestamp"].duplicated().any():
            raise ValueError("upsert input contains duplicate timestamps; normalize it first")
        for month, part in df.groupby(month_key(df["timestamp"]), sort=True):
            existing = self.read_month(timeframe, symbol, month)
            merged, result = merge_frames(existing, part, self.columns)
            if result.inserted or result.updated:
                atomic_write_parquet(self.month_path(timeframe, symbol, month), merged)
                result.months_written.add(month)
            total.merge(result)
        return total

    def replace_month(self, timeframe: str, symbol: str, month: str, df: pd.DataFrame) -> bool:
        """Make the month's file contain exactly ``df``. Returns True if anything changed."""
        path = self.month_path(timeframe, symbol, month)
        df = coerce_frame(df, self.columns).sort_values("timestamp").reset_index(drop=True)
        if df.empty:
            if path.exists():
                path.unlink()
                return True
            return False
        if path.exists() and self.read_month(timeframe, symbol, month).equals(df):
            return False
        atomic_write_parquet(path, df)
        return True
