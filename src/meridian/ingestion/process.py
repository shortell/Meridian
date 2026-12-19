"""Derive the processed layer from the raw layer.

Processed data = raw candles minus any row that fails a row-level validation check, without
ingestion metadata. It is a pure, deterministic function of raw data, so it can always be
rebuilt with ``meridian process``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from meridian.ingestion.schema import PROCESSED_COLUMNS, empty_frame, timeframe_to_ms
from meridian.ingestion.store import OhlcvStore
from meridian.ingestion.validation import invalid_row_mask

logger = logging.getLogger(__name__)


@dataclass
class ProcessResult:
    timeframe: str
    symbol: str
    months_checked: int = 0
    months_written: int = 0
    rows: int = 0
    dropped: int = 0


def process_series(
    raw: OhlcvStore,
    processed: OhlcvStore,
    timeframe: str,
    symbol: str,
    *,
    now_ms: int,
    grace_ms: int = 0,
    months: Iterable[str] | None = None,
) -> ProcessResult:
    """Rebuild processed months from raw. ``months=None`` rebuilds the whole series."""
    tf_ms = timeframe_to_ms(timeframe)
    raw_months = raw.months(timeframe, symbol)
    if months is None:
        targets = raw_months
        # Remove processed months whose raw source no longer exists.
        for orphan in sorted(set(processed.months(timeframe, symbol)) - set(raw_months)):
            processed.replace_month(timeframe, symbol, orphan, empty_frame(PROCESSED_COLUMNS))
    else:
        wanted = set(months)
        targets = [m for m in raw_months if m in wanted]

    result = ProcessResult(timeframe=timeframe, symbol=symbol)
    for month in targets:
        df = raw.read_month(timeframe, symbol, month)
        bad = invalid_row_mask(df, tf_ms, now_ms, grace_ms)
        clean = df.loc[~bad, list(PROCESSED_COLUMNS)]
        result.months_checked += 1
        result.rows += len(clean)
        result.dropped += int(np.count_nonzero(bad))
        if processed.replace_month(timeframe, symbol, month, clean):
            result.months_written += 1
    if result.dropped:
        logger.warning("%s %s: dropped %d invalid raw row(s) during processing",
                       symbol, timeframe, result.dropped)
    return result


def months_needing_processing(
    raw: OhlcvStore,
    processed: OhlcvStore,
    timeframe: str,
    symbol: str,
    touched: Iterable[str] = (),
) -> list[str] | None:
    """Raw months that may differ from processed: everything from the earlier of the last
    processed month and the earliest touched month onward. ``None`` means "all"."""
    _, last_processed = processed.bounds(timeframe, symbol)
    if last_processed is None:
        return None
    floor = min([last_processed.strftime("%Y-%m"), *touched])
    return [m for m in raw.months(timeframe, symbol) if m >= floor]
