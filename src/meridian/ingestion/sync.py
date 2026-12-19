"""Historical download and incremental update ("sync") of candles into the raw store.

The same code path serves the initial backfill, routine updates and the live collector:

* **Resume point comes from the data itself** - the newest stored candle - so there is no
  separate checkpoint that could drift out of sync with what was actually written.
* **Only complete candles are stored** (``open + timeframe + grace <= now``).
* Pages are buffered and flushed every ``flush_rows`` rows and again on exit (including on
  error), so an interrupted download loses at most one partially-fetched page.
* ``overlap_candles`` already-stored candles are re-fetched on every update; if the exchange
  has revised them the store records a conflict.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from meridian.ingestion.collection_log import CollectionLog
from meridian.ingestion.process import ProcessResult, months_needing_processing, process_series
from meridian.ingestion.schema import (
    RAW_COLUMNS,
    ceil_to_grid,
    is_complete,
    ms_to_timestamp,
    normalize_candles,
    timeframe_to_ms,
    timestamp_to_ms,
    timestamps_to_ms,
)
from meridian.ingestion.source import MarketDataSource
from meridian.ingestion.store import MAX_CONFLICT_SAMPLES, OhlcvStore, UpsertResult

logger = logging.getLogger(__name__)


@dataclass
class SyncResult:
    exchange: str
    timeframe: str
    symbol: str
    requests: int = 0
    received: int = 0
    skipped_incomplete: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    conflict_count: int = 0
    conflicts: list[dict] = field(default_factory=list)
    touched_months: set[str] = field(default_factory=set)
    first_timestamp: pd.Timestamp | None = None
    last_timestamp: pd.Timestamp | None = None

    def absorb(self, upsert: UpsertResult) -> None:
        self.inserted += upsert.inserted
        self.updated += upsert.updated
        self.unchanged += upsert.unchanged
        self.conflict_count += upsert.conflict_count
        room = MAX_CONFLICT_SAMPLES - len(self.conflicts)
        if room > 0:
            self.conflicts.extend(upsert.conflicts[:room])
        self.touched_months |= upsert.months_written


class SyncError(RuntimeError):
    """A sync failed part-way; ``result`` describes what was written before the failure."""

    def __init__(self, result: SyncResult, cause: BaseException) -> None:
        super().__init__(f"{result.symbol} {result.timeframe}: {type(cause).__name__}: {cause}")
        self.result = result


def plan_segments(
    first_ms: int | None,
    last_ms: int | None,
    start_ms: int | None,
    tf_ms: int,
    overlap_candles: int,
) -> list[tuple[int, int | None]]:
    """Ranges ``[since, stop)`` to fetch. ``stop=None`` means "up to the present"."""
    if last_ms is None or first_ms is None:
        since = ceil_to_grid(start_ms, tf_ms) if start_ms is not None else 0
        return [(since, None)]
    segments: list[tuple[int, int | None]] = []
    if start_ms is not None and start_ms < first_ms:
        segments.append((ceil_to_grid(start_ms, tf_ms), first_ms))  # extend history backwards
    segments.append((max(first_ms, last_ms + tf_ms - overlap_candles * tf_ms), None))
    return segments


def sync_series(
    source: MarketDataSource,
    store: OhlcvStore,
    symbol: str,
    timeframe: str,
    *,
    now_ms: int,
    start: datetime | pd.Timestamp | None = None,
    page_limit: int = 1000,
    grace_ms: int = 0,
    overlap_candles: int = 1,
    flush_rows: int = 20_000,
) -> SyncResult:
    """Bring one (symbol, timeframe) series in ``store`` up to date with ``source``."""
    tf_ms = timeframe_to_ms(timeframe)
    result = SyncResult(exchange=store.exchange, timeframe=timeframe, symbol=symbol)
    first, last = store.bounds(timeframe, symbol)
    segments = plan_segments(
        timestamp_to_ms(first) if first is not None else None,
        timestamp_to_ms(last) if last is not None else None,
        timestamp_to_ms(start) if start is not None else None,
        tf_ms,
        overlap_candles,
    )
    fetched_at = ms_to_timestamp(now_ms)
    buffer: list[pd.DataFrame] = []
    buffered = 0

    def flush() -> None:
        nonlocal buffered
        if not buffer:
            return
        batch = normalize_candles(pd.concat(buffer, ignore_index=True))
        batch["fetched_at"] = fetched_at
        buffer.clear()
        buffered = 0
        result.absorb(store.upsert(timeframe, symbol, batch[list(RAW_COLUMNS)]))

    try:
        for since, stop in segments:
            while is_complete(since, tf_ms, now_ms, grace_ms) and (stop is None or since < stop):
                page = source.fetch_ohlcv(symbol, timeframe, since, page_limit)
                result.requests += 1
                if page.empty:
                    break
                ts_ms = timestamps_to_ms(page["timestamp"])
                complete = is_complete(ts_ms, tf_ms, now_ms, grace_ms)
                keep = (ts_ms >= since) & complete
                if stop is not None:
                    keep &= ts_ms < stop
                result.skipped_incomplete += int((~complete).sum())
                kept = page.loc[keep]
                if len(kept):
                    buffer.append(kept)
                    buffered += len(kept)
                    result.received += len(kept)
                if buffered >= flush_rows:
                    flush()
                next_since = int(ts_ms.max()) + tf_ms
                if next_since <= since:
                    raise RuntimeError(
                        f"source did not advance past {ms_to_timestamp(since)} for {symbol}")
                since = next_since
        flush()
    except Exception as exc:
        try:
            flush()  # keep whatever was fetched before the failure
        except Exception:  # pragma: no cover - best effort
            logger.exception("failed to flush partial data for %s %s", symbol, timeframe)
        result.first_timestamp, result.last_timestamp = store.bounds(timeframe, symbol)
        raise SyncError(result, exc) from exc

    result.first_timestamp, result.last_timestamp = store.bounds(timeframe, symbol)
    return result


@dataclass
class IngestReport:
    results: list[SyncResult] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    processed: list[ProcessResult] = field(default_factory=list)

    @property
    def inserted(self) -> int:
        return sum(r.inserted for r in self.results)

    @property
    def ok(self) -> bool:
        return not self.errors


def run_ingest(
    source: MarketDataSource,
    raw: OhlcvStore,
    processed: OhlcvStore | None,
    *,
    symbols: Sequence[str],
    timeframes: Sequence[str],
    now_ms: int,
    start: datetime | pd.Timestamp | None = None,
    page_limit: int = 1000,
    grace_ms: int = 0,
    overlap_candles: int = 1,
    flush_rows: int = 20_000,
    log: CollectionLog | None = None,
) -> IngestReport:
    """Sync every (timeframe, symbol) pair, then refresh the processed layer.

    A failure in one series is logged and does not stop the others.
    """
    report = IngestReport()
    for timeframe in timeframes:
        for symbol in symbols:
            ctx = {"exchange": raw.exchange, "timeframe": timeframe, "symbol": symbol}
            touched: set[str] = set()
            try:
                res = sync_series(
                    source, raw, symbol, timeframe, now_ms=now_ms, start=start,
                    page_limit=page_limit, grace_ms=grace_ms,
                    overlap_candles=overlap_candles, flush_rows=flush_rows,
                )
                report.results.append(res)
                touched = res.touched_months
                logger.info("%s %s: +%d new, %d revised, last=%s (%d request(s))",
                            symbol, timeframe, res.inserted, res.updated,
                            res.last_timestamp, res.requests)
                if log:
                    log.record("sync", **ctx, inserted=res.inserted, updated=res.updated,
                               requests=res.requests, skipped_incomplete=res.skipped_incomplete,
                               first=res.first_timestamp, last=res.last_timestamp)
                if res.conflict_count and log:
                    log.record("conflict", level="warning", **ctx,
                               message=f"{res.conflict_count} stored candle(s) revised by exchange",
                               count=res.conflict_count, samples=res.conflicts)
            except Exception as exc:
                partial = exc.result if isinstance(exc, SyncError) else None
                if partial is not None:
                    report.results.append(partial)
                    touched = partial.touched_months
                logger.error("%s %s: sync failed: %s", symbol, timeframe, exc)
                report.errors.append({**ctx, "error": f"{type(exc).__name__}: {exc}"})
                if log:
                    log.record("error", level="error", **ctx, message=str(exc),
                               error_type=type(exc.__cause__ or exc).__name__,
                               inserted_before_failure=partial.inserted if partial else 0)

            if processed is None:
                continue
            try:
                months = months_needing_processing(raw, processed, timeframe, symbol, touched)
                report.processed.append(process_series(
                    raw, processed, timeframe, symbol,
                    now_ms=now_ms, grace_ms=grace_ms, months=months,
                ))
            except Exception as exc:
                logger.exception("%s %s: processing failed", symbol, timeframe)
                report.errors.append({**ctx, "error": f"processing: {type(exc).__name__}: {exc}"})
                if log:
                    log.record("error", level="error", **ctx, message=f"processing: {exc}",
                               error_type=type(exc).__name__)
    return report
