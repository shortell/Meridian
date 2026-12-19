"""Continuous collection of newly closed candles.

The collector wakes shortly after each candle boundary of the smallest configured timeframe
and runs the ordinary incremental sync for every timeframe whose boundary just passed. It is
restartable by construction: the first cycle catches up on everything missed while stopped.

Network errors never kill the loop: failed series are logged and caught up next cycle.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from meridian.config import Settings
from meridian.ingestion.collection_log import CollectionLog
from meridian.ingestion.locks import FileLock
from meridian.ingestion.schema import floor_to_grid, timeframe_to_ms
from meridian.ingestion.source import MarketDataSource
from meridian.ingestion.store import OhlcvStore
from meridian.ingestion.sync import IngestReport, run_ingest

logger = logging.getLogger(__name__)

MAX_SLEEP_CHUNK_SECONDS = 30.0


class LiveCollector:
    def __init__(
        self,
        settings: Settings,
        source: MarketDataSource,
        *,
        raw: OhlcvStore,
        processed: OhlcvStore,
        log: CollectionLog,
        lock: FileLock,
        symbols: list[str] | None = None,
        timeframes: list[str] | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self.source = source
        self.raw = raw
        self.processed = processed
        self.log = log
        self.lock = lock
        self.symbols = symbols or settings.symbols
        self.timeframes = timeframes or list(settings.ingestion.timeframes)
        self._clock = clock
        self._sleep = sleep
        self._grace_ms = settings.ingestion.close_grace_seconds * 1000
        self._tick_ms = min(timeframe_to_ms(tf) for tf in self.timeframes)
        self.reports: list[IngestReport] = []

    def now_ms(self) -> int:
        return int(self._clock() * 1000)

    def next_boundary_ms(self) -> int:
        """The next candle boundary whose post-close grace period has not yet elapsed."""
        return floor_to_grid(self.now_ms() - self._grace_ms, self._tick_ms) + self._tick_ms

    def _sleep_until(self, target_ms: int) -> None:
        # Sleep in chunks so wall-clock jumps (e.g. PC resume from sleep) are noticed.
        while (remaining := target_ms - self.now_ms()) > 0:
            self._sleep(min(remaining / 1000, MAX_SLEEP_CHUNK_SECONDS))

    def run_cycle(self, timeframes: list[str]) -> IngestReport | None:
        started = self.now_ms()
        if not self.lock.acquire(self.settings.live.lock_timeout_seconds):
            logger.warning("Skipping cycle: another process holds the writer lock")
            self.log.record("live_cycle_skipped", level="warning", message="writer lock busy")
            return None
        try:
            ing = self.settings.ingestion
            report = run_ingest(
                self.source, self.raw, self.processed,
                symbols=self.symbols, timeframes=timeframes, now_ms=self.now_ms(),
                start=None, page_limit=self.settings.exchange.page_limit,
                grace_ms=self._grace_ms, overlap_candles=ing.overlap_candles,
                flush_rows=ing.flush_rows, log=self.log,
            )
        except Exception as exc:  # defensive: run_ingest already isolates per-series errors
            logger.exception("Live cycle failed")
            self.log.record("live_cycle_error", level="error", message=str(exc),
                            error_type=type(exc).__name__)
            return None
        finally:
            self.lock.release()
        self.reports.append(report)
        duration = (self.now_ms() - started) / 1000
        logger.info("Cycle done: %d new candle(s), %d error(s), %.1fs",
                    report.inserted, len(report.errors), duration)
        self.log.record("live_cycle", level="info" if report.ok else "warning",
                        timeframes=timeframes, inserted=report.inserted,
                        errors=len(report.errors), duration_seconds=duration)
        return report

    def run(self, max_cycles: int | None = None) -> int:
        """Run until interrupted (or ``max_cycles`` cycles). Returns cycles completed."""
        logger.info("Live collector started: %s on %s (exchange=%s)",
                    ", ".join(self.symbols), ", ".join(self.timeframes), self.raw.exchange)
        self.log.record("live_start", exchange=self.raw.exchange,
                        symbols=self.symbols, timeframes=self.timeframes)
        cycles = 0
        try:
            self.run_cycle(self.timeframes)  # catch up on anything missed while stopped
            cycles += 1
            while max_cycles is None or cycles < max_cycles:
                boundary = self.next_boundary_ms()
                self._sleep_until(boundary + self._grace_ms)
                due = [tf for tf in self.timeframes if boundary % timeframe_to_ms(tf) == 0]
                self.run_cycle(due)
                cycles += 1
        finally:
            self.log.record("live_stop", cycles=cycles)
            logger.info("Live collector stopped after %d cycle(s)", cycles)
        return cycles
