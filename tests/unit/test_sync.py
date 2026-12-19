import pandas as pd
import pytest

from meridian.ingestion.collection_log import CollectionLog
from meridian.ingestion.schema import (
    VALUE_COLUMNS,
    floor_to_grid,
    ms_to_timestamp,
    timestamps_to_ms,
)
from meridian.ingestion.sync import SyncError, plan_segments, run_ingest, sync_series
from meridian.ingestion.validation import find_gaps
from tests.conftest import T0, TF, TF_MS, FakeClock, FakeSource

SYM = "BTC/USDT"
GRACE = 10_000
DAY = 96 * TF_MS
# Three days after T0 plus 7 minutes: the candle opened at T0+3d is still forming.
NOW = T0 + 3 * DAY + 7 * 60_000


def _sync(source, store, now=NOW, **kw):
    kw.setdefault("page_limit", 100)
    kw.setdefault("grace_ms", GRACE)
    return sync_series(source, store, SYM, TF, now_ms=now, **kw)


def _expected_last(now: int) -> int:
    # last candle whose close + grace <= now
    return floor_to_grid(now - GRACE, TF_MS) - TF_MS


def test_plan_segments():
    assert plan_segments(None, None, None, TF_MS, 1) == [(0, None)]
    assert plan_segments(None, None, 1, TF_MS, 1) == [(TF_MS, None)]  # start rounded up to grid
    assert plan_segments(0, 10 * TF_MS, None, TF_MS, 1) == [(10 * TF_MS, None)]
    assert plan_segments(0, 10 * TF_MS, None, TF_MS, 0) == [(11 * TF_MS, None)]
    assert plan_segments(5 * TF_MS, 10 * TF_MS, 0, TF_MS, 1) == [(0, 5 * TF_MS), (10 * TF_MS, None)]


def test_full_backfill_stores_only_complete_candles(raw_store):
    clock = FakeClock(NOW)
    source = FakeSource(clock)
    result = _sync(source, raw_store)

    stored = raw_store.read(TF, SYM)
    assert len(stored) == 3 * 96 == result.inserted
    ts = timestamps_to_ms(stored["timestamp"])
    assert ts[0] == T0
    assert ts[-1] == _expected_last(NOW)
    assert (ts + TF_MS + GRACE <= NOW).all()             # nothing incomplete persisted
    assert result.skipped_incomplete == 1                # the forming candle was seen & dropped
    assert result.requests == 3                          # 288 candles in pages of 100
    assert raw_store.months(TF, SYM) == ["2024-01", "2024-02"]
    assert (stored["fetched_at"] == ms_to_timestamp(NOW)).all()


def test_grace_period_withholds_just_closed_candle(raw_store):
    boundary = T0 + DAY
    source = FakeSource(FakeClock(boundary + 5_000))     # 5s after close, grace is 10s
    _sync(source, raw_store, now=boundary + 5_000)
    _, last = raw_store.bounds(TF, SYM)
    assert last == ms_to_timestamp(boundary - 2 * TF_MS)


def test_second_run_is_a_no_op(raw_store):
    source = FakeSource(FakeClock(NOW))
    _sync(source, raw_store)
    mtimes = {p: p.stat().st_mtime_ns for p in raw_store.root.rglob("*.parquet")}
    again = _sync(source, raw_store)
    assert (again.inserted, again.updated) == (0, 0)
    assert again.requests == 1                           # one page re-reads the overlap candle
    assert {p: p.stat().st_mtime_ns for p in raw_store.root.rglob("*.parquet")} == mtimes


def test_incremental_update_appends_new_candles(raw_store):
    clock = FakeClock(NOW)
    source = FakeSource(clock)
    _sync(source, raw_store)
    clock.ms += 60 * 60_000                              # one hour later
    result = _sync(source, raw_store, now=clock.ms)
    assert result.inserted == 4
    assert len(raw_store.read(TF, SYM)) == 3 * 96 + 4


def test_interrupted_download_resumes_to_identical_result(raw_store, tmp_path):
    from meridian.ingestion.store import OhlcvStore

    clock = FakeClock(NOW)
    flaky = FakeSource(clock, fail_on_calls={3})
    with pytest.raises(SyncError) as excinfo:
        _sync(flaky, raw_store, flush_rows=1)
    assert excinfo.value.result.inserted == 200          # two pages were saved before the crash
    assert len(raw_store.read(TF, SYM)) == 200

    resumed = _sync(flaky, raw_store)                    # call 4+ succeed
    assert resumed.inserted == 88

    reference = OhlcvStore.raw(tmp_path / "reference", "fake")
    _sync(FakeSource(clock), reference)
    cols = ["timestamp", *VALUE_COLUMNS]
    pd.testing.assert_frame_equal(raw_store.read(TF, SYM)[cols], reference.read(TF, SYM)[cols])


def test_exchange_gaps_are_preserved_not_filled(raw_store):
    missing = {T0 + 10 * TF_MS, T0 + 11 * TF_MS}
    _sync(FakeSource(FakeClock(NOW), gaps=missing), raw_store)
    stored = raw_store.read(TF, SYM)
    assert len(stored) == 3 * 96 - 2
    gaps = find_gaps(stored["timestamp"], TF_MS)
    assert gaps["missing"].tolist() == [2]


def test_listing_date_is_respected(raw_store):
    listing = T0 + DAY
    _sync(FakeSource(FakeClock(NOW), listing_ms=listing), raw_store)
    first, _ = raw_store.bounds(TF, SYM)
    assert first == ms_to_timestamp(listing)


def test_start_date_extends_history_backwards(raw_store):
    source = FakeSource(FakeClock(NOW))
    _sync(source, raw_store, start=ms_to_timestamp(T0 + DAY))
    assert len(raw_store.read(TF, SYM)) == 2 * 96
    result = _sync(source, raw_store, start=ms_to_timestamp(T0))
    assert result.inserted == 96
    stored = raw_store.read(TF, SYM)
    assert len(stored) == 3 * 96
    assert stored["timestamp"].is_unique


def test_exchange_revision_is_recorded(raw_store):
    clock = FakeClock(NOW)
    _sync(FakeSource(clock), raw_store)
    last_ms = _expected_last(NOW)

    def revise(ts, values):
        o, h, lo, c, v = values
        return (o, h, lo, c, v + 1.0) if ts == last_ms else values

    result = _sync(FakeSource(clock, revise=revise), raw_store)
    assert (result.updated, result.conflict_count) == (1, 1)
    assert result.conflicts[0]["timestamp"] == ms_to_timestamp(last_ms).isoformat()


def test_source_that_ignores_since_is_detected(raw_store):
    source = FakeSource(FakeClock(NOW), ignore_since=True)
    with pytest.raises(SyncError, match="did not advance"):
        _sync(source, raw_store)


def test_run_ingest_isolates_failures_and_logs(settings, raw_store, processed_store):
    log = CollectionLog(settings.paths.collection_log)
    source = FakeSource(FakeClock(NOW), fail_symbols={"ETH/USDT"})
    report = run_ingest(source, raw_store, processed_store,
                        symbols=["BTC/USDT", "ETH/USDT"], timeframes=[TF],
                        now_ms=NOW, page_limit=100, grace_ms=GRACE, log=log)
    assert not report.ok
    assert [e["symbol"] for e in report.errors] == ["ETH/USDT"]
    assert len(processed_store.read(TF, "BTC/USDT")) == 3 * 96
    events = [(r["event"], r["symbol"]) for r in log.read()]
    assert ("sync", "BTC/USDT") in events
    assert ("error", "ETH/USDT") in events
