from meridian.ingestion.collection_log import CollectionLog
from meridian.ingestion.live import LiveCollector
from meridian.ingestion.locks import FileLock
from meridian.ingestion.schema import ms_to_timestamp
from tests.conftest import T0, TF, TF_MS, FakeClock, FakeSource

START = T0 + 96 * TF_MS + 3 * 60_000  # one day after listing, 3 minutes into a candle


def _collector(settings, raw_store, processed_store, source, clock):
    return LiveCollector(
        settings, source, raw=raw_store, processed=processed_store,
        log=CollectionLog(settings.paths.collection_log), lock=FileLock(settings.paths.lock_file),
        clock=clock.time, sleep=clock.sleep,
    )


def test_live_catches_up_then_collects_each_closed_candle(settings, raw_store, processed_store):
    clock = FakeClock(START)
    collector = _collector(settings, raw_store, processed_store, FakeSource(clock), clock)
    assert collector.run(max_cycles=4) == 4

    # Catch-up cycle stored the first day; each later cycle added exactly one candle.
    # 2 symbols x 96 candles, then 2 symbols x 1 candle per cycle.
    assert [r.inserted for r in collector.reports] == [2 * 96, 2, 2, 2]

    # Cycles wake 10s (grace) after each 15m boundary.
    last_boundary = T0 + 96 * TF_MS + 3 * TF_MS
    assert clock.ms == last_boundary + 10_000
    for symbol in ("BTC/USDT", "ETH/USDT"):
        _, last = processed_store.bounds(TF, symbol)
        assert last == ms_to_timestamp(last_boundary - TF_MS)
    events = [r["event"] for r in collector.log.read()]
    assert events[0] == "live_start" and events[-1] == "live_stop"
    assert events.count("live_cycle") == 4


def test_live_survives_a_failing_cycle(settings, raw_store, processed_store):
    clock = FakeClock(START)
    # Calls 1-2 are the catch-up; call 3 (BTC in cycle 2) fails, ETH continues.
    source = FakeSource(clock, fail_on_calls={3})
    collector = _collector(settings, raw_store, processed_store, source, clock)
    collector.run(max_cycles=3)
    assert len(collector.reports[1].errors) == 1
    assert collector.reports[2].ok
    # BTC caught up in cycle 3 despite the failure in cycle 2.
    _, btc_last = raw_store.bounds(TF, "BTC/USDT")
    _, eth_last = raw_store.bounds(TF, "ETH/USDT")
    assert btc_last == eth_last


def test_live_skips_cycle_when_lock_busy(settings, raw_store, processed_store):
    clock = FakeClock(START)
    settings = settings.model_copy(update={"live": settings.live.model_copy(
        update={"lock_timeout_seconds": 0})})
    collector = _collector(settings, raw_store, processed_store, FakeSource(clock), clock)
    other = FileLock(settings.paths.lock_file)
    assert other.acquire()
    try:
        assert collector.run_cycle([TF]) is None
    finally:
        other.release()
    assert collector.run_cycle([TF]) is not None
