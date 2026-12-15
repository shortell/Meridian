"""End-to-end tests against Binance's public market-data mirror (network required).

Run with:  uv run pytest -m integration
"""

import time

import pytest

from meridian.catalog import connect
from meridian.config import PathsConfig, load_settings
from meridian.ingestion.ccxt_source import CcxtSource
from meridian.ingestion.collection_log import CollectionLog
from meridian.ingestion.live import LiveCollector
from meridian.ingestion.locks import FileLock
from meridian.ingestion.schema import ms_to_timestamp, timeframe_to_ms, timestamps_to_ms
from meridian.ingestion.store import OhlcvStore
from meridian.ingestion.sync import run_ingest
from meridian.ingestion.validation import validate_store
from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.integration

TF = "15m"
TF_MS = timeframe_to_ms(TF)


@pytest.fixture
def settings(tmp_path):
    base = load_settings(REPO_ROOT / "config" / "settings.yaml")
    return base.model_copy(update={
        "paths": PathsConfig(data_root=tmp_path / "data"),
        # Small pages so a 2-day window exercises pagination.
        "exchange": base.exchange.model_copy(update={"page_limit": 100}),
    })


def _stores(settings):
    ex = settings.exchange.id
    return (OhlcvStore.raw(settings.paths.raw_dir, ex),
            OhlcvStore.processed(settings.paths.processed_dir, ex))


def test_download_query_and_rerun(settings):
    raw, processed = _stores(settings)
    source = CcxtSource(settings.exchange, settings.retry)
    now_ms = int(time.time() * 1000)
    grace_ms = settings.ingestion.close_grace_seconds * 1000
    kwargs = dict(symbols=settings.symbols, timeframes=[TF], now_ms=now_ms,
                  start=ms_to_timestamp(now_ms - 2 * 86_400_000), page_limit=100,
                  grace_ms=grace_ms)

    report = run_ingest(source, raw, processed, **kwargs)
    assert report.ok, report.errors
    assert all(r.requests >= 2 for r in report.results)  # pagination exercised

    for symbol in settings.symbols:
        stored = raw.read(TF, symbol)
        ts = timestamps_to_ms(stored["timestamp"])
        assert 180 <= len(stored) <= 193, symbol
        assert (ts % TF_MS == 0).all()
        assert (ts + TF_MS + grace_ms <= now_ms).all()      # no incomplete candles
        assert stored["trade_count"].notna().all()          # Binance extras captured

    issues = validate_store(raw, raw.list_series(), now_ms, grace_ms)
    assert (issues["severity"] == "error").sum() == 0

    con = connect(settings.paths.data_root)
    per_asset = dict(con.sql("SELECT asset, count(*) FROM ohlcv GROUP BY asset").fetchall())
    assert set(per_asset) == {"BTC", "ETH", "SOL", "BNB", "XRP"}

    again = run_ingest(source, raw, processed, **kwargs)      # idempotent re-run
    assert again.ok
    assert sum(r.inserted + r.updated for r in again.results) == 0


def test_live_catch_up_cycle(settings):
    raw, processed = _stores(settings)
    settings = settings.model_copy(update={"ingestion": settings.ingestion.model_copy(
        update={"assets": ["BTC"]})})
    collector = LiveCollector(
        settings, CcxtSource(settings.exchange, settings.retry), raw=raw, processed=processed,
        log=CollectionLog(settings.paths.collection_log), lock=FileLock(settings.paths.lock_file),
    )
    # Seed one hour so the catch-up cycle is small.
    now_ms = int(time.time() * 1000)
    run_ingest(collector.source, raw, None, symbols=["BTC/USDT"], timeframes=[TF],
               now_ms=now_ms, start=ms_to_timestamp(now_ms - 3_600_000))
    assert collector.run_cycle([TF]).ok
    _, last = processed.bounds(TF, "BTC/USDT")
    assert (ms_to_timestamp(now_ms) - last).total_seconds() < 2 * TF_MS / 1000 + 60
