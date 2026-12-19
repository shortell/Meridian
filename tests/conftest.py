"""Shared offline test fixtures: a deterministic fake exchange and a controllable clock."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

import ccxt
import pandas as pd
import pytest

from meridian.config import ExchangeConfig, IngestionConfig, PathsConfig, Settings
from meridian.ingestion.schema import (
    CANDLE_COLUMNS,
    ceil_to_grid,
    coerce_frame,
    floor_to_grid,
    timeframe_to_ms,
    timestamp_to_ms,
)
from meridian.ingestion.store import OhlcvStore

REPO_ROOT = Path(__file__).resolve().parents[1]
TF = "15m"
TF_MS = timeframe_to_ms(TF)
# Starts two days before a month boundary so data spans two monthly partitions.
T0 = timestamp_to_ms("2024-01-30T00:00:00Z")


def candle_values(ts_ms: int, tf_ms: int = TF_MS) -> tuple[float, float, float, float, float]:
    i = ts_ms // tf_ms
    base = 100.0 + (i % 37)
    return base, base + 2.0, base - 1.0, base + 1.0, 10.0 + (i % 5)


class FakeClock:
    def __init__(self, ms: int) -> None:
        self.ms = ms
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.ms / 1000

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.ms += int(round(seconds * 1000))


class FakeSource:
    """Deterministic exchange. Includes the currently-forming candle, like real exchanges."""

    exchange_id = "fake"

    def __init__(
        self,
        clock: FakeClock,
        *,
        listing_ms: int = T0,
        gaps: Iterable[int] = (),
        fail_on_calls: Iterable[int] = (),
        fail_symbols: Iterable[str] = (),
        max_page: int | None = None,
        revise: Callable[[int, tuple], tuple] | None = None,
        ignore_since: bool = False,
    ) -> None:
        self.clock = clock
        self.listing_ms = listing_ms
        self.gaps = set(gaps)
        self.fail_on_calls = set(fail_on_calls)
        self.fail_symbols = set(fail_symbols)
        self.max_page = max_page
        self.revise = revise
        self.ignore_since = ignore_since
        self.calls: list[tuple[str, str, int, int]] = []

    def fetch_ohlcv(self, symbol: str, timeframe: str, since_ms: int, limit: int) -> pd.DataFrame:
        self.calls.append((symbol, timeframe, since_ms, limit))
        if len(self.calls) in self.fail_on_calls or symbol in self.fail_symbols:
            raise ccxt.NetworkError("simulated outage")
        tf_ms = timeframe_to_ms(timeframe)
        since = self.listing_ms if self.ignore_since else since_ms
        ts = max(ceil_to_grid(since, tf_ms), ceil_to_grid(self.listing_ms, tf_ms))
        current_open = floor_to_grid(self.clock.ms, tf_ms)
        cap = min(limit, self.max_page or limit)
        rows = []
        while ts <= current_open and len(rows) < cap:
            if ts not in self.gaps:
                values = candle_values(ts, tf_ms)
                if self.revise:
                    values = self.revise(ts, values)
                rows.append([ts, *values])
            ts += tf_ms
        frame = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        return coerce_frame(frame, CANDLE_COLUMNS)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        exchange=ExchangeConfig(id="fake", page_limit=100),
        ingestion=IngestionConfig(assets=["BTC", "ETH"], timeframes=[TF], close_grace_seconds=10),
        paths=PathsConfig(data_root=tmp_path / "data"),
    )


@pytest.fixture
def raw_store(settings: Settings) -> OhlcvStore:
    return OhlcvStore.raw(settings.paths.raw_dir, "fake")


@pytest.fixture
def processed_store(settings: Settings) -> OhlcvStore:
    return OhlcvStore.processed(settings.paths.processed_dir, "fake")


def make_candles(start_ms: int, n: int, tf_ms: int = TF_MS) -> pd.DataFrame:
    rows = [[start_ms + i * tf_ms, *candle_values(start_ms + i * tf_ms, tf_ms)] for i in range(n)]
    frame = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    return coerce_frame(frame, CANDLE_COLUMNS)
