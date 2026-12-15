"""Market-data source interface.

The ingestion pipeline depends only on this protocol, so exchanges (or test fakes) can be
swapped without touching storage, validation or scheduling code. Sources are read-only:
they expose no order-placement capability.
"""

from __future__ import annotations

from typing import Protocol

import pandas as pd


class MarketDataSource(Protocol):
    exchange_id: str

    def fetch_ohlcv(self, symbol: str, timeframe: str, since_ms: int, limit: int) -> pd.DataFrame:
        """Return up to ``limit`` candles with open time >= ``since_ms``, oldest first.

        The frame uses :data:`meridian.ingestion.schema.CANDLE_COLUMNS`. It MAY include the
        currently-forming candle; callers are responsible for discarding incomplete candles.
        An empty frame means no data exists at or after ``since_ms``.
        """
        ...
