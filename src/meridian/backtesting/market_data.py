"""Prices the backtester needs, derived from stored 1m candles.

Both tables are indexed by decision time ``T`` (the close of an hourly bar), one column per
asset:

* ``close`` - the last traded price at ``T`` (close of the last 1m candle before ``T``);
  used to value the portfolio and size orders. NaN if the whole hour is missing.
* ``fill``  - the executable price for an order decided at ``T``: the 1m close at
  ``T + fill_delay`` (or the 1m open at ``T`` for a zero delay). NaN if that candle is
  missing; such orders are rejected, never filled at a stale price.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from meridian.config import Settings
from meridian.ingestion.schema import TIMESTAMP_DTYPE, timeframe_to_ms
from meridian.ingestion.store import OhlcvStore


@dataclass(frozen=True)
class MarketData:
    close: pd.DataFrame
    fill: pd.DataFrame
    fill_delay: pd.Timedelta


def _series_prices(one_minute: pd.DataFrame, interval: str, delay_minutes: int
                   ) -> tuple[pd.Series, pd.Series]:
    step = pd.Timedelta(milliseconds=timeframe_to_ms(interval))
    df = one_minute.set_index("timestamp").sort_index()
    bucket = df.index.floor(step)
    close = df["close"].groupby(bucket).last()
    close.index = close.index + step
    if delay_minutes == 0:
        fill = df["open"]
    else:
        # The candle opening at T + (delay - 1) min closes at T + delay: map it back to T.
        fill = df["close"].copy()
        fill.index = fill.index - pd.Timedelta(minutes=delay_minutes - 1)
    # Execution prices only matter at decision times (multiples of the interval).
    fill = fill[fill.index == fill.index.floor(step)]
    return close, fill


def market_data_from_minutes(one_minute: dict[str, pd.DataFrame], interval: str,
                             fill_delay_minutes: int) -> MarketData:
    closes, fills = {}, {}
    for asset, df in one_minute.items():
        if df.empty:
            continue
        closes[asset], fills[asset] = _series_prices(df, interval, fill_delay_minutes)
    close = pd.DataFrame(closes).sort_index()
    step = pd.Timedelta(milliseconds=timeframe_to_ms(interval))
    grid = pd.date_range(close.index.min(), close.index.max(), freq=step).astype(
        TIMESTAMP_DTYPE)
    close = close.reindex(grid)
    fill = pd.DataFrame(fills).reindex(index=grid, columns=close.columns)
    return MarketData(close=close, fill=fill,
                      fill_delay=pd.Timedelta(minutes=fill_delay_minutes))


def load_market_data(store: OhlcvStore, settings: Settings,
                     assets: Sequence[str] | None = None) -> MarketData:
    cfg = settings.features
    frames = {a: store.read(cfg.base_timeframe, settings.symbol_for(a))
              for a in assets or settings.ingestion.assets}
    return market_data_from_minutes(frames, cfg.decision_interval,
                                    settings.execution.fill_delay_minutes)
