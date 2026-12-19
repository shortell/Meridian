"""Derive higher-timeframe candles (15m, 1h, 4h, ...) from stored base candles (1m).

Only the base timeframe is stored, so every interval comes from one source of truth and
intervals can never disagree with each other.

Point-in-time rules:

* A derived bar with open time ``t`` covers ``[t, t + target)`` and uses only base candles
  inside that window - the same information an exchange's native bar would contain.
* A bar whose window extends past the last available base candle (i.e. still forming) is
  **dropped**, so callers can never see an unfinished bar.
* Bars with missing base candles (exchange outages, listing mid-bar) are kept but flagged:
  ``source_candles`` / ``missing_candles`` / ``is_complete``. Downstream code decides how to
  treat them; nothing is filled in or fabricated.
"""

from __future__ import annotations

import pandas as pd

from meridian.ingestion.schema import (
    CANDLE_COLUMNS,
    EXTRA_COLUMNS,
    coerce_frame,
    floor_to_grid,
    ms_to_timestamp,
    timeframe_to_ms,
    timestamp_to_ms,
    timestamps_to_ms,
)
from meridian.ingestion.store import OhlcvStore

QUALITY_COLUMNS = ("source_candles", "missing_candles", "is_complete")
RESAMPLED_COLUMNS = (*CANDLE_COLUMNS, *QUALITY_COLUMNS)


def _empty_resampled() -> pd.DataFrame:
    out = coerce_frame(pd.DataFrame(), CANDLE_COLUMNS)
    out["source_candles"] = pd.Series(dtype="int64")
    out["missing_candles"] = pd.Series(dtype="int64")
    out["is_complete"] = pd.Series(dtype="bool")
    return out


def resample_candles(
    df: pd.DataFrame, source_timeframe: str, target_timeframe: str
) -> pd.DataFrame:
    """Aggregate ``df`` (candles at ``source_timeframe``) into ``target_timeframe`` bars.

    open = first open, high = max, low = min, close = last close; volume and the
    exchange-provided extra columns are summed.
    """
    src_ms = timeframe_to_ms(source_timeframe)
    tgt_ms = timeframe_to_ms(target_timeframe)
    if tgt_ms < src_ms or tgt_ms % src_ms:
        raise ValueError(f"Cannot build {target_timeframe} bars from {source_timeframe} candles")
    if df.empty:
        return _empty_resampled()

    df = df.sort_values("timestamp", kind="stable")
    ts_ms = timestamps_to_ms(df["timestamp"])
    buckets = ts_ms // tgt_ms * tgt_ms
    grouped = df.assign(_bucket=buckets).groupby("_bucket", sort=True)

    out = pd.DataFrame({
        "open": grouped["open"].first(),
        "high": grouped["high"].max(),
        "low": grouped["low"].min(),
        "close": grouped["close"].last(),
        "volume": grouped["volume"].sum(min_count=1),
        **{col: grouped[col].sum(min_count=1) for col in EXTRA_COLUMNS if col in df.columns},
        "source_candles": grouped.size(),
    })
    # Drop bars still forming: their window ends after the last available base candle.
    data_end_ms = int(ts_ms.max()) + src_ms
    out = out[out.index.to_numpy() + tgt_ms <= data_end_ms]

    out = out.reset_index(names="timestamp")
    candles = coerce_frame(out, CANDLE_COLUMNS)
    expected = tgt_ms // src_ms
    candles["source_candles"] = out["source_candles"].astype("int64").to_numpy()
    candles["missing_candles"] = expected - candles["source_candles"]
    candles["is_complete"] = candles["missing_candles"] == 0
    return candles


def load_candles(
    store: OhlcvStore,
    symbol: str,
    timeframe: str,
    *,
    base_timeframe: str = "1m",
    start: object | None = None,
    end: object | None = None,
) -> pd.DataFrame:
    """Read ``symbol`` at any ``timeframe`` from ``store``, deriving it from ``base_timeframe``.

    ``start``/``end`` (UTC, ``end`` exclusive) select bars by open time. Reading starts at
    the bar boundary containing ``start``, so the first bar is not artificially truncated.
    """
    if timeframe == base_timeframe:
        start_ts = None if start is None else ms_to_timestamp(timestamp_to_ms(start))
        end_ts = None if end is None else ms_to_timestamp(timestamp_to_ms(end))
        return store.read(base_timeframe, symbol, start=start_ts, end=end_ts)

    tgt_ms = timeframe_to_ms(timeframe)
    start_ts = None
    if start is not None:
        start_ts = ms_to_timestamp(floor_to_grid(timestamp_to_ms(start), tgt_ms))
    end_ts = None
    if end is not None:
        end_ts = ms_to_timestamp(-(-timestamp_to_ms(end) // tgt_ms) * tgt_ms)
    base = store.read(base_timeframe, symbol, start=start_ts, end=end_ts)
    bars = resample_candles(base, base_timeframe, timeframe)
    if start is not None:
        bars = bars[bars["timestamp"] >= ms_to_timestamp(timestamp_to_ms(start))]
    if end is not None:
        bars = bars[bars["timestamp"] < ms_to_timestamp(timestamp_to_ms(end))]
    return bars.reset_index(drop=True)
