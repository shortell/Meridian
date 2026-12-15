"""Statistics of base-timeframe (1m) returns inside each decision bar.

These power the 1m-based volatility features (realized volatility, downside share,
realized skew). Only consecutive base candles form a return: a return spanning a gap is
discarded, so a bar affected by missing minutes has fewer than the expected returns and
is treated as incomplete downstream.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from meridian.ingestion.schema import TIMESTAMP_DTYPE, timeframe_to_ms, timestamps_to_ms

INTRABAR_FIELDS = ("n_returns", "sum_r2", "sum_r3", "sum_r2_down")


def intrabar_stats(one_minute: pd.DataFrame, interval: str, base_timeframe: str = "1m"
                   ) -> pd.DataFrame:
    """Per-bar sums of base log returns, indexed by bar open time (``timestamp``)."""
    if one_minute.empty:
        return pd.DataFrame(columns=["timestamp", *INTRABAR_FIELDS])
    base_ms, tgt_ms = timeframe_to_ms(base_timeframe), timeframe_to_ms(interval)
    df = one_minute.sort_values("timestamp")
    ts = timestamps_to_ms(df["timestamp"])
    log_close = np.log(df["close"].to_numpy(dtype="float64"))
    r = np.full(len(df), np.nan)
    consecutive = np.diff(ts) == base_ms
    r[1:] = np.where(consecutive, np.diff(log_close), np.nan)
    valid = ~np.isnan(r)
    r0 = np.where(valid, r, 0.0)
    frame = pd.DataFrame({
        "bucket": ts // tgt_ms * tgt_ms,
        "n_returns": valid.astype("int64"),
        "sum_r2": r0 ** 2,
        "sum_r3": r0 ** 3,
        "sum_r2_down": np.where(r0 < 0, r0 ** 2, 0.0),
    })
    out = frame.groupby("bucket", sort=True).sum()
    out.index = pd.to_datetime(out.index, unit="ms", utc=True).astype(TIMESTAMP_DTYPE)
    out.index.name = "timestamp"
    return out.reset_index()
