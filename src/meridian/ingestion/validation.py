"""Candle data-quality checks.

Row-level checks (severity ``error``) identify candles that must not be used downstream;
:func:`invalid_row_mask` combines them and the processing step drops those rows.
Gaps (severity ``warning``) are reported but never filled: Meridian does not fabricate prices.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from meridian.ingestion.schema import (
    CANDLE_COLUMNS,
    TIMESTAMP_DTYPE,
    empty_frame,
    ms_to_timestamp,
    timeframe_to_ms,
    timestamps_to_ms,
)
from meridian.ingestion.store import OhlcvStore

ISSUE_COLUMNS = ("issue_type", "severity", "timestamp", "end_timestamp", "count", "detail")
REPORT_COLUMNS = ("exchange", "timeframe", "symbol", *ISSUE_COLUMNS)

ROW_CHECKS = (
    "missing_value",          # NaN in open/high/low/close/volume
    "non_positive_price",     # any price <= 0
    "inconsistent_high_low",  # high below open/close, low above open/close, or low > high
    "negative_volume",
    "misaligned_timestamp",   # open time not on the timeframe grid
    "duplicate_timestamp",    # repeated open time (all but the last copy are flagged)
    "incomplete_candle",      # candle had not closed at validation time
)


def row_issue_masks(
    df: pd.DataFrame, tf_ms: int, now_ms: int, grace_ms: int = 0
) -> dict[str, np.ndarray]:
    """Boolean mask per row-level check (True = row fails the check)."""
    n = len(df)
    if n == 0:
        return {check: np.zeros(0, dtype=bool) for check in ROW_CHECKS}
    ts_ms = timestamps_to_ms(df["timestamp"])
    o, h, lo, c, v = (df[col].to_numpy(dtype="float64")
                      for col in ("open", "high", "low", "close", "volume"))
    prices = np.column_stack([o, h, lo, c])
    missing = np.isnan(prices).any(axis=1) | np.isnan(v)
    with np.errstate(invalid="ignore"):
        non_positive = (prices <= 0).any(axis=1)
        inconsistent = ~missing & (
            (h < np.maximum(o, c)) | (lo > np.minimum(o, c)) | (lo > h)
        )
        negative_volume = v < 0
    return {
        "missing_value": missing,
        "non_positive_price": non_positive,
        "inconsistent_high_low": inconsistent,
        "negative_volume": negative_volume,
        "misaligned_timestamp": ts_ms % tf_ms != 0,
        "duplicate_timestamp": df["timestamp"].duplicated(keep="last").to_numpy(),
        "incomplete_candle": ts_ms + tf_ms + grace_ms > now_ms,
    }


def invalid_row_mask(df: pd.DataFrame, tf_ms: int, now_ms: int, grace_ms: int = 0) -> np.ndarray:
    masks = row_issue_masks(df, tf_ms, now_ms, grace_ms)
    return np.logical_or.reduce(list(masks.values())) if len(df) else np.zeros(0, dtype=bool)


def find_gaps(timestamps: pd.Series, tf_ms: int) -> pd.DataFrame:
    """Missing candles between the first and last stored timestamp.

    Returns one row per gap: first missing open time, last missing open time, count.
    """
    ts_ms = timestamps_to_ms(timestamps)
    ts_ms = np.unique(ts_ms[ts_ms % tf_ms == 0])
    if len(ts_ms) < 2:
        return pd.DataFrame({"start_ms": [], "end_ms": [], "missing": []}, dtype="int64")
    deltas = np.diff(ts_ms)
    idx = np.nonzero(deltas > tf_ms)[0]
    return pd.DataFrame({
        "start_ms": ts_ms[idx] + tf_ms,
        "end_ms": ts_ms[idx + 1] - tf_ms,
        "missing": deltas[idx] // tf_ms - 1,
    })


def _describe(row: pd.Series) -> str:
    return (f"o={row['open']} h={row['high']} l={row['low']} "
            f"c={row['close']} v={row['volume']}")


def validate_frame(
    df: pd.DataFrame, timeframe: str, now_ms: int, grace_ms: int = 0
) -> pd.DataFrame:
    """All issues for one series as a frame with :data:`ISSUE_COLUMNS`."""
    tf_ms = timeframe_to_ms(timeframe)
    records: list[dict] = []
    for check, mask in row_issue_masks(df, tf_ms, now_ms, grace_ms).items():
        for _, row in df.loc[mask].iterrows():
            records.append({
                "issue_type": check, "severity": "error",
                "timestamp": row["timestamp"], "end_timestamp": row["timestamp"],
                "count": 1, "detail": _describe(row),
            })
    for gap in find_gaps(df["timestamp"], tf_ms).itertuples(index=False):
        records.append({
            "issue_type": "gap", "severity": "warning",
            "timestamp": ms_to_timestamp(gap.start_ms),
            "end_timestamp": ms_to_timestamp(gap.end_ms),
            "count": int(gap.missing), "detail": f"{int(gap.missing)} missing candle(s)",
        })
    issues = pd.DataFrame(records, columns=list(ISSUE_COLUMNS))
    issues["timestamp"] = pd.to_datetime(issues["timestamp"], utc=True).astype(TIMESTAMP_DTYPE)
    issues["end_timestamp"] = pd.to_datetime(
        issues["end_timestamp"], utc=True).astype(TIMESTAMP_DTYPE)
    issues["count"] = issues["count"].astype("int64")
    return issues.sort_values(["timestamp", "issue_type"]).reset_index(drop=True)


def validate_store(
    store: OhlcvStore,
    series: Iterable[tuple[str, str]],
    now_ms: int,
    grace_ms: int = 0,
) -> pd.DataFrame:
    """Validate every (timeframe, symbol) series in ``store``; one combined report."""
    frames = []
    for timeframe, symbol in series:
        issues = validate_frame(store.read(timeframe, symbol), timeframe, now_ms, grace_ms)
        issues.insert(0, "symbol", symbol)
        issues.insert(0, "timeframe", timeframe)
        issues.insert(0, "exchange", store.exchange)
        frames.append(issues)
    if not frames:
        empty = validate_frame(empty_frame(CANDLE_COLUMNS), "1d", now_ms)
        for col in ("exchange", "timeframe", "symbol"):
            empty[col] = pd.Series(dtype="object")
        return empty[list(REPORT_COLUMNS)]
    return pd.concat(frames, ignore_index=True)[list(REPORT_COLUMNS)]
