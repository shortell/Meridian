"""Canonical candle schema, timeframe arithmetic and UTC timestamp helpers.

Conventions used throughout Meridian:

* ``timestamp`` is the candle's **open** time, timezone-aware UTC, millisecond precision.
* A candle with open time ``t`` covers ``[t, t + timeframe)`` and is *complete* once
  ``t + timeframe + grace <= now``. Incomplete candles are never persisted.
* Symbols use CCXT's unified form (``BTC/USDT``); on disk they become ``BTC-USDT``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

TIMESTAMP_DTYPE = "datetime64[ms, UTC]"
DAY_MS = 86_400_000

PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")
OHLCV_VALUE_COLUMNS: tuple[str, ...] = (*PRICE_COLUMNS, "volume")
# Optional exchange-provided fields (NaN when the exchange does not supply them).
EXTRA_COLUMNS: tuple[str, ...] = (
    "quote_volume",
    "trade_count",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
)
VALUE_COLUMNS: tuple[str, ...] = (*OHLCV_VALUE_COLUMNS, *EXTRA_COLUMNS)
CANDLE_COLUMNS: tuple[str, ...] = ("timestamp", *VALUE_COLUMNS)
RAW_COLUMNS: tuple[str, ...] = (*CANDLE_COLUMNS, "fetched_at")
PROCESSED_COLUMNS: tuple[str, ...] = CANDLE_COLUMNS
_TIMESTAMP_COLUMNS = frozenset({"timestamp", "fetched_at"})

_TF_RE = re.compile(r"^([1-9]\d*)([mhd])$")
_UNIT_MS = {"m": 60_000, "h": 3_600_000, "d": DAY_MS}


def timeframe_to_ms(timeframe: str) -> int:
    """Convert a timeframe such as ``15m``/``1h``/``1d`` to milliseconds.

    Only timeframes that evenly divide one day are accepted, which guarantees candles
    align to a fixed UTC grid (weekly/monthly candles use exchange-specific anchors).
    """
    match = _TF_RE.match(timeframe)
    if not match:
        raise ValueError(f"Invalid timeframe {timeframe!r}; expected e.g. '15m', '1h', '1d'")
    ms = int(match.group(1)) * _UNIT_MS[match.group(2)]
    if ms > DAY_MS or DAY_MS % ms:
        raise ValueError(f"Timeframe {timeframe!r} must evenly divide one day")
    return ms


_DURATION_RE = re.compile(r"^([1-9]\d*)([mhd])$")


def parse_duration(duration: str) -> pd.Timedelta:
    """Parse ``15m`` / ``24h`` / ``7d`` style durations (any length, unlike timeframes)."""
    match = _DURATION_RE.match(duration)
    if not match:
        raise ValueError(f"Invalid duration {duration!r}; expected e.g. '15m', '24h', '7d'")
    return pd.Timedelta(milliseconds=int(match.group(1)) * _UNIT_MS[match.group(2)])


def floor_to_grid(ms: int, tf_ms: int) -> int:
    return ms // tf_ms * tf_ms


def ceil_to_grid(ms: int, tf_ms: int) -> int:
    return -(-ms // tf_ms) * tf_ms


def is_complete(open_ms: Any, tf_ms: int, now_ms: int, grace_ms: int = 0) -> Any:
    """True where the candle opening at ``open_ms`` has closed (works on scalars and arrays)."""
    return open_ms + tf_ms + grace_ms <= now_ms


def symbol_to_key(symbol: str) -> str:
    """``BTC/USDT`` -> ``BTC-USDT`` (filesystem/partition safe)."""
    return symbol.replace("/", "-")


def key_to_symbol(key: str) -> str:
    return key.replace("-", "/", 1)


def to_utc_timestamp(value: Any) -> pd.Timestamp:
    """Parse a datetime/date/ISO string as a UTC timestamp. Naive values are assumed UTC."""
    ts = pd.Timestamp(value)
    if ts is pd.NaT:
        raise ValueError(f"Cannot parse timestamp from {value!r}")
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def timestamp_to_ms(value: Any) -> int:
    return int(to_utc_timestamp(value).as_unit("ns").value // 1_000_000)


def ms_to_timestamp(ms: int) -> pd.Timestamp:
    return pd.Timestamp(int(ms), unit="ms", tz="UTC")


def timestamps_to_ms(values: Any) -> np.ndarray:
    """Vectorised UTC datetimes -> int64 epoch milliseconds."""
    idx = pd.DatetimeIndex(values)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.as_unit("ms").to_numpy().astype("int64")


def month_key(timestamps: pd.Series) -> pd.Series:
    """Partition key (``YYYY-MM``, UTC) for each timestamp."""
    return timestamps.dt.strftime("%Y-%m")


def _to_utc_series(values: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        parsed = pd.to_datetime(values.astype("float64"), unit="ms", utc=True)
    else:
        parsed = pd.to_datetime(values, utc=True)
    return parsed.astype(TIMESTAMP_DTYPE)


def coerce_frame(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Return a frame with exactly ``columns`` in canonical dtypes.

    Timestamp columns may be epoch-ms numbers or datetimes; value columns may be strings.
    Missing optional columns are filled with NaN/NaT.
    """
    df = df.reset_index(drop=True)
    out = pd.DataFrame(index=df.index)
    for col in columns:
        if col in _TIMESTAMP_COLUMNS:
            if col in df.columns:
                out[col] = _to_utc_series(df[col])
            else:
                out[col] = pd.Series(pd.NaT, index=df.index, dtype=TIMESTAMP_DTYPE)
        elif col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        else:
            out[col] = np.nan
    return out


def empty_frame(columns: Sequence[str]) -> pd.DataFrame:
    return coerce_frame(pd.DataFrame(), columns)


def normalize_candles(df: pd.DataFrame, columns: Sequence[str] = CANDLE_COLUMNS) -> pd.DataFrame:
    """Coerce, drop rows without a timestamp, sort and de-duplicate (last occurrence wins)."""
    out = coerce_frame(df, columns)
    out = out[out["timestamp"].notna()]
    out = out.sort_values("timestamp", kind="stable")
    out = out.drop_duplicates(subset="timestamp", keep="last")
    return out.reset_index(drop=True)
