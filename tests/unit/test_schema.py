import numpy as np
import pandas as pd
import pytest

from meridian.ingestion.schema import (
    CANDLE_COLUMNS,
    RAW_COLUMNS,
    TIMESTAMP_DTYPE,
    ceil_to_grid,
    coerce_frame,
    floor_to_grid,
    is_complete,
    key_to_symbol,
    normalize_candles,
    symbol_to_key,
    timeframe_to_ms,
    timestamp_to_ms,
    timestamps_to_ms,
    to_utc_timestamp,
)


@pytest.mark.parametrize(("tf", "ms"), [
    ("1m", 60_000), ("15m", 900_000), ("1h", 3_600_000), ("4h", 14_400_000), ("1d", 86_400_000),
])
def test_timeframe_to_ms(tf, ms):
    assert timeframe_to_ms(tf) == ms


@pytest.mark.parametrize("tf", ["", "15", "0m", "1w", "1M", "7m", "2d", "15min", "-1h"])
def test_timeframe_rejects_unsupported(tf):
    with pytest.raises(ValueError):
        timeframe_to_ms(tf)


def test_grid_helpers():
    tf = 900_000
    assert floor_to_grid(1_000_000, tf) == 900_000
    assert ceil_to_grid(1_000_000, tf) == 1_800_000
    assert ceil_to_grid(900_000, tf) == 900_000


def test_is_complete_boundary():
    tf, grace = 900_000, 10_000
    open_ms = 900_000
    assert not is_complete(open_ms, tf, now_ms=1_800_000 + 9_999, grace_ms=grace)
    assert is_complete(open_ms, tf, now_ms=1_800_000 + 10_000, grace_ms=grace)
    arr = np.array([0, 900_000, 1_800_000])
    assert is_complete(arr, tf, now_ms=1_800_000).tolist() == [True, True, False]


def test_symbol_keys_roundtrip():
    assert symbol_to_key("BTC/USDT") == "BTC-USDT"
    assert key_to_symbol("BTC-USDT") == "BTC/USDT"


def test_utc_normalisation():
    assert to_utc_timestamp("2024-01-01").tzinfo is not None
    # Naive -> assumed UTC; aware -> converted to UTC.
    assert timestamp_to_ms("2024-01-01T00:00:00") == 1_704_067_200_000
    assert timestamp_to_ms("2024-01-01T02:00:00+02:00") == 1_704_067_200_000
    with pytest.raises(ValueError):
        to_utc_timestamp("not a date")


def test_coerce_frame_from_exchange_payload():
    raw = pd.DataFrame({
        "timestamp": [1_704_067_200_000], "open": ["1.5"], "high": ["2"], "low": ["1"],
        "close": ["1.75"], "volume": ["10"],
    })
    out = coerce_frame(raw, RAW_COLUMNS)
    assert list(out.columns) == list(RAW_COLUMNS)
    assert str(out["timestamp"].dtype) == TIMESTAMP_DTYPE
    assert out.loc[0, "timestamp"] == pd.Timestamp("2024-01-01", tz="UTC")
    assert out.loc[0, "close"] == 1.75
    assert np.isnan(out.loc[0, "quote_volume"])  # missing optional column -> NaN
    assert out["fetched_at"].isna().all()


def test_normalize_sorts_dedupes_and_drops_bad_timestamps():
    df = pd.DataFrame({
        "timestamp": [1_800_000, 900_000, 1_800_000, None],
        "open": [1, 2, 3, 4], "high": [1, 2, 3, 4], "low": [1, 2, 3, 4],
        "close": [1, 2, 3, 4], "volume": [1, 2, 3, 4],
    })
    out = normalize_candles(df, CANDLE_COLUMNS)
    assert timestamps_to_ms(out["timestamp"]).tolist() == [900_000, 1_800_000]
    assert out["open"].tolist() == [2.0, 3.0]  # last duplicate wins
