import numpy as np
import pandas as pd
import pytest

from meridian.ingestion.resample import RESAMPLED_COLUMNS, load_candles, resample_candles
from meridian.ingestion.schema import ms_to_timestamp, timeframe_to_ms, timestamps_to_ms
from tests.conftest import T0, make_candles

M1 = timeframe_to_ms("1m")
M15 = timeframe_to_ms("15m")
SYM = "BTC/USDT"


def one_minute(n: int, start: int = T0) -> pd.DataFrame:
    df = make_candles(start, n, tf_ms=M1)
    df["quote_volume"] = df["volume"] * 100
    return df


def test_aggregation_rules():
    df = one_minute(30)
    bars = resample_candles(df, "1m", "15m")
    assert list(bars.columns) == list(RESAMPLED_COLUMNS)
    assert len(bars) == 2
    first, src = bars.iloc[0], df.iloc[:15]
    assert first["timestamp"] == ms_to_timestamp(T0)
    assert first["open"] == src["open"].iloc[0]
    assert first["high"] == src["high"].max()
    assert first["low"] == src["low"].min()
    assert first["close"] == src["close"].iloc[-1]
    assert first["volume"] == pytest.approx(src["volume"].sum())
    assert first["quote_volume"] == pytest.approx(src["quote_volume"].sum())
    assert np.isnan(first["trade_count"])            # absent in every source candle -> NaN
    assert bars["is_complete"].all()
    assert bars["source_candles"].tolist() == [15, 15]


def test_forming_bar_is_never_returned():
    bars = resample_candles(one_minute(29), "1m", "15m")   # second bar lacks its last minute
    assert timestamps_to_ms(bars["timestamp"]).tolist() == [T0]


def test_missing_minutes_are_flagged_not_filled():
    df = one_minute(30).drop(index=[3, 4, 5]).reset_index(drop=True)
    bars = resample_candles(df, "1m", "15m")
    assert bars["source_candles"].tolist() == [12, 15]
    assert bars["missing_candles"].tolist() == [3, 0]
    assert bars["is_complete"].tolist() == [False, True]


def test_partial_first_bar_after_listing_is_flagged():
    bars = resample_candles(one_minute(25, start=T0 + 5 * M1), "1m", "15m")
    assert bars["is_complete"].tolist() == [False, True]
    assert bars["missing_candles"].iloc[0] == 5


def test_hourly_and_four_hourly_are_utc_aligned():
    df = one_minute(8 * 60 + 7)
    h1 = resample_candles(df, "1m", "1h")
    h4 = resample_candles(df, "1m", "4h")
    assert len(h1) == 8 and len(h4) == 2
    assert (timestamps_to_ms(h4["timestamp"]) % timeframe_to_ms("4h") == 0).all()
    assert h4["volume"].sum() == pytest.approx(df["volume"].iloc[:480].sum())


def test_identity_and_invalid_targets():
    df = one_minute(15)
    with pytest.raises(ValueError):
        resample_candles(df, "15m", "1m")
    with pytest.raises(ValueError):
        resample_candles(df, "4h", "6h")                # 6h is not a multiple of 4h
    assert resample_candles(df.iloc[0:0], "1m", "15m").empty


def test_load_candles_from_store(processed_store):
    processed_store.upsert("1m", SYM, one_minute(24 * 60))
    bars = load_candles(processed_store, SYM, "15m",
                        start=ms_to_timestamp(T0 + 20 * M1), end=ms_to_timestamp(T0 + 5 * M15))
    # Bars are selected by open time: start=00:20 -> first bar opens at 00:30; end is exclusive.
    assert timestamps_to_ms(bars["timestamp"]).tolist() == [T0 + 2 * M15, T0 + 3 * M15,
                                                            T0 + 4 * M15]
    assert bars["is_complete"].all()
    native = load_candles(processed_store, SYM, "1m", end=ms_to_timestamp(T0 + 10 * M1))
    assert len(native) == 10
