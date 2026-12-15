import numpy as np
import pandas as pd

from meridian.ingestion.schema import ms_to_timestamp
from meridian.ingestion.validation import find_gaps, invalid_row_mask, validate_frame
from tests.conftest import T0, TF, TF_MS, make_candles

NOW = T0 + 1_000 * TF_MS


def test_clean_data_has_no_issues():
    assert validate_frame(make_candles(T0, 100), TF, NOW).empty


def test_each_row_check_is_detected():
    df = make_candles(T0, 10)
    df.loc[0, "close"] = np.nan                               # missing_value
    df.loc[1, "low"] = -1.0                                   # non_positive_price
    df.loc[2, "high"] = df.loc[2, "open"] - 5                 # inconsistent_high_low
    df.loc[3, "volume"] = -3.0                                # negative_volume
    df.loc[4, "timestamp"] = df.loc[4, "timestamp"] + pd.Timedelta(minutes=1)  # misaligned
    df.loc[5, "timestamp"] = df.loc[6, "timestamp"]           # duplicate
    df.loc[9, "timestamp"] = ms_to_timestamp(NOW - TF_MS // 2)  # still forming at NOW
    issues = validate_frame(df, TF, NOW)
    errors = set(issues.loc[issues["severity"] == "error", "issue_type"])
    assert errors == {
        "missing_value", "non_positive_price", "inconsistent_high_low", "negative_volume",
        "misaligned_timestamp", "duplicate_timestamp", "incomplete_candle",
    }
    assert invalid_row_mask(df, TF_MS, NOW).sum() == 7


def test_gaps_are_reported_with_counts():
    df = make_candles(T0, 20).drop(index=[5, 6, 7, 12]).reset_index(drop=True)
    gaps = find_gaps(df["timestamp"], TF_MS)
    assert gaps["missing"].tolist() == [3, 1]
    assert gaps["start_ms"].tolist() == [T0 + 5 * TF_MS, T0 + 12 * TF_MS]
    assert gaps["end_ms"].tolist() == [T0 + 7 * TF_MS, T0 + 12 * TF_MS]

    issues = validate_frame(df, TF, NOW)
    assert (issues["issue_type"] == "gap").sum() == 2
    assert set(issues["severity"]) == {"warning"}
    assert str(issues["timestamp"].dt.tz) == "UTC"


def test_zero_volume_flat_candle_is_valid():
    df = make_candles(T0, 3)
    df.loc[1, ["open", "high", "low", "close", "volume"]] = [5.0, 5.0, 5.0, 5.0, 0.0]
    assert validate_frame(df, TF, NOW).empty
