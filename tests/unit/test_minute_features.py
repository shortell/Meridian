"""Minute-resolution features and targets: point-in-time, scale-free, gaps, hand checks."""

import numpy as np
import pandas as pd
import pytest

from meridian.features.minute import (
    FEATURE_NAMES,
    build_panel,
    compute_features,
    compute_targets,
    horizon_of,
    minutes_of,
    target_names,
)
from tests.unit.test_features import synthetic_minutes

M = pd.Timedelta(minutes=1)
HORIZONS = ["5m", "15m", "1h", "24h"]


@pytest.fixture(scope="module")
def minutes():
    return synthetic_minutes(days=9, start="2024-03-01")


@pytest.fixture(scope="module")
def times(minutes):
    # Every 30 minutes over the last two days (after the 7-day warm-up).
    return pd.date_range("2024-03-08 00:30", "2024-03-09 23:30", freq="30min", tz="UTC",
                         name="time")


@pytest.fixture(scope="module")
def full(minutes, times):
    return compute_features(build_panel(minutes), times)


def at(df, t, asset="ETH"):
    return df[(df["time"] == t) & (df["asset"] == asset)].iloc[0]


def test_shape_and_complete_after_warmup(full, times):
    assert list(full.columns) == ["time", "asset", *FEATURE_NAMES]
    assert len(full) == len(times) * 5 and len(FEATURE_NAMES) >= 40
    assert full[FEATURE_NAMES].notna().all().all()          # 7 days of history: all defined
    assert full[FEATURE_NAMES].dtypes.eq("float32").all()


def test_values_match_hand_calculation(minutes, full):
    t = pd.Timestamp("2024-03-08 12:00", tz="UTC")
    eth = minutes["ETH"].set_index("timestamp")["close"]
    close_at = lambda x: eth[x - M]                           # noqa: E731  candle closing at x
    row = at(full, t)
    assert row["ret_5m"] == pytest.approx(np.log(close_at(t) / close_at(t - 5 * M)), rel=1e-5)
    assert row["ret_24h"] == pytest.approx(np.log(close_at(t) / close_at(t - 1440 * M)),
                                           rel=1e-5)
    r = np.log(eth).diff()
    window = r[(r.index > t - M - 60 * M) & (r.index <= t - M)]
    assert row["vol_1h"] == pytest.approx(window.std(), rel=1e-4)
    btc = at(full, t, "BTC")
    assert btc["ret_vs_btc_1h"] == 0 and btc["corr_btc_24h"] == pytest.approx(1.0)
    assert 0 <= row["breadth_24h"] <= 1


@pytest.mark.parametrize("cut", ["2024-03-08 12:00", "2024-03-09 03:30"])
def test_no_lookahead(minutes, full, cut):
    """Deleting every candle that closes after T must not change features at T."""
    cut = pd.Timestamp(cut, tz="UTC")
    truncated = {a: df[df["timestamp"] + M <= cut] for a, df in minutes.items()}
    part = compute_features(build_panel(truncated), pd.DatetimeIndex([cut], name="time"))
    want = full[full["time"] == cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(part, want, rtol=1e-5, atol=1e-7)


def test_in_progress_candle_never_enters(minutes, times):
    """``end`` drops candles closing at or after it, as the live predictor does."""
    t = pd.Timestamp("2024-03-09 12:00", tz="UTC")
    p = build_panel(minutes, end=t + M)
    assert p.index[-1] == t


def test_scale_free(minutes, full, times):
    scaled = {}
    for k, (a, df) in enumerate(minutes.items()):
        df = df.copy()
        for c in ("open", "high", "low", "close"):
            df[c] *= 37.0 * (k + 1)
        for c in ("volume", "quote_volume", "taker_buy_base_volume", "taker_buy_quote_volume"):
            df[c] *= 0.01
        scaled[a] = df
    out = compute_features(build_panel(scaled), times)
    pd.testing.assert_frame_equal(out, full, rtol=2e-4, atol=1e-5)


def test_gaps_blank_short_windows_but_not_long_ones(minutes):
    gap = pd.Timestamp("2024-03-08 10:00", tz="UTC")
    holed = {a: df[(df["timestamp"] < gap) | (df["timestamp"] >= gap + 20 * M)]
             for a, df in minutes.items()}
    t = pd.DatetimeIndex([gap + 40 * M], name="time")
    row = at(compute_features(build_panel(holed), t), t[0])
    assert np.isnan(row["vol_1h"])                  # 60-minute window: strict
    assert np.isfinite(row["vol_24h"]) and np.isfinite(row["vol_7d"])   # tolerant
    assert np.isfinite(row["ret_5m"])               # both endpoints present


def test_targets_look_forward_only(minutes, times):
    panel = build_panel(minutes)
    tg = compute_targets(panel, HORIZONS, times)
    assert list(tg.columns) == ["time", "asset", *target_names(HORIZONS)]
    t = pd.Timestamp("2024-03-08 12:00", tz="UTC")
    eth = minutes["ETH"].set_index("timestamp")["close"]
    row = at(tg, t)
    assert row["fwd_ret_15m"] == pytest.approx(np.log(eth[t + 14 * M] / eth[t - M]), rel=1e-5)
    # The last day has no 24h-ahead price: NaN, never a partial window.
    late = at(tg, pd.Timestamp("2024-03-09 12:00", tz="UTC"))
    assert np.isnan(late["fwd_ret_24h"]) and np.isfinite(late["fwd_ret_1h"])
    # Changing prices after t changes targets at t but not features at t.
    bumped = {a: df.assign(close=np.where(df["timestamp"] >= t, df["close"] * 1.1,
                                          df["close"])) for a, df in minutes.items()}
    tg2 = compute_targets(build_panel(bumped), ["15m"], pd.DatetimeIndex([t], name="time"))
    assert at(tg2, t)["fwd_ret_15m"] == pytest.approx(row["fwd_ret_15m"] + np.log(1.1),
                                                      rel=1e-4)


def test_voladj_target_is_a_z_score(minutes, times):
    tg = compute_targets(build_panel(minutes), ["5m", "1h"], times)
    z = tg["fwd_ret_1h_voladj"].dropna()
    assert 0.5 < z.std() < 2.0                       # roughly unit scale
    rv = tg["fwd_rv_1h_ratio"].dropna()
    assert abs(rv.mean()) < 0.5                      # synthetic vol is stationary


def test_durations():
    assert minutes_of("3d") == 4320 and horizon_of("fwd_ret_15m_voladj") == 15 * M
    with pytest.raises(ValueError):
        minutes_of("30s")
