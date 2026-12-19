import numpy as np
import pandas as pd
import pytest

from meridian.config import MarketIndexConfig
from meridian.features.bars import panel_from_frames
from meridian.features.index import cap_weights, compute_market_index, rebalance_dates

H = pd.Timedelta(hours=1)
START = pd.Timestamp("2024-01-10", tz="UTC")
CFG = MarketIndexConfig(lookback_days=30, min_lookback_days=10, rebalance_months=1,
                        max_weight=0.5)


def hourly_frames(n_hours: int, assets=("BTC", "ETH", "SOL"), seed=0, volumes=None,
                  drop: dict | None = None) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    times = pd.date_range(START, periods=n_hours, freq="1h").as_unit("ms")
    frames = {}
    for k, a in enumerate(assets):
        close = 100.0 * (k + 1) * np.exp(np.cumsum(rng.normal(0, 0.01, n_hours)))
        vol = np.full(n_hours, float((volumes or {}).get(a, 1_000.0 * (k + 1))))
        df = pd.DataFrame({"timestamp": times, "open": close, "high": close * 1.001,
                           "low": close * 0.999, "close": close, "volume": vol / close,
                           "quote_volume": vol, "source_candles": 60, "is_complete": True})
        if drop and a in drop:
            df = df[~df["timestamp"].isin(drop[a])]
        frames[a] = df.reset_index(drop=True)
    return frames


def test_cap_weights_respects_cap_and_proportions():
    w = cap_weights(pd.Series({"A": 80.0, "B": 10.0, "C": 6.0, "D": 4.0}), 0.4)
    assert w.sum() == pytest.approx(1.0)
    assert w.max() <= 0.4 + 1e-12
    assert w["A"] == pytest.approx(0.4)
    # Uncapped assets keep their relative proportions (10 : 6 : 4).
    assert w["B"] / w["C"] == pytest.approx(10 / 6)
    assert w["C"] / w["D"] == pytest.approx(6 / 4)


def test_cap_weights_cascading_and_fallbacks():
    w = cap_weights(pd.Series({"A": 50.0, "B": 45.0, "C": 3.0, "D": 2.0}), 0.3)
    assert w.max() <= 0.3 + 1e-12 and w.sum() == pytest.approx(1.0)
    assert cap_weights(pd.Series({"A": 1.0, "B": 9.0}), 0.4).tolist() == [0.5, 0.5]  # infeasible
    assert cap_weights(pd.Series({"A": 0.0, "B": 0.0}), 0.6).tolist() == [0.5, 0.5]


def test_rebalance_dates_quarterly_with_min_history():
    d = rebalance_dates(pd.Timestamp("2020-08-11", tz="UTC"),
                        pd.Timestamp("2021-08-01", tz="UTC"), 3, pd.Timedelta(days=30))
    assert [x.strftime("%Y-%m-%d") for x in d] == [
        "2020-10-01", "2021-01-01", "2021-04-01", "2021-07-01"]


def test_index_levels_weights_and_continuity():
    panel = panel_from_frames(hourly_frames(24 * 75, volumes={"BTC": 9e6, "ETH": 3e6,
                                                              "SOL": 1e6}), "1h")
    idx = compute_market_index(panel, CFG)
    # Monthly rebalances once 10 days of history exist: Feb 1, Mar 1.
    assert [d.strftime("%m-%d") for d in idx.rebalances] == ["02-01", "03-01"]
    first = idx.rebalances[0]
    assert idx.level.loc[: first - 2 * H].isna().all()           # no index before first rebalance
    assert idx.level.loc[first - H:].iloc[1] == pytest.approx(CFG.base_level, rel=0.05)
    # Volume weights 9:3:1 capped at 0.5 -> BTC 0.5, ETH/SOL share 0.5 pro rata 3:1.
    tw = idx.target_weights.loc[first]
    assert tw["BTC"] == pytest.approx(0.5)
    assert tw["ETH"] == pytest.approx(0.375) and tw["SOL"] == pytest.approx(0.125)
    # Effective weights sum to 1 and drift between rebalances.
    live = idx.weights.dropna()
    np.testing.assert_allclose(live.sum(axis=1), 1.0)
    # Continuity: level just after the second rebalance equals the level implied by old holdings.
    second = idx.rebalances[1]
    before, after = idx.level.loc[second - H], idx.level.loc[second]
    rets = panel["close"].loc[second] / panel["close"].loc[second - H] - 1
    expected = before * (1 + (idx.target_weights.loc[second] * rets).sum())
    assert after == pytest.approx(expected, rel=1e-9)
    assert idx.divisor.loc[second] != idx.divisor.loc[second - H]


def test_index_level_is_price_scale_invariant():
    frames = hourly_frames(24 * 60)
    scaled = {a: f.copy() for a, f in frames.items()}
    for col in ("open", "high", "low", "close"):
        scaled["ETH"][col] *= 1000.0
    a = compute_market_index(panel_from_frames(frames, "1h"), CFG).level
    b = compute_market_index(panel_from_frames(scaled, "1h"), CFG).level
    pd.testing.assert_series_equal(a, b, rtol=1e-9)


def test_index_is_point_in_time():
    """Truncating data at time t must not change any index value at or before t."""
    full_frames = hourly_frames(24 * 70)
    full = compute_market_index(panel_from_frames(full_frames, "1h"), CFG)
    cut = pd.Timestamp("2024-03-05 13:00", tz="UTC")
    truncated = {a: f[f["timestamp"] < cut] for a, f in full_frames.items()}
    part = compute_market_index(panel_from_frames(truncated, "1h"), CFG)
    common = part.level.index
    pd.testing.assert_series_equal(part.level, full.level.loc[common])
    pd.testing.assert_frame_equal(part.weights, full.weights.loc[common])


def test_future_volume_does_not_change_current_weights():
    frames = hourly_frames(24 * 70)
    spiked = {a: f.copy() for a, f in frames.items()}
    # BTC has the smallest default volume; spike it only AFTER the Feb 1 rebalance instant.
    late = spiked["BTC"]["timestamp"] >= pd.Timestamp("2024-02-01", tz="UTC")
    spiked["BTC"].loc[late, "quote_volume"] *= 50
    a = compute_market_index(panel_from_frames(frames, "1h"), CFG)
    b = compute_market_index(panel_from_frames(spiked, "1h"), CFG)
    feb = pd.Timestamp("2024-02-01", tz="UTC")
    pd.testing.assert_series_equal(a.target_weights.loc[feb], b.target_weights.loc[feb])
    assert not a.target_weights.iloc[-1].equals(b.target_weights.iloc[-1])  # March reacts


def test_missing_bar_gives_nan_level_not_fill():
    gap = [pd.Timestamp("2024-02-10 05:00", tz="UTC")]
    idx = compute_market_index(panel_from_frames(hourly_frames(24 * 60, drop={"ETH": gap}),
                                                 "1h"), CFG)
    assert np.isnan(idx.level.loc[gap[0]])
    assert idx.level.loc[gap[0] + H] == idx.level.loc[gap[0] + H]  # resumes afterwards


def test_late_listing_joins_at_next_eligible_rebalance():
    # SOL lists on Feb 22: only ~7 days of history by the Mar 1 rebalance (< 10 required).
    late = pd.date_range(START, START + pd.Timedelta(days=43), freq="1h").as_unit("ms")
    idx = compute_market_index(panel_from_frames(hourly_frames(24 * 75, drop={"SOL": late}),
                                                 "1h"), CFG)
    tw = idx.target_weights
    assert tw.loc["2024-02-01", "SOL"] == 0.0           # not listed yet
    assert tw.loc["2024-03-01", "SOL"] == 0.0           # listed but < 10 days history
    assert (idx.weights.dropna()["SOL"] == 0).all()
