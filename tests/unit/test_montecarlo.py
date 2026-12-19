"""1-minute path model and Monte Carlo paths (review-log entry 68)."""

import numpy as np
import pandas as pd
import pytest

from meridian.models import montecarlo as mc

RNG = np.random.default_rng(0)


def minute_series(n: int = 3000, start: str = "2024-03-01 00:01", rho: float = 0.0,
                  seed: int = 1) -> pd.Series:
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 0.001, n)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = rho * r[i - 1] + e[i]
    return pd.Series(r, index=pd.date_range(start, periods=n, freq="min", tz="UTC"))


@pytest.mark.parametrize("n", [15, 60, 240])
def test_window_and_series_features_agree(n):
    r = minute_series()
    f = mc.series_features(r, n)
    t = 2500
    W = r.to_numpy()[t - n + 1:t + 1][None, :]
    ts = r.index[t]
    X, sig = mc.window_features(W, ts.hour * 60 + ts.minute)
    assert list(X.columns) == mc.feature_names(n)
    np.testing.assert_allclose(X.iloc[0].to_numpy(), f.loc[ts, mc.feature_names(n)].to_numpy(
        dtype="float64"), rtol=1e-9)
    assert sig[0] == pytest.approx(f.loc[ts, "sig"])


def test_features_are_point_in_time_and_scale_free():
    r = minute_series()
    full = mc.series_features(r, 60)
    cut = mc.series_features(r.iloc[:2001], 60)
    cols = mc.feature_names(60) + ["sig"]
    pd.testing.assert_frame_equal(full.loc[r.index[1500:2001], cols],
                                  cut.loc[r.index[1500:2001], cols])
    prices = pd.DataFrame({"A": 100 * np.exp(r.cumsum())})
    a = mc.training_rows(prices, 60)
    b = mc.training_rows(prices * 1000, 60)
    np.testing.assert_allclose(a[mc.feature_names(60)].to_numpy(),
                               b[mc.feature_names(60)].to_numpy(), rtol=1e-6)
    assert (a["time"].dt.minute % 5 == 0).all()
    assert np.isfinite(a[mc.feature_names(60) + ["z_next"]].to_numpy()).all()


def test_gaps_give_no_training_rows():
    r = minute_series()
    r.iloc[1000] = np.nan
    f = mc.series_features(r, 60).dropna()
    hit = (f.index >= r.index[1000]) & (f.index < r.index[1060])
    assert not hit.any()


class Half:
    """A model forecasting z_next = 0.5 * lag_1: an AR(1) in returns."""

    def predict(self, X):
        return 0.5 * X["lag_1"].to_numpy()


def test_recursion_feeds_predictions_back():
    W0 = RNG.normal(0, 0.001, (1, 30))
    paths = mc.simulate_returns(Half(), W0, np.array([600]), 5, 3, RNG,
                                residuals=np.zeros(10))
    assert paths.shape == (1, 3, 6) and (paths[:, :, 0] == 0).all()
    steps = np.diff(paths[0, 0])
    np.testing.assert_allclose(steps, W0[0, -1] * 0.5 ** np.arange(1, 6), rtol=1e-9)
    assert np.allclose(paths[0, 0], paths[0, 2])        # no noise: every path identical


def test_step_noise_has_the_windows_volatility():
    W0 = RNG.normal(0, 0.002, (1, 60))
    sig = np.sqrt(np.mean(W0 ** 2))
    paths = mc.simulate_returns(Half(), W0, np.array([0]), 1, 20_000, RNG,
                                residuals=RNG.normal(size=50_000), use_model=False)
    first = paths[0, :, 1]
    assert first.mean() == pytest.approx(0, abs=4 * sig / np.sqrt(20_000))
    assert first.std() == pytest.approx(sig, rel=0.03)


def test_window_noise_varies_history_but_keeps_the_start():
    W0 = np.full((1, 30), 0.001)

    class Echo:
        def predict(self, X):
            return X["lag_1"].to_numpy()
    paths = mc.simulate_returns(Echo(), W0, np.array([0]), 1, 500, RNG,
                                residuals=np.zeros(5), window_noise_sd=0.0005)
    first = paths[0, :, 1]
    assert first.std() > 0                     # histories differ, so forecasts differ
    assert (paths[0, :, 0] == 0).all()


def test_roll_noise_recovers_bid_ask_bounce():
    rng = np.random.default_rng(4)
    true = np.cumsum(rng.normal(0, 0.001, 200_000))
    observed = true + rng.normal(0, 0.0005, len(true))
    r = pd.Series(np.diff(observed))
    assert mc.roll_noise_sd(r) == pytest.approx(0.0005, rel=0.1)
    assert mc.roll_noise_sd(pd.Series(rng.normal(size=5000)).cumsum().diff()) < 0.2


def test_crps():
    y = np.array([0.0, 1.0])
    exact = np.zeros((2, 100)) + y[:, None]
    assert np.allclose(mc.crps(exact, y), 0)
    wide = np.random.default_rng(2).normal(size=(1, 20_000))
    # CRPS of N(0,1) at y = 0 is (sqrt(2) - 1) / sqrt(pi) ~ 0.2337
    assert mc.crps(wide, np.array([0.0]))[0] == pytest.approx(0.2337, abs=0.01)


def test_fit_learns_autocorrelation_and_simulate_starts_at_the_price(tmp_path):
    r = minute_series(n=60_000, rho=-0.2, seed=3)
    closes = pd.DataFrame({"A": 100 * np.exp(r.cumsum())})
    rows = mc.training_rows(closes, 30, "1min")
    f, res = mc.fit(rows, 30, "ridge")
    assert f.importance()["lag_1"] < 0
    assert abs(res.mean()) < 0.05 and 0.8 < res.std() < 1.2
    model = mc.PathModel("v", 30, "ridge", f, res)
    paths = model.simulate(closes["A"].to_numpy()[-31:], closes.index[-1], "A", 60, 100,
                           seed=7)
    assert paths.shape == (100, 61) and np.allclose(paths[:, 0], closes["A"].iloc[-1])
    again = model.simulate(closes["A"].to_numpy()[-31:], closes.index[-1], "A", 60, 100,
                           seed=7)
    assert np.array_equal(paths, again)
    with pytest.raises(ValueError):
        model.simulate(closes["A"].to_numpy()[-10:], closes.index[-1], "A", 5, 2)


def test_a_flat_quarter_hour_gives_a_finite_vr15():
    rng = np.random.default_rng(3)
    r = rng.normal(0, 1e-3, 60)
    r[-15:] = 0.0                                  # price unchanged for the last 15 minutes
    X, _ = mc.window_features(r[None, :], 600)
    assert X["vr15"].iloc[0] == mc.VR_FLOOR
    s = mc.series_features(pd.Series(r, index=pd.date_range("2024-01-01", periods=60,
                                                             freq="min")), 60)
    assert s["vr15"].iloc[-1] == mc.VR_FLOOR


# ------------------------------------------------------------- longer step sizes
def test_bar_rows_match_window_features_on_right_aligned_bars():
    r = minute_series(n=20_000, seed=5)
    closes = pd.DataFrame({"A": 100 * np.exp(r.cumsum())})
    step, n = 60, 12
    rows = mc.training_rows(closes, n, "15min", step)
    assert set(rows["time"].dt.minute.unique()) == {0, 15, 30, 45}   # every alignment
    names = mc.feature_names(n, step)
    assert names[-2:] == ["dow_sin", "dow_cos"]
    row = rows.iloc[len(rows) // 2]
    t = row["time"]
    bar_closes = closes["A"].reindex(pd.date_range(end=t, periods=n + 1, freq="60min"))
    X, sig = mc.window_features(np.diff(np.log(bar_closes.to_numpy()))[None, :],
                                mc.epoch_minute(t), step)
    np.testing.assert_allclose(X.iloc[0][names].to_numpy(dtype="float64"),
                               row[names].to_numpy(dtype="float64"), rtol=1e-9)
    nxt = closes["A"].loc[t + pd.Timedelta(minutes=step)]
    assert row["r_next"] == pytest.approx(np.log(nxt / closes["A"].loc[t]))


def test_day_of_week_follows_the_calendar():
    monday = pd.Timestamp("2024-03-04 12:00", tz="UTC")
    s, c = mc._dow(np.array([mc.epoch_minute(monday)]))
    assert s[0] == pytest.approx(0) and c[0] == pytest.approx(1)
    s, _ = mc._dow(np.array([mc.epoch_minute(monday + pd.Timedelta(days=2))]))
    assert s[0] == pytest.approx(np.sin(2 * np.pi * 2 / 7))


def test_simulation_clock_advances_by_the_step():
    seen = []

    class Spy:
        def predict(self, X):
            seen.append(X[["tod_sin", "tod_cos", "dow_sin"]].iloc[0].to_numpy())
            return np.zeros(len(X))
    start = mc.epoch_minute(pd.Timestamp("2024-03-04 00:00", tz="UTC"))     # a Monday
    mc.simulate_returns(Spy(), RNG.normal(0, 0.01, (1, 20)), np.array([start]), 3, 2, RNG,
                        residuals=np.zeros(4), step=240)
    hours = [np.degrees(np.arctan2(s, c)) % 360 / 15 for s, c, _ in seen]
    np.testing.assert_allclose(hours, [0, 4, 8], atol=1e-6)


def test_aligned_bars_close_at_the_last_minute():
    from meridian.predict.live import aligned_bars

    t = pd.date_range("2024-01-01 00:00", periods=125, freq="min", tz="UTC")
    df = pd.DataFrame({"timestamp": t, "open": np.arange(125.0), "high": np.arange(125.0) + 1,
                       "low": np.arange(125.0) - 1, "close": np.arange(125.0) + 0.5})
    t_end = t[-1] + pd.Timedelta(minutes=1)                 # 02:05
    bars = aligned_bars(df, t_end, 60, 10)
    assert len(bars) == 2                     # 2 full hours; the 5-minute stub is left out
    last = bars[-1]
    assert last["t"] == int((t_end - pd.Timedelta(hours=1)).timestamp())
    assert (last["o"], last["c"]) == (65.0, 124.5) and last["h"] == 125 and last["l"] == 64
    assert bars[0]["t"] == last["t"] - 3600


def test_path_model_simulates_with_its_step_and_skill_flag():
    r = minute_series(n=30_000, rho=-0.2, seed=6)
    closes = pd.DataFrame({"A": 100 * np.exp(r.cumsum())})
    rows = mc.training_rows(closes, 12, "15min", 60)
    f, res = mc.fit(rows, 12, "ridge", step=60)
    model = mc.PathModel("v", 12, "ridge", f, res, step=60, label="1h", use_model=False)
    bars = closes["A"].iloc[::-60][::-1].to_numpy()[-13:]
    a = model.simulate(bars, closes.index[-1], "A", 10, 50, seed=1)
    flat = np.diff(np.log(a), axis=1)
    assert a.shape == (50, 11) and abs(flat.mean()) < 3 * flat.std() / np.sqrt(flat.size)


def test_volatility_ceiling_stops_shocks_feeding_on_themselves():
    W0 = np.tile([0.001, -0.001], 5)[None, :]          # 10 bars, volatility 0.001
    big = np.full(10, 5.0)                             # every shock is 5 sigma

    def run(cap):
        return mc.simulate_returns(Half(), W0, np.array([0]), 20, 2,
                                   np.random.default_rng(3), residuals=big,
                                   use_model=False, sig_cap=cap)[0, 0]
    free, capped = np.diff(run(0.0)), np.diff(run(3.0))
    assert free[-1] > 50 * free[0]                     # uncapped, the steps explode
    assert np.abs(capped).max() <= 3 * 0.001 * 5 + 1e-12
    assert capped[0] == pytest.approx(free[0])         # below the ceiling: unchanged
    same = mc.simulate_returns(Half(), W0, np.array([0]), 20, 2, np.random.default_rng(3),
                               residuals=big, use_model=False)[0, 0]
    np.testing.assert_array_equal(same, run(0.0))      # 0 means no ceiling
