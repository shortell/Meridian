import numpy as np
import pandas as pd
import pytest

from meridian.features.scaling import CrossSectionalRank, ModelTypeScaler, RollingZScore


def long_table(n_times=300, assets=("BTC", "ETH", "SOL"), seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = pd.date_range("2024-01-01", periods=n_times, freq="1h", tz="UTC")
    rows = []
    for k, a in enumerate(assets):
        x = rng.standard_t(3, n_times) * (k + 1) + k   # fat tails, different scales
        y = np.cumsum(rng.normal(0, 1, n_times))       # drifting level
        rows.append(pd.DataFrame({"time": times, "asset": a, "x": x, "y": y}))
    return pd.concat(rows).sort_values(["time", "asset"]).reset_index(drop=True)


def test_model_type_scaler_uses_training_statistics_only():
    df = long_table()
    train, test = df.iloc[:600], df.iloc[600:].copy()
    scaler = ModelTypeScaler().fit(train)
    t = scaler.transform(train)
    assert t["x"].mean() == pytest.approx(0, abs=1e-9)
    assert t["x"].std() == pytest.approx(1, rel=1e-6)
    lo, hi = train["x"].quantile([0.01, 0.99])
    assert t["x"].max() == pytest.approx((hi - scaler.params_["mean"]["x"])
                                         / scaler.params_["std"]["x"])
    # Changing test data never changes the fitted parameters.
    test["x"] *= 1000
    before = {k: v.copy() for k, v in scaler.params_.items()}
    scaler.transform(test)
    for k in before:
        pd.testing.assert_series_equal(before[k], scaler.params_[k])
    # Extreme test values are clipped at the training bounds.
    assert scaler.transform(test)["x"].abs().max() <= max(abs(t["x"].min()), t["x"].max()) + 1e-9


def test_passthrough_mode_is_identity():
    df = long_table()
    out = ModelTypeScaler(mode="passthrough").fit(df).transform(df)
    pd.testing.assert_frame_equal(out, df)


def test_rolling_zscore_is_point_in_time():
    df = long_table()
    z = RollingZScore(window=48).transform(df)
    cut = df["time"].iloc[400]
    z_cut = RollingZScore(window=48).transform(df[df["time"] <= cut])
    pd.testing.assert_frame_equal(z[z["time"] <= cut].reset_index(drop=True), z_cut)
    first = z.groupby("asset").head(47)
    assert first[["x", "y"]].isna().all().all()            # warm-up rows are NaN


def test_cross_sectional_rank_bounds_and_order():
    df = long_table()
    r = CrossSectionalRank().transform(df)
    assert r[["x", "y"]].min().min() == -1 and r[["x", "y"]].max().max() == 1
    t0 = df[df["time"] == df["time"].iloc[0]].set_index("asset")["x"]
    r0 = r[r["time"] == df["time"].iloc[0]].set_index("asset")["x"]
    assert r0.idxmax() == t0.idxmax() and r0.idxmin() == t0.idxmin()


def test_cross_sectional_rank_handles_missing_assets():
    df = long_table(n_times=5)
    df.loc[(df["asset"] != "BTC") & (df["time"] == df["time"].iloc[0]), "x"] = np.nan
    r = CrossSectionalRank().transform(df)
    first = r[r["time"] == df["time"].iloc[0]].set_index("asset")["x"]
    assert first["BTC"] == 0.0 and first.drop("BTC").isna().all()
