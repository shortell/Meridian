"""Forecast models: forecasters, walk-forward, selection, training and bundles."""

import numpy as np
import pandas as pd
import pytest

from meridian.config import IngestionConfig, ModelsConfig, PathsConfig, Settings
from meridian.features.minute import FEATURE_NAMES
from meridian.models.forecasters import (
    LGBMForecaster,
    RidgeForecaster,
    ZeroForecaster,
    calibration_slope,
)
from meridian.models.run import load_bundle, select, train_final
from meridian.models.walkforward import evaluate_horizon, folds, horizon_rows, on_grid

ASSETS = ["BTC", "ETH", "SOL", "BNB", "XRP"]
RNG = np.random.default_rng(7)


def synthetic_dataset(days=40, signal=0.0, every="15min", rng=None) -> pd.DataFrame:
    """Dataset-shaped frame: features are noise; the 1h target can carry a planted signal
    from ``ret_4h`` (so a working pipeline must find it, and a noise target must not)."""
    rng = rng or RNG
    times = pd.date_range("2024-01-01", periods=days * 96, freq=every, tz="UTC", name="time")
    n = len(times) * len(ASSETS)
    df = pd.DataFrame({"time": times.repeat(len(ASSETS)),
                       "asset": np.tile(ASSETS, len(times))})
    for f in FEATURE_NAMES:
        df[f] = rng.normal(size=n).astype("float32")
    df["vol_24h"] = np.float32(0.001)
    z = signal * df["ret_4h"] + rng.normal(size=n)
    df["fwd_ret_1h_voladj"] = z
    df["fwd_ret_1h"] = z * 0.001 * np.sqrt(60)
    df["fwd_rv_1h_ratio"] = 0.5 * df["vol_1h"] + rng.normal(scale=0.3, size=n)
    return df


def settings(tmp_path, **models) -> Settings:
    cfg = {"horizons": ["1h"], "train_every": {"1h": "15m"}, "test_period": "5d",
           "walk_forward_start": "2024-01-21", **models}
    return Settings(ingestion=IngestionConfig(assets=ASSETS),
                    paths=PathsConfig(data_root=tmp_path),
                    features={"holdout_start": "2024-02-10"}, models=ModelsConfig(**cfg))


# ------------------------------------------------------------------ forecasters
def test_calibration_slope():
    p = np.array([1.0, -1.0, 2.0, -2.0])
    assert calibration_slope(p, 0.25 * p) == pytest.approx(0.25)
    assert calibration_slope(p, -p) == 0.0                     # anti-signal: no scaling up
    assert calibration_slope(p, 3 * p) == 1.0                  # never inflates
    assert calibration_slope(np.zeros(3), np.ones(3)) == 0.0


def test_ridge_preprocessing_is_fit_on_training_data_only():
    X = pd.DataFrame({"a": np.r_[np.arange(100.0), np.nan], "b": RNG.normal(size=101)})
    y = pd.Series(2 * X["a"].fillna(50) / 100)
    m = RidgeForecaster(alpha=1e-6).fit(X, y)
    assert m.lo_[0] == pytest.approx(np.nanquantile(X["a"], 0.01))
    extreme = pd.DataFrame({"a": [1e9], "b": [0.0]})            # clipped to the training max
    capped = pd.DataFrame({"a": [m.hi_[0]], "b": [0.0]})
    assert m.predict(extreme)[0] == pytest.approx(m.predict(capped)[0])
    assert np.isfinite(m.predict(pd.DataFrame({"a": [np.nan], "b": [np.nan]}))[0])
    assert ZeroForecaster().fit(X, y).predict(X).tolist() == [0.0] * 101


def test_lgbm_finds_a_planted_signal_and_shrinks_noise():
    df = synthetic_dataset(days=20, signal=0.5)
    times = df["time"]
    m = LGBMForecaster(params={"min_child_samples": 50}, gap=pd.Timedelta(hours=1)).fit(
        df[FEATURE_NAMES], df["fwd_ret_1h_voladj"], times=times)
    test = synthetic_dataset(days=5, signal=0.5)
    ic = np.corrcoef(m.predict(test[FEATURE_NAMES]), test["fwd_ret_1h_voladj"])[0, 1]
    assert ic > 0.3 and 0 < m.scale_ <= 1
    noise = LGBMForecaster(params={"min_child_samples": 50}, gap=pd.Timedelta(hours=1)).fit(
        df[FEATURE_NAMES], pd.Series(RNG.normal(size=len(df))), times=times)
    # Predictions from noise are tiny next to real moves (target std is 1).
    assert np.std(noise.predict(test[FEATURE_NAMES])) < 0.05
    assert abs(np.mean(noise.predict(test[FEATURE_NAMES]))) < 0.05     # no constant drift


# ----------------------------------------------------------------- walk-forward
def test_folds_stop_at_the_holdout(tmp_path):
    f = folds(settings(tmp_path))
    assert f[0].test_start == pd.Timestamp("2024-01-21", tz="UTC")
    assert f[-1].test_end == pd.Timestamp("2024-02-10", tz="UTC") and len(f) == 4


def test_grid_and_horizon_rows(tmp_path):
    t = pd.Series(pd.date_range("2024-01-01", periods=8, freq="5min", tz="UTC"))
    assert on_grid(t, "15m").tolist() == [True, False, False, True, False, False, True, False]
    df = synthetic_dataset(days=2)
    df.loc[df.index[:5], "fwd_ret_1h_voladj"] = np.nan
    rows = horizon_rows(df, "1h", settings(tmp_path))
    assert rows["fwd_ret_1h_voladj"].notna().all() and len(rows) == len(df) - 5


def test_walk_forward_detects_signal_and_respects_the_purge(tmp_path, monkeypatch):
    s = settings(tmp_path)
    df = synthetic_dataset(signal=0.3)
    seen = []
    real_fit = RidgeForecaster.fit

    def spy(self, X, y):
        seen.append(len(X))
        return real_fit(self, X, y)
    monkeypatch.setattr(RidgeForecaster, "fit", spy)
    r = evaluate_horizon(df, "1h", s)
    pred = r.predictions
    for k, fold in enumerate(folds(s)):
        part = pred[pred["fold"] == k]
        assert part["time"].between(fold.test_start, fold.test_end, inclusive="left").all()
        # Training rows: target known before the test period (time + 1h <= test start).
        expected = ((df["time"] + pd.Timedelta(hours=1) <= fold.test_start)
                    & on_grid(df["time"], "15m")).sum()
        assert seen[k] == expected
    assert r.returns["lgbm"]["ic"] > 0.15 and r.returns["ridge"]["ic"] > 0.15
    assert r.volatility["vol_corr"] > 0.5
    sel = select({"1h": {"returns": r.returns}})
    assert sel["1h"]["skill"]


def test_noise_is_not_called_skill(tmp_path):
    # Own seed: with the shared generator the data depended on which tests ran first, and
    # one order drew a 1-in-1,000 noise sample (daily t 4.2 over only 20 test days).
    data = synthetic_dataset(signal=0.0, rng=np.random.default_rng(11))
    r = evaluate_horizon(data, "1h", settings(tmp_path))
    sel = select({"1h": {"returns": r.returns}})
    assert abs(r.returns["lgbm"]["ic"]) < 0.05
    assert not sel["1h"]["skill"] or sel["1h"]["ic_t"] < 4


# ---------------------------------------------------------------- final models
def test_train_final_and_load_bundle(tmp_path, monkeypatch):
    s = settings(tmp_path)
    df = synthetic_dataset(signal=0.3)
    import meridian.models.run as run
    monkeypatch.setattr(run, "load_dataset", lambda settings, horizons=None: df)
    evaluation = tmp_path / "models" / "evaluations" / "x"
    evaluation.mkdir(parents=True)
    (evaluation / "evaluation.json").write_text(
        '{"selection": {"1h": {"model": "ensemble", "skill": true}}}')
    out = train_final(s, evaluation)
    bundle = load_bundle(s)
    assert bundle.version == out.name and set(bundle.models) == {"1h"}
    m = bundle.models["1h"]
    assert m.kind == "ensemble" and len(m.returns) == 2 and m.skill
    z = m.predict_z(df[FEATURE_NAMES].head(3))
    assert z.shape == (3,) and np.isfinite(z).all()
    assert (tmp_path / "models" / "current.txt").read_text() == out.name


def test_selection_prefers_consistent_skill_over_a_larger_mean():
    """Review-log entry 43: a model that forecast nothing in 3 of 7 periods loses to one
    that is smaller but positive in all of them."""
    def m(folds, t_daily):
        f = np.array(folds)
        return {"ic_folds": folds, "ic_t": f.mean() / f.std(ddof=1) * np.sqrt(len(f)),
                "ic_t_daily": t_daily}
    res = {"1h": {"returns": {"lgbm": m([0.12, 0.09, 0.0, 0.0, 0.08, 0.0, 0.0], 2.4),
                              "ensemble": m([0.03, 0.04, 0.02, 0.03, 0.05, 0.02, 0.03], 3.1),
                              "ridge": m([0.01, 0.02, -0.01, 0.0, 0.02, 0.01, 0.0], 1.2)}}}
    sel = select(res)["1h"]
    assert sel["model"] == "ensemble" and sel["skill"] and sel["positive_folds"] == "7/7"
    assert sel["ic_t"] == 3.1
    del res["1h"]["returns"]["lgbm"]["ic_t_daily"]        # old evaluations: per-period t
    assert select(res)["1h"]["model"] == "ensemble"


def test_daily_t_counts_silent_days_as_zero():
    from meridian.models.walkforward import daily_t

    rng = np.random.default_rng(5)
    times = pd.date_range("2024-01-01", periods=200 * 24, freq="1h", tz="UTC")
    real = rng.normal(size=len(times))
    pred = pd.DataFrame({"time": times, "real": real,
                         "pred": real + rng.normal(scale=3, size=len(times))})
    silent = pred.copy()
    silent.loc[silent["time"] >= "2024-04-01", "pred"] = 0.0      # forecasts nothing later
    assert daily_t(silent, "1h") < 0.8 * daily_t(pred, "1h")
    assert daily_t(silent, "1h") > 2
