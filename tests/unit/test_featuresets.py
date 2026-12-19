"""Adopted research families in the models (research Stage 6): feature lists, training,
bundles, conformal band width and live computation."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from meridian.features.families import FAMILIES, compute_family
from meridian.features.minute import FEATURE_NAMES, build_panel, compute_features
from meridian.models import featuresets as fs
from meridian.models.forecasters import LGBMForecaster, RidgeForecaster
from meridian.models.run import Bundle, HorizonModel, band_scale, load_bundle, train_final
from meridian.models.walkforward import evaluate_horizon
from meridian.predict.live import forecast_record
from tests.unit.test_features import synthetic_minutes
from tests.unit.test_models import ASSETS, synthetic_dataset
from tests.unit.test_models import settings as model_settings
from tests.unit.test_predict import make

LEADLAG = FAMILIES["leadlag"].names


def test_feature_lists_follow_config(tmp_path):
    s = model_settings(tmp_path, return_families=["fragility"],
                       return_families_by_horizon={"1h": ["memory"]},
                       volatility_families=["leadlag", "ranges"])
    assert fs.return_features(s, "1h") == (FEATURE_NAMES + FAMILIES["fragility"].names
                                           + FAMILIES["memory"].names)
    assert fs.return_features(s, "24h") == FEATURE_NAMES + FAMILIES["fragility"].names
    assert fs.volatility_features(s, "1h") == (FEATURE_NAMES + LEADLAG
                                               + FAMILIES["ranges"].names)
    assert fs.all_families(s, ["1h"]) == ["fragility", "memory", "leadlag", "ranges"]
    with pytest.raises(KeyError):
        fs.return_families(model_settings(tmp_path, return_families=["nope"]), "1h")


def test_feature_lookback_is_the_longest_window():
    lb = fs.feature_lookback
    assert lb("ret_5m") == pd.Timedelta(minutes=5)
    assert lb("ret_1m") == pd.Timedelta(minutes=1)          # minutes, not months
    assert lb("rel_volume_15m_24h") == pd.Timedelta(hours=24)
    assert lb("range_1h") == pd.Timedelta(hours=24)         # divided by 24h volatility
    assert lb("tod_sin") == pd.Timedelta(0)
    assert lb(FAMILIES["memory"].names[0]) == pd.Timedelta(days=90)
    with pytest.raises(KeyError):
        lb("no_such_feature")
    assert all(lb(f) <= pd.Timedelta(days=7) for f in FEATURE_NAMES)


def test_lookback_caps_apply_per_horizon(tmp_path):
    s = model_settings(tmp_path, return_families_by_horizon={"4h": ["memory"]},
                       max_lookback={"5m": "1h", "4h": "7d"},
                       volatility_max_lookback={"5m": "4h"})
    short = fs.return_features(s, "5m")
    assert short and all(fs.feature_lookback(f) <= pd.Timedelta(hours=1) for f in short)
    assert "ret_1h" in short and "ret_4h" not in short and "tod_sin" in short
    assert "ret_4h" in fs.volatility_features(s, "5m")
    assert not set(FAMILIES["memory"].names) & set(fs.return_features(s, "4h"))
    assert fs.return_features(s, "1h") == FEATURE_NAMES                  # no cap set
    assert fs.cap_lookback(["ret_7d", "ret_1h"], None) == ["ret_7d", "ret_1h"]


def test_live_lookback_covers_the_longest_family(tmp_path):
    s = model_settings(tmp_path)
    assert fs.live_lookback(s, []) == pd.Timedelta(days=8)
    assert fs.live_lookback(s, ["leadlag"]) == pd.Timedelta(days=8)        # 24h + 1d < 8d
    assert fs.live_lookback(s, ["fragility"]) == pd.Timedelta(days=15)     # 14d + 1d


def test_live_family_features_are_point_in_time():
    minutes = synthetic_minutes(days=3, start="2024-03-01")
    t = pd.Timestamp("2024-03-03 12:00", tz="UTC")
    full = build_panel(minutes)
    cut = build_panel({a: df[df["timestamp"] + pd.Timedelta(minutes=1) <= t]
                       for a, df in minutes.items()})
    live = fs.live_family_features(cut, ["leadlag"], t)
    ref = compute_family(FAMILIES["leadlag"], full, pd.DatetimeIndex([t]))
    assert list(live.columns) == LEADLAG and list(live.index) == ASSETS
    for name in LEADLAG:
        np.testing.assert_allclose(live[name].to_numpy(),
                                   ref[name].iloc[0].reindex(ASSETS).to_numpy(), rtol=1e-9)
    assert live.notna().all().all()


def test_band_scale_is_the_68pct_quantile_of_normalized_errors():
    rng = np.random.default_rng(0)
    n = 20_000
    sigma = np.exp(rng.normal(0, 0.3, n))
    pred = pd.DataFrame({
        "time": pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC"),
        "vol_24h": 0.001, "pred_ridge": 0.0, "pred_vol": np.log(sigma)})
    pred["fwd_ret_1h"] = 2.0 * sigma * rng.normal(size=n) * 0.001 * np.sqrt(60)
    assert band_scale(pred, "1h", "ridge") == pytest.approx(2.0, rel=0.05)    # bands 2x wide
    assert band_scale(pred.head(100), "1h", "ridge") == 1.0                   # too little data


def test_old_bundles_load_with_base_features():
    m = HorizonModel("1h", "ridge", [], None, False)
    state = {k: v for k, v in m.__dict__.items()
             if k not in ("features", "vol_features", "band_scale")}
    old = HorizonModel.__new__(HorizonModel)
    old.__setstate__(state)
    assert old.features == FEATURE_NAMES and old.band_scale == 1.0
    assert pickle.loads(pickle.dumps(m)).features == FEATURE_NAMES


def test_train_final_uses_the_evaluations_families(tmp_path, monkeypatch):
    s = model_settings(tmp_path)                    # config lists no families at all
    df = synthetic_dataset(signal=0.3)
    rng = np.random.default_rng(1)
    for name in LEADLAG:
        df[name] = rng.normal(size=len(df)).astype("float32")
    import meridian.models.run as run
    monkeypatch.setattr(run, "load_dataset", lambda settings, horizons=None: df)
    calls = []

    def attach(frame, settings, families, panel=None):
        calls.append(list(families))
        return frame
    monkeypatch.setattr(run, "attach_families", attach)
    evaluation = tmp_path / "models" / "evaluations" / "x"
    evaluation.mkdir(parents=True)
    r = evaluate_horizon(df, "1h", s, vol_features=FEATURE_NAMES + LEADLAG)
    r.predictions.to_parquet(evaluation / "predictions_1h.parquet")
    (evaluation / "evaluation.json").write_text(
        '{"selection": {"1h": {"model": "ridge", "skill": true}},'
        ' "families": {"1h": {"returns": [], "volatility": ["leadlag"]}}}')
    train_final(s, evaluation)
    bundle = load_bundle(s)
    m = bundle.models["1h"]
    assert calls == [["leadlag"]]
    assert m.features == FEATURE_NAMES and m.vol_features == FEATURE_NAMES + LEADLAG
    assert bundle.features == FEATURE_NAMES + LEADLAG
    assert bundle.manifest["families"] == ["leadlag"]
    assert 0.3 < m.band_scale < 3
    X = df[bundle.features].head(3).astype("float64")
    assert np.isfinite(m.predict_z(X)).all() and np.isfinite(m.predict_log_vol(X)).all()


def test_train_final_uses_the_evaluations_exact_features(tmp_path, monkeypatch):
    s = model_settings(tmp_path)                    # config sets no cap
    df = synthetic_dataset(signal=0.3)
    import meridian.models.run as run
    monkeypatch.setattr(run, "load_dataset", lambda settings, horizons=None: df)
    monkeypatch.setattr(run, "attach_families", lambda frame, *a, **k: frame)
    capped = fs.cap_lookback(FEATURE_NAMES, "1h")
    evaluation = tmp_path / "models" / "evaluations" / "y"
    evaluation.mkdir(parents=True)
    (evaluation / "evaluation.json").write_text(json.dumps({
        "selection": {"1h": {"model": "ridge", "skill": True}},
        "families": {"1h": {"returns": ["memory"], "volatility": []}},   # capped away
        "features": {"1h": {"returns": capped, "volatility": FEATURE_NAMES}}}))
    train_final(s, evaluation)
    bundle = load_bundle(s)
    m = bundle.models["1h"]
    assert m.features == capped and m.vol_features == FEATURE_NAMES
    assert bundle.manifest["families"] == []        # live need not compute memory
    X = df[FEATURE_NAMES].head(3).astype("float64")
    assert np.isfinite(m.predict_z(X)).all()


def test_live_predictor_feeds_family_features_and_scales_the_band(tmp_path):
    minutes = synthetic_minutes(days=9, start="2024-03-01")
    times = pd.date_range("2024-03-08 01:00", "2024-03-09 00:00", freq="10min", tz="UTC",
                          name="time")
    panel = build_panel(minutes)
    f = compute_features(panel, times).set_index(["time", "asset"])
    fam = {k: v.stack() for k, v in compute_family(FAMILIES["leadlag"], panel, times).items()}
    f = f.join(pd.DataFrame(fam).rename_axis(["time", "asset"])).reset_index()
    rng = np.random.default_rng(3)
    vf = FEATURE_NAMES + LEADLAG
    ridge = RidgeForecaster().fit(f[FEATURE_NAMES], pd.Series(rng.normal(size=len(f))))
    vol = LGBMForecaster(params={"n_estimators": 20, "min_child_samples": 20},
                         objective="l2", valid_share=0).fit(
        f[vf], pd.Series(f["idio_ret_1h"].fillna(0) * 50 + rng.normal(scale=0.1, size=len(f))))
    model = HorizonModel("1h", "ridge", [ridge], vol, True, list(FEATURE_NAMES), vf, 1.5)
    bundle = Bundle("fam", vf, {"1h": model}, {"selection": {}, "families": ["leadlag"]})
    p, _, _ = make(tmp_path, minutes, bundle)
    p.poll()
    t = p.due()
    records = p.predict(t)
    got = next(r for r in records if r["asset"] == "ETH")["horizons"][0]
    truncated = {a: df[df["timestamp"] + pd.Timedelta(minutes=1) <= t]
                 for a, df in minutes.items()}
    cut = build_panel(truncated)
    feats = compute_features(cut, pd.DatetimeIndex([t], name="time")).set_index("asset")
    feats = feats.join(fs.live_family_features(cut, ["leadlag"], t))
    want = forecast_record(bundle, t, "ETH", feats.loc["ETH"],
                           float(truncated["ETH"]["close"].iloc[-1]))["horizons"][0]
    assert got["sigma"] == pytest.approx(want["sigma"], rel=1e-6)
    assert got["sigma"] == pytest.approx(1.5 * got["sigma_model"])
    assert p.keep == pd.Timedelta(days=8)
