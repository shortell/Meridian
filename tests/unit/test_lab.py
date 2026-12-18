"""Feature lab: scoring math, and the test itself (planted signal passes, noise fails)."""

import json

import numpy as np
import pandas as pd
import pytest

from meridian.features.families import FAMILIES, Family
from meridian.research import lab
from tests.unit.test_models import settings as model_settings
from tests.unit.test_models import synthetic_dataset


def test_newey_west_t():
    rng = np.random.default_rng(0)
    assert abs(lab.newey_west_t(rng.normal(size=4000), 5)) < 3
    assert lab.newey_west_t(rng.normal(0.2, 1, size=4000), 5) > 8
    # Overlapping (autocorrelated) noise: the plain t-stat overstates, Newey-West less so.
    x = np.convolve(rng.normal(size=4000), np.ones(20), mode="valid")
    plain = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    assert abs(lab.newey_west_t(x, 25)) < abs(plain) or abs(plain) < 1
    assert lab.nw_lags(1095, "3d") >= 4 and lab.nw_lags(1095, "15m") >= 2


def test_daily_ic():
    t = pd.date_range("2024-01-01", periods=96, freq="1h", tz="UTC")
    real = np.arange(96.0) % 7
    pred = pd.DataFrame({"time": t, "pred": real, "real": real})
    ic = lab.daily_ic(pred)
    assert len(ic) == 4 and np.allclose(ic, 1.0)
    pred["pred"] = -real
    assert np.allclose(lab.daily_ic(pred), -1.0)


def test_verdict_rules(tmp_path):
    s = model_settings(tmp_path)

    def row(t, gain, folds=5, vol_t=0.0):
        return {"returns": {"t": t, "folds_better": folds, "ic_gain": gain},
                "volatility": {"t": vol_t}}
    assert lab.verdict({"1h": row(3.5, 0.01)}, s)["passes"]
    assert not lab.verdict({"1h": row(2.9, 0.01)}, s)["passes"]          # below hurdle
    assert not lab.verdict({"1h": row(3.5, 0.01, folds=3)}, s)["passes"]  # unstable
    v = lab.verdict({"1h": row(3.5, 0.01), "24h": row(-1, -0.01, vol_t=4)}, s)
    assert not v["passes"] and v["losing_horizons"] == ["24h"]            # hurts elsewhere
    assert v["volatility_winning_horizons"] == ["24h"]


@pytest.fixture
def lab_setup(tmp_path, monkeypatch):
    base = model_settings(tmp_path)
    s = base.model_copy(update={"research": base.research.model_copy(
        update={"horizons": ["1h"]})})
    df = synthetic_dataset(days=40, signal=0.0)
    rng = np.random.default_rng(5)
    planted = pd.DataFrame({"time": df["time"], "asset": df["asset"],
                            "planted": 0.4 * df["fwd_ret_1h_voladj"] + rng.normal(size=len(df)),
                            "junk": rng.normal(size=len(df))})
    out = lab.dataset_dir(s)
    out.mkdir(parents=True)
    feats = [c for c in df.columns if not c.startswith("fwd_")]
    df[feats].to_parquet(out / "features.parquet")
    df[["time", "asset", "fwd_ret_1h", "fwd_ret_1h_voladj", "fwd_rv_1h_ratio"]].to_parquet(
        out / "targets.parquet")
    (out / "manifest.json").write_text(json.dumps({"created_at": "test"}))
    fams = {"planted": Family("planted", 9, "", {"planted": ""}, lambda p: {}, "1m"),
            "junk": Family("junk", 9, "", {"junk": ""}, lambda p: {}, "1m")}
    monkeypatch.setitem(FAMILIES, "planted", fams["planted"])
    monkeypatch.setitem(FAMILIES, "junk", fams["junk"])
    monkeypatch.setattr(lab, "family_features",
                        lambda settings, family, panel: planted[["time", "asset",
                                                                 *family.names]])
    monkeypatch.setattr(lab, "load_dataset",
                        lambda settings, horizons: pd.read_parquet(out / "features.parquet")
                        .merge(pd.read_parquet(out / "targets.parquet"), on=["time", "asset"]))
    return s


def test_planted_signal_passes_and_noise_fails(lab_setup):
    panel = lambda: pytest.fail("panel must not be needed")  # noqa: E731
    good = lab.run(lab_setup, ["planted"], panel, log_mlflow=False)
    r = good.rows["1h"]["returns"]
    assert good.verdict["passes"] and r["ic_gain"] > 0.1 and r["t"] > 3
    assert good.rows["1h"]["top_new"]["planted"] > 0.1
    bad = lab.run(lab_setup, ["junk"], panel, log_mlflow=False)
    assert not bad.verdict["passes"] and abs(bad.rows["1h"]["returns"]["ic_gain"]) < 0.02
    tab, verdicts = lab.report(lab_setup)
    assert set(verdicts) == {"planted", "junk"} and len(tab) == 2
    assert (lab.lab_dir(lab_setup) / "base" / "1h_ret.parquet").exists()   # base cached


def test_family_must_beat_every_placebo_draw():
    from meridian.config import load_settings
    from meridian.research.lab import placebo_null, verdict
    s = load_settings()

    def res(families, t):
        return {"families": families, "rows": {"1h": {"returns": {"t": t}}}}
    results = {"placebo": res(["placebo"], 2.0), "placebo2": res(["placebo2"], 3.6),
               "memory": res(["memory"], 3.4)}
    null = placebo_null(results, exclude="memory")
    assert null["1h"] == 3.6 and len(null["_labels"]) == 2
    rows = {"1h": {"returns": {"t": 3.4, "folds_better": 6, "ic_gain": 0.01},
                   "volatility": {"t": 0.0}}}
    assert not verdict(rows, s, null)["passes"]                 # t 3.4 < placebo's 3.6
    assert verdict(rows, s)["passes"]                           # without the null: passes
    rows["1h"]["returns"]["t"] = 3.7
    assert verdict(rows, s, null)["passes"]
