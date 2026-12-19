"""Milestone 8: forecast feed and forecast-driven strategies."""

import json

import numpy as np
import pandas as pd
import pytest

from meridian.config import ForecastConfig
from meridian.models import feed
from meridian.strategies.base import Snapshot
from meridian.strategies.baselines import build_strategy
from meridian.strategies.forecast import ForecastStrategy

T0 = pd.Timestamp("2024-01-01", tz="UTC")
ASSETS = ["BTC", "ETH", "SOL", "BNB", "XRP"]


def snap(mu, t=T0):
    f = pd.DataFrame({"ret_1h": 0.0, "mu_24h": mu}, index=pd.Index(ASSETS, name="asset"))
    return Snapshot(time=t, features=f)


def test_gate_holds_positive_forecasts_and_passes_them_to_the_cost_gate():
    out = ForecastStrategy("gate").decide(snap([0.02, 0.001, -0.01, np.nan, 0.0]))
    assert out.weights.to_dict() == {"BTC": 0.2, "ETH": 0.2, "SOL": 0.0, "XRP": 0.0}
    assert out.unknown == ("BNB",)                      # no forecast: frozen, not sold
    assert out.expected_returns["BTC"] == 0.02          # manager gates buys on this


def test_hold_smooths_past_forecasts_only_and_scales_by_holding_period():
    st = ForecastStrategy("hold", ForecastConfig(smooth_halflife_hours=1, hold_days=7))
    st.decide(snap([0.01] * 5))
    out = st.decide(snap([-0.01] * 5, T0 + pd.Timedelta(hours=1)))
    # Half-life 1h, 1h later: half old, half new = 0.
    assert out.expected_returns.abs().max() == pytest.approx(0.0, abs=1e-12)
    st.reset()
    out = st.decide(snap([0.002] * 5))
    assert out.expected_returns["BTC"] == pytest.approx(0.014)


def test_tilt_overweights_better_forecasts_and_stays_fully_allocated():
    out = ForecastStrategy("tilt").decide(snap([0.01, 0.005, 0.0, -0.005, -0.01]))
    w = out.weights
    assert w.sum() == pytest.approx(1.0)
    assert list(w.sort_values(ascending=False).index) == ASSETS
    assert out.expected_returns is None                 # no cost gate for the tilt
    flat = ForecastStrategy("tilt").decide(snap([0.003] * 5)).weights
    np.testing.assert_allclose(flat, 0.2)


def test_weekly_tilt_is_set_on_mondays_and_held_in_between():
    st = ForecastStrategy("tilt_weekly", ForecastConfig(smooth_halflife_hours=0.01))
    monday = pd.Timestamp("2024-01-08", tz="UTC")              # a rerank slot
    first = st.decide(snap([0.01, 0.005, 0.0, -0.005, -0.01], monday)).weights
    assert first["BTC"] > first["XRP"] and first.sum() == pytest.approx(1.0)
    # Forecasts reverse on Wednesday: the weekly tilt keeps Monday's weights...
    wed = st.decide(snap([-0.01, -0.005, 0.0, 0.005, 0.01], monday + pd.Timedelta(days=2)))
    pd.testing.assert_series_equal(wed.weights, first)
    # ...while the hourly tilt follows at once.
    hourly = ForecastStrategy("tilt", ForecastConfig(smooth_halflife_hours=0.01))
    flipped = hourly.decide(snap([-0.01, -0.005, 0.0, 0.005, 0.01], monday)).weights
    assert flipped["XRP"] > flipped["BTC"]
    nxt = st.decide(snap([-0.01, -0.005, 0.0, 0.005, 0.01], monday + pd.Timedelta(days=7)))
    assert nxt.weights["XRP"] > nxt.weights["BTC"]            # next Monday: re-tilted
    # A coin without a forecast on a rerank slot postpones the rerank (as momentum).
    late = st.decide(snap([0.01, 0.005, np.nan, -0.005, -0.01], monday + pd.Timedelta(days=14)))
    assert late.unknown == ("SOL",) and late.weights["XRP"] > late.weights["BTC"]


def test_strategies_are_registered():
    from meridian.config import load_settings
    s = load_settings()
    assert build_strategy("forecast_hold", s).name == "forecast_hold"
    assert build_strategy("forecast_tilt_weekly", s).name == "forecast_tilt_weekly"
    with pytest.raises(ValueError):
        ForecastStrategy("guess")


def fake_evaluation(tmp_path, days=90):
    t = pd.date_range("2022-01-01", periods=days * 24, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    rows = []
    for a in ["BTC", "ETH"]:
        z = rng.normal(size=len(t))
        rows.append(pd.DataFrame({"time": t, "asset": a, "z": z,
                                  "vol_24h": 0.001, "pred_vol": 0.0}))
    base = pd.concat(rows, ignore_index=True)
    for h, minutes in (("1h", 60), ("4h", 240), ("24h", 1440)):
        d = base.copy()
        scale = 0.001 * np.sqrt(minutes)
        d["pred_lgbm"] = d["z"] if h == "24h" else 0.0
        # Realized 24h return = 0.5 x the 24h forecast + noise: weight 0.5 to be found.
        d[f"fwd_ret_{h}"] = 0.5 * d["z"] * scale + rng.normal(0, 0.01, len(d))
        d.drop(columns="z").to_parquet(tmp_path / f"predictions_{h}.parquet")
    (tmp_path / "evaluation.json").write_text(json.dumps(
        {"selection": {h: {"model": "lgbm"} for h in ("1h", "4h", "24h")}}))
    return tmp_path


def test_feed_units_match_the_live_forecast(tmp_path):
    table, _ = feed.forecast_table(fake_evaluation(tmp_path))
    # 24h model: z x per-minute vol x sqrt(1440), as predict/live.py; sigma: exp(0) x same.
    first = table.iloc[0]
    assert first["sigma_24h"] == pytest.approx(0.001 * np.sqrt(1440))
    assert first["mu_24h"] == pytest.approx(first["mu_24h_model"])   # first month: 24h only


def test_stack_weights_use_only_matured_outcomes(tmp_path):
    table, w = feed.forecast_table(fake_evaluation(tmp_path))
    assert w.iloc[0]["mu_24h_model"] == 1.0                 # no history yet
    assert w.iloc[-1]["mu_24h_model"] == pytest.approx(0.5, abs=0.15)
    # Poisoning outcomes after a refit date leaves that refit unchanged.
    raw = feed._horizon(tmp_path, "24h", "lgbm")
    for h in ("1h", "4h"):
        raw = raw.merge(feed._horizon(tmp_path, h, "lgbm"), on=["time", "asset"])
    refit = w.index[-1]
    poisoned = raw.copy()
    poisoned.loc[poisoned["time"] + pd.Timedelta(hours=24) > refit, "realized_24h"] = 99.0
    cols = ["mu_1h", "mu_4h", "mu_24h_model"]
    pd.testing.assert_series_equal(feed.stack_weights(raw, cols).loc[refit],
                                   feed.stack_weights(poisoned, cols).loc[refit])
