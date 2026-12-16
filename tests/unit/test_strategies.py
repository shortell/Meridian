import numpy as np
import pandas as pd
import pytest

from meridian.config import MomentumConfig, Settings
from meridian.strategies import (
    EqualWeight,
    Momentum,
    Snapshot,
    StrategyOutput,
    VolatilityAdjusted,
    build_strategy,
    iter_snapshots,
)
from meridian.strategies.base import snapshot_at

T = pd.Timestamp("2024-03-01 12:00", tz="UTC")
ASSETS = ["BTC", "ETH", "SOL", "BNB", "XRP"]


def snap(**cols) -> Snapshot:
    base = {"ret_1h": [0.001] * 5}
    base.update(cols)
    return Snapshot(time=T, features=pd.DataFrame(base, index=ASSETS))


def test_equal_weight():
    out = EqualWeight().decide(snap())
    assert out.weights.to_dict() == dict.fromkeys(ASSETS, 0.2)
    assert out.unknown == ()


def test_equal_weight_freezes_untradeable_assets_without_inflating_others():
    out = EqualWeight().decide(snap(ret_1h=[0.001, np.nan, 0.001, 0.001, 0.001]))
    assert out.unknown == ("ETH",)
    assert out.weights.to_dict() == {a: 0.2 for a in ASSETS if a != "ETH"}


def test_momentum_picks_top_k_positive():
    s = snap(ret_7d=[0.05, 0.10, -0.02, 0.01, 0.20])
    out = Momentum(MomentumConfig(top_k=3)).decide(s)
    held = set(out.weights[out.weights > 0].index)
    assert held == {"XRP", "ETH", "BTC"}
    assert out.weights.sum() == pytest.approx(1.0)
    assert "XRP=+0.2000" in out.notes["ranking"]


def test_momentum_absolute_filter_leaves_unfilled_slots_in_cash():
    s = snap(ret_7d=[-0.05, 0.10, -0.02, -0.01, -0.20])
    out = Momentum(MomentumConfig(top_k=3)).decide(s)
    assert out.weights[out.weights > 0].to_dict() == {"ETH": pytest.approx(1 / 3)}
    out = Momentum(MomentumConfig(top_k=3, require_positive=False)).decide(s)
    assert set(out.weights[out.weights > 0].index) == {"ETH", "BNB", "SOL"}


def test_momentum_freezes_everything_when_a_score_is_missing():
    out = Momentum().decide(snap(ret_7d=[0.05, np.nan, -0.02, 0.01, 0.20]))
    assert out.weights.empty and out.unknown == tuple(sorted(ASSETS))
    assert "ETH" in out.notes["reason"]


def test_volatility_adjusted_is_inverse_vol():
    out = VolatilityAdjusted().decide(snap(vol_7d=[0.01, 0.02, 0.04, 0.02, 0.01]))
    inv = np.array([100, 50, 25, 50, 100.0])
    np.testing.assert_allclose(out.weights[ASSETS].to_numpy(), inv / inv.sum())


def test_volatility_adjusted_with_missing_vol_keeps_known_share():
    out = VolatilityAdjusted().decide(snap(vol_7d=[0.01, 0.01, np.nan, 0.01, 0.01]))
    assert out.unknown == ("SOL",)
    assert out.weights.sum() == pytest.approx(0.8)          # 4 of 5 assets known
    np.testing.assert_allclose(out.weights.to_numpy(), 0.2)


def test_output_validation():
    with pytest.raises(ValueError, match="long-only"):
        StrategyOutput(weights=pd.Series({"BTC": -0.1}))
    with pytest.raises(ValueError, match="sum"):
        StrategyOutput(weights=pd.Series({"BTC": 0.7, "ETH": 0.5}))
    with pytest.raises(ValueError, match="NaN"):
        StrategyOutput(weights=pd.Series({"BTC": np.nan}))
    with pytest.raises(ValueError, match="unknown"):
        StrategyOutput(weights=pd.Series({"BTC": 0.5}), unknown=("BTC",))


def test_missing_feature_column_is_an_error():
    with pytest.raises(KeyError, match="vol_7d"):
        VolatilityAdjusted().decide(snap())


def test_snapshots_contain_only_their_own_time():
    times = pd.date_range("2024-01-01", periods=4, freq="1h", tz="UTC")
    table = pd.DataFrame({
        "time": np.repeat(times, 2), "asset": ["BTC", "ETH"] * 4,
        "ret_1h": np.arange(8.0), "ret_7d": np.arange(8.0),
    })
    snaps = list(iter_snapshots(table))
    assert [s.time for s in snaps] == list(times)
    assert snaps[2].features["ret_7d"].to_dict() == {"BTC": 4.0, "ETH": 5.0}
    # Decisions at T are unchanged when rows after T are altered or removed.
    future_changed = table.copy()
    future_changed.loc[future_changed["time"] > times[1], "ret_7d"] = -99.0
    for strategy in (EqualWeight(), Momentum(MomentumConfig(top_k=1))):
        a = strategy.decide(snapshot_at(table, times[1]))
        b = strategy.decide(snapshot_at(future_changed, times[1]))
        pd.testing.assert_series_equal(a.weights, b.weights)


def test_build_strategy(tmp_path):
    settings = Settings(ingestion={"assets": ["BTC"]}, paths={"data_root": tmp_path})
    assert build_strategy("momentum", settings).cfg.top_k == 3
    with pytest.raises(ValueError, match="unknown strategy"):
        build_strategy("magic", settings)


def _weekly_snap(time, scores):
    return Snapshot(time=pd.Timestamp(time, tz="UTC"), features=pd.DataFrame(
        {"ret_1h": [0.0] * 5, "ret_7d": scores}, index=ASSETS))


def test_momentum_reranks_weekly_and_holds_picks_in_between():
    m = Momentum(MomentumConfig(top_k=2))                     # weekly by default
    up = [0.05, 0.10, -0.02, 0.01, 0.20]                      # XRP, ETH lead
    flipped = [0.30, 0.01, 0.40, -0.1, -0.2]                  # SOL, BTC lead
    out = m.decide(_weekly_snap("2024-03-06 10:00", up))      # Wednesday: first call ranks
    assert set(out.weights[out.weights > 0].index) == {"XRP", "ETH"} and "ranking" in out.notes
    out = m.decide(_weekly_snap("2024-03-10 23:00", flipped))  # Sunday: hold
    assert set(out.weights[out.weights > 0].index) == {"XRP", "ETH"} and not out.notes
    out = m.decide(_weekly_snap("2024-03-11 00:00", flipped))  # Monday 00:00: re-rank
    assert set(out.weights[out.weights > 0].index) == {"SOL", "BTC"}
    m.reset()
    assert m.picks is None


def test_momentum_postpones_rerank_when_a_score_is_missing():
    m = Momentum(MomentumConfig(top_k=1))
    m.decide(_weekly_snap("2024-03-08 00:00", [0.1, 0.0, 0.0, 0.0, 0.0]))         # BTC
    out = m.decide(_weekly_snap("2024-03-11 00:00", [0.0, np.nan, 0.5, 0.0, 0.0]))
    assert "postponed" in out.notes["rerank"]
    assert out.weights.idxmax() == "BTC" and out.unknown == ()  # ETH tradeable, unscored
    out = m.decide(_weekly_snap("2024-03-11 01:00", [0.0, 0.0, 0.5, 0.0, 0.0]))
    assert out.weights.idxmax() == "SOL"                         # catches up next hour
    out = m.decide(_weekly_snap("2024-03-11 02:00", [0.9, 0.0, 0.5, 0.0, 0.0]))
    assert out.weights.idxmax() == "SOL"                         # then waits a week


def test_momentum_hourly_rerank_option():
    m = Momentum(MomentumConfig(top_k=1, rerank_every="1h"))
    m.decide(_weekly_snap("2024-03-08 00:00", [0.1, 0.0, 0.0, 0.0, 0.0]))
    out = m.decide(_weekly_snap("2024-03-08 01:00", [0.0, 0.2, 0.0, 0.0, 0.0]))
    assert out.weights.idxmax() == "ETH"
