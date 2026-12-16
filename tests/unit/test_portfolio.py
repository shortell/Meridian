import json

import numpy as np
import pandas as pd
import pytest

from meridian.config import CostsConfig, PortfolioConfig
from meridian.portfolio import (
    PortfolioManager,
    PortfolioState,
    cap_and_redistribute,
    constrain_targets,
)
from meridian.strategies import StrategyOutput

T = pd.Timestamp("2024-03-01 12:00", tz="UTC")
H = pd.Timedelta(hours=1)
ASSETS = ["BTC", "ETH", "SOL", "BNB", "XRP"]
CFG = PortfolioConfig()        # 30% cap, 10% reserve, band 2%, turnover 0.5, $10 minimum
COSTS = CostsConfig()


def equal(n=5) -> StrategyOutput:
    return StrategyOutput(weights=pd.Series(1 / n, index=ASSETS[:n]))


def state(weights: dict | None = None, equity=10_000.0, time=T) -> PortfolioState:
    return PortfolioState(time=time, equity=equity,
                          weights=pd.Series(weights or {}, dtype="float64"))


def manager(**overrides) -> PortfolioManager:
    return PortfolioManager(PortfolioConfig.model_validate({**CFG.model_dump(), **overrides}),
                            COSTS)


# ------------------------------------------------------------------ constraints
def test_cap_and_redistribute_cascades_and_conserves():
    w = cap_and_redistribute(pd.Series({"A": 0.6, "B": 0.25, "C": 0.05}), cap=0.4)
    assert w.max() <= 0.4 + 1e-12
    assert w.sum() == pytest.approx(0.9)
    assert w["A"] == pytest.approx(0.4)
    assert w["B"] == pytest.approx(0.4)                # B overflows in turn...
    assert w["C"] == pytest.approx(0.1)                # ...and C absorbs the rest


def test_cap_leaves_excess_in_cash_when_everyone_is_capped():
    w = cap_and_redistribute(pd.Series({"A": 0.6, "B": 0.4}), cap=0.3)
    assert w.to_dict() == {"A": 0.3, "B": 0.3}


@pytest.mark.parametrize("desired, frozen, expected", [
    ({a: 0.2 for a in ASSETS}, 0.0, dict.fromkeys(ASSETS, 0.18)),      # reserve applied
    ({"BTC": 1.0}, 0.0, {"BTC": 0.30}),                                # cap, rest cash
    ({"BTC": 0.5, "ETH": 0.5}, 0.0, {"BTC": 0.30, "ETH": 0.30}),
    ({"BTC": 0.6, "ETH": 0.2, "SOL": 0.2}, 0.0,
     {"BTC": 0.30, "ETH": 0.30, "SOL": 0.30}),                          # redistribution
    ({"BTC": 0.5, "ETH": 0.5}, 0.5, {"BTC": 0.2, "ETH": 0.2}),          # frozen uses budget
])
def test_constrain_targets(desired, frozen, expected):
    got = constrain_targets(pd.Series(desired), frozen, CFG)
    assert got.to_dict() == pytest.approx(expected)
    assert got.sum() <= 1 - CFG.min_reserve - frozen + 1e-12


# ----------------------------------------------------------------- decisions
def test_first_deployment_respects_turnover_limit_then_completes():
    pm = manager()
    d1 = pm.decide(equal(), state(), "equal_weight")
    assert d1.target.to_dict() == pytest.approx(dict.fromkeys(ASSETS, 0.18))
    assert d1.turnover == pytest.approx(0.5)                     # 0.9 wanted, capped at 0.5
    assert all(t.side == "buy" and t.reason == "rebalance" for t in d1.trades)
    assert "turnover_limit" in d1.notes
    assert d1.estimated_cost == pytest.approx(0.5 * 10_000 * 0.0045)
    d2 = pm.decide(equal(), state(d1.post_weights.to_dict(), time=T + H))
    assert d2.post_weights.to_dict() == pytest.approx(dict.fromkeys(ASSETS, 0.18))
    assert d2.post_cash_weight == pytest.approx(0.10)


def test_small_drift_is_not_traded():
    current = {"BTC": 0.19, "ETH": 0.17, "SOL": 0.185, "BNB": 0.175, "XRP": 0.18}
    d = manager().decide(equal(), state(current))
    assert d.trades == []
    assert {s.reason for s in d.skipped} == {"below_band"}
    pd.testing.assert_series_equal(d.post_weights, d.current)


def test_full_exit_ignores_band():
    d = manager().decide(StrategyOutput(weights=pd.Series({"BTC": 1.0, "ETH": 0.0})),
                         state({"BTC": 0.30, "ETH": 0.01}))
    assert [(t.asset, t.side) for t in d.trades] == [("ETH", "sell")]


def test_cap_breach_is_forced_even_beyond_turnover_limit():
    current = {"BTC": 0.60, "ETH": 0.30}           # BTC far over its 30% cap
    pm = manager(max_turnover=0.05)
    d = pm.decide(StrategyOutput(weights=pd.Series({"BTC": 0.5, "ETH": 0.5})), state(current))
    btc = next(t for t in d.trades if t.asset == "BTC")
    assert btc.reason == "cap_breach" and btc.delta_weight == pytest.approx(-0.30)
    assert d.post_weights["BTC"] == pytest.approx(0.30)


def test_drift_within_tolerance_is_not_forced():
    d = manager(rebalance_band=0.05).decide(
        StrategyOutput(weights=pd.Series({"BTC": 0.5, "ETH": 0.5})),
        state({"BTC": 0.315, "ETH": 0.30}))
    assert d.trades == []                          # 31.5% <= 30% + 2% tolerance


def test_reserve_breach_forces_sells():
    current = dict.fromkeys(ASSETS, 0.196)         # cash 2% < 10% - 2% tolerance
    d = manager(rebalance_band=0.05).decide(equal(), state(current))
    assert {t.reason for t in d.trades} == {"reserve_breach"}
    assert d.post_cash_weight == pytest.approx(0.10)


def test_frozen_assets_are_held_not_sold():
    out = StrategyOutput(weights=pd.Series(0.2, index=["BTC", "ETH", "BNB", "XRP"]),
                         unknown=("SOL",))
    d = manager().decide(out, state({"SOL": 0.25, "BTC": 0.18}))
    assert d.frozen == ("SOL",)
    assert "SOL" not in {t.asset for t in d.trades}
    assert d.target["SOL"] == 0.25
    assert d.target.sum() <= 0.9 + 1e-12


def test_cost_gate_blocks_buys_below_round_trip_cost():
    er = pd.Series({"BTC": 0.02, "ETH": 0.005, "SOL": np.nan})
    out = StrategyOutput(weights=pd.Series({"BTC": 1 / 3, "ETH": 1 / 3, "SOL": 1 / 3}),
                         expected_returns=er)
    d = manager().decide(out, state())
    assert [t.asset for t in d.trades] == ["BTC"]              # 2% > 0.9% round trip
    assert {(s.asset, s.reason) for s in d.skipped} == {("ETH", "cost_gate"),
                                                        ("SOL", "cost_gate")}


def test_min_trade_value():
    d = manager(rebalance_band=0.0).decide(StrategyOutput(weights=pd.Series({"BTC": 0.2})),
                                           state(equity=50.0))
    assert d.trades == [] and d.skipped[0].reason == "min_trade_value"   # $9 < $10


def test_circuit_breaker_trips_liquidates_and_resets_after_cooldown():
    pm = manager(circuit_breaker=True)
    held = dict.fromkeys(ASSETS, 0.18)
    d = pm.decide(equal(), state(held, equity=10_000))
    assert not d.breaker_active and d.trades == []
    d = pm.decide(equal(), state(held, equity=8_600, time=T + H))       # -14%
    assert not d.breaker_active
    d = pm.decide(equal(), state(held, equity=8_500, time=T + 2 * H))   # -15%: trip
    assert d.breaker_active and d.drawdown == pytest.approx(0.15)
    assert {t.reason for t in d.trades} == {"circuit_breaker"}
    assert d.post_weights.sum() == pytest.approx(0.0)
    d = pm.decide(equal(), state(equity=8_400, time=T + 2 * H + pd.Timedelta(days=6)))
    assert d.breaker_active and d.trades == []                          # still cooling down
    d = pm.decide(equal(), state(equity=8_400, time=T + 2 * H + pd.Timedelta(days=7)))
    assert not d.breaker_active and d.drawdown == 0 and d.trades        # restart, new peak
    assert pm.risk.peak_equity == 8_400 and pm.risk.trips == 1


def test_decision_record_is_json_serializable():
    d = manager().decide(equal(), state(), "equal_weight")
    record = json.loads(json.dumps(d.to_record()))
    assert record["strategy"] == "equal_weight"
    assert len(record["trades"]) == 5 and record["trades"][0]["reason"] == "rebalance"


def test_state_validation():
    with pytest.raises(ValueError):
        state({"BTC": 0.7, "ETH": 0.4})
    with pytest.raises(ValueError):
        state({"BTC": -0.1})


def test_circuit_breaker_can_be_disabled():
    pm = manager(circuit_breaker=False)
    held = dict.fromkeys(ASSETS, 0.18)
    pm.decide(equal(), state(held, equity=10_000))
    d = pm.decide(equal(), state(held, equity=5_000, time=T + H))       # -50%
    assert not d.breaker_active and d.drawdown == pytest.approx(0.5) and pm.risk.trips == 0
