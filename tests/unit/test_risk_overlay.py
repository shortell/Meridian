"""Risk layers: volatility targeting, drawdown scaling, kill switch, variants."""

import numpy as np
import pandas as pd
import pytest

from meridian.backtesting.run import with_portfolio
from meridian.config import (
    BacktestConfig,
    CostsConfig,
    IngestionConfig,
    PathsConfig,
    PortfolioConfig,
    Settings,
)
from meridian.paper.store import PaperState
from meridian.portfolio import PortfolioManager, PortfolioState
from meridian.portfolio.manager import reset_kill_switch, risk_status
from meridian.portfolio.risk import HOURS_PER_YEAR, drawdown_scale, portfolio_volatility
from meridian.strategies import StrategyOutput

T = pd.Timestamp("2024-03-01 12:00", tz="UTC")
H = pd.Timedelta(hours=1)
D = pd.Timedelta(days=1)
ASSETS = ["BTC", "ETH", "SOL", "BNB", "XRP"]
HELD = dict.fromkeys(ASSETS, 0.18)
ANNUAL = np.sqrt(HOURS_PER_YEAR)


def features(vol_annual=0.6, corr=0.8) -> pd.DataFrame:
    f = pd.DataFrame({"vol_7d": vol_annual / ANNUAL, "corr_btc_7d": corr}, index=ASSETS)
    f.loc["BTC", "corr_btc_7d"] = 1.0
    return f


def manager(**cfg) -> PortfolioManager:
    off = {"vol_target": {"enabled": False}, "drawdown_scaling": {"enabled": False},
           "kill_switch": {"enabled": False}}
    for k, v in cfg.items():
        off[k] = {**off.get(k, {}), **v} if isinstance(v, dict) else v
    return PortfolioManager(PortfolioConfig.model_validate(off), CostsConfig())


def equal() -> StrategyOutput:
    return StrategyOutput(weights=pd.Series(0.2, index=ASSETS))


def state(equity=10_000.0, time=T, weights=None) -> PortfolioState:
    return PortfolioState(time=time, equity=equity,
                          weights=pd.Series(HELD if weights is None else weights,
                                            dtype="float64"))


# ------------------------------------------------------------------ estimates
def test_portfolio_volatility_matches_hand_calculation():
    f = features(vol_annual=0.6, corr=0.5)
    assert portfolio_volatility(pd.Series({"BTC": 1.0}), f, "vol_7d",
                                "corr_btc_7d") == pytest.approx(0.6)
    # BTC + ETH 50/50, corr 0.5: var = 0.25*0.36*2 + 2*0.25*0.36*0.5
    v = portfolio_volatility(pd.Series({"BTC": 0.5, "ETH": 0.5}), f, "vol_7d", "corr_btc_7d")
    assert v == pytest.approx(np.sqrt(0.25 * 0.36 * 2 + 2 * 0.25 * 0.36 * 0.5))
    # ETH and SOL: one-factor correlation = 0.5 * 0.5
    v = portfolio_volatility(pd.Series({"ETH": 0.5, "SOL": 0.5}), f, "vol_7d", "corr_btc_7d")
    assert v == pytest.approx(np.sqrt(0.25 * 0.36 * 2 + 2 * 0.25 * 0.36 * 0.25))
    assert portfolio_volatility(pd.Series(dtype=float), f, "vol_7d", "corr_btc_7d") == 0.0
    f.loc["SOL", "vol_7d"] = np.nan
    assert portfolio_volatility(pd.Series({"SOL": 0.3}), f, "vol_7d", "corr_btc_7d") is None


@pytest.mark.parametrize("dd, expected", [(0.0, 1.0), (0.10, 1.0), (0.175, 0.75),
                                          (0.25, 0.5), (0.6, 0.5)])
def test_drawdown_scale_is_linear_between_start_and_end(dd, expected):
    assert drawdown_scale(dd, 0.10, 0.25, 0.5) == pytest.approx(expected)


# ------------------------------------------------------------- vol targeting
def test_vol_target_scales_exposure_only_when_volatility_is_above_target():
    pm = manager(vol_target={"enabled": True, "target": 0.40})
    calm = pm.decide(equal(), state(), features=features(vol_annual=0.30))
    assert calm.exposure == 1.0 and calm.target.sum() == pytest.approx(0.9)
    wild = pm.decide(equal(), state(time=T + H), features=features(vol_annual=1.2, corr=1.0))
    # Fully correlated, 90% invested at 120% vol -> 108%; scale = 0.40 / 1.08.
    assert wild.exposure == pytest.approx(0.40 / 1.08)
    assert wild.target.sum() == pytest.approx(0.9 * 0.40 / 1.08)
    assert {t.side for t in wild.trades} == {"sell"} and "vol_target" in wild.notes
    assert wild.to_record()["exposure"] == pytest.approx(0.40 / 1.08, abs=1e-4)


def test_vol_target_without_features_does_not_scale():
    pm = manager(vol_target={"enabled": True})
    d = pm.decide(equal(), state())
    assert d.exposure == 1.0


def test_min_exposure_floor():
    pm = manager(vol_target={"enabled": True, "target": 0.1, "min_exposure": 0.5})
    d = pm.decide(equal(), state(), features=features(vol_annual=2.0, corr=1.0))
    assert d.exposure == pytest.approx(0.5)


# ----------------------------------------------------------- drawdown scaling
def test_drawdown_scaling_shrinks_and_regrows():
    pm = manager(drawdown_scaling={"enabled": True, "start": 0.10, "end": 0.25, "floor": 0.5,
                                   "peak_window": ""})
    assert pm.decide(equal(), state(10_000)).exposure == 1.0
    d = pm.decide(equal(), state(8_250, time=T + H))                  # -17.5%
    assert d.exposure == pytest.approx(0.75) and "drawdown_scaling" in d.notes
    assert pm.decide(equal(), state(6_000, time=T + 2 * H)).exposure == pytest.approx(0.5)
    assert pm.decide(equal(), state(9_500, time=T + 3 * H)).exposure == 1.0   # recovered


def test_drawdown_is_measured_from_the_trailing_window_peak():
    pm = manager(drawdown_scaling={"enabled": True, "start": 0.10, "end": 0.25, "floor": 0.5,
                                   "peak_window": "30d"})
    pm.decide(equal(), state(10_000))
    assert pm.decide(equal(), state(7_000, time=T + 10 * D)).exposure == pytest.approx(0.5)
    # 40 days later the 10,000 peak is out of the window; the peak is now 7,000.
    d = pm.decide(equal(), state(7_000, time=T + 41 * D))
    assert d.exposure == 1.0


# ---------------------------------------------------------------- kill switch
def test_kill_switch_liquidates_halts_and_needs_a_manual_reset():
    pm = manager(kill_switch={"enabled": True, "max_drawdown": 0.35})
    pm.decide(equal(), state(10_000))
    assert not pm.decide(equal(), state(6_600, time=T + H)).halted          # -34%
    d = pm.decide(equal(), state(6_500, time=T + 2 * H))                    # -35%: trip
    assert d.halted and d.exposure == 0.0
    assert {t.reason for t in d.trades} == {"kill_switch"} and d.post_weights.sum() == 0
    # Recovery does not restart trading; nothing is bought.
    d = pm.decide(equal(), state(12_000, time=T + 30 * D, weights={}))
    assert d.halted and d.trades == [] and "HALTED" in risk_status(pm.risk)
    reset_kill_switch(pm.risk, 6_500)
    d = pm.decide(equal(), state(6_500, time=T + 31 * D, weights={}))
    assert not d.halted and {t.side for t in d.trades} == {"buy"}
    assert pm.risk.high_water == 6_500 and risk_status(pm.risk) == "trading normally"


def test_kill_switch_outranks_the_overlay_and_disabled_means_never():
    pm = manager(kill_switch={"enabled": False})
    pm.decide(equal(), state(10_000))
    assert not pm.decide(equal(), state(1_000, time=T + H)).halted


def test_risk_state_survives_the_paper_state_file():
    pm = manager(kill_switch={"enabled": True},
                 drawdown_scaling={"enabled": True, "peak_window": "30d"})
    pm.decide(equal(), state(10_000))
    pm.decide(equal(), state(6_000, time=T + D))
    from meridian.execution import Account
    st = PaperState(name="x", strategy="equal_weight", initial_capital=10_000,
                    created_at="now", account=Account(cash=10_000), risk=pm.risk)
    back = PaperState.from_json(st.to_json()).risk
    assert back.halted_at == pm.risk.halted_at == T + D
    assert back.high_water == 10_000 and back.day_peaks == pm.risk.day_peaks
    # Files written before these fields existed still load.
    old = st.to_json()
    for k in ("high_water", "halted_at", "day_peaks"):
        del old["risk"][k]
    assert PaperState.from_json(old).risk.halted_at is None


# ------------------------------------------------------------------- variants
def test_variant_overrides_merge_nested_settings():
    s = Settings(ingestion=IngestionConfig(assets=ASSETS), paths=PathsConfig(data_root="x"),
                 portfolio={"vol_target": {"enabled": True, "target": 0.5}})
    v = with_portfolio(s, {"vol_target": {"enabled": False}, "circuit_breaker": True})
    assert v.portfolio.vol_target.enabled is False and v.portfolio.vol_target.target == 0.5
    assert v.portfolio.circuit_breaker and s.portfolio.vol_target.enabled
    with pytest.raises(ValueError):
        with_portfolio(s, {"kill_switch": {"max_drawdown": 2}})
    with pytest.raises(ValueError):
        BacktestConfig(variants={"bad name": {}})
