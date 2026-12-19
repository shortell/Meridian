from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from meridian.backtesting import market_data_from_minutes
from meridian.backtesting.run import run_strategies, save_run
from meridian.config import load_settings
from meridian.dashboard import charts
from meridian.dashboard.data import (
    allocation,
    daily_close,
    decision_table,
    drawdown,
    list_backtest_runs,
    list_paper_portfolios,
    load_backtest,
    load_paper,
    recent_prices,
)
from meridian.features.build import compute_from_one_minute
from meridian.ingestion.store import OhlcvStore
from meridian.paper import PaperTrader
from tests.unit.test_features import ASSETS, synthetic_minutes

APP = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
H = pd.Timedelta(hours=1)
LAG = pd.Timedelta(minutes=1, seconds=16)
T0 = pd.Timestamp("2024-02-11 21:00", tz="UTC")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """A data root with candles, a paper portfolio after 6 decisions, and a backtest run."""
    root = tmp_path_factory.mktemp("dash")
    data_root = root / "data"
    minutes = synthetic_minutes(days=40)
    store = OhlcvStore.processed(data_root / "processed", "binance")
    for asset, df in minutes.items():
        store.upsert("1m", f"{asset}/USDT", df)
    cfg = root / "settings.yaml"
    cfg.write_text(yaml.safe_dump({
        "ingestion": {"assets": list(ASSETS), "timeframes": ["1m"]},
        "paths": {"data_root": str(data_root)},
        "features": {"holdout_start": "2024-02-25",
                     "market_index": {"lookback_days": 10, "min_lookback_days": 3,
                                      "rebalance_months": 1}},
        "paper": {"portfolio": "demo", "feature_lookback_days": 25},
        "backtest": {"workers": 1, "variants": {"breaker": {"circuit_breaker": True}}},
    }))
    settings = load_settings(cfg)
    trader = PaperTrader(settings, store)
    for i in range(6):
        trader.step(T0 + i * H + LAG)
    fs = compute_from_one_minute(minutes, settings.features)
    md = market_data_from_minutes(minutes, "1h", 1)
    level = fs.index.level.copy()
    level.index = level.index + H                     # decision time, as stored on disk
    run = run_strategies(settings, ["equal_weight"], fs.features, md, index_level=level,
                         start=pd.Timestamp("2024-02-01", tz="UTC"),
                         end=pd.Timestamp("2024-02-25", tz="UTC"))
    save_run(run, settings)
    return {"cfg": cfg, "settings": settings, "store": store}


# ------------------------------------------------------------------------ data
def test_series_helpers():
    t = pd.date_range("2024-01-01", periods=72, freq="1h", tz="UTC")
    eq = pd.Series(np.r_[np.linspace(100, 120, 24), np.linspace(120, 90, 24),
                         np.linspace(90, 130, 24)], index=t)
    dd = drawdown(eq)
    assert dd.max() == 0 and dd.min() == pytest.approx(90 / 120 - 1)
    days = daily_close(eq)
    assert len(days) == 3 and days.iloc[-1] == 130


def test_paper_view(env):
    s, store = env["settings"], env["store"]
    assert list_paper_portfolios(s) == ["demo"]
    view = load_paper(s, "demo", store)
    assert len(view.equity) == 6 and len(view.fills) > 0
    weights = allocation(view)
    assert weights.sum() == pytest.approx(1.0) and "Cash" in weights.index
    assert weights["Cash"] >= 0.1 - 0.02
    curve = view.equity_curve()
    assert curve.index[-1] > T0 + 5 * H                     # live valuation appended
    table = decision_table(view.decisions)
    assert len(table) == 6 and table["time"].is_monotonic_decreasing
    assert "rebalance" in table["trades"].iloc[-1]


def test_backtest_view(env):
    runs = list_backtest_runs(env["settings"])
    assert len(runs) == 1
    bt = load_backtest(runs[0])
    assert bt.strategies == ["equal_weight", "equal_weight@breaker"]
    assert {"btc_hold", "equal_weight_hold", "market_index"} <= set(bt.curves.columns)
    assert (bt.curves.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    assert "sharpe" in bt.metrics.columns


def test_recent_prices(env):
    p = recent_prices(env["store"], env["settings"], "ETH", hours=6)
    assert len(p) == 6 * 60 + 1 and list(p.columns) == ["timestamp", "close"]


# ---------------------------------------------------------------------- charts
def test_colors_follow_the_entity_not_the_rank():
    assert charts.entity_color("BTC") == charts.PALETTE["light"][0]
    assert charts.entity_color("XRP", "dark") == charts.PALETTE["dark"][4]
    assert charts.entity_color("momentum_no_breaker") == charts.entity_color("momentum")
    assert charts.entity_color("momentum@no_overlay") == charts.entity_color("momentum")
    assert charts.is_variant("momentum@x") and not charts.is_variant("momentum")
    assert charts.entity_color("Cash") == charts.NEUTRAL["light"]
    assert charts.entity_color("something_new") == charts.NEUTRAL["light"]
    t = pd.date_range("2024-01-01", periods=5, freq="1D", tz="UTC")
    full = pd.DataFrame({"equal_weight": 1.0, "momentum": 2.0, "btc_hold": 3.0}, index=t)
    a = charts.line_chart(full, y_title="x").to_dict()
    b = charts.line_chart(full[["btc_hold"]], y_title="x").to_dict()

    def scale(spec):
        enc = spec["layer"][0]["encoding"]["color"]["scale"]
        return dict(zip(enc["domain"], enc["range"], strict=True))

    assert scale(a)["btc_hold"] == scale(b)["btc_hold"]       # survivor keeps its hue
    assert "legend" in b["layer"][0]["encoding"]["color"]        # no legend for 1 series
    assert b["layer"][0]["encoding"]["color"]["legend"] is None


def test_other_charts_build():
    t = pd.date_range("2024-01-01", periods=10, freq="1D", tz="UTC")
    r = pd.Series(np.linspace(-0.02, 0.03, 10), index=t)
    assert charts.returns_bar_chart(r).to_dict()["mark"]["type"] == "bar"
    assert charts.drawdown_chart(-r.abs()).to_dict()["mark"]["type"] == "area"
    spec = charts.allocation_chart(pd.Series({"BTC": 0.3, "ETH": 0.2, "Cash": 0.5}))
    assert len(spec.to_dict()["layer"]) == 2                     # bars + value labels


# ------------------------------------------------------------------------- app
def test_app_renders_every_tab(env, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("MERIDIAN_CONFIG", str(env["cfg"]))
    # A live forecast server running on this machine would replace the stored-price view.
    monkeypatch.setattr("meridian.predict.server.is_running", lambda *a, **k: False)
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [m.label for m in at.metric]
    for label in ("Portfolio value", "Available cash", "Risk state", "BTC/USDT"):
        assert label in labels
    headers = [h.value for h in at.subheader]
    for h in ("Equity", "Allocation", "Open positions", "Trade history",
              "Performance vs benchmarks", "Return by period"):
        assert h in headers
    assert len(at.dataframe) >= 5
