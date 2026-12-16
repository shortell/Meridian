import gzip
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from meridian import cli
from meridian.backtesting import (
    market_data_from_minutes,
    performance,
    period_table,
    run_backtest,
    walk_forward_splits,
)
from meridian.backtesting.benchmarks import compute_benchmarks
from meridian.backtesting.metrics import max_drawdown
from meridian.config import IngestionConfig, PathsConfig, Settings
from meridian.features.build import compute_from_one_minute
from meridian.ingestion.store import OhlcvStore
from meridian.strategies import EqualWeight, Momentum, VolatilityAdjusted
from tests.unit.test_features import ASSETS, CFG, synthetic_minutes

M = pd.Timedelta(minutes=1)
H = pd.Timedelta(hours=1)
START = pd.Timestamp("2024-02-01", tz="UTC")


def make_settings(tmp_path, **portfolio) -> Settings:
    return Settings(ingestion=IngestionConfig(assets=list(ASSETS)),
                    paths=PathsConfig(data_root=tmp_path), features=CFG,
                    portfolio=portfolio or {})


def prepare(minutes):
    fs = compute_from_one_minute(minutes, CFG)
    return fs, market_data_from_minutes(minutes, "1h", 1)


@pytest.fixture(scope="module")
def minutes():
    return synthetic_minutes(days=40)


@pytest.fixture(scope="module")
def prepared(minutes):
    return prepare(minutes)


# ------------------------------------------------------------------ market data
@pytest.mark.parametrize("delay", [0, 1, 3])
def test_market_data_prices(minutes, delay):
    md = market_data_from_minutes(minutes, "1h", delay)
    eth = minutes["ETH"].set_index("timestamp")
    t = pd.Timestamp("2024-02-10 05:00", tz="UTC")
    assert md.close.at[t, "ETH"] == eth.at[t - M, "close"]          # last price at T
    expected = eth.at[t, "open"] if delay == 0 else eth.at[t + (delay - 1) * M, "close"]
    assert md.fill.at[t, "ETH"] == expected                          # price after T
    assert md.fill_delay == delay * M


# ----------------------------------------------------------------------- engine
def test_equity_reconciles_with_ledger(prepared, tmp_path):
    fs, md = prepared
    settings = make_settings(tmp_path)
    res = run_backtest(VolatilityAdjusted(), fs.features, md, settings, start=START)
    assert len(res.fills) > 20 and res.rejections.empty
    assert (res.fills["time"] == res.fills["decision_time"] + M).all()
    # Cash at each decision = initial cash + all fills decided before it.
    dt, flow = res.fills["decision_time"].to_numpy(), res.fills["cash_flow"].to_numpy()
    expected_cash = [10_000 + flow[dt < t].sum() for t in res.equity.index.to_numpy()]
    np.testing.assert_allclose(res.equity["cash"], expected_cash, rtol=1e-9)
    # Every planned trade became a fill (or a rejection).
    n_trades = sum(len(d["trades"]) for d in res.decisions)
    assert n_trades == len(res.fills) + len(res.rejections)
    assert len(res.decisions) == len(res.equity)
    # Limits hold at every decision time.
    w = res.equity[list(ASSETS)]
    assert w.max().max() <= 0.30 + 0.02 + 0.01
    # Cash can drift below the reserve band within an hour; the next decision must fix it.
    cash = (res.equity["cash"] / res.equity["equity"]).to_numpy()
    for c, d in zip(cash, res.decisions, strict=True):
        if c < 0.10 - 0.02 - 1e-9:
            assert any(t["reason"] == "reserve_breach" for t in d["trades"])
            assert d["post_weights"] and 1 - sum(d["post_weights"].values()) >= 0.10 - 1e-6


def test_with_flat_prices_equity_falls_by_exactly_the_costs(minutes, tmp_path):
    flat = {}
    for k, (a, df) in enumerate(minutes.items()):
        df = df.copy()
        df[["open", "high", "low", "close"]] = 10.0 * (k + 1)
        flat[a] = df
    fs, md = prepare(flat)
    res = run_backtest(EqualWeight(), fs.features, md, make_settings(tmp_path), start=START)
    f = res.fills
    slippage_cost = (f["quantity"] * f["reference_price"] * 0.0005).sum()
    assert res.equity["equity"].iloc[-1] == pytest.approx(
        10_000 - f["fee"].sum() - slippage_cost, rel=1e-10)
    assert res.equity["invested"].iloc[-1] == pytest.approx(0.9, abs=0.01)


def test_no_lookahead_changing_the_future_does_not_change_the_past(minutes, prepared,
                                                                   tmp_path):
    cut = pd.Timestamp("2024-02-12 07:00", tz="UTC")
    rng = np.random.default_rng(9)
    altered = {}
    for a, df in minutes.items():
        df = df.copy()
        later = df["timestamp"] >= cut
        shock = np.exp(np.cumsum(rng.normal(0, 0.01, later.sum())))
        for c in ("open", "high", "low", "close"):
            df.loc[later, c] *= shock
        df.loc[later, "quote_volume"] *= 3
        altered[a] = df
    settings = make_settings(tmp_path)
    for strategy in (EqualWeight(), Momentum(settings.strategies.momentum),
                     VolatilityAdjusted()):
        a = run_backtest(strategy, prepared[0].features, prepared[1], settings, start=START)
        fs_b, md_b = prepare(altered)
        b = run_backtest(strategy, fs_b.features, md_b, settings, start=START)
        pd.testing.assert_frame_equal(a.equity[a.equity.index <= cut],
                                      b.equity[b.equity.index <= cut])
        pd.testing.assert_frame_equal(a.fills[a.fills["decision_time"] < cut],
                                      b.fills[b.fills["decision_time"] < cut])
        assert not a.equity.equals(b.equity)                 # the future did change


def test_missing_fill_price_rejects_instead_of_using_a_stale_price(minutes, tmp_path):
    holed = dict(minutes)
    eth = minutes["ETH"]
    holed["ETH"] = eth[eth["timestamp"] != START]              # 1m candle used to fill at START
    fs, md = prepare(holed)
    res = run_backtest(EqualWeight(), fs.features, md, make_settings(tmp_path), start=START)
    assert res.rejections[["asset", "reason"]].values.tolist() == [["ETH", "no_price"]]
    assert "ETH" in set(res.fills["asset"])                    # bought at a later hour


def test_circuit_breaker_in_a_crash(minutes, tmp_path):
    crash_start = pd.Timestamp("2024-02-10", tz="UTC")
    crashed = {}
    for a, df in minutes.items():
        df = df.copy()
        minutes_in = ((df["timestamp"] - crash_start) / M).clip(lower=0, upper=3 * 1440)
        factor = 1 - 0.4 * minutes_in / (3 * 1440)            # -40% over three days
        for c in ("open", "high", "low", "close"):
            df[c] *= factor
        crashed[a] = df
    fs, md = prepare(crashed)
    res = run_backtest(EqualWeight(), fs.features, md,
                       make_settings(tmp_path, circuit_breaker=True), start=START)
    assert res.breaker_trips >= 1
    sold = res.fills[res.fills["reason"] == "circuit_breaker"]
    assert set(sold["asset"]) == set(ASSETS) and (sold["side"] == "sell").all()
    after = res.equity.loc[sold["decision_time"].max() + H:][:"2024-02-16"]
    assert after["invested"].max() == pytest.approx(0.0, abs=1e-12)   # in cash, cooling down
    # Losses stop near the 15% limit until the cooldown ends (one hour of crash plus
    # exit costs can add a little). After the restart the peak is reset, so a new
    # drawdown is measured from there - the limit applies per episode.
    peak = res.equity["equity"][:"2024-02-10"].max()
    cooldown = res.equity["equity"]["2024-02-10":"2024-02-17 20:00"]
    assert cooldown.min() > peak * (1 - 0.15 - 0.01)


# ------------------------------------------------------------------- benchmarks
def test_benchmarks(prepared, tmp_path):
    _, md = prepared
    settings = make_settings(tmp_path)
    times = md.close.loc[START:].index
    level = pd.Series(np.linspace(50, 75, len(times)), index=times)
    b = compute_benchmarks(md, times, 10_000, settings.costs, level)
    qty = 10_000 / (md.fill.at[START, "BTC"] * 1.0005 * 1.004)
    assert b["btc_hold"].iloc[-1] == pytest.approx(qty * md.close["BTC"].iloc[-1])
    assert b["market_index"].iloc[0] == 10_000 and b["market_index"].iloc[-1] == 15_000
    assert b["equal_weight_hold"].iloc[0] == pytest.approx(10_000 / 1.0005 / 1.004, rel=2e-3)


# ---------------------------------------------------------------------- metrics
def hourly(values, start="2023-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="1h",
                                                 tz="UTC"))


def test_performance_on_known_curves():
    n = int(365.25 * 24) + 1
    growth = hourly(10_000 * 2 ** (np.arange(n) / (n - 1)))      # doubles in exactly a year
    m = performance(growth)
    assert m["total_return"] == pytest.approx(1.0)
    assert m["cagr"] == pytest.approx(1.0)
    assert m["max_drawdown"] == 0 and np.isnan(m["calmar"])
    assert m["volatility"] < 0.01          # ~0: only the partial last day differs
    assert max_drawdown(hourly([100, 120, 90, 130, 65])) == pytest.approx(0.5)


def test_performance_trading_stats_and_benchmark_relative():
    eq = hourly(np.linspace(100, 110, 24 * 60))
    fills = pd.DataFrame({
        "time": eq.index[[10, 20, 30, 40]], "side": ["buy", "sell", "buy", "sell"],
        "notional": [50.0, 50.0, 40.0, 40.0], "fee": [0.2, 0.2, 0.16, 0.16],
        "realized_pnl": [0.0, 1.5, 0.0, -0.5]})
    bench = hourly(np.linspace(100, 105, 24 * 60))
    m = performance(eq, fills, benchmarks={"btc_hold": bench})
    assert m["trades"] == 4 and m["win_rate"] == 0.5
    assert m["fees"] == pytest.approx(0.72)
    years = (eq.index[-1] - eq.index[0]) / pd.Timedelta(days=365.25)
    assert m["turnover"] == pytest.approx(180 / eq.mean() / years)
    assert m["excess_cagr_vs_btc_hold"] > 0 and m["info_ratio_vs_btc_hold"] > 0


def test_period_table_compounds_to_total():
    rng = np.random.default_rng(3)
    curve = hourly(100 * np.exp(np.cumsum(rng.normal(0, 0.003, 24 * 800))), "2022-03-15")
    table = period_table({"s": curve}, "YE")
    assert list(table["period"]) == ["2022", "2023", "2024"]
    assert np.prod(1 + table["return"]) - 1 == pytest.approx(curve.iloc[-1] / curve.iloc[0] - 1)


def test_walk_forward_splits():
    s = walk_forward_splits(pd.Timestamp("2021-01-01", tz="UTC"),
                            pd.Timestamp("2024-07-01", tz="UTC"),
                            train=pd.DateOffset(years=1), test=pd.DateOffset(years=1))
    assert [(x.test_start.year, x.test_end.strftime("%Y-%m")) for x in s] == [
        (2022, "2023-01"), (2023, "2024-01"), (2024, "2024-07")]
    assert all(x.train_end == x.test_start and x.train_start.year == 2021 for x in s)
    rolling = walk_forward_splits(pd.Timestamp("2021-01-01", tz="UTC"),
                                  pd.Timestamp("2024-01-01", tz="UTC"),
                                  train=pd.DateOffset(years=1), test=pd.DateOffset(years=1),
                                  expanding=False)
    assert [x.train_start.year for x in rolling] == [2021, 2022]


# -------------------------------------------------------------------------- CLI
def test_cli_backtest_end_to_end(minutes, tmp_path, capsys):
    data_root = tmp_path / "data"
    store = OhlcvStore.processed(data_root / "processed", "binance")
    for asset, df in minutes.items():
        store.upsert("1m", f"{asset}/USDT", df)
    cfg = tmp_path / "settings.yaml"
    cfg.write_text(yaml.safe_dump({
        "ingestion": {"assets": list(ASSETS), "timeframes": ["1m"]},
        "paths": {"data_root": str(data_root)},
        "features": {"holdout_start": "2024-02-20",
                     "market_index": {"lookback_days": 10, "min_lookback_days": 3,
                                      "rebalance_months": 1}},
        "backtest": {"period": "ME", "variants": {"breaker": {"circuit_breaker": True}}},
    }))
    base = ["--config", str(cfg), "--log-level", "WARNING"]
    assert cli.main([*base, "backtest"]) == 1                      # features not built
    assert cli.main([*base, "features", "build"]) == 0
    capsys.readouterr()
    assert cli.main([*base, "backtest", "--start", "2024-02-01"]) == 0
    out = capsys.readouterr().out
    assert "Research backtest 2024-02-01 00:00 -> 2024-02-19 23:00" in out
    for name in ("equal_weight", "momentum", "volatility_adjusted", "btc_hold",
                 "market_index", "equal_weight_hold"):
        assert name in out
    run_dir = next((data_root / "backtests").iterdir())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["holdout"] is False and len(manifest["strategies"]) == 6
    assert "momentum@breaker" in manifest["strategies"] and "momentum@breaker" in out
    metrics = pd.read_parquet(run_dir / "metrics.parquet")
    assert set(metrics["name"]) >= {"equal_weight", "btc_hold", "market_index"}
    with gzip.open(run_dir / "momentum" / "decisions.jsonl.gz", "rt") as fh:
        first = json.loads(fh.readline())
    assert first["strategy"] == "momentum" and first["time"].startswith("2024-02-01")
    assert cli.main([*base, "backtest", "--start", "2024-02-25"]) == 2   # in hold-out
    assert cli.main([*base, "backtest", "--holdout", "--no-save",
                     "--strategies", "equal_weight"]) == 0
    assert "HOLD-OUT backtest 2024-02-20 00:00" in capsys.readouterr().out
