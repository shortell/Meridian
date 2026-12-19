import json

import pandas as pd
import pytest
from pydantic import ValidationError

from meridian.backtesting import market_data_from_minutes, run_backtest
from meridian.config import IngestionConfig, PaperConfig, PathsConfig, Settings
from meridian.execution import Account, Order, PaperBroker
from meridian.features.build import compute_from_one_minute
from meridian.ingestion.store import OhlcvStore
from meridian.paper import PaperStore, PaperTrader
from meridian.strategies import build_strategy
from tests.unit.test_features import ASSETS, CFG, synthetic_minutes

H = pd.Timedelta(hours=1)
LAG = pd.Timedelta(minutes=1, seconds=15) + pd.Timedelta(seconds=1)   # 1m fill + 10s + 5s
T0 = pd.Timestamp("2024-02-11 21:00", tz="UTC")       # Sunday evening; Monday re-rank inside
STEPS = 7


@pytest.fixture(scope="module")
def minutes():
    return synthetic_minutes(days=40)


@pytest.fixture(scope="module")
def data_root(minutes, tmp_path_factory):
    root = tmp_path_factory.mktemp("paper") / "data"
    store = OhlcvStore.processed(root / "processed", "binance")
    for asset, df in minutes.items():
        store.upsert("1m", f"{asset}/USDT", df)
    return root


def make_settings(data_root, tmp_path, strategy="volatility_adjusted", **paper):
    return Settings(
        ingestion=IngestionConfig(assets=list(ASSETS)),
        paths=PathsConfig(data_root=data_root), features=CFG,
        paper=PaperConfig(strategy=strategy, feature_lookback_days=25,
                          portfolio=f"p{abs(hash(tmp_path)) % 10**8}", **paper),
    )


def trader(settings):
    store = OhlcvStore.processed(settings.paths.processed_dir, "binance")
    return PaperTrader(settings, store)


def run_steps(tr, start=T0, n=STEPS):
    return [tr.step(start + i * H + LAG) for i in range(n)]


def test_paper_steps_reproduce_the_backtest_exactly(minutes, data_root, tmp_path):
    settings = make_settings(data_root, tmp_path)
    tr = trader(settings)
    results = run_steps(tr)
    assert [r.decision_time for r in results] == [T0 + i * H for i in range(STEPS)]
    assert results[0].status == "traded"

    fs = compute_from_one_minute(minutes, CFG)
    md = market_data_from_minutes(minutes, "1h", 1)
    bt = run_backtest(build_strategy("volatility_adjusted", settings), fs.features, md,
                      settings, start=T0, end=T0 + STEPS * H)
    paper_equity = tr.portfolio.equity().set_index("time")
    pd.testing.assert_frame_equal(paper_equity, bt.equity, check_freq=False, rtol=1e-9)
    paper_fills = tr.portfolio.fills().reset_index(drop=True)
    pd.testing.assert_frame_equal(paper_fills, bt.fills, check_dtype=False, rtol=1e-9)
    decisions = tr.portfolio.decisions()
    assert [d["time"] for d in decisions] == [t.isoformat() for t in bt.equity.index]


def test_step_is_idempotent_and_skips_missed_hours(data_root, tmp_path):
    tr = trader(make_settings(data_root, tmp_path))
    first = tr.step(T0 + LAG)
    again = tr.step(T0 + LAG + pd.Timedelta(minutes=30))
    assert again.status == "already_done" and len(tr.portfolio.fills()) == len(first.fills)
    later = tr.step(T0 + 5 * H + LAG)                     # stopped for 4 hours
    assert later.decision_time == T0 + 5 * H
    assert list(tr.portfolio.equity()["time"]) == [T0, T0 + 5 * H]   # no retroactive trades


def test_restart_with_stateful_strategy_matches_uninterrupted_run(data_root, tmp_path):
    a = trader(make_settings(data_root, tmp_path / "a", strategy="momentum"))
    run_steps(a)
    b_settings = make_settings(data_root, tmp_path / "b", strategy="momentum")
    run_steps(trader(b_settings), n=3)
    run_steps(trader(b_settings), start=T0 + 3 * H, n=STEPS - 3)   # fresh process
    b = trader(b_settings)
    pd.testing.assert_frame_equal(a.portfolio.equity(), b.portfolio.equity())
    pd.testing.assert_frame_equal(a.portfolio.fills(), b.portfolio.fills())
    reranks = [d for d in b.portfolio.decisions() if "ranking" in d["notes"]]
    assert [d["time"] for d in reranks] == ["2024-02-12T00:00:00+00:00"]   # Monday only


def test_interrupted_step_is_rolled_back(data_root, tmp_path):
    settings = make_settings(data_root, tmp_path)
    clean = trader(make_settings(data_root, tmp_path / "clean"))
    run_steps(clean, n=3)

    tr = trader(settings)
    run_steps(tr, n=2)
    # Simulate a crash after writing step 3's ledger rows but before the commit.
    original_commit = tr.portfolio.commit
    tr.portfolio.commit = lambda state: (_ for _ in ()).throw(RuntimeError("crash"))
    with pytest.raises(RuntimeError):
        tr.step(T0 + 2 * H + LAG)
    tr.portfolio.commit = original_commit
    assert len(tr.portfolio.equity()) == 3                 # uncommitted row on disk

    resumed = trader(settings)
    resumed.step(T0 + 2 * H + LAG)                          # load() rolls back, then redoes
    pd.testing.assert_frame_equal(resumed.portfolio.equity(), clean.portfolio.equity())
    pd.testing.assert_frame_equal(resumed.portfolio.fills(), clean.portfolio.fills())
    assert len(resumed.portfolio.decisions()) == 3


def test_stale_data_makes_no_decision(data_root, tmp_path):
    tr = trader(make_settings(data_root, tmp_path))
    result = tr.step(pd.Timestamp("2024-03-15 12:00", tz="UTC"))   # data ends Feb 29
    assert result.status == "stale_data"
    assert tr.portfolio.equity().empty and tr.portfolio.fills().empty


def test_state_round_trip_and_strategy_switch_guard(data_root, tmp_path):
    settings = make_settings(data_root, tmp_path)
    tr = trader(settings)
    run_steps(tr, n=2)
    state = PaperStore(tr.portfolio.root).load()
    raw = json.loads(tr.portfolio.state_path.read_text())
    assert raw["mode"] == "paper" and raw["last_decision_time"].startswith("2024-02-11T22")
    assert state.account.cash == pytest.approx(raw["account"]["cash"])
    switched = settings.model_copy(update={"paper": settings.paper.model_copy(
        update={"strategy": "momentum"})})
    with pytest.raises(ValueError, match="new paper.portfolio name"):
        trader(switched).step(T0 + 2 * H + LAG)


def test_paper_only_guards():
    with pytest.raises(ValidationError):
        PaperConfig(mode="live")
    broker = PaperBroker(Account(cash=100.0), Settings.model_fields["costs"].default_factory())
    t = pd.Timestamp("2024-01-01 12:00", tz="UTC")
    with pytest.raises(ValueError, match="before its decision"):
        broker.submit(Order("BTC", "buy", 1.0, decision_time=t), 10.0, t - H)
    assert broker.mode == "paper"


def test_cli_paper_commands(data_root, tmp_path, capsys):
    import yaml

    from meridian import cli

    cfg = tmp_path / "settings.yaml"
    cfg.write_text(yaml.safe_dump({
        "ingestion": {"assets": list(ASSETS), "timeframes": ["1m"]},
        "paths": {"data_root": str(data_root)},
        "paper": {"portfolio": "cli_test", "feature_lookback_days": 25},
    }))
    base = ["--config", str(cfg), "--log-level", "WARNING", "paper"]
    assert cli.main([*base, "status"]) == 1                     # nothing yet
    # The synthetic data ended in 2024, so "now" has no fresh data: no decision is made.
    assert cli.main([*base, "step", "--no-sync"]) == 1
    assert "stale_data" in capsys.readouterr().out
    assert cli.main([*base, "status"]) == 0
    out = capsys.readouterr().out
    assert "'cli_test' (equal_weight, paper)" in out and "Equity 10,000.00" in out


def test_kill_switch_halts_paper_trading_until_reset_by_cli(data_root, tmp_path, capsys):
    import yaml

    from meridian import cli

    name = "kill_test"
    cfg = tmp_path / "settings.yaml"
    cfg.write_text(yaml.safe_dump({
        "ingestion": {"assets": list(ASSETS), "timeframes": ["1m"]},
        "paths": {"data_root": str(data_root)},
        "paper": {"portfolio": name, "feature_lookback_days": 25},
        "portfolio": {"kill_switch": {"enabled": True, "max_drawdown": 0.35}},
    }))
    from meridian.config import load_settings
    settings = load_settings(cfg)
    tr = trader(settings)
    run_steps(tr, n=2)
    store = PaperStore(settings.paths.paper_dir / name)
    state = store.load()
    state.risk.high_water = 1e9                      # pretend equity fell far from a peak
    store.commit(state)
    result = tr.step(T0 + 2 * H + LAG)
    assert {f.reason for f in result.fills} == {"kill_switch"}
    assert store.load().risk.halted_at == T0 + 2 * H
    assert tr.step(T0 + 3 * H + LAG).fills == []      # stays halted, buys nothing

    base = ["--config", str(cfg), "--log-level", "WARNING", "paper"]
    capsys.readouterr()
    assert cli.main([*base, "status"]) == 0
    assert "HALTED by kill switch" in capsys.readouterr().out
    assert cli.main([*base, "reset-kill-switch"]) == 1                # needs --yes
    assert store.load().risk.halted_at is not None
    assert cli.main([*base, "reset-kill-switch", "--yes"]) == 0
    assert store.load().risk.halted_at is None
    assert {f.side for f in tr.step(T0 + 4 * H + LAG).fills} == {"buy"}   # trading again
