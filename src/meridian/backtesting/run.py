"""Run several strategies plus benchmarks over one period, and save the results.

Output (``data/backtests/<run id>/``)::

    manifest.json               period, strategies, config, feature-set and git versions
    metrics.parquet / .csv      one row per strategy and benchmark
    periods.parquet             per-period (walk-forward) return, Sharpe and drawdown
    benchmarks.parquet          benchmark equity curves
    <strategy>/equity.parquet   equity, cash, invested share and weights per decision time
    <strategy>/fills.parquet    trade ledger (fills incl. fees and realized P&L)
    <strategy>/rejections.parquet
    <strategy>/decisions.jsonl.gz  one audit record per decision
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from meridian.backtesting.benchmarks import compute_benchmarks
from meridian.backtesting.engine import BacktestResult, run_backtest
from meridian.backtesting.market_data import MarketData
from meridian.backtesting.metrics import performance, period_table
from meridian.config import PortfolioConfig, Settings
from meridian.features.build import git_commit, output_dir, read_manifest
from meridian.ingestion.store import atomic_write_parquet
from meridian.strategies import build_strategy

logger = logging.getLogger(__name__)


@dataclass
class BacktestRun:
    results: dict[str, BacktestResult]
    benchmarks: pd.DataFrame
    metrics: pd.DataFrame
    periods: pd.DataFrame
    start: pd.Timestamp
    end: pd.Timestamp
    holdout: bool
    seconds: float


def load_index_level(settings: Settings) -> pd.Series | None:
    path = output_dir(settings) / "market_index.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path, columns=["time", "level"])
    return df.set_index("time")["level"]


VARIANT_SEP = "@"


def _merge(base: dict, overrides: dict) -> dict:
    out = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def with_portfolio(settings: Settings, overrides: dict) -> Settings:
    """``settings`` with portfolio fields replaced (nested dicts merged, then validated)."""
    portfolio = PortfolioConfig.model_validate(
        _merge(settings.portfolio.model_dump(), overrides))
    return settings.model_copy(update={"portfolio": portfolio})


def _job(args: tuple) -> BacktestResult:
    """One backtest (top-level so worker processes can run it)."""
    label, name, settings, features, market, start, end = args
    t0 = time.perf_counter()
    result = run_backtest(build_strategy(name, settings), features, market, settings,
                          start=start, end=end, label=label)
    logger.info("%s backtest took %.1fs", label, time.perf_counter() - t0)
    return result


def run_strategies(settings: Settings, strategy_names: Sequence[str], features: pd.DataFrame,
                   market: MarketData, *, index_level: pd.Series | None = None,
                   start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
                   holdout: bool = False) -> BacktestRun:
    started = time.perf_counter()
    jobs = [(name, name, settings, features, market, start, end) for name in strategy_names]
    for variant, overrides in settings.backtest.variants.items():
        changed = with_portfolio(settings, overrides)
        jobs += [(name + VARIANT_SEP + variant, name, changed, features, market, start, end)
                 for name in strategy_names]
    workers = settings.backtest.workers or min(len(jobs), os.cpu_count() or 1)
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            outputs = list(pool.map(_job, jobs))
    else:
        outputs = [_job(job) for job in jobs]
    results = {job[0]: out for job, out in zip(jobs, outputs, strict=True)}
    times = next(iter(results.values())).equity.index
    bench = compute_benchmarks(market, times, settings.portfolio.initial_capital,
                               settings.costs, index_level, settings.features.benchmark_asset)
    compare = {c: bench[c] for c in bench.columns if c != "equal_weight_hold"}

    rows = {}
    for name, res in results.items():
        rows[name] = performance(res.equity["equity"], res.fills, res.equity["invested"],
                                 compare)
        rows[name]["breaker_trips"] = res.breaker_trips
        rows[name]["kill_switch_at"] = (res.halted_at.isoformat()
                                        if res.halted_at is not None else "")
    for name in bench.columns:
        rows[name] = performance(bench[name], benchmarks={
            k: v for k, v in compare.items() if k != name})
    metrics = pd.DataFrame(rows).T
    metrics.index.name = "name"
    curves = {**{n: r.equity["equity"] for n, r in results.items()},
              **{c: bench[c] for c in bench.columns}}
    periods = period_table(curves, settings.backtest.period)
    return BacktestRun(results=results, benchmarks=bench, metrics=metrics, periods=periods,
                       start=times[0], end=times[-1], holdout=holdout,
                       seconds=time.perf_counter() - started)


def save_run(run: BacktestRun, settings: Settings, label: str = "") -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}_{'holdout' if run.holdout else 'research'}{'_' + label if label else ''}"
    out = settings.paths.backtests_dir / run_id
    out.mkdir(parents=True, exist_ok=False)
    for name, res in run.results.items():
        d = out / name
        d.mkdir()
        atomic_write_parquet(d / "equity.parquet", res.equity.reset_index())
        atomic_write_parquet(d / "fills.parquet", res.fills)
        atomic_write_parquet(d / "rejections.parquet", res.rejections)
        if res.decisions:
            with gzip.open(d / "decisions.jsonl.gz", "wt", encoding="utf-8") as fh:
                for record in res.decisions:
                    fh.write(json.dumps(record) + "\n")
    atomic_write_parquet(out / "benchmarks.parquet", run.benchmarks.rename_axis("time")
                         .reset_index())
    atomic_write_parquet(out / "metrics.parquet", run.metrics.reset_index())
    run.metrics.to_csv(out / "metrics.csv")
    atomic_write_parquet(out / "periods.parquet", run.periods)
    try:
        feature_manifest = read_manifest(settings)
    except FileNotFoundError:
        feature_manifest = {}
    manifest = {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "holdout": run.holdout,
        "period": [run.start.isoformat(), run.end.isoformat()],
        "strategies": list(run.results),
        "benchmarks": list(run.benchmarks.columns),
        "runtime_seconds": round(run.seconds, 1),
        "feature_set": {k: feature_manifest.get(k) for k in
                        ("feature_set_version", "created_at", "git_commit", "time_range")},
        "config": {k: json.loads(getattr(settings, k).model_dump_json())
                   for k in ("costs", "portfolio", "strategies", "execution", "backtest",
                             "features")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out
