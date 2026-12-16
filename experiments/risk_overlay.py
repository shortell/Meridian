"""Experiment: which risk layers help? (Milestone 4b)

Runs every baseline strategy under a grid of portfolio risk settings over the research
period only (2020-08-11 to 2024-12-31; the 2025+ hold-out is never loaded) and reports
metrics on two windows:

* select: 2020-08-11 .. 2022-12-31 - settings are chosen here;
* check:  2023-01-01 .. 2024-12-31 - the choice is confirmed here, not re-optimized.

Usage:  uv run python experiments/risk_overlay.py
Writes: experiments/results/risk_overlay_<UTC stamp>.csv (and prints a summary).
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from meridian.backtesting.market_data import load_market_data
from meridian.backtesting.metrics import performance
from meridian.backtesting.run import load_index_level, run_strategies
from meridian.config import load_settings
from meridian.features.build import load_features
from meridian.ingestion.store import OhlcvStore

OFF = {"vol_target": {"enabled": False}, "drawdown_scaling": {"enabled": False},
       "kill_switch": {"enabled": False}, "circuit_breaker": False}
DD_A = {"enabled": True, "start": 0.10, "end": 0.25, "floor": 0.5, "peak_window": "180d"}
DD_B = {"enabled": True, "start": 0.15, "end": 0.35, "floor": 0.5, "peak_window": "180d"}
DD_ATH = {**DD_A, "peak_window": ""}

GRID: dict[str, dict] = {
    "breaker15": {"circuit_breaker": True},
    "vt30": {"vol_target": {"enabled": True, "target": 0.30}},
    "vt40": {"vol_target": {"enabled": True, "target": 0.40}},
    "vt50": {"vol_target": {"enabled": True, "target": 0.50}},
    "vt60": {"vol_target": {"enabled": True, "target": 0.60}},
    "ddA": {"drawdown_scaling": DD_A},
    "ddB": {"drawdown_scaling": DD_B},
    "ddA_ath": {"drawdown_scaling": DD_ATH},
    "vt40_ddA": {"vol_target": {"enabled": True, "target": 0.40}, "drawdown_scaling": DD_A},
    "vt50_ddA": {"vol_target": {"enabled": True, "target": 0.50}, "drawdown_scaling": DD_A},
    "ks35": {"kill_switch": {"enabled": True, "max_drawdown": 0.35}},
    "ks50": {"kill_switch": {"enabled": True, "max_drawdown": 0.50}},
}
WINDOWS = {"select": ("2020-08-11", "2023-01-01"), "check": ("2023-01-01", "2025-01-01"),
           "full": ("2020-08-11", "2025-01-01")}
STRATEGIES = ["equal_weight", "momentum", "volatility_adjusted"]


def main() -> int:
    base = load_settings()
    settings = base.model_copy(update={
        "portfolio": base.portfolio.model_validate({**base.portfolio.model_dump(), **OFF}),
        "backtest": base.backtest.model_copy(update={"variants": GRID,
                                                     "record_decisions": False}),
    })
    features = load_features(settings, include_holdout=False)
    holdout = pd.Timestamp(settings.features.holdout_start)
    store = OhlcvStore.processed(settings.paths.processed_dir, settings.exchange.id)
    market = load_market_data(store, settings, sorted(features["asset"].unique()))
    run = run_strategies(settings, STRATEGIES, features, market,
                         index_level=load_index_level(settings), end=holdout)
    print(f"{len(run.results)} runs in {run.seconds:.0f}s", file=sys.stderr)

    rows = []
    curves = {**{n: (r.equity["equity"], r.fills, r.equity["invested"], r.halted_at)
                 for n, r in run.results.items()},
              **{c: (run.benchmarks[c], None, None, None) for c in run.benchmarks}}
    for name, (eq, fills, inv, halted) in curves.items():
        strategy, _, variant = name.partition("@")
        for window, (a, b) in WINDOWS.items():
            lo, hi = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")
            e = eq[(eq.index >= lo) & (eq.index < hi)]
            f = None if fills is None else fills[(fills["time"] >= lo) & (fills["time"] < hi)]
            x = None if inv is None else inv.reindex(e.index)
            m = performance(e, f, x)
            rows.append({"strategy": strategy, "variant": variant or
                         ("none" if strategy in STRATEGIES else "benchmark"),
                         "window": window, **m,
                         "kill_switch_at": "" if halted is None else halted.isoformat()})
    out = pd.DataFrame(rows)
    path = Path(__file__).parent / "results"
    path.mkdir(exist_ok=True)
    file = path / f"risk_overlay_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.csv"
    out.to_csv(file, index=False)
    cols = ["cagr", "volatility", "sharpe", "max_drawdown", "calmar", "avg_exposure",
            "turnover", "fees"]
    for window in WINDOWS:
        t = out[out["window"] == window].set_index(["strategy", "variant"])
        t = t[[c for c in cols if c in t.columns]]
        print(f"\n=== {window} {WINDOWS[window]} ===")
        print(t.to_string(float_format=lambda v: f"{v:,.3f}"))
    trips = out.loc[out["kill_switch_at"] != "", ["strategy", "variant", "kill_switch_at"]]
    print("\nKill switch trips:\n" + trips.drop_duplicates().to_string(index=False))
    print(f"\nSaved {file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
