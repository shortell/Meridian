"""Read-only data access for the dashboard.

Everything here reads what the trading system wrote (paper portfolios, backtest runs,
stored candles) and computes display series. No trading logic lives here: valuation uses
``meridian.paper.valuation`` and the metrics come from ``meridian.backtesting.metrics``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from meridian.backtesting.metrics import daily_returns, performance
from meridian.config import Settings
from meridian.ingestion.store import OhlcvStore
from meridian.paper import PaperState, PaperStore
from meridian.paper.valuation import Valuation, latest_prices, value_account


def drawdown(equity: pd.Series) -> pd.Series:
    """Drawdown from the running peak, as a negative fraction (0 at new highs)."""
    e = equity.dropna()
    return e / e.cummax() - 1


def daily_close(series: pd.Series) -> pd.Series:
    """Last value of each UTC day: thins hourly curves for display."""
    return series.dropna().resample("1D").last().dropna()


# ----------------------------------------------------------------------- paper
@dataclass
class PaperView:
    state: PaperState
    valuation: Valuation | None      # None if a held asset has no stored price
    equity: pd.DataFrame             # per decision: equity, cash, invested, weights
    fills: pd.DataFrame
    rejections: pd.DataFrame
    decisions: list[dict]

    @property
    def total_return(self) -> float | None:
        if self.valuation is None:
            return None
        return self.valuation.equity / self.state.initial_capital - 1

    def equity_curve(self) -> pd.Series:
        """Equity at each decision, plus the current valuation as the last point."""
        if self.equity.empty:
            return pd.Series(dtype="float64")
        curve = self.equity.set_index("time")["equity"]
        v = self.valuation
        if v is not None and v.priced_at is not None and v.priced_at > curve.index[-1]:
            curve = pd.concat([curve, pd.Series({v.priced_at: v.equity})])
        return curve

    def metrics(self) -> dict[str, float] | None:
        curve = self.equity_curve()
        if len(curve) < 2:
            return None
        return performance(curve, self.fills if len(self.fills) else None)


def list_paper_portfolios(settings: Settings) -> list[str]:
    root = settings.paths.paper_dir
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "state.json").exists())


def load_paper(settings: Settings, name: str, market_store: OhlcvStore,
               max_decisions: int = 200) -> PaperView:
    store = PaperStore(settings.paths.paper_dir / name)
    state = store.load()
    try:
        valuation = value_account(state.account, latest_prices(
            market_store, settings, state.account.positions))
    except ValueError:
        valuation = None
    return PaperView(state=state, valuation=valuation, equity=store.equity(),
                     fills=store.fills(), rejections=store.rejections(),
                     decisions=store.decisions(last=max_decisions))


def allocation(view: PaperView) -> pd.Series:
    """Current weights including cash (sums to 1)."""
    v = view.valuation
    if v is None:
        return pd.Series(dtype="float64")
    weights = v.positions["weight"].astype("float64") if len(v.positions) else \
        pd.Series(dtype="float64")
    return pd.concat([weights, pd.Series({"Cash": v.cash / v.equity})])


def decision_table(decisions: list[dict]) -> pd.DataFrame:
    """One row per decision: time, trades with reasons, skips, notes."""
    rows = []
    for d in reversed(decisions):
        trades = ", ".join(f"{t['side']} {t['asset']} {t['value']:,.0f} ({t['reason']})"
                           for t in d["trades"])
        skips = ", ".join(f"{s['asset']} ({s['reason']})" for s in d["skipped"])
        rows.append({"time": pd.Timestamp(d["time"]), "equity": d["equity"],
                     "drawdown": d["drawdown"], "trades": trades or "-",
                     "skipped": skips or "-",
                     "notes": "; ".join(f"{k}: {v}" for k, v in d["notes"].items()) or "-"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ backtests
@dataclass
class BacktestView:
    path: Path
    manifest: dict
    metrics: pd.DataFrame            # index = run / benchmark name
    periods: pd.DataFrame
    curves: pd.DataFrame             # daily equity, one column per strategy / benchmark

    @property
    def strategies(self) -> list[str]:
        return list(self.manifest["strategies"])

    @property
    def benchmarks(self) -> list[str]:
        return list(self.manifest["benchmarks"])


def list_backtest_runs(settings: Settings) -> list[Path]:
    root = settings.paths.backtests_dir
    if not root.exists():
        return []
    return sorted((p for p in root.iterdir() if (p / "manifest.json").exists()),
                  reverse=True)


def load_backtest(path: Path) -> BacktestView:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    metrics = pd.read_parquet(path / "metrics.parquet").set_index("name")
    periods = pd.read_parquet(path / "periods.parquet")
    curves = {}
    for name in manifest["strategies"]:
        eq = pd.read_parquet(path / name / "equity.parquet", columns=["time", "equity"])
        curves[name] = daily_close(eq.set_index("time")["equity"])
    bench = pd.read_parquet(path / "benchmarks.parquet").set_index("time")
    for name in bench.columns:
        curves[name] = daily_close(bench[name])
    return BacktestView(path=path, manifest=manifest, metrics=metrics, periods=periods,
                        curves=pd.DataFrame(curves))


# --------------------------------------------------------------------- market
def recent_prices(market_store: OhlcvStore, settings: Settings, asset: str,
                  hours: int = 24) -> pd.DataFrame:
    """Recent 1m candles (timestamp = candle open, close) for the live price chart."""
    tf = settings.features.base_timeframe
    symbol = settings.symbol_for(asset)
    _, last_open = market_store.bounds(tf, symbol)
    if last_open is None:
        return pd.DataFrame(columns=["timestamp", "close"])
    df = market_store.read(tf, symbol, start=last_open - pd.Timedelta(hours=hours))
    return df[["timestamp", "close"]]


__all__ = [
    "BacktestView",
    "PaperView",
    "allocation",
    "daily_close",
    "daily_returns",
    "decision_table",
    "drawdown",
    "list_backtest_runs",
    "list_paper_portfolios",
    "load_backtest",
    "load_paper",
    "recent_prices",
]
