"""Performance metrics and walk-forward period tools.

Conventions: returns are simple returns; risk metrics use daily returns (equity at the
last decision of each UTC day) annualized with 365 days, because crypto trades every day.
The risk-free rate is 0. Max drawdown is reported as a positive fraction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365.0
YEAR = pd.Timedelta(days=365.25)


def daily_returns(equity: pd.Series) -> pd.Series:
    daily = equity.dropna().resample("1D").last().dropna()
    return daily.pct_change().dropna()


def max_drawdown(equity: pd.Series) -> float:
    e = equity.dropna()
    return float(-(e / e.cummax() - 1).min()) if len(e) else np.nan


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den and np.isfinite(den) and den > 0 else np.nan


def performance(equity: pd.Series, fills: pd.DataFrame | None = None,
                exposure: pd.Series | None = None,
                benchmarks: dict[str, pd.Series] | None = None) -> dict[str, float]:
    """Metrics for one equity curve. ``fills`` adds trading statistics; ``benchmarks``
    adds excess return and information ratio against each benchmark."""
    e = equity.dropna()
    if len(e) < 2:
        raise ValueError("need at least two equity points")
    years = (e.index[-1] - e.index[0]) / YEAR
    total = e.iloc[-1] / e.iloc[0] - 1
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else np.nan
    r = daily_returns(e)
    vol = r.std() * np.sqrt(DAYS_PER_YEAR)
    downside = np.sqrt((r.clip(upper=0) ** 2).mean()) * np.sqrt(DAYS_PER_YEAR)
    mdd = max_drawdown(e)
    out = {
        "start_equity": float(e.iloc[0]), "end_equity": float(e.iloc[-1]),
        "total_return": float(total), "cagr": float(cagr), "volatility": float(vol),
        "sharpe": _ratio(r.mean() * DAYS_PER_YEAR, vol),
        "sortino": _ratio(r.mean() * DAYS_PER_YEAR, downside),
        "max_drawdown": mdd, "calmar": _ratio(cagr, mdd),
    }
    if exposure is not None:
        out["avg_exposure"] = float(exposure.reindex(e.index).mean())
    if fills is not None:
        in_period = fills[(fills["time"] > e.index[0]) & (fills["time"] <= e.index[-1])] \
            if len(fills) else fills
        sells = in_period[in_period["side"] == "sell"] if len(in_period) else in_period
        traded = float(in_period["notional"].sum()) if len(in_period) else 0.0
        out.update({
            "trades": int(len(in_period)),
            "turnover": _ratio(traded / e.mean(), years),   # traded value / avg equity / year
            "fees": float(in_period["fee"].sum()) if len(in_period) else 0.0,
            "win_rate": float((sells["realized_pnl"] > 0).mean()) if len(sells) else np.nan,
        })
    for name, bench in (benchmarks or {}).items():
        b = bench.reindex(e.index).dropna()
        if len(b) < 2:
            continue
        b_total = b.iloc[-1] / b.iloc[0] - 1
        b_cagr = (1 + b_total) ** (1 / years) - 1 if years > 0 and b_total > -1 else np.nan
        active = (r - daily_returns(b)).dropna()
        out[f"excess_cagr_vs_{name}"] = float(cagr - b_cagr)
        out[f"info_ratio_vs_{name}"] = _ratio(active.mean() * DAYS_PER_YEAR,
                                              active.std() * np.sqrt(DAYS_PER_YEAR))
    return out


@dataclass(frozen=True)
class Split:
    train_start: pd.Timestamp
    train_end: pd.Timestamp        # exclusive
    test_start: pd.Timestamp
    test_end: pd.Timestamp         # exclusive


def walk_forward_splits(start: pd.Timestamp, end: pd.Timestamp, *, train: pd.DateOffset,
                        test: pd.DateOffset, expanding: bool = True) -> list[Split]:
    """Chronological train/test windows: each test window directly follows its training
    window and test windows never overlap. Expanding windows keep the original start."""
    splits = []
    train_start, test_start = start, start + train
    while test_start < end:
        test_end = min(test_start + test, end)
        splits.append(Split(train_start, test_start, test_start, test_end))
        test_start = test_end
        if not expanding:
            train_start = test_start - train
    return splits


def period_bounds(index: pd.DatetimeIndex, freq: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Calendar periods covering ``index``: [(start, end_exclusive), ...]."""
    first, last = index[0], index[-1]
    edges = pd.date_range(first.normalize(), last, freq=freq.replace("E", "S"))
    edges = [e for e in edges if e > first]
    starts = [first, *edges]
    ends = [*edges, last + pd.Timedelta(microseconds=1)]
    return list(zip(starts, ends, strict=True))


def period_table(curves: dict[str, pd.Series], freq: str = "YE") -> pd.DataFrame:
    """Per-period return, Sharpe and max drawdown for each curve. Each period starts from
    the last value of the previous period, so period returns compound to the total."""
    index = next(iter(curves.values())).index
    rows = []
    for start, end in period_bounds(index, freq):
        for name, curve in curves.items():
            prev = curve[curve.index < start].tail(1)
            seg = pd.concat([prev, curve[(curve.index >= start) & (curve.index < end)]])
            seg = seg.dropna()
            if len(seg) < 2:
                continue
            r = daily_returns(seg)
            vol = r.std() * np.sqrt(DAYS_PER_YEAR)
            rows.append({"period": start.strftime("%Y-%m" if freq != "YE" else "%Y"),
                         "name": name, "return": seg.iloc[-1] / seg.iloc[0] - 1,
                         "sharpe": _ratio(r.mean() * DAYS_PER_YEAR, vol),
                         "max_drawdown": max_drawdown(seg)})
    return pd.DataFrame(rows)
