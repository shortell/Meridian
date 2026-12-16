"""Passive benchmarks, on the same time grid and capital as the strategies.

* ``btc_hold``          - all capital into BTC at the first decision, held (entry costs paid).
* ``equal_weight_hold`` - capital split equally across assets priced at the first decision,
                          bought once and never rebalanced (entry costs paid).
* ``market_index``      - the S&P-style market index rebased to the starting capital
                          (a theoretical index: no trading costs).

Benchmarks are fully invested and ignore the portfolio limits on purpose: they show what
passive exposure would have done.
"""

from __future__ import annotations

import pandas as pd

from meridian.backtesting.market_data import MarketData
from meridian.config import CostsConfig


def _hold(allocations: dict[str, float], market: MarketData, times: pd.DatetimeIndex,
          capital: float, costs: CostsConfig) -> pd.Series:
    t0 = times[0]
    value = pd.Series(0.0, index=times)
    prices = market.close.ffill().reindex(times)
    for asset, share in allocations.items():
        fill = market.fill.at[t0, asset]
        if not fill > 0:
            fill = market.close.at[t0, asset]
        qty = capital * share / (fill * (1 + costs.slippage_rate) * (1 + costs.fee_rate))
        value += qty * prices[asset]
    return value


def compute_benchmarks(market: MarketData, times: pd.DatetimeIndex, capital: float,
                       costs: CostsConfig, index_level: pd.Series | None = None,
                       benchmark_asset: str = "BTC") -> pd.DataFrame:
    """Benchmark equity curves indexed by ``times`` (decision times)."""
    t0 = times[0]
    out: dict[str, pd.Series] = {}
    if benchmark_asset in market.close.columns:
        out[f"{benchmark_asset.lower()}_hold"] = _hold({benchmark_asset: 1.0}, market, times,
                                                       capital, costs)
    listed = [a for a in market.close.columns if pd.notna(market.close.at[t0, a])]
    out["equal_weight_hold"] = _hold({a: 1 / len(listed) for a in listed}, market, times,
                                     capital, costs)
    if index_level is not None:
        level = index_level.reindex(times).ffill()
        first = level.first_valid_index()
        if first is not None:
            out["market_index"] = capital * level / level[first]
    return pd.DataFrame(out, index=times)
