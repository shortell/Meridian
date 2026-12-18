"""Trade-level order flow (spot aggTrades, BTC and ETH), from ``meridian bulk``.

The 1m candles only carry total taker-buy volume. The trade file adds who traded and
how: large vs small trades, how persistent the order-flow sign is, and how bursty
trading is. Coins without trade data (SOL, BNB, XRP) get NaN for the per-coin features;
the ``btc_*`` features carry BTC's flow to every coin, which tests whether BTC's order
flow leads the alts.

* flow / whale imbalance: (buy - sell) / (buy + sell), all trades and trades above the
  previous month's 95th percentile of size (Silantyev 2019: trade-flow imbalance).
* VPIN-style toxicity (Easley, López de Prado & O'Hara): mean |buy - sell| / volume over
  5-minute buckets (time buckets: the archive was reduced to minutes).
* Kyle's lambda: slope of the 5m return on 5m signed flow (relative to its 24h mean
  volume), in units of the 24h return volatility: price impact per unit of flow.
* sign persistence: share of consecutive trades that change side (low = herding).
* reflexivity (Filimonov & Sornette; Hardiman & Bouchaud): for a stationary Hawkes
  process the Fano factor of counts in bins much longer than the excitation memory is
  1 / (1 - n)^2, so the branching ratio is n = 1 - 1 / sqrt(Fano), from 1-minute trade
  counts. Biased down when the memory is not short next to a minute, and up by
  intraday seasonality and regime shifts: a relative gauge, not a precise estimate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from meridian.features.families import Family, register
from meridian.features.minute import MinutePanel, _broadcast, _clean, _roll, minutes_of

FEATURES = {
    "flow_imb_15m": "taker (buy - sell) / total quote volume, 15 minutes",
    "flow_imb_1h": "the same, 1 hour",
    "whale_imb_1h": "imbalance of trades above last month's 95th size percentile, 1h",
    "whale_imb_24h": "the same, 24 hours",
    "huge_share_24h": "share of volume in trades above the 99.5th percentile, 24h",
    "vpin_24h": "mean |buy - sell| / volume over 5-minute buckets, 24h",
    "kyle_lambda_24h": "5m return per unit of relative signed flow, in 24h-vol units",
    "sign_flip_rate_1h": "share of consecutive trades that switch side, 1h",
    "branching_1h": "Hawkes branching ratio from the Fano factor of 1m counts, 1h",
    "branching_4h": "the same, 4 hours",
    "btc_flow_imb_15m": "BTC's flow imbalance, 15m, for every coin",
    "btc_flow_imb_1h": "BTC's flow imbalance, 1h, for every coin",
    "btc_whale_imb_1h": "BTC's whale imbalance, 1h, for every coin",
}


def _imb(buy: pd.DataFrame, sell: pd.DataFrame, n: int) -> pd.DataFrame:
    b, s = _roll(buy, n).sum(), _roll(sell, n).sum()
    return _clean((b - s) / (b + s))


def branching(n_trades: pd.DataFrame, window: int) -> pd.DataFrame:
    """n = 1 - 1/sqrt(Fano) of 1-minute trade counts over ``window`` minutes."""
    r = _roll(n_trades, window)
    fano = r.var() / r.mean()
    return _clean(1 - 1 / np.sqrt(fano.clip(lower=1.0)))


def compute(p: MinutePanel) -> dict:
    buy, sell = p["trades.buy_q"], p["trades.sell_q"]
    vol = buy + sell
    out = {f"flow_imb_{w}": _imb(buy, sell, minutes_of(w)) for w in ("15m", "1h")}
    for w in ("1h", "24h"):
        out[f"whale_imb_{w}"] = _imb(p["trades.buy_q_large"], p["trades.sell_q_large"],
                                     minutes_of(w))
    n24 = minutes_of("24h")
    huge = p["trades.buy_q_huge"] + p["trades.sell_q_huge"]
    out["huge_share_24h"] = _clean(_roll(huge, n24).sum() / _roll(vol, n24).sum())
    on5 = pd.Series(p.index.minute % 5 == 0, index=p.index)
    signed5 = _roll(buy - sell, 5).sum().where(on5, axis=0)
    vol5 = _roll(vol, 5).sum().where(on5, axis=0)
    out["vpin_24h"] = _clean(_roll5(signed5.abs() / vol5, n24).mean())
    lc = np.log(p["close"])
    r5 = (lc - lc.shift(5)).where(on5, axis=0)
    x = signed5 / _roll5(vol5, n24).mean()
    both = r5.notna() & x.notna()
    r5, x = r5.where(both), x.where(both)
    cov = _roll5(r5 * x, n24).mean() - _roll5(r5, n24).mean() * _roll5(x, n24).mean()
    varx = _roll5(x * x, n24).mean() - _roll5(x, n24).mean() ** 2
    sd = _roll5(r5, n24).std()
    out["kyle_lambda_24h"] = _clean(cov / varx / sd)
    n1h = minutes_of("1h")
    out["sign_flip_rate_1h"] = _clean(_roll(p["trades.flips"], n1h).sum()
                                      / _roll(p["trades.n"], n1h).sum())
    for w in ("1h", "4h"):
        out[f"branching_{w}"] = branching(p["trades.n"], minutes_of(w))
    bench = p.benchmark
    for name, src in (("btc_flow_imb_15m", "flow_imb_15m"), ("btc_flow_imb_1h", "flow_imb_1h"),
                      ("btc_whale_imb_1h", "whale_imb_1h")):
        col = out[src][bench] if bench in out[src] else out[src].iloc[:, 0] * np.nan
        out[name] = _broadcast(col, lc)
    return out


def _roll5(df: pd.DataFrame, n: int):
    """Rolling window over values present only every 5th minute (90% coverage)."""
    return df.rolling(n, min_periods=int(0.9 * n / 5))


register(Family("trades", 4, "order flow from spot trades (BTC, ETH; BTC's flow for all)",
                FEATURES, compute, lookback="24h", needs=("trades",)))
