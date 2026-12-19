"""Explicit lead-lag: BTC's and the market's very recent moves as inputs for every coin.

The base set only sees BTC indirectly (relative returns, 24h beta). If BTC leads the alts
by minutes, its last 1-15 minutes should help forecast them. Also the lagged cross-
correlations that measure the lead directly, and the coin's own move net of BTC beta.
"""

from __future__ import annotations

import numpy as np

from meridian.features.families import Family, register
from meridian.features.minute import MinutePanel, _broadcast, _clean, _roll, minutes_of

FEATURES = {
    "btc_ret_1m": "BTC log return over the last minute",
    "btc_ret_5m": "BTC log return over 5 minutes",
    "btc_ret_15m": "BTC log return over 15 minutes",
    "mkt_ret_5m": "equal-weight market log return over 5 minutes",
    "mkt_ret_15m": "equal-weight market log return over 15 minutes",
    "btc_lead_corr_24h": "24h correlation of this coin's 1m return with BTC's previous one",
    "coin_lead_corr_24h": "24h correlation of BTC's 1m return with this coin's previous one",
    "idio_ret_15m": "15m return minus 24h-beta x BTC's 15m return",
    "idio_ret_1h": "1h return minus 24h-beta x BTC's 1h return",
}


def compute(p: MinutePanel) -> dict:
    lc = np.log(p["close"])
    r1 = lc.diff()
    n24 = minutes_of("24h")
    mkt_r1 = r1.mean(axis=1).where(r1.notna().all(axis=1))
    out = {f"mkt_ret_{w}": _broadcast(_roll(mkt_r1, minutes_of(w)).sum(), lc)
           for w in ("5m", "15m")}
    if p.benchmark not in lc.columns:
        nan = lc * np.nan
        out.update({k: nan for k in FEATURES if k not in out})
        return out
    lb = lc[p.benchmark]
    b = r1[p.benchmark]
    for w in ("1m", "5m", "15m"):
        out[f"btc_ret_{w}"] = _broadcast(lb - lb.shift(minutes_of(w)), lc)
    out["btc_lead_corr_24h"] = _roll(r1, n24).corr(b.shift(1))
    out["coin_lead_corr_24h"] = _roll(r1.shift(1), n24).corr(b)
    beta = _roll(r1, n24).cov(b).div(_roll(b, n24).var(), axis=0)
    for w in ("15m", "1h"):
        k = minutes_of(w)
        ret = lc - lc.shift(k)
        out[f"idio_ret_{w}"] = ret - beta.mul(lb - lb.shift(k), axis=0)
    return {k: _clean(v) for k, v in out.items()}


register(Family("leadlag", 1, "BTC and market lead-lag, idiosyncratic moves", FEATURES,
                compute, lookback="24h"))
