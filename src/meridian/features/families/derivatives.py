"""Perpetual-futures positioning (USD-M), from ``meridian bulk``. Historical test only.

The live futures API is geo-blocked from this PC, so these features cannot be used live
unless another source is chosen; this family only measures whether they would help.
Open interest and long/short ratios exist for ETH, SOL, BNB and XRP only from
2021-12 (BTC from 2020-09); earlier rows are NaN.

* basis: the premium index ((perp - spot index) / index), as level and as a z-score
  against its own week: crowded longs pay a premium.
* funding: the last settled rate and its 7-day mean (what longs pay shorts).
* open interest: log changes over 1h and 24h, and its size relative to 24h spot volume.
* long/short: log of the account long/short ratio and of the taker buy/sell ratio.
* perp activity: log(perp / spot 24h volume) and the perp taker imbalance over 1h.
Every input is a ratio or a log change, so the features are scale-free.
"""

from __future__ import annotations

import numpy as np

from meridian.features.families import Family, register
from meridian.features.minute import MinutePanel, _clean, _roll, minutes_of

FEATURES = {
    "basis_1h": "mean premium index over 1 hour",
    "basis_z_7d": "(1h basis - 7-day mean) / 7-day sd",
    "funding_last": "last settled funding rate",
    "funding_7d": "mean settled funding rate over 7 days (21 settlements)",
    "oi_change_1h": "log change in open interest over 1 hour",
    "oi_change_24h": "log change in open interest over 24 hours",
    "oi_to_volume": "log(open interest value / 24h spot quote volume)",
    "account_ls": "log account long/short ratio",
    "taker_ls": "log taker buy/sell volume ratio (5-minute)",
    "perp_spot_volume": "log(perp / spot quote volume), 24h",
    "perp_taker_imb_1h": "perp taker buy share minus 1/2, 1 hour",
}


def compute(p: MinutePanel) -> dict:
    n1h, n24, n7d = minutes_of("1h"), minutes_of("24h"), minutes_of("7d")
    prem = p["premium.close"]
    b1h = _roll(prem, n1h).mean()
    out = {"basis_1h": b1h,
           "basis_z_7d": _clean((b1h - _roll(prem, n7d).mean()) / _roll(prem, n7d).std())}
    rate = p["funding.rate"]
    out["funding_last"] = rate
    settled = rate.where(rate.ne(rate.shift(1)))
    out["funding_7d"] = settled.rolling(n7d, min_periods=15).mean().ffill(limit=9 * 60)
    oi = np.log(p["metrics.oi"])
    out["oi_change_1h"] = oi - oi.shift(n1h)
    out["oi_change_24h"] = oi - oi.shift(n24)
    spot24 = _roll(p["quote_volume"], n24).sum()
    out["oi_to_volume"] = _clean(np.log(p["metrics.oi_value"] / spot24))
    out["account_ls"] = _clean(np.log(p["metrics.account_ls"]))
    out["taker_ls"] = _clean(np.log(p["metrics.taker_ls_vol"]))
    perp24 = _roll(p["perp.quote_volume"], n24).sum()
    out["perp_spot_volume"] = _clean(np.log(perp24 / spot24))
    tb, tv = (_roll(p["perp.taker_buy_quote_volume"], n1h).sum(),
              _roll(p["perp.quote_volume"], n1h).sum())
    out["perp_taker_imb_1h"] = _clean(tb / tv - 0.5)
    return out


register(Family("derivatives", 4, "perp basis, funding, open interest, long/short (history)",
                FEATURES, compute, lookback="7d",
                needs=("premium", "funding", "metrics", "perp")))
