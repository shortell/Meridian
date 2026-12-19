"""Long memory: 14-90 day trends, volatility-scaled momentum, distance to highs and lows.

* Time-series momentum scaled by volatility (Moskowitz, Ooi & Pedersen; crypto: Liu &
  Tsyvinski, RFS 2021 find strong time-series momentum).
* Distance to the 30/90-day high and low in daily-volatility units: the crypto version
  of the 52-week-high anchor (George & Hwang 2004), untested in crypto.
"""

from __future__ import annotations

import numpy as np

from meridian.features.families import Family, register
from meridian.features.minute import MinutePanel, _clean, _roll, minutes_of

FEATURES = {
    "ret_14d": "log return over 14 days",
    "ret_30d": "log return over 30 days",
    "ret_90d": "log return over 90 days",
    "tsmom_7d": "7d log return / (7d volatility x sqrt(minutes)): a trend t-stat",
    "tsmom_30d": "30d log return / (30d volatility x sqrt(minutes))",
    "vol_30d": "std of 1m log returns over 30 days",
    "vol_ratio_7d_30d": "log(vol_7d / vol_30d)",
    "sma_ratio_30d": "log(close / 30d simple moving average)",
    "dist_high_30d": "log(close / 30d high) in daily-volatility units (<= 0)",
    "dist_low_30d": "log(close / 30d low) in daily-volatility units (>= 0)",
    "dist_high_90d": "log(close / 90d high) in daily-volatility units",
    "dist_low_90d": "log(close / 90d low) in daily-volatility units",
    "range_pos_90d": "position of close within the 90d low-high range (0 = low, 1 = high)",
}


def compute(p: MinutePanel) -> dict:
    c = p["close"]
    lc = np.log(c)
    r1 = lc.diff()
    n = {w: minutes_of(w) for w in ("24h", "7d", "14d", "30d", "90d")}
    vol = {w: _roll(r1, n[w]).std() for w in ("24h", "7d", "30d")}
    out = {f"ret_{w}": lc - lc.shift(n[w]) for w in ("14d", "30d", "90d")}
    out["tsmom_7d"] = (lc - lc.shift(n["7d"])) / (vol["7d"] * np.sqrt(n["7d"]))
    out["tsmom_30d"] = out["ret_30d"] / (vol["30d"] * np.sqrt(n["30d"]))
    out["vol_30d"] = vol["30d"]
    out["vol_ratio_7d_30d"] = np.log(vol["7d"] / vol["30d"])
    out["sma_ratio_30d"] = np.log(c / _roll(c, n["30d"]).mean())
    day_vol = vol["24h"] * np.sqrt(n["24h"])
    for w in ("30d", "90d"):
        hi = _roll(p["high"], n[w]).max()
        lo = _roll(p["low"], n[w]).min()
        out[f"dist_high_{w}"] = np.log(c / hi) / day_vol
        out[f"dist_low_{w}"] = np.log(c / lo) / day_vol
        if w == "90d":
            out["range_pos_90d"] = np.log(c / lo) / np.log(hi / lo)
    return {k: _clean(v) for k, v in out.items()}


register(Family("memory", 1, "14-90 day trends, vol-scaled momentum, distance to highs/lows",
                FEATURES, compute, lookback="90d", extra_horizons=["3d"]))
