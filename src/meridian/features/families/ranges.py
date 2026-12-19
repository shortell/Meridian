"""Volatility done properly: range estimators, jumps, tail shape.

* Parkinson and Rogers-Satchell use each minute's high and low, which carry more
  information about volatility than closes alone. The previous close stands in for the
  open (crypto trades continuously). Each is reported relative to close-to-close
  volatility, so it is scale-free and measures *intra-minute* turbulence.
* Bipower variation (Barndorff-Nielsen & Shephard) is robust to jumps, so 1 - BV/RV is
  the share of variance that came from jumps. HAR studies on Bitcoin find jump and
  signed terms help volatility forecasts at longer horizons.
"""

from __future__ import annotations

import numpy as np

from meridian.features.families import Family, register
from meridian.features.minute import MinutePanel, _clean, _roll, minutes_of

FEATURES = {
    "parkinson_ratio_1h": "log(Parkinson range vol / close-to-close vol), 1h",
    "parkinson_ratio_24h": "log(Parkinson range vol / close-to-close vol), 24h",
    "rs_ratio_24h": "log(Rogers-Satchell vol / close-to-close vol), 24h",
    "jump_share_4h": "share of 4h realized variance from jumps (1 - bipower / realized)",
    "jump_share_24h": "share of 24h realized variance from jumps",
    "signed_jump_4h": "(upside - downside semivariance) / realized variance, 4h",
    "kurtosis_ratio_24h": "log(mean r^4 / mean(r^2)^2) of 1m returns over 24h (fat tails)",
}


def compute(p: MinutePanel) -> dict:
    c, h, lo = p["close"], p["high"], p["low"]
    lc = np.log(c)
    r1 = lc.diff()
    prev = c.shift(1)
    r2 = r1 ** 2
    n = {w: minutes_of(w) for w in ("1h", "4h", "24h")}
    rv = {w: _roll(r2, n[w]).mean() for w in n}
    pk = np.log(h / lo) ** 2 / (4 * np.log(2))
    rs = np.log(h / prev) * np.log(h / c) + np.log(lo / prev) * np.log(lo / c)
    out = {f"parkinson_ratio_{w}": 0.5 * np.log(_roll(pk, n[w]).mean() / rv[w])
           for w in ("1h", "24h")}
    out["rs_ratio_24h"] = 0.5 * np.log(_roll(rs, n["24h"]).mean() / rv["24h"])
    bv = (np.pi / 2) * r1.abs() * r1.abs().shift(1)
    for w in ("4h", "24h"):
        out[f"jump_share_{w}"] = (1 - _roll(bv, n[w]).mean() / rv[w]).clip(lower=0.0)
    up = _roll(r2.where(r1 > 0, 0.0).where(r1.notna()), n["4h"]).mean()
    down = _roll(r2.where(r1 < 0, 0.0).where(r1.notna()), n["4h"]).mean()
    out["signed_jump_4h"] = (up - down) / rv["4h"]
    out["kurtosis_ratio_24h"] = np.log(_roll(r1 ** 4, n["24h"]).mean() / rv["24h"] ** 2)
    return {k: _clean(v) for k, v in out.items()}


register(Family("ranges", 1, "range-based volatility, jump share, fat tails", FEATURES,
                compute, lookback="24h"))
