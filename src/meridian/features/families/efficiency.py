"""Market-efficiency gauges: is the recent path trending, mean-reverting or random?

* Variance ratio (Lo & MacKinlay): Var(q-minute returns) / (q x Var(1m returns)).
  Above 1 = trending, below 1 = mean-reverting.
* Hurst exponent from aggregated variance across scales (0.5 = random walk).
* Kaufman efficiency ratio: net move / total distance travelled.
* Lag-1 autocorrelation of returns.
* Permutation entropy (Bandt & Pompe), order 3: how predictable the ordering of
  consecutive prices is (1 = fully random, lower = more structure).

These tell a model *when* its reversal signals tend to work.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from meridian.features.families import Family, register
from meridian.features.minute import MinutePanel, _clean, _roll, minutes_of

FEATURES = {
    "var_ratio_15m_7d": "log variance ratio of 15m vs 1m returns over 7d",
    "var_ratio_60m_7d": "log variance ratio of 60m vs 1m returns over 7d",
    "hurst_7d": "Hurst exponent from the variance of 5m vs 4h returns over 7d",
    "efficiency_1h": "|1h net move| / sum of |1m moves| over 1h",
    "efficiency_24h": "|24h net move| / sum of |1m moves| over 24h",
    "autocorr_1m_24h": "lag-1 autocorrelation of 1m returns over 24h",
    "autocorr_5m_7d": "lag-1 autocorrelation of 5m returns over 7d",
    "perm_entropy_1h": "order-3 permutation entropy of 1m closes over 1h (0-1)",
    "perm_entropy_24h": "order-3 permutation entropy of 1m closes over 24h (0-1)",
}


def ordinal_pattern(lc: pd.DataFrame) -> pd.DataFrame:
    """Order-3 ordinal pattern id (0-7 code; 6 reachable) of (x[t-2], x[t-1], x[t])."""
    a, b = lc.shift(2), lc.shift(1)
    code = (a < b).astype("float64") * 4 + (b < lc).astype("float64") * 2 \
        + (a < lc).astype("float64")
    return code.where(a.notna() & b.notna() & lc.notna())


def permutation_entropy(lc: pd.DataFrame, n: int) -> pd.DataFrame:
    pat = ordinal_pattern(lc)
    counts = [_roll((pat == k).astype("float64").where(pat.notna()), n).sum()
              for k in range(8)]
    total = sum(counts)
    ent = sum(-(c / total) * np.log((c / total).where(c > 0, 1.0)) for c in counts)
    return ent / np.log(6)


def compute(p: MinutePanel) -> dict:
    lc = np.log(p["close"])
    r1 = lc.diff()
    n = {w: minutes_of(w) for w in ("1h", "24h", "7d")}
    var1 = _roll(r1, n["7d"]).var()
    out = {}
    for q in (15, 60):
        out[f"var_ratio_{q}m_7d"] = np.log(_roll(lc - lc.shift(q), n["7d"]).var() / (q * var1))
    v5 = _roll(lc - lc.shift(5), n["7d"]).var()
    v240 = _roll(lc - lc.shift(240), n["7d"]).var()
    out["hurst_7d"] = 0.5 * np.log(v240 / v5) / np.log(240 / 5)
    for w in ("1h", "24h"):
        out[f"efficiency_{w}"] = (lc - lc.shift(n[w])).abs() / _roll(r1.abs(), n[w]).sum()
    out["autocorr_1m_24h"] = _roll(r1, n["24h"]).corr(r1.shift(1))
    r5 = lc - lc.shift(5)
    out["autocorr_5m_7d"] = _roll(r5, n["7d"]).corr(r5.shift(5))
    for w in ("1h", "24h"):
        out[f"perm_entropy_{w}"] = permutation_entropy(lc, n[w])
    return {k: _clean(v) for k, v in out.items()}


register(Family("efficiency", 1, "variance ratio, Hurst, efficiency ratio, entropy",
                FEATURES, compute, lookback="7d"))
