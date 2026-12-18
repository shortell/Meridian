"""Liquidity from candles, and round-number levels.

* Corwin & Schultz (2012) bid-ask spread estimator from the high-low range of two
  consecutive bars (a 2-bar range widens by volatility but not by the spread).
* Abdi & Ranaldo (2017) estimator from close and mid-range prices.
  Both are reported in units of 1m volatility, and short vs long, so they are scale-free.
* Round-number gravity: resting orders cluster at round prices (stop-loss clustering in
  FX, Osler 2003). Distance to the nearest round level in volatility units, at two
  scales: a "minor" step of 10^(digits-2) (BTC 45,123 -> 1,000) and a "major" step of
  10^(digits-1) (-> 10,000). Invariant to scaling prices by powers of ten only.
"""

from __future__ import annotations

import numpy as np

from meridian.features.families import Family, register
from meridian.features.minute import MinutePanel, _clean, _roll, minutes_of

FEATURES = {
    "cs_spread_24h": "Corwin-Schultz spread over 24h / 1m volatility",
    "cs_ratio_1h_24h": "log(Corwin-Schultz spread 1h / 24h)",
    "ar_spread_24h": "Abdi-Ranaldo spread over 24h / 1m volatility",
    "round_minor": "log(close / nearest minor round level) / hourly volatility",
    "round_major": "log(close / nearest major round level) / daily volatility",
}
K = 3 - 2 * np.sqrt(2)


def corwin_schultz(h, lo):
    h1, l1 = h.shift(1), lo.shift(1)
    beta = np.log(h / lo) ** 2 + np.log(h1 / l1) ** 2
    gamma = np.log(np.maximum(h, h1) / np.minimum(lo, l1)) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / K - np.sqrt(gamma / K)
    spread = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return spread.clip(lower=0.0)


def compute(p: MinutePanel) -> dict:
    c, h, lo = p["close"], p["high"], p["low"]
    lc = np.log(c)
    r1 = lc.diff()
    n1, n24 = minutes_of("1h"), minutes_of("24h")
    vol = _roll(r1, n24).std()
    cs = corwin_schultz(h, lo)
    cs1, cs24 = _roll(cs, n1).mean(), _roll(cs, n24).mean()
    eta = (np.log(h) + np.log(lo)) / 2
    s2 = 4 * (lc.shift(1) - eta.shift(1)) * (lc.shift(1) - eta)
    ar = np.sqrt(_roll(s2, n24).mean().clip(lower=0.0))
    digits = np.floor(np.log10(c))
    out = {
        "cs_spread_24h": cs24 / vol,
        "cs_ratio_1h_24h": np.log(cs1.where(cs1 > 0) / cs24.where(cs24 > 0)),
        "ar_spread_24h": ar / vol,
    }
    for name, d, scale in (("round_minor", 2, n1), ("round_major", 1, n24)):
        step = 10.0 ** (digits - d + 1)
        nearest = (c / step).round() * step
        out[name] = np.log(c / nearest) / (vol * np.sqrt(scale))
    return {k: _clean(v) for k, v in out.items()}


register(Family("liquidity", 1, "spread estimators and round-number levels", FEATURES,
                compute, lookback="24h"))
