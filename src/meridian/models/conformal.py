"""Adaptive conformal bands (Gibbs & Candès 2021) around the forecast.

The live band is forecast ± k x sigma, where sigma comes from the volatility model. With
k = 1 it is meant to cover the outcome about 68% of the time, but nothing guarantees it.
Adaptive conformal inference keeps the *realized* coverage on target under any data
shift: after each known outcome, the miss-rate target ``alpha_t`` moves by
``gamma x (alpha - miss)``, and ``k`` is the (1 - alpha_t) quantile of recent
nonconformity scores |z - z_pred| / sigma. Outcomes are used only once they are known
(``time + horizon``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = 0.6827                       # the ±1 sd convention of the chart


def aci_multipliers(times: pd.Series, scores: pd.Series, horizon: pd.Timedelta,
                    coverage: float = TARGET, gamma: float = 0.005, window: int = 5000,
                    refresh: int = 50) -> np.ndarray:
    """Band multiplier ``k`` for every row, from scores that had matured by its time.

    ``scores`` = |z - z_pred| / sigma (NaN when unknown). Rows must be sorted by time.
    The quantile is recomputed every ``refresh`` new outcomes (speed); alpha_t every one.
    """
    alpha = 1 - coverage
    t = times.to_numpy()
    mature = (times + horizon).to_numpy()
    sc = scores.to_numpy(dtype="float64")
    order = np.argsort(mature, kind="stable")
    k = np.full(len(sc), 1.0)
    alpha_t = alpha
    seen: list[float] = []
    j = 0
    current = 1.0
    for i in range(len(sc)):
        while j < len(order) and mature[order[j]] <= t[i]:
            s = sc[order[j]]
            if np.isfinite(s):
                miss = float(s > k[order[j]])       # judged with the band used back then
                alpha_t = float(np.clip(alpha_t + gamma * (alpha - miss), 1e-3, 0.999))
                seen.append(s)
                if len(seen) >= 100 and len(seen) % refresh == 0:
                    seen = seen[-window:]
                    current = float(np.quantile(seen, 1 - alpha_t))
            j += 1
        k[i] = current
    return k


def coverage_report(times: pd.Series, scores: pd.Series, k: np.ndarray | float) -> dict:
    """Overall coverage and its worst monthly deviation from the target."""
    ok = scores.notna().to_numpy()
    covered = pd.Series((scores.to_numpy() <= np.broadcast_to(k, scores.shape))[ok],
                        index=pd.DatetimeIndex(times[ok]).tz_localize(None))
    monthly = covered.groupby(covered.index.to_period("M")).mean()
    return {"coverage": float(covered.mean()),
            "worst_month_gap": float((monthly - TARGET).abs().max()),
            "months_within_5pct": float(((monthly - TARGET).abs() <= 0.05).mean())}
