"""Topology of the market, and the simple fragility gauges it has to beat.

``topology`` (Gidea & Katz; Gidea et al. 2019 on crypto crashes): every hour, the five
coins' recent returns form a point cloud in 5-D (one point per time step, each coin's
returns divided by its 24h volatility so the cloud is scale-free). Vietoris-Rips
persistent homology finds loops (H1) in that cloud; the L1 norm of the H1 persistence
landscape, which equals the sum of (death - birth)^2 / 4 over the loops, grows when the
joint dynamics become tangled. Gidea & Katz report that the variance and lag-1
autocorrelation of this norm rise before crashes ("critical slowing down"). Evidence is
from in-sample crash case studies, so it is tested, not assumed.

``fragility`` (the controls): Kritzman et al.'s absorption ratio (the share of variance
in the largest eigenvector of the 5x5 correlation matrix: high = tightly coupled
market), and the classic early-warning statistics of the market return itself (rolling
lag-1 autocorrelation, change in variance). If topology adds nothing over these, it is
not worth its cost.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from meridian.features.families import Family, register
from meridian.features.families.regimes import to_minutes
from meridian.features.minute import MinutePanel, _roll, minutes_of


def landscape_l1(points: np.ndarray) -> tuple[float, float]:
    """(H1 landscape L1 norm, H0 total persistence) of a Vietoris-Rips filtration."""
    from ripser import ripser

    dgms = ripser(points, maxdim=1)["dgms"]
    h0 = dgms[0][np.isfinite(dgms[0][:, 1])]
    h1 = dgms[1]
    l1 = float(((h1[:, 1] - h1[:, 0]) ** 2).sum() / 4) if len(h1) else 0.0
    return l1, float((h0[:, 1] - h0[:, 0]).sum())


def clouds(z: pd.DataFrame, at: pd.DatetimeIndex, n: int, step: int):
    """Yield (time, points): the last ``n`` minutes of standardized returns summed into
    ``step``-minute increments, rows without every coin dropped."""
    values = z.to_numpy(dtype="float64")
    pos = z.index.get_indexer(at)
    for t, i in zip(at, pos, strict=True):
        if i < n - 1:
            yield t, None
            continue
        win = values[i - n + 1:i + 1]
        if step > 1:
            win = win.reshape(-1, step, win.shape[1]).sum(axis=1) / np.sqrt(step)
        win = win[np.isfinite(win).all(axis=1)]
        yield t, (win if len(win) >= 0.9 * (n // step) else None)


def topology_compute(p: MinutePanel) -> dict:
    lc = np.log(p["close"])
    r1 = lc.diff()
    z = r1 / _roll(r1, minutes_of("24h")).std().shift(1)
    on_hour = p.index[p.index.minute == 0]
    out = {}
    for name, n, step in (("1h", 60, 1), ("24h", 1440, 15)):
        l1s, h0s = [], []
        for _, pts in clouds(z, on_hour, n, step):
            if pts is None:
                l1s.append(np.nan)
                h0s.append(np.nan)
                continue
            a, b = landscape_l1(pts)
            l1s.append(a)
            h0s.append(b)
        l1 = pd.Series(np.log1p(l1s), index=on_hour)
        out[f"tda_l1_{name}"] = l1
        if name == "24h":
            out["tda_h0_24h"] = pd.Series(np.log1p(h0s), index=on_hour)
            week = 168
            out["tda_l1_var_7d"] = np.log(l1.rolling(week, min_periods=150).var())
            out["tda_l1_ac1_7d"] = l1.rolling(week, min_periods=150).corr(l1.shift(1))
    return {k: to_minutes(v.replace([np.inf, -np.inf], np.nan), p) for k, v in out.items()}


def absorption(r: np.ndarray) -> float:
    r = r[np.isfinite(r).all(axis=1)]
    if len(r) < 30:
        return np.nan
    c = np.corrcoef(r.T)
    if not np.isfinite(c).all():
        return np.nan
    ev = np.linalg.eigvalsh(c)
    return float(ev[-1] / ev.sum())


def fragility_compute(p: MinutePanel) -> dict:
    lc = np.log(p["close"])
    r1 = lc.diff()
    values = r1.to_numpy(dtype="float64")
    on_hour = p.index[p.index.minute == 0]
    pos = p.index.get_indexer(on_hour)
    out = {}
    for name, n in (("24h", minutes_of("24h")), ("7d", minutes_of("7d"))):
        step = 1 if n <= 1440 else 15                 # 7d: 15-minute returns
        ar = []
        for i in pos:
            if i < n - 1:
                ar.append(np.nan)
                continue
            win = values[i - n + 1:i + 1]
            if step > 1:
                win = win.reshape(-1, step, win.shape[1]).sum(axis=1)
            ar.append(absorption(win))
        out[f"absorption_{name}"] = pd.Series(ar, index=on_hour)
    out["absorption_change"] = out["absorption_24h"] - out["absorption_7d"]
    mkt = r1.mean(axis=1).where(r1.notna().all(axis=1))
    n24 = minutes_of("24h")
    out["mkt_ac1_24h"] = _roll(mkt, n24).corr(mkt.shift(1)).reindex(on_hour)
    v24 = _roll(mkt, n24).var()
    out["mkt_var_trend"] = np.log(v24 / v24.shift(minutes_of("7d"))).reindex(on_hour)
    return {k: to_minutes(v.replace([np.inf, -np.inf], np.nan), p) for k, v in out.items()}


register(Family("topology", 3, "TDA: persistence landscapes of the 5-coin return cloud",
                {"tda_l1_1h": "log(1 + H1 landscape L1 norm), last 60 one-minute returns",
                 "tda_l1_24h": "log(1 + H1 landscape L1 norm), last 24h of 15m returns",
                 "tda_h0_24h": "log(1 + H0 total persistence), 24h: how spread the cloud is",
                 "tda_l1_var_7d": "log variance of the hourly 24h L1 norm over 7 days",
                 "tda_l1_ac1_7d": "lag-1 autocorrelation of the hourly 24h L1 norm, 7 days"},
                topology_compute, lookback="8d"))
register(Family("fragility", 3, "absorption ratio and early-warning controls for topology",
                {"absorption_24h": "variance share of the top eigenvector of 1m correlations, 24h",
                 "absorption_7d": "the same over 7 days of 15m returns",
                 "absorption_change": "absorption 24h minus 7d: coupling rising?",
                 "mkt_ac1_24h": "lag-1 autocorrelation of market 1m returns over 24h",
                 "mkt_var_trend": "log(market 24h variance / its value a week ago)"},
                fragility_compute, lookback="14d"))
