"""Prediction targets (labels). THESE CONTAIN FUTURE INFORMATION.

Targets are stored in a separate table from features and must never be used as model
inputs. Each target at decision time ``T`` (close of bar ``t``) describes what happens
*after* ``T``:

* ``fwd_ret_{h}``          log(close[t+h] / close[t]) - the real, tradeable return
* ``fwd_ret_{h}_voladj``   fwd_ret / vol_24h(t) - volatility-adjusted (vol known at T)
* ``fwd_smooth_{h}``       log(mean(close[t+1..t+h]) / close[t]) - smoothed experiment

A target is NaN if any price it needs is missing (no filling).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from meridian.features.bars import BarPanel
from meridian.ingestion.schema import parse_duration

TARGET_KINDS = ("fwd_ret", "fwd_ret_voladj", "fwd_smooth")


def target_names(horizons: Sequence[str]) -> list[str]:
    names = []
    for h in horizons:
        names += [f"fwd_ret_{h}", f"fwd_ret_{h}_voladj", f"fwd_smooth_{h}"]
    return names


def compute_targets(
    panel: BarPanel, horizons: Sequence[str], vol_24h: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    c = panel["close"]
    lc = np.log(c)
    out: dict[str, pd.DataFrame] = {}
    for h in horizons:
        bars = parse_duration(h) / panel.interval_td
        if bars < 1 or bars != int(bars):
            raise ValueError(f"target horizon {h} is not a whole number of {panel.interval} bars")
        n = int(bars)
        fwd = lc.shift(-n) - lc
        out[f"fwd_ret_{h}"] = fwd
        out[f"fwd_ret_{h}_voladj"] = (fwd / vol_24h).replace([np.inf, -np.inf], np.nan)
        # mean of close[t+1 .. t+n]: rolling window over the series shifted back by n
        future_mean = c.shift(-n).rolling(n, min_periods=n).mean()
        out[f"fwd_smooth_{h}"] = np.log(future_mean / c)
    return out


def horizon_timedelta(name: str) -> pd.Timedelta:
    """Horizon of a target column name, e.g. ``fwd_ret_24h_voladj`` -> 24 hours."""
    for part in name.split("_"):
        try:
            return parse_duration(part)
        except ValueError:
            continue
    raise ValueError(f"no horizon in target name {name!r}")
