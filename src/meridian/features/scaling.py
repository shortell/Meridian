"""Interchangeable feature-scaling strategies (AGENTS.md section 11, decision 6).

None of these is applied to the stored feature table. Models choose a scaler, and any
scaler with fitted parameters is fit on a training window only:

* :class:`ModelTypeScaler` - fitted. ``passthrough`` (tree models) or percentile clipping
  plus standardization (linear models). ``fit`` must only ever see training rows.
* :class:`RollingZScore` - stateless and point-in-time: each value is standardized by
  the same asset's trailing window, so it can be applied to the full table safely.
* :class:`CrossSectionalRank` - stateless: ranks assets against each other at each
  timestamp, scaled to [-1, 1].

All operate on a long table with ``time`` and ``asset`` columns plus feature columns.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def _feature_columns(df: pd.DataFrame, columns: Sequence[str] | None) -> list[str]:
    return list(columns) if columns is not None else [
        c for c in df.columns if c not in ("time", "asset")]


@dataclass
class ModelTypeScaler:
    """``mode='linear'``: clip to training quantiles, then z-score with training stats.
    ``mode='passthrough'``: no-op (tree models only use the order of values)."""

    mode: str = "linear"
    lower_quantile: float = 0.01
    upper_quantile: float = 0.99
    columns: Sequence[str] | None = None
    params_: dict[str, pd.Series] = field(default_factory=dict, init=False)

    def fit(self, train: pd.DataFrame) -> ModelTypeScaler:
        if self.mode not in ("linear", "passthrough"):
            raise ValueError(f"unknown mode {self.mode!r}")
        cols = _feature_columns(train, self.columns)
        self.columns = cols
        if self.mode == "linear":
            x = train[cols]
            lo, hi = x.quantile(self.lower_quantile), x.quantile(self.upper_quantile)
            clipped = x.clip(lo, hi, axis=1)
            std = clipped.std().replace(0, np.nan)
            self.params_ = {"lo": lo, "hi": hi, "mean": clipped.mean(), "std": std}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.columns is None:
            raise RuntimeError("fit() must be called first")
        out = df.copy()
        if self.mode == "linear":
            p = self.params_
            x = df[self.columns].clip(p["lo"], p["hi"], axis=1)
            out[self.columns] = (x - p["mean"]) / p["std"]
        return out


@dataclass
class RollingZScore:
    """Per-asset trailing z-score: ``(x - mean_w) / std_w`` over the last ``window`` rows of
    that asset (including the current one). Needs ``min_periods`` rows of warm-up."""

    window: int = 24 * 90
    min_periods: int | None = None
    columns: Sequence[str] | None = None

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = _feature_columns(df, self.columns)
        minp = self.min_periods or self.window
        out = df.sort_values(["asset", "time"]).copy()
        grouped = out.groupby("asset", sort=False)[cols]
        mean = grouped.transform(lambda s: s.rolling(self.window, min_periods=minp).mean())
        std = grouped.transform(lambda s: s.rolling(self.window, min_periods=minp).std())
        out[cols] = (out[cols] - mean) / std.replace(0, np.nan)
        return out.sort_values(["time", "asset"]).reset_index(drop=True)


@dataclass
class CrossSectionalRank:
    """Rank of each asset among all assets at the same timestamp, scaled to [-1, 1].
    Ties share the average rank; a timestamp with a single valid asset maps to 0."""

    columns: Sequence[str] | None = None

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = _feature_columns(df, self.columns)
        out = df.copy()
        ranks = out.groupby("time")[cols].rank(method="average")
        counts = out.groupby("time")[cols].transform("count")
        scaled = 2 * (ranks - 1) / (counts - 1) - 1
        out[cols] = scaled.where(counts > 1, 0.0).where(df[cols].notna())
        return out


SCALERS = {
    "model_type": ModelTypeScaler,
    "rolling_zscore": RollingZScore,
    "cross_sectional_rank": CrossSectionalRank,
}
