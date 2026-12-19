"""Forecasters: fit on (features, target), predict a target. Model-agnostic interface.

All forecasters learn **dimensionless** targets (volatility-adjusted returns or log
volatility ratios); converting a prediction back to a return or a price band happens
outside (``meridian.models.predict``), so every model is comparable across horizons.

Any preprocessing with fitted parameters (clip bounds, medians, means) is fit in ``fit``,
i.e. inside each training window only, never on the full dataset.
"""

from __future__ import annotations

import os
from typing import Protocol

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def _threads() -> int:
    """Leave two cores free for whatever else is running (paper trader, dashboard)."""
    return max(1, (os.cpu_count() or 2) - 2)


class Forecaster(Protocol):
    name: str

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Forecaster: ...

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


class ZeroForecaster:
    """The baseline every model must beat: predicts 0 (no change / average volatility)."""

    name = "zero"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ZeroForecaster:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(X))


class RidgeForecaster:
    """Ridge regression on clipped, median-filled, standardized features.

    Clip bounds (training percentiles), fill values (training medians), means and
    standard deviations are all fit on the training window only.
    """

    name = "ridge"

    def __init__(self, alpha: float = 100.0, clip: tuple[float, float] = (0.01, 0.99)):
        self.alpha, self.clip = alpha, clip

    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        x = X[self.columns_].to_numpy(dtype="float64")
        x = np.clip(x, self.lo_, self.hi_)
        x = np.where(np.isnan(x), self.median_, x)
        return (x - self.mean_) / self.std_

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RidgeForecaster:
        self.columns_ = list(X.columns)
        x = X.to_numpy(dtype="float64")
        self.lo_, self.hi_ = np.nanquantile(x, self.clip[0], axis=0), \
            np.nanquantile(x, self.clip[1], axis=0)
        x = np.clip(x, self.lo_, self.hi_)
        self.median_ = np.nan_to_num(np.nanmedian(x, axis=0))
        x = np.where(np.isnan(x), self.median_, x)
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        self.model_ = Ridge(alpha=self.alpha).fit((x - self.mean_) / self.std_,
                                                  y.to_numpy(dtype="float64"))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(self._transform(X))

    def importance(self) -> pd.Series:
        return pd.Series(self.model_.coef_, index=self.columns_)


LGBM_PARAMS = {
    # Strong regularization: the signal is small and rows overlap, so we want few, shallow,
    # well-populated leaves rather than a model that memorizes noise.
    "n_estimators": 400,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 2000,
    "subsample": 0.5,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_lambda": 10.0,
    "max_bin": 127,
}


def calibration_slope(pred: np.ndarray, y: np.ndarray) -> float:
    """Regression slope of y on pred (cov / var), clipped to [0, 1].

    Weak-signal models get the ordering right but overstate the size of moves; scaling
    the *variation* of predictions by this slope makes their magnitude honest. A model
    whose predictions barely vary (or vary the wrong way) gets 0: no usable signal.
    """
    ok = np.isfinite(pred) & np.isfinite(y)
    p, t = pred[ok] - pred[ok].mean(), y[ok] - y[ok].mean()
    den = float((p ** 2).sum())
    if den <= 1e-18 * max(len(p), 1):
        return 0.0
    return float(np.clip((p * t).sum() / den, 0.0, 1.0))


class LGBMForecaster:
    """LightGBM regression with early stopping on the last part of the training window.

    The chronologically last ``valid_share`` of training rows is held back, in two halves
    each separated by ``gap`` of time so overlapping targets do not leak: the number of
    trees is chosen on the first half, the prediction scale (if ``calibrate``, see
    :func:`calibration_slope`) on the second. Calibrating on the half used for early
    stopping would be optimistic: that half was chosen to make the model look good.
    """

    name = "lgbm"

    def __init__(self, params: dict | None = None, valid_share: float = 0.15,
                 gap: pd.Timedelta | None = None, objective: str = "huber",
                 calibrate: bool = True):
        self.params = {**LGBM_PARAMS, **(params or {})}
        self.valid_share, self.gap, self.objective = valid_share, gap, objective
        self.calibrate = calibrate
        self.scale_, self.center_ = 1.0, 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series, times: pd.Series | None = None
            ) -> LGBMForecaster:
        self.columns_ = list(X.columns)
        model = lgb.LGBMRegressor(objective=self.objective, n_jobs=_threads(), verbose=-1,
                                  **self.params)
        if times is None or self.valid_share <= 0:
            self.model_ = model.fit(X, y)
            return self
        cut = times.quantile(1 - self.valid_share)
        cut2 = times.quantile(1 - self.valid_share / 2)
        gap = self.gap or pd.Timedelta(0)
        tr = (times < cut - gap).to_numpy()
        es = ((times >= cut) & (times < cut2 - gap)).to_numpy()
        cal = (times >= cut2).to_numpy()
        self.model_ = model.fit(X[tr], y[tr], eval_X=(X[es],), eval_y=(y[es],),
                                callbacks=[lgb.early_stopping(50, verbose=False)])
        if self.calibrate:
            raw = self.model_.predict(X[cal])
            self.scale_ = calibration_slope(raw, y[cal].to_numpy(dtype="float64"))
            # The model's constant offset (e.g. the average drift of the training years)
            # is not skill: only variation around it is kept, scaled.
            self.center_ = float(np.mean(raw))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model_.predict(X[self.columns_])
        if not self.calibrate:
            return raw
        return self.scale_ * (raw - self.center_)

    def importance(self) -> pd.Series:
        return pd.Series(self.model_.booster_.feature_importance("gain"),
                         index=self.columns_)


def make(name: str, **kwargs) -> Forecaster:
    return {"zero": ZeroForecaster, "ridge": RidgeForecaster, "lgbm": LGBMForecaster}[name](
        **kwargs)
