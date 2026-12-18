"""Walk-forward evaluation of the forecast models, one horizon at a time.

Folds: consecutive test periods of ``models.test_period`` from ``models.walk_forward_start``
up to the hold-out start. Each fold trains on every earlier row whose **target was already
known** before the test period (time + horizon <= test start: the purge), i.e. an expanding
window. Nothing is shuffled; scalers and early stopping live inside the training window.

Every model is scored on the **real forward return** (not the volatility-adjusted target
it was trained on):

* ``ic``        Spearman rank correlation of prediction and forward return (pooled);
* ``ic_xs``     mean per-time rank correlation across the assets (allocation-relevant);
* ``hit``       share of non-zero predictions with the right sign (a zero forecast makes
  no call); ``coverage`` = share of predictions that are non-zero;
* ``r2_vs_zero`` 1 - squared error / squared error of predicting 0 (on the z-scored target);
  negative means worse than no forecast;
* ``ic_folds``  per-fold IC, to judge stability; ``ic_t`` = mean / std x sqrt(folds).

Volatility models are scored by ``vol_corr`` (prediction vs realized log volatility ratio)
and ``vol_r2_vs_naive`` (against assuming the next period is as volatile as the last 24h).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from math import ceil

import numpy as np
import pandas as pd

from meridian.config import Settings
from meridian.features.minute import FEATURE_NAMES, minutes_of
from meridian.ingestion.schema import parse_duration
from meridian.models.forecasters import LGBMForecaster, RidgeForecaster

logger = logging.getLogger(__name__)
RETURN_MODELS = ("ridge", "lgbm", "ensemble")


@dataclass(frozen=True)
class Fold:
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def folds(settings: Settings) -> list[Fold]:
    cfg = settings.models
    start = pd.Timestamp(cfg.walk_forward_start)
    end = pd.Timestamp(settings.features.holdout_start)
    step = parse_duration(cfg.test_period)
    out, t = [], start
    while t < end:
        out.append(Fold(t, min(t + step, end)))
        t += step
    return out


def on_grid(times: pd.Series, every: str) -> pd.Series:
    """True where ``times`` falls on the clock grid of ``every`` (e.g. every 15 minutes)."""
    return times.dt.floor(parse_duration(every)) == times


def horizon_rows(df: pd.DataFrame, horizon: str, settings: Settings) -> pd.DataFrame:
    every = settings.models.train_every.get(horizon, settings.models.sample_every)
    rows = df[on_grid(df["time"], every)]
    return rows[rows[f"fwd_ret_{horizon}_voladj"].notna()].reset_index(drop=True)


def _xs_ic(rows: pd.DataFrame, pred: str, real: str) -> float:
    """Mean over times of the rank correlation across assets."""
    wide_p = rows.pivot(index="time", columns="asset", values=pred)
    wide_r = rows.pivot(index="time", columns="asset", values=real)
    ok = wide_p.notna().all(axis=1) & wide_r.notna().all(axis=1)
    if ok.sum() == 0:
        return np.nan
    p = wide_p[ok].rank(axis=1).to_numpy()
    r = wide_r[ok].rank(axis=1).to_numpy()
    p = p - p.mean(axis=1, keepdims=True)
    r = r - r.mean(axis=1, keepdims=True)
    den = np.sqrt((p ** 2).sum(axis=1) * (r ** 2).sum(axis=1))
    valid = den > 0
    return float(((p * r).sum(axis=1)[valid] / den[valid]).mean())


def rank_ic(p: pd.Series, r: pd.Series) -> float:
    """Spearman correlation; a constant forecast carries no information, so it scores 0."""
    if len(p) < 3 or p.nunique() <= 1 or r.nunique() <= 1:
        return 0.0
    return float(p.corr(r, method="spearman"))


def daily_ic(pred: pd.DataFrame) -> pd.Series:
    """Rank correlation of ``pred`` and ``real`` within each UTC day."""
    ok = pred["pred"].notna() & pred["real"].notna()
    d = pred.loc[ok, ["pred", "real"]]
    day = pred.loc[ok, "time"].dt.floor("D")
    rk = d.groupby(day).rank()
    pm = rk["pred"] - rk["pred"].groupby(day).transform("mean")
    rm = rk["real"] - rk["real"].groupby(day).transform("mean")
    num = (pm * rm).groupby(day).sum()
    den = np.sqrt((pm ** 2).groupby(day).sum() * (rm ** 2).groupby(day).sum())
    return (num / den.where(den > 0)).dropna()


def newey_west_t(x: np.ndarray, lags: int) -> float:
    """t-stat of the mean of ``x`` with a Bartlett-kernel (Newey-West) standard error."""
    x = np.asarray(x, dtype="float64")
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    s = e @ e / n
    for lag in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else np.nan


def nw_lags(n_days: int, horizon: str) -> int:
    """Newey-West rule of thumb, at least the number of days a target overlaps."""
    overlap = ceil(minutes_of(horizon) / 1440) + 1
    return max(overlap, int(4 * (n_days / 100) ** (2 / 9)))


def daily_t(pred: pd.DataFrame, horizon: str) -> float:
    """Newey-West t-stat of the mean daily rank IC (``pred`` has time, pred, real).

    A day on which the model forecasts a constant (a calibrated model that found no
    signal predicts zero) has no rank IC; it counts as IC 0 here, not as a missing day,
    so a model is not rewarded for staying silent when it is unsure."""
    days = pred["time"].dt.floor("D").unique()
    ic = daily_ic(pred).reindex(days, fill_value=0.0)
    return newey_west_t(ic.to_numpy(), nw_lags(len(ic), horizon)) if len(ic) > 2 else np.nan


def score_returns(pred: pd.DataFrame, horizon: str) -> dict[str, dict[str, float]]:
    real, z = f"fwd_ret_{horizon}", f"fwd_ret_{horizon}_voladj"
    out = {}
    for m in RETURN_MODELS:
        col = f"pred_{m}"
        p, r = pred[col], pred[real]
        ok = p.notna() & r.notna()
        per_fold = pred[ok].groupby("fold").apply(
            lambda g, c=col: rank_ic(g[c], g[real]), include_groups=False)
        nonzero = ok & (r != 0) & (p != 0)
        out[m] = {
            "ic": rank_ic(p[ok], r[ok]),
            "ic_xs": _xs_ic(pred[ok], col, real),
            "hit": float((np.sign(p[nonzero]) == np.sign(r[nonzero])).mean())
            if nonzero.any() else np.nan,
            "coverage": float((p[ok] != 0).mean()),
            "r2_vs_zero": float(1 - ((pred.loc[ok, z] - p[ok]) ** 2).sum()
                                / (pred.loc[ok, z] ** 2).sum()),
            "ic_folds": [round(float(v), 4) for v in per_fold],
            "ic_t": float(per_fold.mean() / per_fold.std(ddof=1) * np.sqrt(len(per_fold)))
            if len(per_fold) > 1 and per_fold.std(ddof=1) > 0 else np.nan,
            "ic_t_daily": daily_t(pred.loc[ok, ["time"]].assign(pred=p[ok], real=r[ok]),
                                  horizon),
            "rows": int(ok.sum()),
        }
    return out


def score_volatility(pred: pd.DataFrame, horizon: str) -> dict[str, float]:
    y = pred[f"fwd_rv_{horizon}_ratio"]
    p = pred["pred_vol"]
    ok = y.notna() & p.notna()
    return {"vol_corr": float(p[ok].corr(y[ok])),
            "vol_r2_vs_naive": float(1 - ((y[ok] - p[ok]) ** 2).sum() / (y[ok] ** 2).sum()),
            "vol_rows": int(ok.sum())}


@dataclass
class HorizonResult:
    horizon: str
    predictions: pd.DataFrame
    returns: dict[str, dict[str, float]]
    volatility: dict[str, float]
    importance: pd.DataFrame = field(default_factory=pd.DataFrame)
    seconds: float = 0.0


def evaluate_horizon(df: pd.DataFrame, horizon: str, settings: Settings,
                     features: list[str] | None = None,
                     vol_features: list[str] | None = None) -> HorizonResult:
    """Walk-forward fit/predict for one horizon. ``df`` = load_dataset output (plus any
    family columns). ``features`` feed the return models, ``vol_features`` the
    volatility model (both default to the base set)."""
    t0 = time.perf_counter()
    feats = features or FEATURE_NAMES
    vfeats = vol_features or FEATURE_NAMES
    h = pd.Timedelta(minutes=minutes_of(horizon))
    rows = horizon_rows(df, horizon, settings)
    z, rvt = f"fwd_ret_{horizon}_voladj", f"fwd_rv_{horizon}_ratio"
    keep = ["time", "asset", f"fwd_ret_{horizon}", z, rvt, "vol_24h"]
    parts, imps = [], []
    for k, fold in enumerate(folds(settings)):
        train = rows[rows["time"] + h <= fold.test_start]
        test = rows[(rows["time"] >= fold.test_start) & (rows["time"] < fold.test_end)]
        if len(train) < 1000 or test.empty:
            continue
        X, Xt = train[feats], test[feats]
        V, Vt = train[vfeats], test[vfeats]
        ridge = RidgeForecaster().fit(X, train[z])
        lgbm = LGBMForecaster(gap=h).fit(X, train[z], times=train["time"])
        vol_rows = train[rvt].notna()
        vol = LGBMForecaster(gap=h, objective="l2", calibrate=False).fit(
            V[vol_rows], train.loc[vol_rows, rvt], times=train.loc[vol_rows, "time"])
        out = test[keep].copy()
        out["fold"] = k
        out["pred_ridge"] = ridge.predict(Xt)
        out["pred_lgbm"] = lgbm.predict(Xt)
        out["pred_ensemble"] = (out["pred_ridge"] + out["pred_lgbm"]) / 2
        out["pred_vol"] = vol.predict(Vt)
        parts.append(out)
        imps.append(pd.DataFrame({"fold": k, "ridge": ridge.importance(),
                                  "lgbm_gain": lgbm.importance(),
                                  "lgbm_trees": lgbm.model_.best_iteration_ or
                                  lgbm.params["n_estimators"]}))
        logger.info("%s fold %d (%s): train %d rows, test %d rows", horizon, k,
                    fold.test_start.date(), len(train), len(test))
    pred = pd.concat(parts, ignore_index=True)
    return HorizonResult(horizon, pred, score_returns(pred, horizon),
                         score_volatility(pred, horizon),
                         pd.concat(imps).rename_axis("feature").reset_index(),
                         time.perf_counter() - t0)
