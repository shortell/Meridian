"""Recursive path models and Monte Carlo price paths (display only).

One model per step size (1m, 5m, 15m, ... 3d). Each forecasts the next bar's log return
of a coin from its last ``n`` bar returns and the clock, i.e. only from things that can
be recomputed on a *simulated* path. That makes it recursive: predict one bar, append the
simulated return to the window, move the clock one bar, repeat. A 15-minute model takes
15-minute steps, so it reaches further than the 1-minute model in the same number of
steps. Monte Carlo paths come from adding noise at every step:

* **step noise:** the model's own forecast errors (standardized residuals from training,
  bootstrapped, so the fat tails of real minutes are kept), times ``noise_scale``, times
  the window's current volatility. Volatility is recomputed from each simulated window, so
  a path that has a violent minute stays volatile for a while, as real markets do;
* **window noise (optional):** the observed past minutes themselves are perturbed by the
  coin's estimated microstructure noise (Roll: the bid-ask bounce implied by the negative
  autocovariance of 1-minute returns), so every path starts from a slightly different but
  equally plausible history. The last price is kept, so every path starts at the live price.

Lookback ``n``, model and noise are chosen per step by pre-registered experiments:
``experiments/path_model.py`` for 1m (review-log entries 68-69) and
``experiments/step_models.py`` for the others (entry 70). Forecasts never trade.

Bars are right-aligned to the decision time: bar ``j`` back covers
(t - (j + 1) x step, t - j x step]. Training uses every offset on the ``train_every`` grid,
so all bar alignments are seen.

Features, for a window of the last ``n`` bar returns (``r_1`` = the most recent):

* ``sig``: root mean square of the window (its volatility); every other feature is in
  units of ``sig``, so the model is scale-free;
* ``lag_k``: ``r_k / sig`` for k = 1..10;
* ``blk_a_b``: sum of ``r_{a+1}..r_b`` / (``sig`` x sqrt(b - a)), for blocks beyond lag 10;
* ``vr15``: log(RMS of the last 15 returns / ``sig``), when n > 15 (floored at -5);
* ``tod_sin``, ``tod_cos``: time of day (UTC) at the decision time;
* ``dow_sin``, ``dow_cos``: day of week (UTC), for steps of an hour or more.

Target: the next bar's return / ``sig``.
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from meridian.config import Settings

logger = logging.getLogger(__name__)
LAGS = 10
EDGES = (10, 30, 60, 120, 240, 480)
MINUTES_PER_DAY = 1440


# ------------------------------------------------------------------- features
VR_FLOOR = -5.0      # vr15 floor: a perfectly flat 15 minutes would give log(0)


def blocks(n: int) -> list[tuple[int, int]]:
    """Lag blocks beyond the individual lags: (10, 30], (30, 60], ... up to ``n``."""
    if n <= LAGS:
        return []
    edges = [e for e in EDGES if e < n] + [n]
    return list(zip(edges[:-1], edges[1:], strict=False))


DOW_FROM_STEP = 60          # day-of-week features for steps of an hour or more


def feature_names(n: int, step: int = 1) -> list[str]:
    names = [f"lag_{k}" for k in range(1, min(LAGS, n) + 1)]
    names += [f"blk_{a}_{b}" for a, b in blocks(n)]
    if n > 15:
        names.append("vr15")
    names += ["tod_sin", "tod_cos"]
    return names + (["dow_sin", "dow_cos"] if step >= DOW_FROM_STEP else [])


def _dow(minute: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Day of week (Monday = 0) from UTC minutes since 1970-01-01 (a Thursday)."""
    day = (np.floor(np.asarray(minute, dtype="float64") / MINUTES_PER_DAY) + 3) % 7
    angle = 2 * np.pi * day / 7
    return np.sin(angle), np.cos(angle)


def epoch_minute(t: pd.Timestamp | pd.DatetimeIndex) -> np.ndarray | int:
    """UTC minutes since 1970-01-01 (the clock the simulation advances)."""
    if isinstance(t, pd.DatetimeIndex):
        return (t.as_unit("ns").asi8 // 60_000_000_000).astype("int64")
    return int(pd.Timestamp(t).value // 60_000_000_000)


def _tod(minute_of_day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    angle = 2 * np.pi * (np.asarray(minute_of_day, dtype="float64") % MINUTES_PER_DAY) \
        / MINUTES_PER_DAY
    return np.sin(angle), np.cos(angle)


def window_features(W: np.ndarray, minute: np.ndarray | float, step: int = 1
                    ) -> tuple[pd.DataFrame, np.ndarray]:
    """Features of windows ``W`` (rows = windows, last column = most recent bar return)
    and each window's volatility ``sig``. ``minute`` is the decision time in UTC minutes
    since 1970 (:func:`epoch_minute`; a minute of the day also works for steps under an
    hour, which have no day-of-week features). ``step``: bar size in minutes."""
    m, n = W.shape
    sig = np.sqrt(np.mean(W ** 2, axis=1))
    safe = np.where(sig > 0, sig, np.nan)
    cols: dict[str, np.ndarray] = {}
    for k in range(1, min(LAGS, n) + 1):
        cols[f"lag_{k}"] = W[:, n - k] / safe
    for a, b in blocks(n):
        cols[f"blk_{a}_{b}"] = W[:, n - b:n - a].sum(axis=1) / (safe * np.sqrt(b - a))
    if n > 15:
        with np.errstate(divide="ignore"):
            cols["vr15"] = np.maximum(
                np.log(np.sqrt(np.mean(W[:, -15:] ** 2, axis=1)) / safe), VR_FLOOR)
    clock = np.broadcast_to(minute, (m,))
    cols["tod_sin"], cols["tod_cos"] = _tod(clock)
    if step >= DOW_FROM_STEP:
        cols["dow_sin"], cols["dow_cos"] = _dow(clock)
    return pd.DataFrame(cols), sig


def series_features(r: pd.Series, n: int, step: int = 1) -> pd.DataFrame:
    """The same features at every bar of a regular bar-return series ``r`` (index = the
    bar's close time, i.e. the decision time; spacing ``step`` minutes), with ``sig``, the
    target ``z_next`` and the real next return ``r_next``. Windows with a missing bar give
    NaN."""
    sig = np.sqrt((r ** 2).rolling(n, min_periods=n).mean())
    safe = sig.where(sig > 0)
    out: dict[str, pd.Series] = {}
    for k in range(1, min(LAGS, n) + 1):
        out[f"lag_{k}"] = r.shift(k - 1) / safe
    for a, b in blocks(n):
        out[f"blk_{a}_{b}"] = r.rolling(b - a, min_periods=b - a).sum().shift(a) \
            / (safe * np.sqrt(b - a))
    if n > 15:
        with np.errstate(divide="ignore"):
            out["vr15"] = np.log(np.sqrt((r ** 2).rolling(15, min_periods=15).mean())
                                 / safe).clip(lower=VR_FLOOR)
    clock = epoch_minute(pd.DatetimeIndex(r.index))
    s, c = _tod(clock)
    out["tod_sin"] = pd.Series(s, index=r.index)
    out["tod_cos"] = pd.Series(c, index=r.index)
    if step >= DOW_FROM_STEP:
        s, c = _dow(clock)
        out["dow_sin"] = pd.Series(s, index=r.index)
        out["dow_cos"] = pd.Series(c, index=r.index)
    out["sig"] = sig
    out["r_next"] = r.shift(-1)
    out["z_next"] = r.shift(-1) / safe
    return pd.DataFrame(out)


FFILL_MINUTES = 60          # bars of 5m+: a missing boundary minute takes the last close


def bar_series(logc: pd.Series, step: int, offset: int) -> pd.Series:
    """Log closes every ``step`` minutes at UTC minutes = ``offset`` (mod ``step``), on a
    regular grid (missing bars NaN). ``logc``: minute grid, index = close time."""
    sel = logc[epoch_minute(pd.DatetimeIndex(logc.index)) % step == offset]
    if sel.empty:
        return sel
    grid = pd.date_range(sel.index[0], sel.index[-1], freq=f"{step}min")
    return sel.reindex(grid)


def training_rows(closes: pd.DataFrame, n: int, every: str = "5min",
                  step: int = 1) -> pd.DataFrame:
    """Long frame [time, asset, features..., sig, z_next, r_next] at decision times on the
    ``every`` grid, complete windows and targets only. ``closes``: wide minute grid of
    close prices (index = close time), e.g. ``research_panel(...)["close"]``. For
    ``step`` > 1 every bar alignment on the ``every`` grid is used (overlapping bars)."""
    every_m = int(pd.Timedelta(every) / pd.Timedelta(minutes=1))
    if step > 1 and every_m < step and step % every_m:
        raise ValueError(f"train_every {every} must divide the step ({step} min)")
    parts = []
    for asset in closes.columns:
        if step == 1:
            r = np.log(closes[asset]).diff()
            f = series_features(r, n)
            frames = [f[f.index.floor(every) == f.index].dropna()]
        else:
            logc = np.log(closes[asset].ffill(limit=FFILL_MINUTES))
            frames = []
            for off in (range(0, step, every_m) if every_m < step else [0]):
                f = series_features(bar_series(logc, step, off).diff(), n, step)
                if every_m > step:
                    f = f[f.index.floor(every) == f.index]
                frames.append(f.dropna())
        for f in frames:
            f = f.copy()
            f.insert(0, "asset", asset)
            parts.append(f.rename_axis("time").reset_index())
    return pd.concat(parts, ignore_index=True).sort_values(["time", "asset"],
                                                           ignore_index=True)


def roll_noise_sd(r: pd.Series) -> float:
    """Roll's estimate of microstructure noise in log price: sqrt(-cov(r_t, r_t-1)),
    0 when the autocovariance is not negative."""
    x = r.dropna().to_numpy(dtype="float64")
    if len(x) < 100:
        return 0.0
    x = x - x.mean()
    cov = float(np.mean(x[1:] * x[:-1]))
    return float(np.sqrt(-cov)) if cov < 0 else 0.0


# ------------------------------------------------------------------- simulation
def simulate_returns(model: Any, W0: np.ndarray, minute0: np.ndarray, steps: int,
                     n_paths: int, rng: np.random.Generator, *, residuals: np.ndarray,
                     noise: str = "bootstrap", noise_scale: float = 1.0,
                     window_noise_sd: np.ndarray | float = 0.0,
                     use_model: bool = True, step: int = 1,
                     sig_cap: float = 0.0) -> np.ndarray:
    """Cumulative log-return paths, shape (starts, n_paths, steps + 1), first column 0.

    ``W0``: (starts, n) windows of real bar returns (last column most recent);
    ``minute0``: (starts,) decision time of each start in UTC minutes since 1970 (a
    minute of the day is enough for steps under an hour); ``step``: bar size in minutes,
    the clock advances by it each step. ``use_model=False`` gives the no-forecast control
    (same noise, zero drift). ``sig_cap`` > 0 caps the volatility that sizes each step at
    that multiple of the starting window's, so a run of big simulated shocks cannot keep
    feeding on itself (0: no cap).
    """
    starts, n = W0.shape
    W = np.repeat(W0, n_paths, axis=0)
    wn = np.repeat(np.broadcast_to(np.asarray(window_noise_sd, dtype="float64"),
                                   (starts,)), n_paths)
    if np.any(wn > 0):
        eta = rng.normal(size=(len(W), n + 1)) * wn[:, None]
        eta[:, -1] = 0.0                       # keep the live price: paths start there
        W = W + np.diff(eta, axis=1)
    minute = np.repeat(np.asarray(minute0, dtype="float64"), n_paths)
    ceiling = sig_cap * np.sqrt(np.mean(W ** 2, axis=1)) if sig_cap > 0 else None
    res = np.asarray(residuals, dtype="float64")
    out = np.zeros((len(W), steps + 1))
    for k in range(steps):
        X, sig = window_features(W, minute + k * step, step)
        if ceiling is not None:
            sig = np.minimum(sig, ceiling)
        mu = model.predict(X) if use_model else np.zeros(len(W))
        mu = np.nan_to_num(np.asarray(mu, dtype="float64"))
        if noise == "gaussian":
            e = rng.normal(size=len(W)) * res.std()
        else:
            e = res[rng.integers(0, len(res), size=len(W))]
        ret = np.nan_to_num(sig) * (mu + noise_scale * e)
        out[:, k + 1] = out[:, k] + ret
        W = np.concatenate([W[:, 1:], ret[:, None]], axis=1)
    return out.reshape(starts, n_paths, steps + 1)


def crps(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Continuous ranked probability score of sample forecasts (rows) against ``y``
    (lower is better): E|X - y| - 0.5 E|X - X'|, via the sorted-sample formula."""
    x = np.sort(samples, axis=1)
    m = x.shape[1]
    term1 = np.mean(np.abs(x - y[:, None]), axis=1)
    i = np.arange(1, m + 1)
    term2 = np.sum((2 * i - m - 1) * x, axis=1) / (m * m)
    return term1 - term2


# ---------------------------------------------------------------------- model
@dataclass
class PathModel:
    version: str
    n: int                                      # lookback, in bars
    kind: str                                   # "ridge" or "lgbm"
    forecaster: Any
    residuals: np.ndarray                       # standardized residual sample
    noise: str = "bootstrap"
    noise_scale: float = 1.0
    window_noise: dict[str, float] = field(default_factory=dict)   # per asset, log price
    manifest: dict = field(default_factory=dict)
    step: int = 1                               # bar size in minutes
    label: str = "1m"                           # e.g. "15m", "4h", "3d"
    use_model: bool = True                      # False: no skill, zero drift (noise only)
    sig_cap: float = 0.0                        # volatility ceiling (x starting), 0 = none

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.forecaster.predict(X[feature_names(self.n, self.step)])

    def simulate(self, closes: np.ndarray, last_close_time: pd.Timestamp, asset: str,
                 steps: int, n_paths: int, seed: int | None = None) -> np.ndarray:
        """Price paths (n_paths, steps + 1) from the last ``n + 1`` closes (oldest first,
        one per bar, i.e. ``step`` minutes apart, the last at ``last_close_time``);
        column 0 is the last close and column k the close ``k`` bars later."""
        closes = np.asarray(closes, dtype="float64")
        if len(closes) < self.n + 1:
            raise ValueError(f"need {self.n + 1} closes, got {len(closes)}")
        r = np.diff(np.log(closes[-(self.n + 1):]))
        missing = ~np.isfinite(r)
        if missing.mean() > 0.05:
            raise ValueError("too many missing bars in the lookback window")
        r[missing] = 0.0
        rng = np.random.default_rng(seed)
        paths = simulate_returns(self, r[None, :], np.array([epoch_minute(last_close_time)]),
                                 steps, n_paths, rng, residuals=self.residuals,
                                 noise=self.noise, noise_scale=self.noise_scale,
                                 window_noise_sd=self.window_noise.get(asset, 0.0),
                                 use_model=self.use_model, step=self.step,
                                 sig_cap=self.sig_cap)[0]
        return closes[-1] * np.exp(paths)


def paths_dir(settings: Settings, label: str | None = None) -> Path:
    root = settings.paths.models_dir / "montecarlo"
    return root / label if label else root


def save(model: PathModel, settings: Settings) -> Path:
    """Store under montecarlo/<label>/<version>/ and make it that step's current model."""
    base = paths_dir(settings, model.label)
    out = base / model.version
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    (out / "manifest.json").write_text(json.dumps(model.manifest, indent=2, default=float),
                                       encoding="utf-8")
    (base / "current.txt").write_text(model.version, encoding="utf-8")
    return out


def load(settings: Settings, label: str = "1m") -> PathModel:
    cur = paths_dir(settings, label) / "current.txt"
    if not cur.exists():
        raise FileNotFoundError(f"No {label} path model yet. Run `meridian models montecarlo`.")
    version = cur.read_text(encoding="utf-8").strip()
    with open(paths_dir(settings, label) / version / "model.pkl", "rb") as fh:
        model = pickle.load(fh)
    cfg = settings.montecarlo.models.get(label)
    model.sig_cap = cfg.sig_cap if cfg else 0.0     # a simulation setting: no retraining
    return model


def load_all(settings: Settings) -> dict[str, PathModel]:
    """Every configured step that has a trained model, shortest step first."""
    out = {}
    for label in settings.montecarlo.models:
        try:
            out[label] = load(settings, label)
        except FileNotFoundError:
            continue
    return dict(sorted(out.items(), key=lambda kv: kv[1].step))


def stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


# --------------------------------------------------------------------- fitting
TARGET_CLIP = 10.0        # |z| above this (a minute 10x the window's volatility) is clipped
RESIDUAL_CLIP = 20.0
RESIDUAL_SAMPLE = 200_000


def fit(rows: pd.DataFrame, n: int, kind: str, seed: int = 0, step: int = 1
        ) -> tuple[Any, np.ndarray]:
    """Fit a path model on ``training_rows`` output; returns the forecaster and a sample
    of its standardized residuals (the step noise)."""
    from meridian.models.forecasters import LGBMForecaster, RidgeForecaster

    X = rows[feature_names(n, step)]
    z = rows["z_next"]
    y = z.clip(-TARGET_CLIP, TARGET_CLIP)
    if kind == "ridge":
        f = RidgeForecaster().fit(X, y)
    elif kind == "lgbm":
        f = LGBMForecaster(gap=pd.Timedelta(minutes=step)).fit(X, y, times=rows["time"])
    else:
        raise ValueError(f"unknown model {kind}")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(rows), size=min(RESIDUAL_SAMPLE, len(rows)), replace=False)
    res = (z.to_numpy()[idx] - f.predict(X.iloc[idx])).clip(-RESIDUAL_CLIP, RESIDUAL_CLIP)
    return f, res.astype("float32")


def train(settings: Settings, closes: pd.DataFrame, label: str = "1m") -> PathModel:
    """Fit step ``label``'s configured model on all research minutes (``closes``: wide
    minute grid of closes before the hold-out) and estimate each coin's window noise."""
    from meridian.features.minute import minutes_of

    cfg = settings.montecarlo.models[label]
    step = minutes_of(label)
    rows = training_rows(closes, cfg.lookback, cfg.train_every, step)
    f, res = fit(rows, cfg.lookback, cfg.model, step=step)
    roll = {a: roll_noise_sd(np.log(closes[a]).diff()) for a in closes.columns}
    version = stamp()
    manifest = {"version": version, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "label": label, "step_minutes": step, "lookback": cfg.lookback,
                "model": cfg.model, "use_model": cfg.use_model, "noise": cfg.noise,
                "noise_scale": cfg.noise_scale, "window_noise": cfg.window_noise,
                "roll_noise_sd": roll, "rows": len(rows),
                "trained_through": str(closes.index.max()),
                "residual_mean": float(res.mean()), "residual_sd": float(res.std())}
    return PathModel(version, cfg.lookback, cfg.model, f, res, cfg.noise, cfg.noise_scale,
                     roll if cfg.window_noise else {}, manifest, step=step, label=label,
                     use_model=cfg.use_model)
