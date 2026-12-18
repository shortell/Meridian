"""Feature lab: does a candidate feature family add forecasting skill to the base set?

Every family gets the same test, fixed in ``settings.research`` before any results:

1. Walk-forward exactly as ``models evaluate`` (same folds, purge, row spacing), with a
   LightGBM return model and a LightGBM volatility model, on the **base** features and on
   **base + family**. The return model is uncalibrated here: the lab compares rankings
   (IC), and calibration can zero a whole fold, hiding differences.
2. Daily rank IC of each model against the real forward return over 2022-2024
   (about 1,095 days). The family's gain = candidate minus base, per day; its
   **Newey-West t-stat** (lags cover the target overlap) must reach ``hurdle_t``, and the
   gain must be positive in at least ``min_better_folds`` of the 7 folds, on at least one
   horizon, with no horizon losing more than ``max_ic_loss`` IC.
3. The volatility model is compared the same way on daily squared error (reported; a
   family can be useful for volatility bands alone).

Base results are cached per horizon (``data/research/base/``) and family features per
family (``data/features/1m/families/``), both keyed by the dataset build and the code
that made them. Nothing here reads the hold-out.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from meridian.config import Settings
from meridian.features.families import FAMILIES
from meridian.features.minute import FEATURE_NAMES, MinutePanel, minutes_of
from meridian.ingestion.store import atomic_write_parquet
from meridian.models.dataset import dataset_dir, load_dataset
from meridian.models.featuresets import family_features, family_key  # noqa: F401
from meridian.models.forecasters import LGBMForecaster
from meridian.models.walkforward import (  # noqa: F401 - daily_ic etc. re-exported
    daily_ic,
    folds,
    horizon_rows,
    newey_west_t,
    nw_lags,
    rank_ic,
)

logger = logging.getLogger(__name__)
LAB_VERSION = "2"
KEYS = ["time", "asset"]


def lab_dir(settings: Settings) -> Path:
    return settings.paths.data_root / "research"


def _hash(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def _dataset_stamp(settings: Settings) -> str:
    manifest = dataset_dir(settings) / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError("No model dataset yet. Run `meridian models dataset`.")
    return json.loads(manifest.read_text(encoding="utf-8"))["created_at"]


# --------------------------------------------------------------------- features
# Family features are cached by ``models/featuresets.py`` (shared with model training).


# ------------------------------------------------------------------ walk-forward
@dataclass
class Walk:
    predictions: pd.DataFrame        # time, asset, fold, pred, real
    importance: pd.Series            # mean gain share per feature


def walk(df: pd.DataFrame, horizon: str, settings: Settings, feats: list[str],
         kind: str, transform: Callable[[], Any] | None = None) -> Walk:
    """Walk-forward predictions of one LightGBM model (``kind`` = "ret" or "vol").

    ``transform`` (Stage 5): a factory of objects with ``fit(train, feats, target,
    cutoff)`` and ``transform(frame) -> DataFrame``. A fresh one is fitted on each
    fold's training rows only, and its output replaces ``feats`` as model inputs.
    """
    h = pd.Timedelta(minutes=minutes_of(horizon))
    rows = horizon_rows(df, horizon, settings)
    if kind == "ret":
        target, real, objective = f"fwd_ret_{horizon}_voladj", f"fwd_ret_{horizon}", "huber"
    else:
        target = real = f"fwd_rv_{horizon}_ratio"
        objective = "l2"
        rows = rows[rows[target].notna()]
    parts, gains = [], []
    for k, fold in enumerate(folds(settings)):
        train = rows[rows["time"] + h <= fold.test_start]
        test = rows[(rows["time"] >= fold.test_start) & (rows["time"] < fold.test_end)]
        if len(train) < 1000 or test.empty:
            continue
        cols = feats
        if transform is not None:
            tr = transform().fit(train, feats, target, fold.test_start)
            train = pd.concat([train[["time"]], tr.transform(train), train[[target]]], axis=1)
            test = pd.concat([test[["time", "asset", real]], tr.transform(test)], axis=1)
            cols = [c for c in train.columns if c not in ("time", target)]
        cfg = settings.research
        preds, imps = [], []
        for seed in range(cfg.seeds):        # average seeds: compare features, not luck
            model = LGBMForecaster(
                params={"random_state": seed, "colsample_bytree": cfg.colsample},
                gap=h, objective=objective, calibrate=False,
            ).fit(train[cols], train[target], times=train["time"])
            preds.append(model.predict(test[cols]))
            g = model.importance()
            imps.append(g / g.sum() if g.sum() > 0 else g)
        parts.append(pd.DataFrame({"time": test["time"].to_numpy(),
                                   "asset": test["asset"].to_numpy(), "fold": k,
                                   "pred": np.mean(preds, axis=0),
                                   "real": test[real].to_numpy()}))
        gains.append(pd.concat(imps, axis=1).mean(axis=1))
    return Walk(pd.concat(parts, ignore_index=True), pd.concat(gains, axis=1).mean(axis=1))


def base_walk(df: pd.DataFrame, horizon: str, settings: Settings, kind: str) -> Walk:
    """The base-feature walk, cached per dataset build and lab version."""
    root = lab_dir(settings) / "base"
    path = root / f"{horizon}_{kind}.parquet"
    meta = root / f"{horizon}_{kind}.json"
    key = _hash(LAB_VERSION, _dataset_stamp(settings), ",".join(FEATURE_NAMES),
                json.dumps(settings.models.train_every, sort_keys=True),
                settings.models.test_period, str(settings.models.walk_forward_start),
                json.dumps(settings.research.model_dump(mode="json"), sort_keys=True),
                inspect.getsource(LGBMForecaster), inspect.getsource(walk))
    if path.exists() and meta.exists():
        m = json.loads(meta.read_text())
        if m["key"] == key:
            return Walk(pd.read_parquet(path), pd.Series(m["importance"]))
    w = walk(df, horizon, settings, FEATURE_NAMES, kind)
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(path, w.predictions)
    meta.write_text(json.dumps({"key": key, "importance": w.importance.to_dict()}))
    return w


# ---------------------------------------------------------------------- scoring
def compare_returns(base: pd.DataFrame, cand: pd.DataFrame, horizon: str) -> dict:
    b, c = daily_ic(base), daily_ic(cand)
    days = b.index.intersection(c.index)
    diff = (c[days] - b[days]).to_numpy()
    fb = base.groupby("fold").apply(lambda g: rank_ic(g["pred"], g["real"]),
                                    include_groups=False)
    fc = cand.groupby("fold").apply(lambda g: rank_ic(g["pred"], g["real"]),
                                    include_groups=False)
    fold_gain = (fc - fb).dropna()
    return {"ic_base": float(b[days].mean()), "ic_cand": float(c[days].mean()),
            "ic_gain": float(diff.mean()), "t": newey_west_t(diff, nw_lags(len(days), horizon)),
            "folds_better": int((fold_gain > 0).sum()), "folds": len(fold_gain),
            "fold_gain": [round(float(v), 4) for v in fold_gain], "days": len(days)}


def compare_volatility(base: pd.DataFrame, cand: pd.DataFrame, horizon: str) -> dict:
    keys = ["time", "asset"]
    m = base.merge(cand[keys + ["pred"]], on=keys, suffixes=("_b", "_c")).dropna()
    day = m["time"].dt.floor("D")
    se_b = ((m["real"] - m["pred_b"]) ** 2).groupby(day).mean()
    se_c = ((m["real"] - m["pred_c"]) ** 2).groupby(day).mean()
    gain = (se_b - se_c).to_numpy()
    naive = (m["real"] ** 2).sum()
    return {"r2_base": float(1 - ((m["real"] - m["pred_b"]) ** 2).sum() / naive),
            "r2_cand": float(1 - ((m["real"] - m["pred_c"]) ** 2).sum() / naive),
            "t": newey_west_t(gain, nw_lags(len(gain), horizon))}


def verdict(rows: dict[str, dict], settings: Settings,
            null: dict[str, float] | None = None) -> dict:
    """``null``: per horizon, the largest t any placebo draw reached (lab v2)."""
    cfg = settings.research
    null = null or {}
    bar = {h: max(cfg.hurdle_t, null.get(h, -np.inf)) for h in rows}
    winners = [h for h, r in rows.items()
               if r["returns"]["t"] >= bar[h]
               and r["returns"]["folds_better"] >= cfg.min_better_folds]
    losers = [h for h, r in rows.items() if r["returns"]["ic_gain"] < -cfg.max_ic_loss]
    vol_winners = [h for h, r in rows.items() if r["volatility"]["t"] >= cfg.hurdle_t]
    return {"passes": bool(winners) and not losers, "winning_horizons": winners,
            "losing_horizons": losers, "volatility_winning_horizons": vol_winners,
            "t_bar": {h: round(float(b), 2) for h, b in bar.items()},
            "placebo_draws": len(null.get("_labels", []))}


def latest_results(settings: Settings) -> dict[str, dict]:
    """Latest result per label, current lab version only."""
    root = lab_dir(settings) / "runs"
    latest: dict[str, dict] = {}
    for p in sorted(root.glob("*/result.json")) if root.exists() else []:
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("lab_version") == LAB_VERSION and "rows" in r and "families" in r:
            latest[r["label"]] = r
    return latest


def placebo_null(results: dict[str, dict], exclude: str = "") -> dict:
    """Per horizon, the max t of the placebo draws (excluding ``exclude``)."""
    null: dict = {"_labels": []}
    for label, r in results.items():
        if label == exclude or not all(f.startswith("placebo") for f in r["families"]):
            continue
        null["_labels"].append(label)
        for h, row in r["rows"].items():
            null[h] = max(null.get(h, -np.inf), row["returns"]["t"])
    return null


# -------------------------------------------------------------------------- run
@dataclass
class LabResult:
    label: str
    families: list[str]
    rows: dict[str, dict]
    verdict: dict
    path: Path


def run(settings: Settings, families: list[str], panel: Callable[[], MinutePanel],
        horizons: list[str] | None = None, log_mlflow: bool = True) -> LabResult:
    """Test ``families`` together (one candidate = base + all their features)."""
    unknown = [f for f in families if f not in FAMILIES]
    if unknown:
        raise KeyError(f"unknown families {unknown}; known: {sorted(FAMILIES)}")
    fams = [FAMILIES[f] for f in families]
    hs = list(horizons or settings.research.horizons)
    for fam in fams:
        hs += [h for h in fam.extra_horizons if h not in hs]
    label = "+".join(families)
    cached: dict[str, MinutePanel] = {}

    def lazy_panel() -> MinutePanel:
        if "p" not in cached:
            cached["p"] = panel()
        return cached["p"]

    frames = [family_features(settings, f, lazy_panel) for f in fams]
    cached.clear()
    new = [n for f in fams for n in f.names]
    df = load_dataset(settings, hs)
    for fr in frames:
        df = df.merge(fr, on=KEYS, how="left", validate="one_to_one")
    feats = FEATURE_NAMES + new
    rows: dict[str, dict] = {}
    for h in hs:
        t0 = time.perf_counter()
        r: dict = {}
        for kind, compare in (("ret", compare_returns), ("vol", compare_volatility)):
            base = base_walk(df, h, settings, kind)
            cand = walk(df, h, settings, feats, kind)
            r["returns" if kind == "ret" else "volatility"] = compare(
                base.predictions, cand.predictions, h)
            if kind == "ret":
                share = cand.importance.reindex(new).fillna(0.0)
                r["new_gain_share"] = float(share.sum())
                r["top_new"] = {k: round(float(v), 4) for k, v in
                                share.sort_values(ascending=False).head(5).items()}
        r["seconds"] = round(time.perf_counter() - t0, 1)
        rows[h] = r
        rr = r["returns"]
        logger.info("%s %s: IC %.4f -> %.4f (gain %+.4f, t %.2f, %d/%d folds); vol t %.2f",
                    label, h, rr["ic_base"], rr["ic_cand"], rr["ic_gain"], rr["t"],
                    rr["folds_better"], rr["folds"], r["volatility"]["t"])
    v = verdict(rows, settings, placebo_null(latest_results(settings), exclude=label))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = lab_dir(settings) / "runs" / f"{stamp}_{label}"
    out.mkdir(parents=True, exist_ok=True)
    result = {"label": label, "families": families, "features": new, "rows": rows,
              "verdict": v, "test": settings.research.model_dump(mode="json"),
              "lab_version": LAB_VERSION, "dataset": _dataset_stamp(settings),
              "created_at": stamp}
    (out / "result.json").write_text(json.dumps(result, indent=2, default=float),
                                     encoding="utf-8")
    table(result).to_csv(out / "summary.csv")
    if log_mlflow:
        _log_mlflow(settings, result)
    return LabResult(label, families, rows, v, out)


def table(result: dict) -> pd.DataFrame:
    recs = []
    for h, r in result["rows"].items():
        rr, vv = r["returns"], r["volatility"]
        recs.append({"family": result["label"], "horizon": h, "ic_base": rr["ic_base"],
                     "ic_cand": rr["ic_cand"], "ic_gain": rr["ic_gain"], "t": rr["t"],
                     "folds_better": f"{rr['folds_better']}/{rr['folds']}",
                     "vol_r2_base": vv["r2_base"], "vol_r2_cand": vv["r2_cand"],
                     "vol_t": vv["t"], "new_gain_share": r["new_gain_share"],
                     "top_new": ", ".join(r["top_new"])})
    return pd.DataFrame(recs).set_index(["family", "horizon"])


def report(settings: Settings) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Latest result of every tested label: per-horizon table and verdicts."""
    latest = latest_results(settings)
    if not latest:
        raise FileNotFoundError("No lab results yet. Run `meridian research run <family>`.")
    # Verdicts are recomputed against the current placebo null, so a family tested
    # before the placebo draws is judged by the same bar as one tested after.
    verdicts = {k: verdict(r["rows"], settings, placebo_null(latest, exclude=k))
                for k, r in latest.items()}
    return pd.concat([table(r) for r in latest.values()]), verdicts


def _log_mlflow(settings: Settings, result: dict) -> None:
    try:
        import mlflow
    except ImportError:          # pragma: no cover - declared dependency
        return
    mlflow.set_tracking_uri(f"sqlite:///{(settings.paths.data_root / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("meridian-research")
    with mlflow.start_run(run_name=result["label"]):
        mlflow.log_params({"families": result["label"], "new_features": len(result["features"]),
                           "lab_version": LAB_VERSION, "passes": result["verdict"]["passes"]})
        for h, r in result["rows"].items():
            for k in ("ic_gain", "t"):
                mlflow.log_metric(f"{h}.{k}", float(r["returns"][k]))
            mlflow.log_metric(f"{h}.vol_t", float(r["volatility"]["t"]))
