"""Evaluate, select and train the forecast models; save and load model bundles.

Flow (see README "Forecast models"):

1. ``evaluate``: walk-forward for every horizon (``walkforward.py``). Results go to
   ``data/models/evaluations/<UTC stamp>/`` and to MLflow (``data/mlflow.db``).
2. ``select``: per horizon, the return model with the highest Newey-West t-stat of its
   daily IC (size *and* consistency; review-log entry 43 - the first version took the
   best mean per-fold IC, which picked a LightGBM that forecast zero in 3 of 7 test
   periods at 1h). A horizon counts as having **skill** only if that model's mean fold IC
   is positive in most folds and the t-stat is at least 2; otherwise it is still shown
   live, but labelled "no demonstrated skill".
3. ``train_final``: refit the selected return model and the volatility model per horizon
   on all research data (targets known before the hold-out) and save a bundle under
   ``data/models/bundles/<UTC stamp>/``; ``data/models/current.txt`` names the live one.
"""

from __future__ import annotations

import json
import logging
import pickle
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from meridian.config import Settings
from meridian.features.build import git_commit
from meridian.features.families import FAMILIES
from meridian.features.minute import FEATURE_NAMES, MinutePanel, minutes_of
from meridian.models.dataset import dataset_dir, load_dataset
from meridian.models.featuresets import (
    all_families,
    attach_families,
    family_names,
    return_families,
    return_features,
    volatility_families,
    volatility_features,
)
from meridian.models.forecasters import LGBMForecaster, RidgeForecaster
from meridian.models.walkforward import (
    RETURN_MODELS,
    HorizonResult,
    evaluate_horizon,
    horizon_rows,
    score_returns,
    score_volatility,
)

logger = logging.getLogger(__name__)
SKILL_MIN_T = 2.0


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


# --------------------------------------------------------------------- selection
def _t(metrics: dict) -> float:
    """Selection statistic: Newey-West t of the daily IC (about 1,000 test days), or the
    per-period t for evaluations saved before it existed. The per-period t over only 7
    periods is fragile: near-identical small ICs give a huge t even on pure noise."""
    if not metrics["ic_folds"]:
        return -np.inf
    t = metrics.get("ic_t_daily", metrics["ic_t"])
    return float(t) if t is not None and np.isfinite(t) else -np.inf


def select(results: dict[str, dict]) -> dict[str, dict]:
    """``results[h]`` = {"returns": {model: metrics}, ...} -> per-horizon choice."""
    out = {}
    for h, res in results.items():
        scores = {m: float(np.nan_to_num(np.mean(v["ic_folds"]), nan=-np.inf))
                  if v["ic_folds"] else -np.inf for m, v in res["returns"].items()}
        tstats = {m: _t(v) for m, v in res["returns"].items()}
        best = max(tstats, key=tstats.get)
        m = res["returns"][best]
        positive = sum(v > 0 for v in m["ic_folds"])
        t = tstats[best]
        skill = (scores[best] > 0 and positive > len(m["ic_folds"]) / 2
                 and np.isfinite(t) and t >= SKILL_MIN_T)
        out[h] = {"model": best, "mean_fold_ic": round(scores[best], 4),
                  "positive_folds": f"{positive}/{len(m['ic_folds'])}",
                  "ic_t": round(t, 2) if np.isfinite(t) else None,
                  "skill": bool(skill)}
    return out


# -------------------------------------------------------------------- evaluation
@dataclass
class Evaluation:
    path: Path
    results: dict[str, dict]
    selection: dict[str, dict]


def _summary(r: HorizonResult) -> dict:
    return {"returns": r.returns, "volatility": r.volatility,
            "seconds": round(r.seconds, 1)}


def evaluate(settings: Settings, horizons: list[str] | None = None,
             log_mlflow: bool = True, panel: Callable[[], MinutePanel] | None = None
             ) -> Evaluation:
    """``panel`` builds the research minute panel if an adopted family's features are
    not cached yet."""
    horizons = horizons or settings.models.horizons
    df = attach_families(load_dataset(settings, horizons), settings,
                         all_families(settings, horizons), panel)
    out = settings.paths.models_dir / "evaluations" / _stamp()
    out.mkdir(parents=True)
    results = {}
    for h in horizons:
        r = evaluate_horizon(df, h, settings, return_features(settings, h),
                             volatility_features(settings, h))
        logger.info("%s: lgbm IC %.4f ridge IC %.4f vol corr %.3f (%.0fs)", h,
                    r.returns["lgbm"]["ic"], r.returns["ridge"]["ic"],
                    r.volatility["vol_corr"], r.seconds)
        results[h] = _summary(r)
        r.predictions.to_parquet(out / f"predictions_{h}.parquet", index=False)
        r.importance.to_parquet(out / f"importance_{h}.parquet", index=False)
    selection = select(results)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "dataset": json.loads((dataset_dir(settings) / "manifest.json").read_text()),
        "config": json.loads(settings.models.model_dump_json()),
        "families": {h: {"returns": return_families(settings, h),
                         "volatility": volatility_families(settings, h)} for h in horizons},
        # Exact per-horizon inputs (after any lookback cap); train_final reuses them.
        "features": {h: {"returns": return_features(settings, h),
                         "volatility": volatility_features(settings, h)} for h in horizons},
        "results": results,
        "selection": selection,
    }
    (out / "evaluation.json").write_text(json.dumps(manifest, indent=2, default=float),
                                         encoding="utf-8")
    metrics_table(results).to_csv(out / "metrics.csv")
    if log_mlflow:
        _log_mlflow(settings, out, results, selection)
    return Evaluation(out, results, selection)


def rescore(settings: Settings, path: Path | None = None, log_mlflow: bool = True
            ) -> Evaluation:
    """Recompute metrics and selection from an evaluation's saved predictions (no
    retraining), e.g. after a scoring fix. Rewrites evaluation.json and metrics.csv."""
    path = path or latest_evaluation(settings)
    manifest = json.loads((path / "evaluation.json").read_text(encoding="utf-8"))
    results = {}
    for h, old in manifest["results"].items():
        pred = pd.read_parquet(path / f"predictions_{h}.parquet")
        results[h] = {"returns": score_returns(pred, h),
                      "volatility": score_volatility(pred, h),
                      "seconds": old.get("seconds")}
    selection = select(results)
    manifest.update(results=results, selection=selection,
                    rescored_at=datetime.now(UTC).isoformat(timespec="seconds"))
    (path / "evaluation.json").write_text(json.dumps(manifest, indent=2, default=float),
                                          encoding="utf-8")
    metrics_table(results).to_csv(path / "metrics.csv")
    if log_mlflow:
        _log_mlflow(settings, path, results, selection)
    return Evaluation(path, results, selection)


def metrics_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for h, res in results.items():
        for m in RETURN_MODELS:
            v = res["returns"][m]
            rows.append({"horizon": h, "model": m, **{k: v[k] for k in
                         ("ic", "ic_xs", "hit", "coverage", "r2_vs_zero", "ic_t", "rows")},
                         "min_fold_ic": min(v["ic_folds"]), "max_fold_ic": max(v["ic_folds"])})
        rows.append({"horizon": h, "model": "volatility", "ic": res["volatility"]["vol_corr"],
                     "r2_vs_zero": res["volatility"]["vol_r2_vs_naive"],
                     "rows": res["volatility"]["vol_rows"]})
    return pd.DataFrame(rows).set_index(["horizon", "model"])


def _log_mlflow(settings: Settings, out: Path, results: dict, selection: dict) -> None:
    try:
        import mlflow
    except ImportError:          # pragma: no cover - mlflow is a declared dependency
        logger.warning("mlflow not installed; skipping experiment logging")
        return
    mlflow.set_tracking_uri(f"sqlite:///{(settings.paths.data_root / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("meridian-forecasts")
    with mlflow.start_run(run_name=f"walk-forward {out.name}"):
        mlflow.log_params({"horizons": ",".join(results), "features": len(FEATURE_NAMES),
                           "return_families": ",".join(settings.models.return_families),
                           "volatility_families": ",".join(
                               settings.models.volatility_families),
                           "test_period": settings.models.test_period,
                           "walk_forward_start": str(settings.models.walk_forward_start),
                           "git_commit": git_commit() or "unknown"})
        for h, res in results.items():
            for m, v in res["returns"].items():
                for k in ("ic", "ic_xs", "hit", "r2_vs_zero"):
                    mlflow.log_metric(f"{h}.{m}.{k}", float(v[k]))
            mlflow.log_metric(f"{h}.vol.corr", float(res["volatility"]["vol_corr"]))
            mlflow.log_metric(f"{h}.skill", float(selection[h]["skill"]))
        mlflow.log_artifact(str(out / "evaluation.json"))
        mlflow.log_artifact(str(out / "metrics.csv"))


def latest_evaluation(settings: Settings) -> Path:
    root = settings.paths.models_dir / "evaluations"
    runs = sorted(p for p in root.glob("*") if (p / "evaluation.json").exists()) \
        if root.exists() else []
    if not runs:
        raise FileNotFoundError("No model evaluation yet. Run `meridian models evaluate`.")
    return runs[-1]


# ------------------------------------------------------------------ final models
@dataclass
class HorizonModel:
    horizon: str
    kind: str                      # ridge | lgbm | ensemble
    returns: list                  # fitted forecasters (averaged for the ensemble)
    volatility: LGBMForecaster
    skill: bool
    features: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    vol_features: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    band_scale: float = 1.0        # conformal: +-band_scale x sigma covers ~68% (see below)

    def predict_z(self, X: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict(X[self.features]) for m in self.returns], axis=0)

    def predict_log_vol(self, X: pd.DataFrame) -> np.ndarray:
        return self.volatility.predict(X[self.vol_features])

    def __setstate__(self, state: dict) -> None:      # bundles from before Stage 6
        state.setdefault("features", list(FEATURE_NAMES))
        state.setdefault("vol_features", list(FEATURE_NAMES))
        state.setdefault("band_scale", 1.0)
        self.__dict__.update(state)


BAND_COVERAGE = 0.6827
BAND_WINDOW = pd.Timedelta(days=365)


def band_scale(pred: pd.DataFrame, horizon: str, model: str) -> float:
    """Split-conformal width for the live +-1 sigma band.

    From walk-forward (out-of-sample) predictions over the last ``BAND_WINDOW`` of
    research data: the 68.27% quantile of |actual z - forecast z| / predicted sigma. A
    fixed +-1 sigma covered 65-77% depending on the horizon (research model layer); this
    makes the band's average coverage right. Returns 1.0 if there is too little data.
    """
    z = pred[f"fwd_ret_{horizon}"] / (pred["vol_24h"] * np.sqrt(minutes_of(horizon)))
    col = "pred_ensemble" if model == "ensemble" else f"pred_{model}"
    score = (z - pred[col]).abs() / np.exp(pred["pred_vol"])
    recent = pred["time"] >= pred["time"].max() - BAND_WINDOW
    score = score[recent & np.isfinite(score)]
    return float(np.quantile(score, BAND_COVERAGE)) if len(score) >= 500 else 1.0


@dataclass
class Bundle:
    version: str
    features: list[str]
    models: dict[str, HorizonModel]
    manifest: dict


def train_final(settings: Settings, evaluation: Path | None = None,
                panel: Callable[[], MinutePanel] | None = None) -> Path:
    """Fit the selected models on all research data and save a new live bundle.

    Uses the features the evaluation used (not the current config), so the bundle is
    exactly what was evaluated, and sets each horizon's conformal band width
    from that evaluation's out-of-sample predictions."""
    evaluation = evaluation or latest_evaluation(settings)
    ev = json.loads((evaluation / "evaluation.json").read_text(encoding="utf-8"))
    selection = ev["selection"]
    horizons = list(selection)
    fams = ev.get("families", {})
    ret_fams = {h: fams.get(h, {}).get("returns", []) for h in horizons}
    vol_fams = {h: fams.get(h, {}).get("volatility", []) for h in horizons}
    # Evaluations from before lookback caps record families only: every feature of them.
    exact = ev.get("features", {})
    ret_feats = {h: exact.get(h, {}).get("returns", FEATURE_NAMES + family_names(ret_fams[h]))
                 for h in horizons}
    vol_feats = {h: exact.get(h, {}).get("volatility",
                                         FEATURE_NAMES + family_names(vol_fams[h]))
                 for h in horizons}
    # A family a lookback cap removed entirely is not needed (live need not compute it).
    ret_fams = {h: [f for f in ret_fams[h] if set(FAMILIES[f].names) & set(ret_feats[h])]
                for h in horizons}
    vol_fams = {h: [f for f in vol_fams[h] if set(FAMILIES[f].names) & set(vol_feats[h])]
                for h in horizons}
    used = list(dict.fromkeys(f for h in horizons for f in ret_fams[h] + vol_fams[h]))
    df = attach_families(load_dataset(settings, horizons), settings, used, panel)
    models: dict[str, HorizonModel] = {}
    for h in horizons:
        gap = pd.Timedelta(minutes=minutes_of(h))
        rows = horizon_rows(df, h, settings)
        feats, vfeats = ret_feats[h], vol_feats[h]
        X, z = rows[feats], rows[f"fwd_ret_{h}_voladj"]
        kind = selection[h]["model"]
        fitted = []
        if kind in ("ridge", "ensemble"):
            fitted.append(RidgeForecaster().fit(X, z))
        if kind in ("lgbm", "ensemble"):
            fitted.append(LGBMForecaster(gap=gap).fit(X, z, times=rows["time"]))
        rvt = f"fwd_rv_{h}_ratio"
        ok = rows[rvt].notna()
        vol = LGBMForecaster(gap=gap, objective="l2", calibrate=False).fit(
            rows.loc[ok, vfeats], rows.loc[ok, rvt], times=rows.loc[ok, "time"])
        saved = evaluation / f"predictions_{h}.parquet"
        if saved.exists():
            scale = band_scale(pd.read_parquet(saved), h, kind)
        else:
            logger.warning("%s: no saved walk-forward predictions; band left at +-1 sigma", h)
            scale = 1.0
        models[h] = HorizonModel(h, kind, fitted, vol, selection[h]["skill"], feats, vfeats,
                                 scale)
        logger.info("%s: trained %s on %d rows (through %s); band x%.3f", h, kind,
                    len(rows), rows["time"].max(), scale)
    version = _stamp()
    out = settings.paths.models_dir / "bundles" / version
    out.mkdir(parents=True)
    manifest = {
        "version": version,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "evaluation": evaluation.name,
        "selection": selection,
        "features": FEATURE_NAMES,
        "families": used,
        "horizon_features": {h: {"returns": ret_fams[h], "volatility": vol_fams[h],
                                 "n_return_features": len(ret_feats[h]),
                                 "n_volatility_features": len(vol_feats[h]),
                                 "band_scale": round(models[h].band_scale, 4)}
                             for h in horizons},
        "trained_through": str(pd.Timestamp(settings.features.holdout_start)),
    }
    with open(out / "bundle.pkl", "wb") as fh:
        all_feats = FEATURE_NAMES + family_names(used)
        pickle.dump(Bundle(version, all_feats, models, manifest), fh)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (settings.paths.models_dir / "current.txt").write_text(version, encoding="utf-8")
    return out


def load_bundle(settings: Settings, version: str | None = None) -> Bundle:
    root = settings.paths.models_dir
    if version is None:
        pointer = root / "current.txt"
        if not pointer.exists():
            raise FileNotFoundError("No trained models yet. Run `meridian models train`.")
        version = pointer.read_text(encoding="utf-8").strip()
    with open(root / "bundles" / version / "bundle.pkl", "rb") as fh:
        bundle = pickle.load(fh)          # our own files only (written by train_final)
    expected = FEATURE_NAMES + family_names(bundle_families(bundle))
    if list(bundle.features) != expected:
        raise ValueError("model bundle was trained on a different feature list; retrain")
    return bundle


def bundle_families(bundle: Bundle) -> list[str]:
    """Research families the bundle's models need (empty for pre-Stage-6 bundles)."""
    return list(bundle.manifest.get("families", []))
