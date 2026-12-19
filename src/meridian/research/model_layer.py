"""Model-layer experiments on saved walk-forward predictions (no retraining).

* Dynamic model averaging of zero / ridge / LightGBM vs the current rule (the model with
  the best mean fold IC per horizon), compared on daily IC (Newey-West t of the
  difference) and on error vs predicting zero (forecast size matters here).
* Adaptive conformal bands vs the fixed ±1 sigma band: realized coverage of the 68%
  band, overall and month by month.

Uses the latest ``meridian models evaluate`` run (research data only).
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from meridian.config import Settings
from meridian.features.minute import minutes_of
from meridian.models.combine import dma_forecast, dma_weights
from meridian.models.conformal import aci_multipliers, coverage_report
from meridian.models.run import latest_evaluation
from meridian.research.lab import daily_ic, lab_dir, newey_west_t, nw_lags

logger = logging.getLogger(__name__)


def r2_vs_zero(z: pd.Series, p: np.ndarray) -> float:
    ok = z.notna().to_numpy() & np.isfinite(p)
    zz = z.to_numpy()[ok]
    return float(1 - ((zz - p[ok]) ** 2).sum() / (zz ** 2).sum())


def evaluate_horizon(pred: pd.DataFrame, horizon: str, selected: str) -> dict:
    pred = pred.sort_values("time", kind="stable").reset_index(drop=True)
    h = pd.Timedelta(minutes=minutes_of(horizon))
    z, real = pred[f"fwd_ret_{horizon}_voladj"], pred[f"fwd_ret_{horizon}"]
    models = pd.DataFrame({"zero": 0.0, "ridge": pred["pred_ridge"],
                           "lgbm": pred["pred_lgbm"]})
    w = dma_weights(pred["time"], models, z, h)
    candidates = {"selected": pred[f"pred_{selected}"].to_numpy(),
                  "lgbm": pred["pred_lgbm"].to_numpy(),
                  "ensemble": pred["pred_ensemble"].to_numpy(),
                  "dma": dma_forecast(pred["time"], models, w)}
    ics = {k: daily_ic(pd.DataFrame({"time": pred["time"], "pred": v, "real": real}))
           for k, v in candidates.items()}
    # A day where a model's forecast is constant (calibrated to zero) has no rank IC:
    # it counts as 0, i.e. no information that day.
    days = ics["dma"].index.union(ics["selected"].index)
    ics = {k: v.reindex(days, fill_value=0.0) for k, v in ics.items()}
    diff = (ics["dma"] - ics["selected"]).to_numpy()
    out = {"selected_model": selected,
           "models": {k: {"daily_ic": float(ics[k].mean()),
                          "r2_vs_zero": r2_vs_zero(z, v)} for k, v in candidates.items()},
           "dma_vs_selected_t": newey_west_t(diff, nw_lags(len(days), horizon)),
           "mean_weights": {k: round(float(v), 3) for k, v in w.mean().items()}}
    # Conformal bands around the selected forecast.
    sigma = np.exp(pred["pred_vol"])
    scores = (z - pred[f"pred_{selected}"]).abs() / sigma
    k = aci_multipliers(pred["time"], scores, h)
    out["bands"] = {"fixed_1sd": coverage_report(pred["time"], scores, 1.0),
                    "adaptive": coverage_report(pred["time"], scores, k),
                    "adaptive_k_median": float(np.median(k))}
    return out


def run(settings: Settings) -> tuple[dict, str]:
    ev = latest_evaluation(settings)
    manifest = json.loads((ev / "evaluation.json").read_text(encoding="utf-8"))
    results = {}
    for h, sel in manifest["selection"].items():
        pred = pd.read_parquet(ev / f"predictions_{h}.parquet")
        results[h] = evaluate_horizon(pred, h, sel["model"])
        logger.info("%s: done", h)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = lab_dir(settings) / "runs" / f"{stamp}_model_layer"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({"evaluation": ev.name, "rows": results},
                                                indent=2, default=float), encoding="utf-8")
    return results, str(out)
