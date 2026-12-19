"""Experiment: horizon-appropriate lookback windows (review-log entry 66).

Every horizon's model sees the same base features, whose windows reach back 7 days, plus
research families reaching back up to 90 days. This tests capping each horizon's
feature windows at a length that suits it, with the rule fixed before running
(2026-12-17):

* For each horizon, each cap in ``CAPS`` keeps only features whose longest window is at
  or below the cap (``featuresets.cap_lookback``). Each capped set is compared with
  the current, uncapped set using the lab's walk-forward (LightGBM, 3 seeds, 2022-2024
  test periods).
* Return models: a cap is acceptable if the daily-IC change is at least -0.002 (the
  lab's non-inferiority margin) and its Newey-West t is above -2.
* Volatility models: a cap is acceptable if the daily squared-error change has t > -2
  and R2 drops by no more than 0.005.
* Each horizon adopts the shortest acceptable cap, separately for returns and
  volatility. If no cap is acceptable, the horizon stays uncapped and the cost is
  reported so the owner can decide.

Usage:  uv run python experiments/lookback_caps.py
Writes: experiments/results/lookback_caps_<UTC stamp>.json (and prints a summary).
The 2025+ hold-out is never read (``load_dataset`` refuses hold-out rows).
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

from meridian.cli import App
from meridian.config import load_settings
from meridian.features.families import FAMILIES
from meridian.ingestion.schema import parse_duration
from meridian.models.dataset import load_dataset, research_panel
from meridian.models.featuresets import (
    all_families,
    cap_lookback,
    feature_lookback,
    return_features,
    volatility_features,
)
from meridian.research import lab

CAPS = {
    "5m": ["1h", "4h", "24h"],
    "15m": ["1h", "4h", "24h"],
    "30m": ["1h", "4h", "24h"],
    "1h": ["4h", "24h", "3d", "7d"],
    "4h": ["24h", "3d", "7d", "14d"],
    "24h": ["3d", "7d"],
    "3d": ["3d"],
}
MAX_IC_LOSS, MIN_T, MAX_R2_LOSS = 0.002, -2.0, 0.005


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    settings = load_settings()
    if settings.models.max_lookback or settings.models.volatility_max_lookback:
        raise SystemExit("clear models.max_lookback first: the reference must be uncapped")
    app = App.from_settings(settings)
    cache: dict = {}

    def panel():
        if "p" not in cache:
            cache["p"] = research_panel(app.processed, settings)
        return cache["p"]

    horizons = list(CAPS)
    df = load_dataset(settings, horizons)
    for f in all_families(settings, horizons):
        df = df.merge(lab.family_features(settings, FAMILIES[f], panel), on=lab.KEYS,
                      how="left", validate="one_to_one")
    cache.clear()

    out: dict = {}
    for h in horizons:
        res: dict = {"returns": {}, "volatility": {}}
        for kind, ref_feats in (("ret", return_features(settings, h)),
                                ("vol", volatility_features(settings, h))):
            longest = max(feature_lookback(f) for f in ref_feats)
            ref = lab.walk(df, h, settings, ref_feats, kind).predictions
            logging.info("%s %s reference: %d features (to %s)", h, kind, len(ref_feats),
                         longest)
            seen = {tuple(ref_feats)}
            for cap in CAPS[h]:
                feats = cap_lookback(ref_feats, cap)
                if tuple(feats) in seen or parse_duration(cap) >= longest:
                    continue
                seen.add(tuple(feats))
                cand = lab.walk(df, h, settings, feats, kind).predictions
                if kind == "ret":
                    r = lab.compare_returns(ref, cand, h)
                    r["ok"] = bool(r["ic_gain"] >= -MAX_IC_LOSS and r["t"] > MIN_T)
                    res["returns"][cap] = {**r, "n_features": len(feats)}
                else:
                    r = lab.compare_volatility(ref, cand, h)
                    r["ok"] = bool(r["t"] > MIN_T
                                   and r["r2_cand"] >= r["r2_base"] - MAX_R2_LOSS)
                    res["volatility"][cap] = {**r, "n_features": len(feats)}
                logging.info("%s %s cap %s: %d features, %s", h, kind, cap, len(feats),
                             {k: round(v, 4) for k, v in r.items()
                              if isinstance(v, float)})
            res[f"{kind}_reference"] = {"n_features": len(ref_feats), "longest": str(longest)}
        res["choice"] = {
            k: next((c for c, r in res[k].items() if r["ok"]), None)
            for k in ("returns", "volatility")}
        out[h] = res

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = Path("experiments/results") / f"lookback_caps_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")

    print("\nReturns (IC change vs uncapped, NW t, test periods better)")
    for h, res in out.items():
        for cap, r in res["returns"].items():
            print(f"  {h:>4} cap {cap:>4} ({r['n_features']:>2} feats) "
                  f"{r['ic_base']:.4f} -> {r['ic_cand']:.4f} {r['ic_gain']:+.4f} "
                  f"t {r['t']:+.2f} {r['folds_better']}/{r['folds']} {'ok' if r['ok'] else '-'}")
    print("\nVolatility (R2 vs naive, NW t of squared-error change)")
    for h, res in out.items():
        for cap, r in res["volatility"].items():
            print(f"  {h:>4} cap {cap:>4} ({r['n_features']:>2} feats) "
                  f"{r['r2_base']:.4f} -> {r['r2_cand']:.4f} t {r['t']:+.2f} "
                  f"{'ok' if r['ok'] else '-'}")
    print("\nChoices: " + json.dumps({h: r["choice"] for h, r in out.items()}))
    print(f"Saved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
