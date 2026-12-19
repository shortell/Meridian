"""Experiment: noise augmentation and a market-relative target (review-log entry 67).

Rules fixed before running (2026-12-17). Each variant is compared with the current
return model of each horizon (its configured features, after the lookback caps of entry
66), in the lab's walk-forward (LightGBM, 3 seeds, 2022-2024 test periods):

A. **Noise augmentation:** one noisy copy of every training row is added; each feature
   gets Gaussian noise with sd k x its training-window sd (k = 0.05, 0.10, 0.25), with
   calendar features, times and targets unchanged; test rows are never touched.
   ``A_ens`` averages the plain model and the k = 0.10 model.
   A variant is adopted if, on at least one horizon, the daily-IC gain has t >= 3.52 (the
   largest t of the ten noise draws) with at least 4 of 7 test periods better, and no
   horizon loses more than 0.002 IC.
B. **Market-relative target:** train on each coin's forward return minus the coins'
   mean, scored on the real return. Adopted at a horizon if the cross-coin IC gain has
   t >= 3.52 with at least 4 of 7 periods better and the daily IC loses no more than
   0.002. A cross-coin win with a daily-IC loss is reported, not adopted.

Usage:  uv run python experiments/augment_target.py
Writes: experiments/results/augment_target_<UTC stamp>.json (and prints a summary).
The 2025+ hold-out is never read (``load_dataset`` refuses hold-out rows).
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from meridian.cli import App
from meridian.config import load_settings
from meridian.features.families import FAMILIES
from meridian.models.dataset import load_dataset, research_panel
from meridian.models.featuresets import all_families, return_features
from meridian.research import lab

HORIZONS = ["15m", "1h", "4h", "24h", "3d"]
NOISE_T, MIN_FOLDS, MAX_LOSS = 3.52, 4, 0.002
LEVELS = {"A_005": 0.05, "A_010": 0.10, "A_025": 0.25}


def ensemble(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    m = a.merge(b[lab.KEYS + ["pred"]], on=lab.KEYS, suffixes=("", "_b"))
    return m.assign(pred=(m["pred"] + m["pred_b"]) / 2).drop(columns="pred_b")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    settings = load_settings()
    app = App.from_settings(settings)
    cache: dict = {}

    def panel():
        if "p" not in cache:
            cache["p"] = research_panel(app.processed, settings)
        return cache["p"]

    df = load_dataset(settings, HORIZONS)
    for f in all_families(settings, HORIZONS):
        df = df.merge(lab.family_features(settings, FAMILIES[f], panel), on=lab.KEYS,
                      how="left", validate="one_to_one")
    cache.clear()

    out: dict = {}
    for h in HORIZONS:
        feats = return_features(settings, h)
        ref = lab.walk(df, h, settings, feats, "ret").predictions
        logging.info("%s reference done (%d features)", h, len(feats))
        res: dict = {}
        preds: dict[str, pd.DataFrame] = {}
        for name, k in LEVELS.items():
            preds[name] = lab.walk(df, h, settings, feats, "ret",
                                   augment=lab.NoiseAugment(k)).predictions
            res[name] = lab.compare_returns(ref, preds[name], h)
            logging.info("%s %s: gain %+.4f t %+.2f", h, name, res[name]["ic_gain"],
                         res[name]["t"])
        res["A_ens"] = lab.compare_returns(ref, ensemble(ref, preds["A_010"]), h)
        rel = lab.walk(df, h, settings, feats, "ret", target_kind="relative").predictions
        res["B"] = lab.compare_returns(ref, rel, h)
        logging.info("%s B: daily %+.4f (t %+.2f) cross-coin %+.4f (t %+.2f)", h,
                     res["B"]["ic_gain"], res["B"]["t"], res["B"]["xs_gain"],
                     res["B"]["xs_t"])
        out[h] = res

    decisions: dict = {}
    for name in [*LEVELS, "A_ens"]:
        rows = {h: out[h][name] for h in HORIZONS}
        wins = [h for h, r in rows.items() if r["t"] >= NOISE_T
                and r["folds_better"] >= MIN_FOLDS]
        losses = [h for h, r in rows.items() if r["ic_gain"] < -MAX_LOSS]
        decisions[name] = {"adopt": bool(wins) and not losses, "wins": wins,
                           "losses": losses}
    b_rows = {h: out[h]["B"] for h in HORIZONS}
    xs_wins = [h for h, r in b_rows.items() if r["xs_t"] >= NOISE_T
               and r["xs_folds_better"] >= MIN_FOLDS]
    decisions["B"] = {"adopt": [h for h in xs_wins if b_rows[h]["ic_gain"] >= -MAX_LOSS],
                      "report_only": [h for h in xs_wins
                                      if b_rows[h]["ic_gain"] < -MAX_LOSS]}

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = Path("experiments/results") / f"augment_target_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"results": out, "decisions": decisions}, indent=2,
                               default=float), encoding="utf-8")

    print("\nDaily IC change vs current model (NW t, periods better); cross-coin IC change")
    for name in [*LEVELS, "A_ens", "B"]:
        print(f"  {name}")
        for h in HORIZONS:
            r = out[h][name]
            print(f"    {h:>4} {r['ic_base']:.4f} -> {r['ic_cand']:.4f} {r['ic_gain']:+.4f}"
                  f" t {r['t']:+.2f} {r['folds_better']}/{r['folds']} | xs "
                  f"{r['xs_base']:.4f} -> {r['xs_cand']:.4f} t {r['xs_t']:+.2f}")
    print(f"\nDecisions: {json.dumps(decisions)}\nSaved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
