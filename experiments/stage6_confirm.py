"""Experiment: confirm the research-lab winners before adoption (research Stage 6).

The lab tested each feature family alone against the base set. Before anything goes into
the live models, this script re-tests the winners *together* and settles the open
per-horizon question, with rules fixed before running (2026-12-17, review-log entry 59):

Return models (LightGBM, 3 seeds, the lab's walk-forward, 2022-2024 test periods):

* R1 ``fragility`` at 3d: the lab tested it on 15m-24h only. It is used at 3d unless
  it loses more than 0.002 IC there.
* R2 ``memory`` on top of base + fragility, per horizon. Adopted at a horizon only if
  the daily-IC gain has t >= 3.52 (the largest t any of the ten noise draws reached)
  and is better in at least 4 of 7 test periods. Per-horizon adoption was not in the
  original rule, hence the stricter noise-based bar.

Volatility models (scored by daily squared error vs the realized volatility ratio):

* V1 base + ``leadlag`` + ``ranges`` + ``liquidity`` against base. Adopted if t >= 3.9
  (the largest |t| noise reached on volatility) on at least one horizon and t > -2 on
  every horizon. ``fragility`` is *not* in the volatility set: alone it made volatility
  forecasts worse (t -5.7 at 15m).
* V2 leave one family out of V1: a family stays only if dropping it costs t >= 2 on
  at least one horizon.
* V3 ``memory`` on top of V1 (its 30-day volatility might help long horizons), same
  rule as V1.

Usage:  uv run python experiments/stage6_confirm.py
Writes: experiments/results/stage6_confirm_<UTC stamp>.json (and prints a summary).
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
from meridian.features.minute import FEATURE_NAMES
from meridian.models.dataset import load_dataset, research_panel
from meridian.research import lab

HORIZONS = ["15m", "1h", "4h", "24h", "3d"]
RET_NOISE_T, VOL_NOISE_T = 3.52, 3.9
VOL = ["leadlag", "ranges", "liquidity"]


def names(*families: str) -> list[str]:
    return [n for f in families for n in FAMILIES[f].names]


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
    for f in ["fragility", "memory", *VOL]:
        df = df.merge(lab.family_features(settings, FAMILIES[f], panel), on=lab.KEYS,
                      how="left", validate="one_to_one")
    cache.clear()

    walks: dict[tuple, pd.DataFrame] = {}

    def run(h: str, kind: str, families: tuple[str, ...]) -> pd.DataFrame:
        key = (h, kind, families)
        if key not in walks:
            if not families:
                walks[key] = lab.base_walk(df, h, settings, kind).predictions
            else:
                feats = FEATURE_NAMES + names(*families)
                walks[key] = lab.walk(df, h, settings, feats, kind).predictions
            logging.info("walk %s %s %s done", h, kind, "+".join(families) or "base")
        return walks[key]

    out: dict = {"R1": {}, "R2": {}, "V1": {}, "V2": {}, "V3": {}}
    for h in HORIZONS:
        f = ("fragility",)
        out["R1"][h] = lab.compare_returns(run(h, "ret", ()), run(h, "ret", f), h)
        out["R2"][h] = lab.compare_returns(run(h, "ret", f), run(h, "ret", f + ("memory",)), h)
        v = tuple(VOL)
        out["V1"][h] = lab.compare_volatility(run(h, "vol", ()), run(h, "vol", v), h)
        out["V2"][h] = {fam: lab.compare_volatility(
            run(h, "vol", tuple(x for x in v if x != fam)), run(h, "vol", v), h)
            for fam in VOL}
        out["V3"][h] = lab.compare_volatility(run(h, "vol", v), run(h, "vol", v + ("memory",)), h)
        for k in [k for k in walks if k[0] == h]:
            del walks[k]                      # keep memory flat: horizons are independent

    decisions = {
        "fragility_3d": out["R1"]["3d"]["ic_gain"] >= -settings.research.max_ic_loss,
        "memory_return_horizons": [h for h, r in out["R2"].items()
                                   if r["t"] >= RET_NOISE_T and r["folds_better"] >= 4],
        "vol_set_adopted": (any(r["t"] >= VOL_NOISE_T for r in out["V1"].values())
                            and all(r["t"] > -2 for r in out["V1"].values())),
        "vol_families_kept": [fam for fam in VOL
                              if any(out["V2"][h][fam]["t"] >= 2 for h in HORIZONS)],
        "memory_in_vol": (any(r["t"] >= VOL_NOISE_T for r in out["V3"].values())
                          and all(r["t"] > -2 for r in out["V3"].values())),
    }
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = Path("experiments/results") / f"stage6_confirm_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"results": out, "decisions": decisions}, indent=2,
                               default=float), encoding="utf-8")

    print("\nReturns (daily IC gain, NW t, test periods better)")
    for tag, label in (("R1", "base -> +fragility"), ("R2", "+fragility -> +memory")):
        print(f"  {label}")
        for h, r in out[tag].items():
            print(f"    {h:>4} {r['ic_base']:.4f} -> {r['ic_cand']:.4f}  gain {r['ic_gain']:+.4f}"
                  f"  t {r['t']:+.2f}  {r['folds_better']}/{r['folds']}")
    print("\nVolatility (R2 vs naive, NW t of daily squared-error gain)")
    for tag, label in (("V1", "base -> +leadlag+ranges+liquidity"),
                       ("V3", "vol set -> +memory")):
        print(f"  {label}")
        for h, r in out[tag].items():
            print(f"    {h:>4} {r['r2_base']:.4f} -> {r['r2_cand']:.4f}  t {r['t']:+.2f}")
    print("  cost of dropping each family from the vol set (t)")
    for h in HORIZONS:
        print(f"    {h:>4} " + "  ".join(f"{fam} {out['V2'][h][fam]['t']:+.2f}" for fam in VOL))
    print(f"\nDecisions: {json.dumps(decisions)}\nSaved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
