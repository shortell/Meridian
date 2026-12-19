"""Experiment: a volatility ceiling for the Monte Carlo step models (review-log entry 72).

Rules fixed before running (2026-12-18). Problem (entry 71): with a short window a big
simulated shock raises the window's volatility, which sizes the next shocks, so a few
paths per run spiral. Fix under test: cap the volatility that sizes each step at a
multiple of the starting window's (``sig_cap`` in ``montecarlo.simulate_returns``).

Per step (5m ... 3d), with its configured model (settings.yaml ``montecarlo.models``),
refitted per walk-forward period on everything before it (purged), as in entry 70:

* options: no ceiling, and ceilings at 5x, 3x and 2x the starting volatility;
* 150 random starts per test period (any coin, the full reach inside the period), 200
  paths of the default reach; every option uses the same starts and the same random
  draws, so differences are paired;
* scored against what really happened after a quarter of the reach and the full reach:
  CRPS; coverage of the central 50 / 80 / 95 / 99% ranges; the share of paths whose
  window volatility ever exceeds 5x its start (the runaway rate, reported only).

Choice per step: the tightest ceiling that does no harm. It qualifies if, at both
horizons, its CRPS is not worse than no ceiling (paired t of the difference below +2,
over all starts) and its 95% coverage falls by no more than 2 points. If none qualifies,
no ceiling. The 1-minute model (240-bar window) is not tested.

Usage:  uv run python experiments/vol_ceiling.py [STEP ...]
Writes: experiments/results/vol_ceiling_<UTC stamp>.json (updated after every step).
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from meridian.cli import App
from meridian.config import load_settings
from meridian.features.minute import minutes_of
from meridian.models import montecarlo as mc
from meridian.models.dataset import research_panel
from meridian.models.walkforward import folds

STEPS = ["5m", "15m", "30m", "1h", "4h", "24h", "3d"]
OPTIONS = {"none": 0.0, "cap5": 5.0, "cap3": 3.0, "cap2": 2.0}
TIGHTEST_FIRST = ["cap2", "cap3", "cap5"]
STARTS, PATHS, CHUNK = 150, 200, 25
HARM_T, COVER_DROP, RUNAWAY = 2.0, 0.02, 5.0


def runaway_share(W0: np.ndarray, sim: np.ndarray) -> np.ndarray:
    """Per start: share of paths whose rolling window volatility ever exceeds RUNAWAY x
    the starting window's."""
    starts, paths, _ = sim.shape
    n = W0.shape[1]
    r = np.diff(sim, axis=2)
    full = np.concatenate([np.broadcast_to(W0[:, None, :], (starts, paths, n)), r], axis=2)
    cs = np.concatenate([np.zeros((starts, paths, 1)), np.cumsum(full ** 2, axis=2)], axis=2)
    ss = cs[:, :, n:] - cs[:, :, :-n]                   # sum of squares of each window
    sig = np.sqrt(ss / n)
    sig0 = sig[:, :, :1]
    with np.errstate(invalid="ignore", divide="ignore"):
        hit = (sig > RUNAWAY * sig0).any(axis=2)
    return hit.mean(axis=1)


def paired_t(d: np.ndarray) -> float:
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if d.std() > 0 else 0.0


def run_step(closes: pd.DataFrame, label: str, settings, fl: list,
             rng: np.random.Generator) -> dict:
    cfg = settings.montecarlo.models[label]
    step, n, K = minutes_of(label), cfg.lookback, cfg.default_steps
    hs = (max(1, K // 4), K)
    span = pd.Timedelta(minutes=step)
    rows = mc.training_rows(closes, n, cfg.train_every, step)
    L = np.log(closes.ffill(limit=mc.FFILL_MINUTES)).to_numpy()
    index = closes.index
    clock = mc.epoch_minute(pd.DatetimeIndex(index))
    back, ahead = step * np.arange(-n, 1), step * np.arange(0, K + 1)
    crps = {o: {h: [] for h in hs} for o in OPTIONS}
    pit: dict[str, list] = {o: [] for o in OPTIONS}
    run: dict[str, list] = {o: [] for o in OPTIONS}
    for k, fold in enumerate(fl):
        train = rows[rows["time"] + span <= fold.test_start]
        if train.empty:
            continue
        f, res = mc.fit(train, n, cfg.model, seed=k, step=step)
        lo = max(int(index.searchsorted(fold.test_start)), n * step)
        hi = int(index.searchsorted(fold.test_end)) - K * step - 1
        if hi <= lo:
            continue
        picks, tries = [], 0
        while len(picks) < STARTS and tries < STARTS * 50:
            tries += 1
            i, a = int(rng.integers(lo, hi)), int(rng.integers(L.shape[1]))
            if np.isfinite(L[i + back, a]).all() and np.isfinite(L[i + ahead, a]).all():
                picks.append((i, a))
        W0 = np.array([np.diff(L[i + back, a]) for i, a in picks])
        minute0 = np.array([clock[i] for i, _ in picks])
        real = {h: np.array([L[i + h * step, a] - L[i, a] for i, a in picks]) for h in hs}
        for name, cap in OPTIONS.items():
            sims = []
            for c in range(0, len(picks), CHUNK):
                sl = slice(c, c + CHUNK)
                draws = np.random.default_rng([42, k, c])    # same draws for every option
                sims.append(mc.simulate_returns(
                    f, W0[sl], minute0[sl], K, PATHS, draws, residuals=res,
                    noise=cfg.noise, noise_scale=cfg.noise_scale, use_model=cfg.use_model,
                    step=step, sig_cap=cap))
            sim = np.concatenate(sims)
            for h in hs:
                crps[name][h].extend(mc.crps(sim[:, :, h], real[h]).tolist())
            pit[name].extend((sim[:, :, K] < real[K][:, None]).mean(axis=1).tolist())
            run[name].extend(runaway_share(W0, sim).tolist())
        logging.info("%s fold %d done (%d starts)", label, k, len(picks))
    del rows

    out: dict = {}
    for name in OPTIONS:
        p = np.array(pit[name])
        out[name] = {f"crps_{h}": float(np.mean(crps[name][h])) for h in hs}
        for w in (50, 80, 95, 99):
            tail = (1 - w / 100) / 2
            out[name][f"cover_{w}"] = float(np.mean((p > tail) & (p < 1 - tail)))
        out[name]["runaway_share"] = float(np.mean(run[name]))
        if name != "none":
            for h in hs:
                d = np.array(crps[name][h]) - np.array(crps["none"][h])
                out[name][f"crps_diff_{h}"] = float(d.mean())
                out[name][f"crps_diff_t_{h}"] = paired_t(d)
    choice = "none"
    for name in TIGHTEST_FIRST:
        x = out[name]
        harmless = all(x[f"crps_diff_t_{h}"] < HARM_T for h in hs)
        covered = x["cover_95"] >= out["none"]["cover_95"] - COVER_DROP
        x["qualifies"] = bool(harmless and covered)
        if x["qualifies"] and choice == "none":
            choice = name
    return {"lookback": n, "reach": K, "horizons": list(hs), "options": out,
            "choice": choice, "sig_cap": OPTIONS[choice], "starts": len(pit["none"])}


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    labels = argv or STEPS
    settings = load_settings()
    closes = research_panel(App.from_settings(settings).processed, settings)["close"]
    fl = folds(settings)
    rng = np.random.default_rng(42)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = Path("experiments/results") / f"vol_ceiling_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    for label in labels:
        results[label] = run_step(closes, label, settings, fl, rng)
        path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    for label, r in results.items():
        h1, h2 = r["horizons"]
        print(f"\n=== {label} (window {r['lookback']} bars, reach {r['reach']}) ===")
        print(f"  option  CRPSx1e4 {h1:>3} / {h2:>3}   diff t {h1} / {h2}   "
              "cover 50/80/95/99   runaway")
        for name, x in r["options"].items():
            t = (f"{x[f'crps_diff_t_{h1}']:+6.2f} / {x[f'crps_diff_t_{h2}']:+6.2f}"
                 if name != "none" else " " * 15)
            print(f"  {name:<6} {x[f'crps_{h1}'] * 1e4:8.2f} / {x[f'crps_{h2}'] * 1e4:8.2f}"
                  f"   {t}   {x['cover_50']:.2f} {x['cover_80']:.2f} {x['cover_95']:.2f} "
                  f"{x['cover_99']:.2f}   {x['runaway_share']:.4f}")
        print(f"  choice: {r['choice']}")
    print(f"\nSaved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
