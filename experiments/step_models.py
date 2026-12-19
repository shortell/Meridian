"""Experiment: recursive path models for every step size beyond 1 minute (entry 70).

Rules fixed before running (2026-12-18), the same procedure as the 1-minute model
(``experiments/path_model.py``, entries 68-69), once per step size. Data: research
minutes only (before 2025); walk-forward test periods of 180 days from 2022-01-01, each
model trained on everything before its period (purged: a training row's next bar must
close before the period starts). Every coin pooled in one model per step; training rows
at every bar alignment on the ``every`` grid.

Per step (``SPECS``: lookbacks in bars, training grid, reach in steps):

1. **Lookback and model.** For each lookback and model in ridge, LightGBM: daily rank IC
   of the predicted next-bar return against the real one. The choice is the simplest
   candidate within 0.002 of the best mean daily IC (shortest lookback first, ridge
   before LightGBM). Newey-West t with lags of at least twice the step in days (the
   targets overlap). If the chosen candidate's t is below 3 the model has no skill and its
   paths run with zero drift (noise only).
2. **Noise.** With the chosen model, 150 random starts per test period (any coin, the
   full reach inside the period), 200 paths of ``reach`` steps, scored against what
   really happened after a quarter of the reach and after the full reach:
   - B080 / B090 / B100 / B110 / B125: bootstrapped residuals x 0.8 ... 1.25;
   - G100: Gaussian residuals with the same sd;
   - C100: control, B100 noise with no model (zero drift).
   Window noise is not tested: it is microstructure noise, negligible at 5 minutes and
   more, and it did not help even at 1 minute. The choice is the lowest mean CRPS at the
   full reach among B* and G100; G100 only if it beats the best B option by more than
   0.5%. Coverage of the central 50 / 80 / 95% ranges and the PIT histogram are reported.

Usage:  uv run python experiments/step_models.py [STEP ...]
Writes: experiments/results/step_models_<UTC stamp>.json (updated after every step) and
prints the settings.yaml block for the chosen models.
"""

from __future__ import annotations

import json
import logging
import math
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
from meridian.models.walkforward import daily_ic, folds, newey_west_t

SPECS = {      # lookbacks (bars) | training grid | reach (steps): the chart's default run
    "5m": {"lookbacks": [12, 24, 48, 96, 192], "every": "5min", "reach": 48},    # 4 h
    "15m": {"lookbacks": [8, 16, 32, 64, 128], "every": "5min", "reach": 32},    # 8 h
    "30m": {"lookbacks": [8, 16, 32, 64, 128], "every": "10min", "reach": 48},   # 24 h
    "1h": {"lookbacks": [12, 24, 48, 96, 192], "every": "15min", "reach": 48},   # 2 days
    "4h": {"lookbacks": [12, 24, 48, 96, 180], "every": "30min", "reach": 42},   # 7 days
    "24h": {"lookbacks": [10, 20, 30, 45, 60], "every": "1h", "reach": 30},      # 30 days
    "3d": {"lookbacks": [5, 10, 15, 20, 29], "every": "2h", "reach": 20},        # 60 days
}
KINDS = ["ridge", "lgbm"]
MARGIN, SKILL_T = 0.002, 3.0
STARTS, PATHS, CHUNK = 150, 200, 25
OPTIONS = {"B080": ("bootstrap", 0.8), "B090": ("bootstrap", 0.9),
           "B100": ("bootstrap", 1.0), "B110": ("bootstrap", 1.1),
           "B125": ("bootstrap", 1.25), "G100": ("gaussian", 1.0),
           "C100": ("bootstrap", 1.0)}


def nw_t(x: np.ndarray, step: int) -> float:
    lags = max(int(4 * (len(x) / 100) ** (2 / 9)), 2 * math.ceil(step / 1440), 1)
    return newey_west_t(x, lags)


def choose_model(closes: pd.DataFrame, label: str, fl: list) -> tuple[dict, dict, dict]:
    spec, step = SPECS[label], minutes_of(label)
    span = pd.Timedelta(minutes=step)
    scores: dict = {}
    fitted: dict = {}
    for n in spec["lookbacks"]:
        rows = mc.training_rows(closes, n, spec["every"], step)
        logging.info("%s n=%d: %d rows", label, n, len(rows))
        for kind in KINDS:
            parts = []
            for k, fold in enumerate(fl):
                train = rows[rows["time"] + span <= fold.test_start]
                test = rows[(rows["time"] >= fold.test_start) & (rows["time"] < fold.test_end)]
                if train.empty or test.empty:
                    continue
                f, res = mc.fit(train, n, kind, seed=k, step=step)
                fitted[(n, kind, k)] = (f, res)
                parts.append(pd.DataFrame({"time": test["time"].to_numpy(),
                                           "pred": f.predict(test[mc.feature_names(n, step)]),
                                           "real": test["r_next"].to_numpy()}))
            ic = daily_ic(pd.concat(parts, ignore_index=True))
            scores[f"{n}_{kind}"] = {"n": n, "kind": kind, "ic": float(ic.mean()),
                                     "t": nw_t(ic.to_numpy(), step), "days": len(ic)}
            logging.info("%s n=%d %s: daily IC %.4f t %.2f", label, n, kind, ic.mean(),
                         scores[f"{n}_{kind}"]["t"])
        del rows
    best = max(scores.values(), key=lambda s: s["ic"])
    ok = [s for s in scores.values() if s["ic"] >= best["ic"] - MARGIN]
    choice = min(ok, key=lambda s: (s["n"], KINDS.index(s["kind"])))
    choice = {**choice, "skill": bool(choice["t"] >= SKILL_T)}
    keep = {k[2]: v for k, v in fitted.items() if (k[0], k[1]) == (choice["n"], choice["kind"])}
    logging.info("%s chosen: n=%d %s (skill %s)", label, choice["n"], choice["kind"],
                 choice["skill"])
    return scores, choice, keep


def choose_noise(closes: pd.DataFrame, label: str, fl: list, choice: dict,
                 models: dict, rng: np.random.Generator) -> tuple[dict, dict]:
    spec, step = SPECS[label], minutes_of(label)
    n, K = choice["n"], spec["reach"]
    hs = (max(1, K // 4), K)
    L = np.log(closes.ffill(limit=mc.FFILL_MINUTES)).to_numpy()
    index = closes.index
    clock = mc.epoch_minute(pd.DatetimeIndex(index))
    crps = {o: {h: [] for h in hs} for o in OPTIONS}
    pit: dict[str, list] = {o: [] for o in OPTIONS}
    back = step * np.arange(-n, 1)                       # window: n + 1 closes ending at i
    ahead = step * np.arange(0, K + 1)
    for k, fold in enumerate(fl):
        if k not in models:
            continue
        f, res = models[k]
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
        for name, (noise, scale) in OPTIONS.items():
            sims = []
            for c in range(0, len(picks), CHUNK):
                sl = slice(c, c + CHUNK)
                sims.append(mc.simulate_returns(
                    f, W0[sl], minute0[sl], K, PATHS, rng, residuals=res, noise=noise,
                    noise_scale=scale, use_model=choice["skill"] and name != "C100",
                    step=step))
            sim = np.concatenate(sims)
            for h in hs:
                crps[name][h].extend(mc.crps(sim[:, :, h], real[h]).tolist())
            pit[name].extend((sim[:, :, K] < real[K][:, None]).mean(axis=1).tolist())
        logging.info("%s fold %d noise options done (%d starts)", label, k, len(picks))
    out: dict = {}
    for name in OPTIONS:
        p = np.array(pit[name])
        out[name] = {f"crps_{h}": float(np.mean(crps[name][h])) for h in hs}
        out[name].update({
            "cover_50": float(np.mean((p > 0.25) & (p < 0.75))),
            "cover_80": float(np.mean((p > 0.10) & (p < 0.90))),
            "cover_95": float(np.mean((p > 0.025) & (p < 0.975))),
            "pit_deciles": np.histogram(p, bins=10, range=(0, 1))[0].tolist()})
    key = f"crps_{K}"
    pick = min((o for o in OPTIONS if o.startswith("B")), key=lambda o: out[o][key])
    if out["G100"][key] < out[pick][key] * (1 - 0.005):
        pick = "G100"
    gain = np.array(crps["C100"][K]) - np.array(crps["B100"][K])
    noise, scale = OPTIONS[pick]
    decision = {"option": pick, "noise": noise, "noise_scale": scale, "horizons": list(hs),
                "model_vs_control_crps_gain": float(gain.mean()),
                "model_vs_control_t": float(gain.mean() / (gain.std() / np.sqrt(len(gain))))
                if len(gain) > 1 and gain.std() > 0 else 0.0}
    return out, decision


def yaml_block(label: str, d: dict) -> str:
    spec = SPECS[label]
    return (f"    {label}:\n      lookback: {d['lookback']}\n      model: {d['model']}\n"
            f"      use_model: {'true' if d['skill'] else 'false'}\n"
            f"      noise: {d['noise']}\n      noise_scale: {d['noise_scale']}\n"
            f"      train_every: {spec['every']}\n      default_steps: {spec['reach']}\n")


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    labels = argv or list(SPECS)
    settings = load_settings()
    closes = research_panel(App.from_settings(settings).processed, settings)["close"]
    fl = folds(settings)
    rng = np.random.default_rng(42)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = Path("experiments/results") / f"step_models_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    for label in labels:
        scores, choice, models = choose_model(closes, label, fl)
        noise, nd = choose_noise(closes, label, fl, choice, models, rng)
        res_all = np.concatenate([r for _, r in models.values()])
        results[label] = {"spec": SPECS[label], "lookback_model": scores, "noise": noise,
                          "decision": {"lookback": choice["n"], "model": choice["kind"],
                                       "ic": choice["ic"], "t": choice["t"],
                                       "skill": choice["skill"], **nd,
                                       "residual_mean": float(res_all.mean()),
                                       "residual_sd": float(res_all.std())}}
        path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        del models

    for label, r in results.items():
        d, K = r["decision"], r["spec"]["reach"]
        print(f"\n=== {label} steps (reach {K}) ===")
        for s in r["lookback_model"].values():
            print(f"  n={s['n']:>3} {s['kind']:<5} IC {s['ic']:+.4f}  t {s['t']:+.2f}")
        h1, h2 = d["horizons"]
        print(f"  noise (CRPS x 1e4 at {h1} / {h2} steps; coverage 50/80/95%)")
        for name, x in r["noise"].items():
            print(f"    {name}  {x[f'crps_{h1}'] * 1e4:8.2f} / {x[f'crps_{h2}'] * 1e4:8.2f}   "
                  f"{x['cover_50']:.2f} {x['cover_80']:.2f} {x['cover_95']:.2f}")
        print(f"  decision: {json.dumps(d)}")
    print("\nsettings.yaml (montecarlo.models):")
    for label, r in results.items():
        d = r["decision"]
        print(yaml_block(label, {"lookback": d["lookback"], "model": d["model"],
                                 "skill": d["skill"], "noise": d["noise"],
                                 "noise_scale": d["noise_scale"]}), end="")
    print(f"\nSaved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
