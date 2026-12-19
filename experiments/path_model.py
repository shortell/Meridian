"""Experiment: the 1-minute recursive path model and its Monte Carlo noise (entry 68).

Rules fixed before running (2026-12-18). Data: research minutes only (before 2025);
walk-forward test periods of 180 days from 2022-01-01, each model trained on everything
before its period. Training rows every 5 minutes; every coin pooled in one model.

1. **Lookback and model.** For n in 15, 30, 60, 120, 240 minutes and model in ridge,
   LightGBM: daily rank IC of the predicted next-minute return against the real one.
   The best is the highest mean daily IC; the choice is the simplest candidate within
   0.002 of it (shortest n first, ridge before LightGBM). If the chosen candidate's
   daily-IC t-stat is below 3, the forecast is treated as having no skill and the
   Monte Carlo runs with zero drift (noise only).
2. **Noise.** With the chosen model, 150 random starts per test period (any coin,
   complete next hour), 200 paths of 60 minutes each, scored against what really
   happened 15 and 60 minutes later:
   - B080 / B090 / B100 / B110 / B125: bootstrapped model residuals x 0.8 ... 1.25;
   - G100: Gaussian residuals with the same sd;
   - W100: B100 plus window noise (Roll microstructure sd, estimated on the training
     window);
   - C100: control, B100 noise with no model (zero drift).
   The choice is the lowest mean CRPS of the 60-minute log return among B*, G100 and
   W100. G100 or W100 is chosen only if it beats the best B option by more than 0.5%
   (the simpler setting wins ties). Coverage of the central 50 / 80 / 95% ranges and the
   PIT histogram are reported. C100 shows whether the model adds anything over noise.

Usage:  uv run python experiments/path_model.py
Writes: experiments/results/path_model_<UTC stamp>.json (and prints a summary).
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
from meridian.models import montecarlo as mc
from meridian.models.dataset import research_panel
from meridian.models.walkforward import daily_ic, folds, newey_west_t

LOOKBACKS = [15, 30, 60, 120, 240]
KINDS = ["ridge", "lgbm"]
MARGIN, SKILL_T = 0.002, 3.0
STARTS, PATHS, STEPS, CHUNK = 150, 200, 60, 25
OPTIONS = {"B080": ("bootstrap", 0.8, False), "B090": ("bootstrap", 0.9, False),
           "B100": ("bootstrap", 1.0, False), "B110": ("bootstrap", 1.1, False),
           "B125": ("bootstrap", 1.25, False), "G100": ("gaussian", 1.0, False),
           "W100": ("bootstrap", 1.0, True), "C100": ("bootstrap", 1.0, False)}
MINUTE = pd.Timedelta(minutes=1)


def lag_t(x: np.ndarray) -> float:
    return newey_west_t(x, max(1, int(4 * (len(x) / 100) ** (2 / 9))))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    settings = load_settings()
    app = App.from_settings(settings)
    closes = research_panel(app.processed, settings)["close"]
    logr = np.log(closes).diff()
    fl = folds(settings)

    # ---------------------------------------------------- 1. lookback and model
    scores: dict = {}
    fitted: dict = {}
    for n in LOOKBACKS:
        rows = mc.training_rows(closes, n, "5min")
        logging.info("n=%d: %d rows", n, len(rows))
        for kind in KINDS:
            parts = []
            for k, fold in enumerate(fl):
                train = rows[rows["time"] + MINUTE <= fold.test_start]
                test = rows[(rows["time"] >= fold.test_start) & (rows["time"] < fold.test_end)]
                f, res = mc.fit(train, n, kind, seed=k)
                fitted[(n, kind, k)] = (f, res)
                parts.append(pd.DataFrame({"time": test["time"].to_numpy(),
                                           "pred": f.predict(test[mc.feature_names(n)]),
                                           "real": test["r_next"].to_numpy()}))
            ic = daily_ic(pd.concat(parts, ignore_index=True))
            scores[f"{n}_{kind}"] = {"n": n, "kind": kind, "ic": float(ic.mean()),
                                     "t": lag_t(ic.to_numpy()), "days": len(ic)}
            logging.info("n=%d %s: daily IC %.4f t %.2f", n, kind, ic.mean(),
                         scores[f"{n}_{kind}"]["t"])
        del rows
    best = max(scores.values(), key=lambda s: s["ic"])
    ok = [s for s in scores.values() if s["ic"] >= best["ic"] - MARGIN]
    choice = min(ok, key=lambda s: (s["n"], KINDS.index(s["kind"])))
    skill = choice["t"] >= SKILL_T
    n, kind = choice["n"], choice["kind"]
    for key in [k for k in fitted if (k[0], k[1]) != (n, kind)]:
        del fitted[key]
    logging.info("chosen: n=%d %s (skill %s)", n, kind, skill)

    # ------------------------------------------------------------- 2. noise
    rng = np.random.default_rng(42)
    R = logr.to_numpy()
    cum = np.vstack([np.zeros((1, R.shape[1])), np.nancumsum(R, axis=0)])
    index = logr.index
    crps: dict[str, dict[int, list]] = {o: {15: [], 60: []} for o in OPTIONS}
    pit: dict[str, list] = {o: [] for o in OPTIONS}
    for k, fold in enumerate(fl):
        f, res = fitted[(n, kind, k)]
        lo = index.searchsorted(fold.test_start)
        hi = index.searchsorted(fold.test_end) - STEPS - 1
        window = slice(max(0, lo - 180 * 1440), lo)
        roll = np.array([mc.roll_noise_sd(logr.iloc[window, a]) for a in range(R.shape[1])])
        picks = []
        while len(picks) < STARTS:
            i, a = int(rng.integers(lo, hi)), int(rng.integers(R.shape[1]))
            if np.isfinite(R[i - n + 1:i + STEPS + 2, a]).all():
                picks.append((i, a))
        W0 = np.array([R[i - n + 1:i + 1, a] for i, a in picks])
        minute0 = np.array([index[i].hour * 60 + index[i].minute for i, _ in picks])
        real = {h: np.array([cum[i + 1 + h, a] - cum[i + 1, a] for i, a in picks])
                for h in (15, 60)}
        wn = np.array([roll[a] for _, a in picks])
        for name, (noise, scale, use_wn) in OPTIONS.items():
            sims = []
            for c in range(0, STARTS, CHUNK):
                sl = slice(c, c + CHUNK)
                sims.append(mc.simulate_returns(
                    f, W0[sl], minute0[sl], STEPS, PATHS, rng, residuals=res, noise=noise,
                    noise_scale=scale, window_noise_sd=wn[sl] if use_wn else 0.0,
                    use_model=skill and name != "C100"))
            sim = np.concatenate(sims)
            for h in (15, 60):
                crps[name][h].extend(mc.crps(sim[:, :, h], real[h]).tolist())
            pit[name].extend((sim[:, :, 60] < real[60][:, None]).mean(axis=1).tolist())
        logging.info("fold %d noise options done", k)

    noise_out: dict = {}
    for name in OPTIONS:
        p = np.array(pit[name])
        noise_out[name] = {
            "crps_15": float(np.mean(crps[name][15])), "crps_60": float(np.mean(crps[name][60])),
            "cover_50": float(np.mean((p > 0.25) & (p < 0.75))),
            "cover_80": float(np.mean((p > 0.10) & (p < 0.90))),
            "cover_95": float(np.mean((p > 0.025) & (p < 0.975))),
            "pit_deciles": np.histogram(p, bins=10, range=(0, 1))[0].tolist()}
    bs = min((o for o in OPTIONS if o.startswith("B")), key=lambda o: noise_out[o]["crps_60"])
    pick = bs
    for alt in ("G100", "W100"):
        if noise_out[alt]["crps_60"] < noise_out[pick]["crps_60"] * (1 - 0.005):
            pick = alt
    model_vs_control = (np.array(crps["C100"][60]) - np.array(crps["B100"][60]))
    noise, scale, use_wn = OPTIONS[pick]
    decision = {"lookback": n, "model": kind, "skill": bool(skill), "noise": noise,
                "noise_scale": scale, "window_noise": use_wn,
                "model_vs_control_crps60_gain": float(model_vs_control.mean()),
                "model_vs_control_t": float(model_vs_control.mean()
                                            / (model_vs_control.std() / np.sqrt(
                                                len(model_vs_control))))}
    res_all = np.concatenate([fitted[(n, kind, k)][1] for k in range(len(fl))])
    decision["residual_mean"] = float(res_all.mean())
    decision["residual_sd"] = float(res_all.std())

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = Path("experiments/results") / f"path_model_{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"lookback_model": scores, "noise": noise_out,
                                "decision": decision}, indent=2), encoding="utf-8")
    print("\n1-minute forecast skill (daily rank IC, t)")
    for s in scores.values():
        print(f"  n={s['n']:>3} {s['kind']:<5} IC {s['ic']:+.4f}  t {s['t']:+.2f}")
    print("\nNoise options (CRPS of 15m / 60m log return x 1e4; coverage 50/80/95%)")
    for name, r in noise_out.items():
        print(f"  {name}  {r['crps_15'] * 1e4:.3f} / {r['crps_60'] * 1e4:.3f}   "
              f"{r['cover_50']:.2f} {r['cover_80']:.2f} {r['cover_95']:.2f}")
    print(f"\nDecision: {json.dumps(decision)}\nSaved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
