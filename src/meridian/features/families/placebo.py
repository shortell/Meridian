"""Placebo: pure noise, run through the lab exactly like a real family.

It must fail. Its result shows how much "improvement" the harness produces by chance
when a model is given extra columns (random feature sampling changes the trees), which
is the empirical null for every other family's numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from meridian.features.families import Family, register
from meridian.features.minute import MinutePanel

FEATURES = {f"noise_{i}": "standard normal noise (seeded by time and asset)" for i in range(8)}


def noise(seed: int):
    def compute(p: MinutePanel) -> dict:
        c = p["close"]
        rng = np.random.default_rng(seed)
        return {k: pd.DataFrame(rng.standard_normal(c.shape), index=c.index,
                                columns=c.columns) for k in FEATURES}
    return compute


# Independent draws: the lab's empirical null is the largest t among them. Three were
# run first; seven more (placebo4..10) were added after placebo #1 reached t 3.52 at 1h,
# to estimate the tail of the null better (review log, entry 56).
_DRAWS = [("placebo", 20261216)] + [(f"placebo{i}", i) for i in range(2, 11)]
for _name, _seed in _DRAWS:
    register(Family(_name, 0, "pure-noise control (must fail)", FEATURES, noise(_seed),
                    lookback="1m"))
