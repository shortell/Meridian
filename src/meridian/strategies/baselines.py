"""Baseline strategies: equal-weight, momentum and volatility-adjusted (inverse volatility).

These are benchmarks for later models, not expected winners. Each is a pure function of
one snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from meridian.config import MomentumConfig, Settings, VolatilityConfig
from meridian.strategies.base import Snapshot, Strategy, StrategyOutput

# A bar is tradeable at decision time if its latest 1h return exists (complete bar).
TRADEABLE_FEATURE = "ret_1h"


def _split_known(snapshot: Snapshot, required: list[str]) -> tuple[pd.DataFrame, tuple[str, ...]]:
    cols = [TRADEABLE_FEATURE, *required]
    missing = [c for c in cols if c not in snapshot.features.columns]
    if missing:
        raise KeyError(f"features not in snapshot: {missing}")
    ok = snapshot.features[cols].notna().all(axis=1)
    return snapshot.features[ok], tuple(sorted(snapshot.features.index[~ok]))


@dataclass(frozen=True)
class EqualWeight:
    name: str = "equal_weight"

    def decide(self, snapshot: Snapshot) -> StrategyOutput:
        known, unknown = _split_known(snapshot, [])
        n = len(snapshot.features)       # equal share of the whole listed universe
        weights = pd.Series(1.0 / n if n else 0.0, index=known.index, dtype="float64")
        return StrategyOutput(weights=weights, unknown=unknown)


@dataclass(frozen=True)
class Momentum:
    cfg: MomentumConfig = MomentumConfig()
    name: str = "momentum"

    def decide(self, snapshot: Snapshot) -> StrategyOutput:
        feat = self.cfg.score_feature
        known, unknown = _split_known(snapshot, [feat])
        if unknown:
            # Ranking needs every asset's score; without them, freeze everything.
            return StrategyOutput(weights=pd.Series(dtype="float64"),
                                  unknown=tuple(sorted(snapshot.features.index)),
                                  notes={"reason": f"missing {feat} for {', '.join(unknown)}"})
        score = known[feat].sort_values(ascending=False, kind="stable")
        chosen = score.head(self.cfg.top_k)
        if self.cfg.require_positive:
            chosen = chosen[chosen > 0]
        weights = pd.Series(0.0, index=known.index)
        if len(chosen):
            weights[chosen.index] = 1.0 / self.cfg.top_k   # unfilled slots stay in cash
        return StrategyOutput(weights=weights, notes={
            "ranking": ", ".join(f"{a}={v:+.4f}" for a, v in score.items())})


@dataclass(frozen=True)
class VolatilityAdjusted:
    cfg: VolatilityConfig = VolatilityConfig()
    name: str = "volatility_adjusted"

    def decide(self, snapshot: Snapshot) -> StrategyOutput:
        feat = self.cfg.vol_feature
        known, unknown = _split_known(snapshot, [feat])
        vol = known[feat].where(known[feat] > 0)
        inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
        unknown = tuple(sorted({*unknown, *inv.index[inv.isna()]}))
        inv = inv.dropna()
        n_total = len(snapshot.features)
        # Known assets share the fraction of the book they would hold in an all-known
        # universe (n_known / n_total); frozen assets keep the rest.
        share = len(inv) / n_total if n_total else 0.0
        weights = inv / inv.sum() * share if len(inv) else inv
        return StrategyOutput(weights=weights, unknown=unknown)


def build_strategy(name: str, settings: Settings) -> Strategy:
    cfg = settings.strategies
    builders = {
        "equal_weight": lambda: EqualWeight(),
        "momentum": lambda: Momentum(cfg.momentum),
        "volatility_adjusted": lambda: VolatilityAdjusted(cfg.volatility_adjusted),
    }
    if name not in builders:
        raise ValueError(f"unknown strategy {name!r}; choose from {', '.join(builders)}")
    return builders[name]()


STRATEGY_NAMES = ("equal_weight", "momentum", "volatility_adjusted")
