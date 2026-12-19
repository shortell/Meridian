"""Baseline strategies: equal-weight, momentum and volatility-adjusted (inverse volatility).

These are benchmarks for later models, not expected winners. Equal-weight and
volatility-adjusted are pure functions of one snapshot; momentum also remembers its last
weekly picks (state built only from earlier snapshots). Create a fresh instance per run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from meridian.config import MomentumConfig, Settings, VolatilityConfig
from meridian.ingestion.schema import parse_duration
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


# Re-rank schedules are anchored to a Monday 00:00 UTC.
RERANK_ANCHOR = pd.Timestamp("2020-01-06", tz="UTC")


@dataclass
class Momentum:
    """Top-k by momentum score, re-ranked on a fixed schedule (weekly by default).

    Between re-ranks the strategy keeps its previous picks, so the portfolio manager only
    corrects drift. The picks are state built from past snapshots only. If a scheduled
    re-rank cannot run (a score is missing), it runs at the next hour that has all scores.
    """

    cfg: MomentumConfig = field(default_factory=MomentumConfig)
    name: str = "momentum"
    picks: tuple[str, ...] | None = field(default=None, init=False)
    last_rank: pd.Timestamp | None = field(default=None, init=False)

    def reset(self) -> None:
        """Forget the picks (called at the start of every backtest run)."""
        self.picks = None
        self.last_rank = None

    def _due(self, time: pd.Timestamp) -> bool:
        if self.picks is None or self.last_rank is None:
            return True
        period = parse_duration(self.cfg.rerank_every)
        # Due once a schedule point has passed since the last ranking.
        last_slot = (self.last_rank - RERANK_ANCHOR) // period
        return (time - RERANK_ANCHOR) // period > last_slot

    def decide(self, snapshot: Snapshot) -> StrategyOutput:
        feat = self.cfg.score_feature
        known, unknown = _split_known(snapshot, [feat])
        notes: dict[str, str] = {}
        if self._due(snapshot.time):
            if unknown:
                # Ranking needs every score; keep the old picks (or wait) and retry hourly.
                if self.picks is None:
                    return StrategyOutput(
                        weights=pd.Series(dtype="float64"),
                        unknown=tuple(sorted(snapshot.features.index)),
                        notes={"reason": f"missing {feat} for {', '.join(unknown)}"})
                notes["rerank"] = f"postponed: missing {feat} for {', '.join(unknown)}"
            else:
                score = known[feat].sort_values(ascending=False, kind="stable")
                chosen = score.head(self.cfg.top_k)
                if self.cfg.require_positive:
                    chosen = chosen[chosen > 0]
                self.picks = tuple(chosen.index)
                self.last_rank = snapshot.time
                notes["ranking"] = ", ".join(f"{a}={v:+.4f}" for a, v in score.items())
        # Hold the picks. Scores only matter when ranking; holding needs only a tradeable
        # price, so only assets without one this hour are frozen.
        tradeable, frozen = _split_known(snapshot, [])
        held = [a for a in self.picks if a in tradeable.index]
        weights = pd.Series(0.0, index=list(tradeable.index))
        weights[held] = 1.0 / self.cfg.top_k            # unfilled slots stay in cash
        return StrategyOutput(weights=weights, unknown=frozen, notes=notes)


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
    from meridian.strategies.forecast import RULES, ForecastStrategy
    for rule in RULES:
        builders[f"forecast_{rule}"] = lambda rule=rule: ForecastStrategy(rule, cfg.forecast)
    if name not in builders:
        raise ValueError(f"unknown strategy {name!r}; choose from {', '.join(builders)}")
    return builders[name]()


STRATEGY_NAMES = ("equal_weight", "momentum", "volatility_adjusted")
# Need forecast columns (``meridian models backtest`` adds them from walk-forward models).
FORECAST_STRATEGY_NAMES = ("forecast_gate", "forecast_hold", "forecast_tilt",
                           "forecast_tilt_weekly")
