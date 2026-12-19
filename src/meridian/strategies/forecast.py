"""Forecast-driven strategies (Milestone 8): turn expected 24h returns into weights.

They read forecast columns from the snapshot (``mu_24h``; see ``models/feed.py``), which
come from out-of-sample walk-forward models, so the strategies see nothing a live system
would not have had. The portfolio manager still applies every hard limit (caps, cash
reserve, rebalance band, turnover limit, drawdown scaling, kill switch) and the cost gate,
which needs ``expected_returns`` to exceed ``cost_gate_multiplier`` x round-trip cost.

Coins with no forecast this hour are reported as unknown and keep their current weight.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from meridian.config import ForecastConfig
from meridian.ingestion.schema import parse_duration
from meridian.strategies.base import Snapshot, StrategyOutput
from meridian.strategies.baselines import RERANK_ANCHOR, _split_known

RULES = ("gate", "hold", "tilt", "tilt_weekly")


@dataclass
class ForecastStrategy:
    rule: str
    cfg: ForecastConfig = field(default_factory=ForecastConfig)
    smooth: dict[str, float] = field(default_factory=dict, init=False)
    last: pd.Timestamp | None = field(default=None, init=False)
    held: pd.Series | None = field(default=None, init=False)       # tilt_weekly target
    last_rank: pd.Timestamp | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise ValueError(f"unknown forecast rule {self.rule!r}; choose from {RULES}")

    @property
    def name(self) -> str:
        return f"forecast_{self.rule}"

    def reset(self) -> None:
        self.smooth, self.last = {}, None
        self.held, self.last_rank = None, None

    def _due(self, time: pd.Timestamp) -> bool:
        if self.held is None or self.last_rank is None:
            return True
        period = parse_duration(self.cfg.rerank_every)
        return (time - RERANK_ANCHOR) // period > (self.last_rank - RERANK_ANCHOR) // period

    def _smoothed(self, time: pd.Timestamp, mu: pd.Series) -> pd.Series:
        """Exponentially weighted average of past hourly forecasts (state from the past)."""
        hours = 1.0 if self.last is None else (time - self.last) / pd.Timedelta(hours=1)
        keep = 0.5 ** (max(hours, 0.0) / self.cfg.smooth_halflife_hours)
        for a, v in mu.items():
            prev = self.smooth.get(a)
            self.smooth[a] = v if prev is None else keep * prev + (1 - keep) * v
        self.last = time
        return pd.Series({a: self.smooth[a] for a in mu.index}, dtype="float64")

    def decide(self, snapshot: Snapshot) -> StrategyOutput:
        col = self.cfg.mu_column
        known, unknown = _split_known(snapshot, [col])
        n = len(snapshot.features)
        share = 1.0 / n if n else 0.0
        mu = known[col].astype("float64")
        notes = {"forecast": ", ".join(f"{a}={v:+.4%}" for a, v in mu.items())}
        if self.rule == "gate":
            weights = pd.Series(np.where(mu > self.cfg.exit_below, share, 0.0), index=mu.index)
            return StrategyOutput(weights=weights, unknown=unknown, expected_returns=mu,
                                  notes=notes)
        s = self._smoothed(snapshot.time, mu)
        notes["smoothed"] = ", ".join(f"{a}={v:+.4%}" for a, v in s.items())
        if self.rule == "hold":
            weights = pd.Series(np.where(s > self.cfg.exit_below, share, 0.0), index=s.index)
            return StrategyOutput(weights=weights, unknown=unknown,
                                  expected_returns=s * self.cfg.hold_days, notes=notes)
        # tilt, tilt_weekly
        if self.rule == "tilt_weekly" and not self._due(snapshot.time):
            held = self.held.reindex(s.index).fillna(share)
            total = share * len(s)
            weights = held / held.sum() * total if held.sum() > 0 else held
            notes["rerank"] = f"holding the tilt set at {self.last_rank}"
            return StrategyOutput(weights=weights, unknown=unknown, notes=notes)
        sd = s.std(ddof=0)
        z = (s - s.mean()) / sd if len(s) > 1 and sd > 0 else s * 0.0
        raw = share * (1 + self.cfg.tilt_strength * z).clip(0.0, 2.0)
        total = share * len(s)                    # the known coins' equal-weight share
        weights = raw / raw.sum() * total if raw.sum() > 0 else raw
        if self.rule == "tilt_weekly":
            if unknown:                           # rank on every coin, as momentum does
                notes["rerank"] = f"postponed: no forecast for {', '.join(unknown)}"
                if self.held is not None:
                    held = self.held.reindex(s.index).fillna(share)
                    weights = held / held.sum() * total if held.sum() > 0 else held
            else:
                self.held, self.last_rank = weights.copy(), snapshot.time
        return StrategyOutput(weights=weights, unknown=unknown, notes=notes)
