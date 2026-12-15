"""Strategy interface.

A strategy sees only a :class:`Snapshot`: the feature rows of one decision time. Because
stored features are point-in-time, a strategy cannot see the future by construction.

It returns a :class:`StrategyOutput` of *desired* weights as if fully invested
(summing to at most 1). The portfolio manager, not the strategy, applies the cash reserve,
per-asset caps, turnover limits and risk rules. Assets the strategy cannot evaluate
(missing inputs) are reported as ``unknown`` and are frozen at their current weight rather
than sold. Predictive models will implement the same interface in a later milestone.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol

import pandas as pd


@dataclass(frozen=True)
class Snapshot:
    time: pd.Timestamp                 # decision time (close of the latest bar)
    features: pd.DataFrame             # index = asset, columns = feature names

    @property
    def assets(self) -> list[str]:
        return list(self.features.index)


@dataclass(frozen=True)
class StrategyOutput:
    weights: pd.Series                 # asset -> desired weight (>= 0, sum <= 1)
    unknown: tuple[str, ...] = ()      # assets that could not be evaluated
    expected_returns: pd.Series | None = None   # optional, enables the cost gate
    notes: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        w = self.weights
        if w.isna().any():
            raise ValueError("weights must not contain NaN; report such assets as unknown")
        if (w < 0).any():
            raise ValueError("long-only: weights must be >= 0")
        if w.sum() > 1 + 1e-9:
            raise ValueError(f"weights sum to {w.sum():.6f} > 1")
        if set(self.unknown) & set(w.index):
            raise ValueError("an asset cannot be both weighted and unknown")


class Strategy(Protocol):
    name: str

    def decide(self, snapshot: Snapshot) -> StrategyOutput: ...


def iter_snapshots(features: pd.DataFrame) -> Iterator[Snapshot]:
    """Yield one snapshot per decision time from a long (time, asset, ...) table."""
    for time, rows in features.groupby("time", sort=True):
        yield Snapshot(time=time, features=rows.drop(columns="time").set_index("asset"))


def snapshot_at(features: pd.DataFrame, time: pd.Timestamp) -> Snapshot:
    rows = features[features["time"] == time]
    if rows.empty:
        raise KeyError(f"no feature rows at {time}")
    return Snapshot(time=time, features=rows.drop(columns="time").set_index("asset"))
