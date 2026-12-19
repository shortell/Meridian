"""Candidate feature families for the research lab (``meridian research``).

Each family is a group of related minute features computed on a :class:`MinutePanel`,
with the same conventions as the base set in ``features/minute.py``:

* point-in-time: the value at decision time ``t`` uses candles closed at or before ``t``;
* missing minutes stay NaN (short windows strict, long windows 95% coverage via ``_roll``);
* scale-free: no raw prices or volumes enter (the round-number family is invariant to
  scaling by powers of ten only, by design: round numbers are a base-10 human artifact).

Families stay out of the live models until they pass the lab's pre-registered test and
are promoted into the base set (see ``research/lab.py`` and docs/research-notes.md).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from meridian.features.minute import MinutePanel

Wide = pd.DataFrame


@dataclass(frozen=True)
class Family:
    name: str
    stage: int
    description: str
    features: dict[str, str]                  # feature name -> description
    compute: Callable[[MinutePanel], dict[str, Wide]]
    lookback: str                             # longest history the features need
    extra_horizons: list[str] = field(default_factory=list)   # also tested on these
    needs: tuple[str, ...] = ()               # bulk datasets (``meridian bulk``) it reads

    @property
    def names(self) -> list[str]:
        return list(self.features)


FAMILIES: dict[str, Family] = {}


def register(family: Family) -> Family:
    if family.name in FAMILIES:
        raise ValueError(f"family {family.name} registered twice")
    FAMILIES[family.name] = family
    return family


def compute_family(family: Family, panel: MinutePanel,
                   times: pd.DatetimeIndex | None = None) -> dict[str, Wide]:
    """The family's wide frames, checked to match its declared features."""
    out = family.compute(panel)
    if set(out) != set(family.features):
        raise RuntimeError(f"{family.name}: computed {sorted(out)} but declares "
                           f"{sorted(family.features)}")
    if times is not None:
        out = {k: v.reindex(times) for k, v in out.items()}
    return out


# Registration happens on import.
from meridian.features.families import (  # noqa: E402,F401
    clocks,
    derivatives,
    efficiency,
    leadlag,
    liquidity,
    memory,
    placebo,
    ranges,
    regimes,
    signature,
    topology,
    trades,
)
