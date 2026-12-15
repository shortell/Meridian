"""Wide, time-aligned bar panels for many assets.

A :class:`BarPanel` holds one DataFrame per bar field (``close``, ``quote_volume``, ...),
each indexed by bar **open** time on a regular grid, with one column per asset.

Timing convention (used by every feature module):
    the bar indexed ``t`` covers ``[t, t + interval)`` and is known at ``t + interval``.

Missing bars (exchange outages, before listing) are NaN rows - never filled. Bars that
exist but lack some base candles are present with ``is_complete == False``; their OHLC
values are masked to NaN by default so no feature silently uses a partial bar.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from meridian.ingestion.resample import load_candles
from meridian.ingestion.schema import VALUE_COLUMNS, timeframe_to_ms
from meridian.ingestion.store import OhlcvStore

PANEL_FIELDS = (*VALUE_COLUMNS, "source_candles", "is_complete")


@dataclass(frozen=True)
class BarPanel:
    interval: str
    fields: dict[str, pd.DataFrame]

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.fields["close"].index

    @property
    def assets(self) -> list[str]:
        return list(self.fields["close"].columns)

    @property
    def interval_td(self) -> pd.Timedelta:
        return pd.Timedelta(milliseconds=timeframe_to_ms(self.interval))

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.fields[name]

    def truncate(self, end: pd.Timestamp) -> BarPanel:
        """Panel restricted to bars that are known by ``end`` (bar close <= end)."""
        keep = self.index + self.interval_td <= end
        return BarPanel(self.interval, {k: v.loc[keep] for k, v in self.fields.items()})


def panel_from_frames(
    frames: dict[str, pd.DataFrame], interval: str, *, mask_incomplete: bool = True
) -> BarPanel:
    """Build a panel from per-asset bar frames (``timestamp`` column + bar fields)."""
    step = pd.Timedelta(milliseconds=timeframe_to_ms(interval))
    non_empty = {a: f for a, f in frames.items() if not f.empty}
    if not non_empty:
        raise ValueError("no bars to build a panel from")
    start = min(f["timestamp"].min() for f in non_empty.values())
    end = max(f["timestamp"].max() for f in non_empty.values())
    grid = pd.date_range(start, end, freq=step, name="timestamp").as_unit("ms")

    fields: dict[str, pd.DataFrame] = {}
    for name in PANEL_FIELDS:
        cols = {}
        for asset, frame in frames.items():
            if name not in frame.columns:
                continue
            cols[asset] = frame.set_index("timestamp")[name].reindex(grid)
        if cols:
            fields[name] = pd.DataFrame(cols, index=grid)
    if "is_complete" not in fields:  # native (non-derived) bars: present means complete
        fields["is_complete"] = fields["close"].notna()
        fields["source_candles"] = fields["close"].notna().astype("int64")
    fields["is_complete"] = fields["is_complete"].fillna(False).astype(bool)
    fields["source_candles"] = fields["source_candles"].fillna(0).astype("int64")
    if mask_incomplete:
        bad = ~fields["is_complete"]
        for name in VALUE_COLUMNS:
            if name in fields:
                fields[name] = fields[name].mask(bad)
    return BarPanel(interval, fields)


def load_bar_panel(
    store: OhlcvStore,
    assets: Sequence[str],
    interval: str,
    *,
    quote: str = "USDT",
    base_timeframe: str = "1m",
    start: object | None = None,
    end: object | None = None,
    mask_incomplete: bool = True,
) -> BarPanel:
    """Load ``interval`` bars for ``assets`` (e.g. ``["BTC", "ETH"]``) into one panel."""
    frames = {
        asset: load_candles(store, f"{asset}/{quote}", interval,
                            base_timeframe=base_timeframe, start=start, end=end)
        for asset in assets
    }
    return panel_from_frames(frames, interval, mask_incomplete=mask_incomplete)
