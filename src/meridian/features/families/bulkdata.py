"""Attach research archives (``meridian bulk``) to a minute panel, point-in-time.

Each dataset becomes extra wide fields named ``<dataset>.<column>`` on the panel's grid
(index = decision time, columns = assets; NaN where an asset has no data):

* trades, premium, perp: 1m rows keyed by candle open time -> known at open + 1 minute.
* funding: a settled rate is known at its settlement time; held for up to 9 hours.
* metrics: 5-minute snapshots, treated as known 5 minutes after their timestamp
  (conservative: the archive does not say when each value was published); held for up
  to 15 minutes.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pandas as pd

from meridian.features.minute import MinutePanel
from meridian.ingestion import bulk

MINUTE = pd.Timedelta(minutes=1)
LAG = {"trades": MINUTE, "premium": MINUTE, "perp": MINUTE,
       "funding": pd.Timedelta(0), "metrics": pd.Timedelta(minutes=5)}
HOLD = {"trades": 0, "premium": 0, "perp": 0, "funding": 9 * 60, "metrics": 15}


def _wide(root: Path, dataset: str, assets: list[str], index: pd.DatetimeIndex
          ) -> dict[str, pd.DataFrame]:
    frames = {}
    for a in assets:
        try:
            df = bulk.load(root, dataset, f"{a}USDT")
        except FileNotFoundError:
            continue
        t = pd.to_datetime(df.pop("timestamp"), unit="ms", utc=True) + LAG[dataset]
        if dataset in ("funding", "metrics"):
            t = t.dt.ceil("min")                  # usable from the next whole minute
        df.index = t
        df = df[~df.index.duplicated(keep="last")].sort_index()
        frames[a] = df
    cols = sorted({c for f in frames.values() for c in f.columns})
    out = {}
    for c in cols:
        wide = pd.DataFrame(index=index, columns=assets, dtype="float64")
        for a, f in frames.items():
            if c in f:
                s = f[c].astype("float64")
                if HOLD[dataset]:
                    s = s.reindex(s.index.union(index)).ffill(limit=None)
                    age = pd.Series(f.index, index=f.index).reindex(
                        s.index).ffill()
                    s = s.where((s.index - age) <= pd.Timedelta(minutes=HOLD[dataset]))
                wide[a] = s.reindex(index)
        out[f"{dataset}.{c}"] = wide
    return out


def attach(panel: MinutePanel, root: Path, needs: tuple[str, ...]) -> MinutePanel:
    fields = dict(panel.fields)
    for ds in needs:
        fields.update(_wide(root, ds, panel.assets, panel.index))
    return replace(panel, fields=fields)


def data_key(root: Path, needs: tuple[str, ...]) -> str:
    """Changes whenever the archive files a family reads change."""
    h = hashlib.sha256()
    for ds in needs:
        for f in sorted((root / "bulk" / ds).glob("*/*.parquet")):
            h.update(f"{f.relative_to(root)}:{f.stat().st_size}".encode())
    return h.hexdigest()[:16]
