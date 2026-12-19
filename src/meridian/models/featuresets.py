"""Which features each model uses: the base minute set plus adopted research families.

Families (``features/families``) enter the models only after passing the research lab and
being listed in config (``models.return_families``, ``return_families_by_horizon``,
``volatility_families``). Return and volatility models have separate lists because a
family can help one and hurt the other (``fragility`` sharpens return forecasts but made
volatility forecasts worse; review-log entries 55-59).

* Research and training read family features from the cache the lab writes
  (``data/features/1m/families/<name>.parquet``), computed from the same pre-hold-out
  minute panel as the base dataset, keyed by the code that computes them.
* Live forecasting computes them on the live candle buffer at each decision time.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import re
import time
from collections.abc import Callable

import pandas as pd

from meridian.config import Settings
from meridian.features import minute
from meridian.features.families import FAMILIES, Family, bulkdata, compute_family
from meridian.features.minute import FEATURE_NAMES, MinutePanel, _long
from meridian.ingestion.schema import parse_duration
from meridian.ingestion.store import atomic_write_parquet
from meridian.models.dataset import dataset_dir, sample_times

logger = logging.getLogger(__name__)
KEYS = ["time", "asset"]
CACHE_VERSION = "2"          # part of each cache key; equal to the lab version that wrote it


def _hash(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def _dataset_stamp(settings: Settings) -> str:
    manifest = dataset_dir(settings) / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError("No model dataset yet. Run `meridian models dataset`.")
    return json.loads(manifest.read_text(encoding="utf-8"))["created_at"]


# ------------------------------------------------------------------ feature lists
def _known(names: list[str]) -> list[str]:
    unknown = [n for n in names if n not in FAMILIES]
    if unknown:
        raise KeyError(f"unknown feature families {unknown}; known: {sorted(FAMILIES)}")
    return names


def return_families(settings: Settings, horizon: str) -> list[str]:
    cfg = settings.models
    extra = cfg.return_families_by_horizon.get(horizon, [])
    return _known(list(dict.fromkeys(cfg.return_families + extra)))


def volatility_families(settings: Settings, horizon: str) -> list[str]:
    return _known(list(settings.models.volatility_families))


def family_names(families: list[str]) -> list[str]:
    return [n for f in families for n in FAMILIES[f].names]


def return_features(settings: Settings, horizon: str) -> list[str]:
    feats = FEATURE_NAMES + family_names(return_families(settings, horizon))
    return cap_lookback(feats, settings.models.max_lookback.get(horizon))


def volatility_features(settings: Settings, horizon: str) -> list[str]:
    feats = FEATURE_NAMES + family_names(volatility_families(settings, horizon))
    return cap_lookback(feats, settings.models.volatility_max_lookback.get(horizon))


# ------------------------------------------------------------------ lookbacks
_WINDOW = re.compile(r"^\d+[mhd]$")
# Base features whose name does not show their longest window.
_LOOKBACK_OVERRIDES = {"range_1h": "24h"}        # 1h range divided by 24h volatility


def feature_lookback(name: str) -> pd.Timedelta:
    """How far back a feature reads: the longest window in a base feature's name
    (``rel_volume_15m_24h`` -> 24h; calendar features -> 0), or the family's declared
    lookback for research-family features."""
    if name in _LOOKBACK_OVERRIDES:
        return parse_duration(_LOOKBACK_OVERRIDES[name])
    for fam in FAMILIES.values():
        if name in fam.features:
            return parse_duration(fam.lookback)
    if name not in FEATURE_NAMES:
        raise KeyError(f"unknown feature {name}")
    windows = [parse_duration(t) for t in name.split("_") if _WINDOW.match(t)]
    return max(windows, default=pd.Timedelta(0))


def cap_lookback(features: list[str], limit: str | None) -> list[str]:
    """``features`` that read no further back than ``limit`` (all of them if None)."""
    if not limit:
        return list(features)
    cap = parse_duration(limit)
    return [f for f in features if feature_lookback(f) <= cap]


def all_families(settings: Settings, horizons: list[str] | None = None) -> list[str]:
    hs = horizons or settings.models.horizons
    out: list[str] = []
    for h in hs:
        out += return_families(settings, h) + volatility_families(settings, h)
    return list(dict.fromkeys(out))


def live_lookback(settings: Settings, families: list[str]) -> pd.Timedelta:
    """Candle history the live predictor keeps: the base window or the longest family's
    lookback plus a day of margin, whichever is longer."""
    base = parse_duration(settings.models.live_lookback)
    need = [parse_duration(FAMILIES[f].lookback) + pd.Timedelta(days=1) for f in families]
    return max([base, *need])


# ------------------------------------------------------------- research dataset
def family_key(settings: Settings, family: Family) -> str:
    code = inspect.getsource(inspect.getmodule(family.compute))
    data = bulkdata.data_key(settings.paths.data_root, family.needs) if family.needs else ""
    return _hash(CACHE_VERSION, _dataset_stamp(settings), code, inspect.getsource(minute), data)


def family_features(settings: Settings, family: Family,
                    panel: Callable[[], MinutePanel] | None) -> pd.DataFrame:
    """The family's features at the dataset's sample times (cached; ``panel`` builds the
    research minute panel on a cache miss)."""
    root = dataset_dir(settings) / "families"
    path, meta = root / f"{family.name}.parquet", root / f"{family.name}.json"
    key = family_key(settings, family)
    if path.exists() and meta.exists() and json.loads(meta.read_text())["key"] == key:
        return pd.read_parquet(path)
    if panel is None:
        raise FileNotFoundError(f"family {family.name} is not computed for this dataset; "
                                "run `meridian models dataset` (or `meridian research run "
                                f"{family.name}`)")
    t0 = time.perf_counter()
    p = panel()
    if family.needs:
        p = bulkdata.attach(p, settings.paths.data_root, family.needs)
    times = sample_times(p.index, settings.models.sample_every)
    frame = _long(compute_family(family, p, times), family.names)
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(path, frame)
    meta.write_text(json.dumps({"key": key, "rows": len(frame),
                                "seconds": round(time.perf_counter() - t0, 1)}))
    logger.info("%s: %d features computed in %.0fs", family.name, len(family.names),
                time.perf_counter() - t0)
    return frame


def attach_families(df: pd.DataFrame, settings: Settings, families: list[str],
                    panel: Callable[[], MinutePanel] | None = None) -> pd.DataFrame:
    """``df`` (load_dataset output) with the families' feature columns joined on."""
    cached: dict[str, MinutePanel] = {}

    def lazy() -> MinutePanel:
        if "p" not in cached:
            cached["p"] = panel()
        return cached["p"]

    for f in families:
        frame = family_features(settings, FAMILIES[f], lazy if panel is not None else None)
        df = df.merge(frame, on=KEYS, how="left", validate="one_to_one")
    return df


# ------------------------------------------------------------------------ live
def live_family_features(panel: MinutePanel, families: list[str],
                         t: pd.Timestamp) -> pd.DataFrame:
    """Family features at decision time ``t``: one row per asset, one column per feature."""
    if not families:
        return pd.DataFrame(index=pd.Index(panel.assets, name="asset"))
    at = pd.DatetimeIndex([t], name="time")
    cols = {}
    for f in families:
        fam = FAMILIES[f]
        if fam.needs:
            raise ValueError(f"family {f} needs bulk data that has no live source")
        wides = compute_family(fam, panel, at)
        for name in fam.names:
            cols[name] = wides[name].iloc[0]
    return pd.DataFrame(cols).rename_axis("asset")
