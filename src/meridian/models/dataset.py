"""Research dataset for the forecast models: minute features and forward targets.

Built from stored 1m candles that close **before the hold-out start** only, so no feature or
target can see hold-out prices: a target whose horizon would reach the hold-out is NaN.

Layout (``data/features/1m/``)::

    features.parquet   time, asset, <minute features>   one row per asset every sample_every
    targets.parquet    time, asset, fwd_ret_<h>, fwd_ret_<h>_voladj, fwd_rv_<h>_ratio
    manifest.json      build time, git commit, horizons, row counts, hold-out start
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from meridian.config import Settings
from meridian.features.build import git_commit
from meridian.features.minute import (
    FEATURE_NAMES,
    MinutePanel,
    build_panel,
    compute_features,
    compute_targets,
    target_names,
)
from meridian.ingestion.schema import parse_duration
from meridian.ingestion.store import OhlcvStore, atomic_write_parquet

logger = logging.getLogger(__name__)
KEYS = ["time", "asset"]


def dataset_dir(settings: Settings) -> Path:
    return settings.paths.features_dir / "1m"


def sample_times(index: pd.DatetimeIndex, every: str) -> pd.DatetimeIndex:
    """Decision times on a clock-aligned grid (e.g. :00, :05, ...) within ``index``."""
    step = parse_duration(every)
    start = index[0].ceil(step)
    return pd.date_range(start, index[-1], freq=step, name="time")


def research_panel(store: OhlcvStore, settings: Settings) -> MinutePanel:
    """The minute panel of every configured asset, from candles that close before the
    hold-out start only (shared by the model dataset and the research lab)."""
    holdout = pd.Timestamp(settings.features.holdout_start)
    candles = {}
    for asset in settings.ingestion.assets:
        df = store.read("1m", settings.symbol_for(asset))
        candles[asset] = df[df["timestamp"] + pd.Timedelta(minutes=1) < holdout]
        logger.info("%s: %d candles before the hold-out", asset, len(candles[asset]))
    return build_panel(candles, settings.features.benchmark_asset, end=holdout)


def build_dataset(store: OhlcvStore, settings: Settings) -> Path:
    t0 = time.perf_counter()
    holdout = pd.Timestamp(settings.features.holdout_start)
    cfg = settings.models
    panel = research_panel(store, settings)
    times = sample_times(panel.index, cfg.sample_every)
    logger.info("computing features at %d times x %d assets", len(times), len(panel.assets))
    features = compute_features(panel, times)
    logger.info("computing targets for %s", ", ".join(cfg.horizons))
    targets = compute_targets(panel, cfg.horizons, times)
    out = dataset_dir(settings)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(out / "features.parquet", features)
    atomic_write_parquet(out / "targets.parquet", targets)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "holdout_start": holdout.isoformat(),
        "time_range": [times[0].isoformat(), times[-1].isoformat()],
        "sample_every": cfg.sample_every,
        "horizons": cfg.horizons,
        "features": FEATURE_NAMES,
        "rows": len(features),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("dataset written to %s in %.0fs", out, manifest["seconds"])
    return out


def load_dataset(settings: Settings, horizons: list[str] | None = None) -> pd.DataFrame:
    """Features joined with the targets of ``horizons`` (default: all configured)."""
    out = dataset_dir(settings)
    if not (out / "features.parquet").exists():
        raise FileNotFoundError("No model dataset yet. Run `meridian models dataset`.")
    cols = None if horizons is None else KEYS + target_names(horizons)
    df = pd.read_parquet(out / "features.parquet").merge(
        pd.read_parquet(out / "targets.parquet", columns=cols), on=KEYS, how="left",
        validate="one_to_one")
    holdout = pd.Timestamp(settings.features.holdout_start)
    if (df["time"] >= holdout).any():               # cannot happen by construction
        raise RuntimeError("model dataset contains hold-out rows; rebuild it")
    return df
