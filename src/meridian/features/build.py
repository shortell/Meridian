"""Build, store and load the feature and target tables.

Output (``data/features/<interval>/``)::

    features.parquet      one row per (time, asset); time = decision time (bar close)
    targets.parquet       same keys; FUTURE information, never a model input
    market_index.parquet  index level, divisor and effective weights per bar
    manifest.json         version, config, data range, feature catalog, git commit

Loading defaults to the research period: rows at or after ``holdout_start`` are excluded,
and targets whose horizon reaches into the hold-out are blanked ("purged"), so hold-out
prices cannot leak into research labels.
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from meridian.config import FeaturesConfig, Settings
from meridian.features.bars import BarPanel, panel_from_frames
from meridian.features.definitions import CATALOG, FeatureContext, compute_all
from meridian.features.index import MarketIndex, compute_market_index
from meridian.features.intrabar import INTRABAR_FIELDS, intrabar_stats
from meridian.features.targets import compute_targets, horizon_timedelta
from meridian.ingestion.resample import resample_candles
from meridian.ingestion.schema import timeframe_to_ms
from meridian.ingestion.store import OhlcvStore, atomic_write_parquet

logger = logging.getLogger(__name__)

FEATURE_SET_VERSION = "1"
KEY_COLUMNS = ("time", "asset")


class HoldoutAccessError(RuntimeError):
    pass


@dataclass(frozen=True)
class FeatureSet:
    features: pd.DataFrame
    targets: pd.DataFrame
    index: MarketIndex
    panel: BarPanel


def _to_long(wide: dict[str, pd.DataFrame], interval_td: pd.Timedelta,
             listed: pd.DataFrame) -> pd.DataFrame:
    """Wide (bar open x asset) frames -> long rows keyed by (decision time, asset)."""
    stacked = {name: frame.where(listed).stack(future_stack=True)
               for name, frame in wide.items()}
    long = pd.concat(stacked, axis=1)
    keep = listed.stack(future_stack=True).reindex(long.index).fillna(False).to_numpy(bool)
    long = long.loc[keep].copy()
    long.index = long.index.set_names(["bar_open", "asset"])
    long = long.reset_index()
    long.insert(0, "time", long.pop("bar_open") + interval_td)
    return long.sort_values(list(KEY_COLUMNS)).reset_index(drop=True)


def compute_feature_set(
    bar_frames: dict[str, pd.DataFrame],
    intrabar_frames: dict[str, pd.DataFrame],
    cfg: FeaturesConfig,
) -> FeatureSet:
    """Pure computation from per-asset decision bars and intrabar stats."""
    interval = cfg.decision_interval
    panel = panel_from_frames(bar_frames, interval)
    intrabar = {
        name: pd.DataFrame({a: f.set_index("timestamp")[name] for a, f in intrabar_frames.items()
                            if not f.empty}).reindex(index=panel.index, columns=panel.assets)
        for name in INTRABAR_FIELDS
    }
    intrabar["n_returns"] = intrabar["n_returns"].fillna(0)
    index = compute_market_index(panel, cfg.market_index)
    expected = timeframe_to_ms(interval) // timeframe_to_ms(cfg.base_timeframe)
    ctx = FeatureContext(panel=panel, intrabar=intrabar, index=index,
                         expected_returns=expected, benchmark=cfg.benchmark_asset)
    wide = compute_all(ctx)
    targets_wide = compute_targets(panel, cfg.target_horizons, wide["vol_24h"])

    # An asset's rows start at its first bar (no rows before listing).
    listed = panel["source_candles"].gt(0).cummax()
    step = panel.interval_td
    return FeatureSet(
        features=_to_long(wide, step, listed),
        targets=_to_long(targets_wide, step, listed),
        index=index,
        panel=panel,
    )


def compute_from_one_minute(one_minute: dict[str, pd.DataFrame], cfg: FeaturesConfig
                            ) -> FeatureSet:
    bars = {a: resample_candles(df, cfg.base_timeframe, cfg.decision_interval)
            for a, df in one_minute.items()}
    intra = {a: intrabar_stats(df, cfg.decision_interval, cfg.base_timeframe)
             for a, df in one_minute.items()}
    return compute_feature_set(bars, intra, cfg)


def build_from_store(store: OhlcvStore, settings: Settings,
                     assets: Sequence[str] | None = None) -> FeatureSet:
    """Build from stored 1m candles, one asset at a time to bound memory."""
    cfg = settings.features
    bars, intra = {}, {}
    for asset in assets or settings.ingestion.assets:
        base = store.read(cfg.base_timeframe, settings.symbol_for(asset))
        logger.info("%s: %d %s candles", asset, len(base), cfg.base_timeframe)
        bars[asset] = resample_candles(base, cfg.base_timeframe, cfg.decision_interval)
        intra[asset] = intrabar_stats(base, cfg.decision_interval, cfg.base_timeframe)
        del base
    return compute_feature_set(bars, intra, cfg)


# --------------------------------------------------------------------------- storage
def output_dir(settings: Settings) -> Path:
    return settings.paths.features_dir / settings.features.decision_interval


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    except Exception:
        return None


def write_feature_set(fs: FeatureSet, settings: Settings) -> Path:
    out = output_dir(settings)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(out / "features.parquet", fs.features)
    atomic_write_parquet(out / "targets.parquet", fs.targets)
    idx = pd.concat({"level": fs.index.level, "divisor": fs.index.divisor}, axis=1)
    idx = idx.join(fs.index.weights.add_prefix("weight_"))
    idx.index = idx.index + fs.panel.interval_td
    atomic_write_parquet(out / "market_index.parquet", idx.rename_axis("time").reset_index())
    feature_cols = [c for c in fs.features.columns if c not in KEY_COLUMNS]
    manifest = {
        "feature_set_version": FEATURE_SET_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "decision_interval": settings.features.decision_interval,
        "assets": sorted(fs.features["asset"].unique().tolist()),
        "time_range": [str(fs.features["time"].min()), str(fs.features["time"].max())],
        "rows": len(fs.features),
        "features": [{"name": f.name, "group": f.group, "description": f.description}
                     for f in CATALOG if f.name in feature_cols],
        "targets": [c for c in fs.targets.columns if c not in KEY_COLUMNS],
        "index_rebalances": [str(d) for d in fs.index.rebalances],
        "config": json.loads(settings.features.model_dump_json()),
        "exchange": settings.exchange.id,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def read_manifest(settings: Settings) -> dict:
    path = output_dir(settings) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError("No feature set built yet. Run `meridian features build`.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_features(settings: Settings, *, include_holdout: bool = False,
                  with_targets: bool = False) -> pd.DataFrame:
    """Load the feature table (optionally joined with targets).

    By default rows at or after ``holdout_start`` are excluded and targets whose horizon
    reaches into the hold-out period are set to NaN.
    """
    out = output_dir(settings)
    if not (out / "features.parquet").exists():
        raise FileNotFoundError("No feature set built yet. Run `meridian features build`.")
    df = pd.read_parquet(out / "features.parquet")
    holdout = pd.Timestamp(settings.features.holdout_start)
    if with_targets:
        tg = pd.read_parquet(out / "targets.parquet")
        df = df.merge(tg, on=list(KEY_COLUMNS), how="left", validate="one_to_one")
        if not include_holdout:
            for col in tg.columns:
                if col in KEY_COLUMNS:
                    continue
                reaches = df["time"] + horizon_timedelta(col) > holdout
                df.loc[reaches, col] = np.nan
    if not include_holdout:
        df = df[df["time"] < holdout]
    return df.reset_index(drop=True)


def assert_research_only(times: pd.Series, settings: Settings) -> None:
    """Raise if any timestamp falls in the hold-out period."""
    holdout = pd.Timestamp(settings.features.holdout_start)
    if (times >= holdout).any():
        raise HoldoutAccessError(
            f"Data at or after the hold-out start ({holdout:%Y-%m-%d}) was requested for "
            "research. Pass include_holdout=True / --holdout only for the final evaluation."
        )
