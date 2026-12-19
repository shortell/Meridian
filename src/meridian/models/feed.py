"""Out-of-sample forecast feed for trading research (Milestone 8).

Turns the walk-forward predictions of a ``meridian models evaluate`` run into hourly
expected returns that strategies can read from their snapshots. Every prediction there
comes from a model trained only on data that ended before its test period (purged), so a
backtest over these forecasts never sees a model that knew the future. They exist only for
the walk-forward test periods (2022-01-01 onward, research data).

Columns (per decision time and asset):

* ``mu_1h``, ``mu_4h``, ``mu_24h_model``: expected log return of each horizon's selected
  model: vol-adjusted forecast x ``vol_24h`` (the per-minute volatility over the last 24h,
  known at decision time) x sqrt(horizon in minutes), exactly as ``predict/live.py``.
* ``mu_24h``: the 24h trading forecast, a multi-horizon ensemble: non-negative least
  squares of the realized 24h return on the three forecasts, refit at each month start on
  rows whose 24h outcome had already happened (expanding window). Until 30 days of
  outcomes exist it is the 24h model alone.
* ``sigma_24h``: forecast 24h volatility (volatility model), in return units.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from meridian.features.minute import minutes_of

logger = logging.getLogger(__name__)
HORIZONS = ("1h", "4h", "24h")
DAY = pd.Timedelta(hours=24)
MIN_HISTORY = pd.Timedelta(days=30)


def _horizon(ev: Path, h: str, model: str) -> pd.DataFrame:
    cols = ["time", "asset", "vol_24h", f"pred_{model}", f"fwd_ret_{h}"]
    if h == "24h":
        cols.append("pred_vol")
    d = pd.read_parquet(ev / f"predictions_{h}.parquet", columns=cols)
    d = d[d["time"].dt.minute == 0]                         # hourly decisions
    out = d[["time", "asset"]].copy()
    name = "mu_24h_model" if h == "24h" else f"mu_{h}"
    scale = d["vol_24h"] * np.sqrt(minutes_of(h))
    out[name] = d[f"pred_{model}"] * scale
    if h == "24h":
        out["sigma_24h"] = np.exp(d["pred_vol"]) * scale
        out["realized_24h"] = d["fwd_ret_24h"]
    return out


def stack_weights(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Monthly NNLS weights from matured outcomes only (index = month start)."""
    start = table["time"].min().floor("D")
    months = pd.date_range(start, table["time"].max(), freq="MS")
    if len(months) == 0 or months[0] > start:
        months = months.insert(0, start)
    rows = []
    for m in months:
        known = table[(table["time"] + DAY <= m)].dropna(subset=[*columns, "realized_24h"])
        if known.empty or known["time"].max() - known["time"].min() < MIN_HISTORY:
            w = np.array([1.0 if c == "mu_24h_model" else 0.0 for c in columns])
        else:
            w, _ = nnls(known[columns].to_numpy(), known["realized_24h"].to_numpy())
        rows.append(pd.Series(w, index=columns, name=m))
    return pd.DataFrame(rows)


def forecast_table(ev: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(hourly forecast table, monthly ensemble weights) for evaluation folder ``ev``."""
    manifest = json.loads((ev / "evaluation.json").read_text(encoding="utf-8"))
    sel = manifest["selection"]
    missing = [h for h in HORIZONS if h not in sel]
    if missing:
        raise ValueError(f"evaluation {ev.name} lacks horizons {missing}")
    table = _horizon(ev, "24h", sel["24h"]["model"])
    for h in ("1h", "4h"):
        table = table.merge(_horizon(ev, h, sel[h]["model"]), on=["time", "asset"],
                            how="left", validate="one_to_one")
    cols = ["mu_1h", "mu_4h", "mu_24h_model"]
    weights = stack_weights(table, cols)
    # Each row uses the latest refit made at or before its decision time.
    pos = weights.index.searchsorted(table["time"].to_numpy(), side="right") - 1
    w = weights.to_numpy()[pos.clip(min=0)]
    table["mu_24h"] = (table[cols].fillna(0.0).to_numpy() * w).sum(axis=1)
    table.loc[table["mu_24h_model"].isna(), "mu_24h"] = np.nan
    return table.drop(columns="realized_24h"), weights
