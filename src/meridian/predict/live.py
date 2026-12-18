"""Live forecasts: re-predict every horizon each minute as candles close.

* **Candles.** A trailing buffer of *closed* 1m candles per asset is kept in memory
  (warmed up from the store, then extended by polling the exchange every
  ``models.live_poll_seconds``). A candle counts as closed ``ingestion.close_grace_seconds``
  after its minute ends, as in the rest of the system. The in-progress candle is published
  for display only; it never reaches the models.
* **Forecasts.** When every asset's candle closing at minute ``t`` is in (or 20 s past the
  grace period), features are computed at ``t`` from the buffer and each horizon's model
  predicts. A prediction becomes a forecast in price terms:

  - expected log return = z x vol_24h(t) x sqrt(horizon in minutes);
  - band = predicted volatility over the horizon (the volatility model), as a log-return
    standard deviation around the expected return, widened or narrowed by the horizon's
    conformal ``band_scale`` so that +-band covers about 68% (set at training time).
* **Features.** The base minute features, plus any research families the bundle was
  trained with (``models/featuresets.py``); the candle buffer is long enough for the
  longest family lookback.

* **Record.** Every forecast is appended to ``data/predictions/<UTC date>.jsonl``, so live
  accuracy can be measured later; closed candles are saved to the store once a minute.

Forecasts never place trades (AGENTS.md section 11, decision 2).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from meridian.config import Settings
from meridian.features.minute import build_panel, compute_features, minutes_of
from meridian.ingestion.store import OhlcvStore
from meridian.models.featuresets import live_family_features, live_lookback
from meridian.models.run import Bundle, bundle_families

logger = logging.getLogger(__name__)
MINUTE = pd.Timedelta(minutes=1)
LATE_ASSET_WAIT = pd.Timedelta(seconds=20)
Publish = Callable[[str, dict], None]


def _sec(ts: pd.Timestamp) -> int:
    return int(ts.timestamp())


def candle_event(asset: str, row: pd.Series, closed: bool) -> dict:
    return {"asset": asset, "t": _sec(row["timestamp"]), "o": float(row["open"]),
            "h": float(row["high"]), "l": float(row["low"]), "c": float(row["close"]),
            "closed": closed}


def forecast_record(bundle: Bundle, t: pd.Timestamp, asset: str, features: pd.Series,
                    price: float) -> dict | None:
    """One asset's forecasts for every horizon at decision time ``t`` (None if unusable)."""
    vol24 = float(features["vol_24h"])
    if not np.isfinite(vol24) or vol24 <= 0 or not np.isfinite(price):
        return None
    X = features[bundle.features].to_frame().T.astype("float64")
    horizons = []
    for h, model in bundle.models.items():
        n = minutes_of(h)
        scale = vol24 * np.sqrt(n)
        ret = float(model.predict_z(X)[0]) * scale
        raw = float(np.exp(model.predict_log_vol(X)[0])) * scale
        horizons.append({"h": h, "minutes": n, "ret": ret, "sigma": raw * model.band_scale,
                         "sigma_model": raw, "model": model.kind, "skill": model.skill})
    return {"time": _sec(t), "asset": asset, "price": price, "bundle": bundle.version,
            "horizons": horizons}


class PredictionLog:
    """Append-only JSONL per UTC day under ``data/predictions/``."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def append(self, records: list[dict]) -> None:
        if not records:
            return
        day = datetime.fromtimestamp(records[0]["time"], UTC).strftime("%Y-%m-%d")
        with open(self.root / f"{day}.jsonl", "a", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")

    def recent(self, since: pd.Timestamp) -> list[dict]:
        out: list[dict] = []
        day = since.floor("D")
        while day <= pd.Timestamp.now(tz="UTC"):
            path = self.root / f"{day:%Y-%m-%d}.jsonl"
            if path.exists():
                with open(path, encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            r = json.loads(line)
                        except json.JSONDecodeError:      # a torn last line after a crash
                            continue
                        if r["time"] >= _sec(since):
                            out.append(r)
            day += pd.Timedelta(days=1)
        return out


class LivePredictor:
    def __init__(self, settings: Settings, store: OhlcvStore, source: Any, bundle: Bundle,
                 *, publish: Publish | None = None, persist: Callable[[], Any] | None = None,
                 clock: Callable[[], pd.Timestamp] | None = None,
                 log: PredictionLog | None = None):
        self.settings, self.store, self.source, self.bundle = settings, store, source, bundle
        self.assets = list(settings.ingestion.assets)
        self.publish = publish or (lambda event, data: None)
        self.persist = persist
        self.clock = clock or (lambda: pd.Timestamp.now(tz="UTC"))
        self.log = log or PredictionLog(settings.paths.predictions_dir)
        self.families = bundle_families(bundle)
        self.keep = live_lookback(settings, self.families)
        self.grace = pd.Timedelta(seconds=settings.ingestion.close_grace_seconds)
        self.lock = threading.Lock()
        self.closed: dict[str, pd.DataFrame] = {}
        self.forming: dict[str, dict] = {}
        self.forecasts: deque[dict] = deque(maxlen=len(self.assets) * 5 * 1440)
        self.last_decision: pd.Timestamp | None = None
        self.last_error: str | None = None

    # ----------------------------------------------------------------- candles
    def warm_up(self) -> None:
        now = self.clock()
        for a in self.assets:
            df = self.store.read("1m", self.settings.symbol_for(a))
            df = df[df["timestamp"] >= now - self.keep - MINUTE].reset_index(drop=True)
            self.closed[a] = df
            logger.info("%s: %d stored candles in the live window", a, len(df))
        cutoff = now - pd.Timedelta(minutes=max(minutes_of(h) for h in self.bundle.models))
        with self.lock:
            self.forecasts.extend(self.log.recent(cutoff))

    def _is_closed(self, open_time: pd.Timestamp, now: pd.Timestamp) -> bool:
        return open_time + MINUTE + self.grace <= now

    def poll(self) -> None:
        """Fetch new candles for every asset; backfills gaps up to 1000 minutes per call."""
        now = self.clock()
        self.last_error = None
        for a in self.assets:
            have = self.closed.get(a)
            last = have["timestamp"].iloc[-1] if have is not None and len(have) else None
            since = (last + MINUTE) if last is not None else now.floor("min") - self.keep
            since = max(since, now.floor("min") - self.keep)
            try:
                df = self.source.fetch_ohlcv(self.settings.symbol_for(a), "1m",
                                             _sec(since) * 1000, 1000)
            except Exception as exc:          # network trouble: keep going, try next poll
                self.last_error = f"{a}: {exc}"
                logger.warning("poll failed for %s: %s", a, exc)
                continue
            if df.empty:
                continue
            done = df[df["timestamp"].map(lambda t: self._is_closed(t, now))]
            open_ = df[~df.index.isin(done.index)]
            with self.lock:
                if not done.empty:
                    merged = pd.concat([self.closed.get(a, done.iloc[:0]), done])
                    merged = merged.drop_duplicates("timestamp", keep="last")
                    merged = merged[merged["timestamp"] >= now - self.keep - MINUTE]
                    self.closed[a] = merged.sort_values("timestamp").reset_index(drop=True)
                if not open_.empty:
                    self.forming[a] = candle_event(a, open_.iloc[-1], closed=False)
            for _, row in done.tail(3).iterrows():
                self.publish("candle", candle_event(a, row, closed=True))
            if not open_.empty:
                self.publish("candle", self.forming[a])

    # --------------------------------------------------------------- forecasts
    def due(self) -> pd.Timestamp | None:
        """Latest decision time not yet predicted, once its candles are in (or overdue)."""
        now = self.clock()
        t = (now - self.grace).floor("min")
        if self.last_decision is not None and t <= self.last_decision:
            return None
        have = [a for a in self.assets if len(self.closed.get(a, ())) and
                self.closed[a]["timestamp"].iloc[-1] + MINUTE >= t]
        if len(have) == len(self.assets) or now >= t + self.grace + LATE_ASSET_WAIT:
            return t
        return None

    def predict(self, t: pd.Timestamp) -> list[dict]:
        with self.lock:
            candles = {a: df.copy() for a, df in self.closed.items() if len(df)}
        if not candles:
            return []
        panel = build_panel(candles, self.settings.features.benchmark_asset, end=t + MINUTE)
        if panel.index[-1] < t:
            return []
        feats = compute_features(panel, pd.DatetimeIndex([t], name="time"))
        feats = feats.set_index("asset")
        if self.families:
            feats = feats.join(live_family_features(panel, self.families, t))
        records = []
        for a in self.assets:
            if a not in feats.index:
                continue
            price = float(panel["close"].loc[t, a])
            rec = forecast_record(self.bundle, t, a, feats.loc[a], price)
            if rec is not None:
                records.append(rec)
        with self.lock:
            self.forecasts.extend(records)
            self.last_decision = t
        self.log.append(records)
        for r in records:
            self.publish("forecast", r)
        return records

    def step(self) -> list[dict]:
        self.poll()
        t = self.due()
        if t is None:
            return []
        started = time.perf_counter()
        records = self.predict(t)
        logger.info("forecasts for %s: %d assets in %.2fs", t, len(records),
                    time.perf_counter() - started)
        if self.persist is not None:
            try:
                self.persist()                 # save closed candles to the store
            except Exception as exc:           # storage trouble must not stop forecasting
                logger.warning("saving candles failed: %s", exc)
        return records

    def run(self, stop: threading.Event | None = None) -> None:
        stop = stop or threading.Event()
        period = self.settings.models.live_poll_seconds
        while not stop.is_set():
            started = time.monotonic()
            try:
                self.step()
            except Exception:
                logger.exception("live forecast step failed; retrying")
            stop.wait(max(0.0, period - (time.monotonic() - started)))

    # ---------------------------------------------------------------- snapshot
    def snapshot(self, asset: str, minutes: int = 360) -> dict:
        """What a freshly opened chart needs: recent candles, forecasts and model info."""
        with self.lock:
            df = self.closed.get(asset)
            df = df.copy() if df is not None else None
            forming = self.forming.get(asset)
            forecasts = [r for r in self.forecasts if r["asset"] == asset]
        if asset not in self.assets:
            raise KeyError(asset)
        if forecasts:                  # minute detail for 6h, hourly before (smaller payload)
            recent = forecasts[-1]["time"] - 6 * 3600
            forecasts = [r for r in forecasts if r["time"] >= recent or r["time"] % 3600 == 0]
        candles_1m, candles_1h = [], []
        if df is not None and len(df):
            recent = df[df["timestamp"] >= df["timestamp"].iloc[-1] - minutes * MINUTE]
            candles_1m = [candle_event(asset, r, True) for _, r in recent.iterrows()]
            hourly = (df.set_index("timestamp")
                      .resample("1h").agg({"open": "first", "high": "max", "low": "min",
                                           "close": "last"}).dropna().reset_index())
            candles_1h = [candle_event(asset, r, True) for _, r in hourly.iterrows()]
        sel = self.bundle.manifest.get("selection", {})
        return {
            "asset": asset, "assets": self.assets, "candles_1m": candles_1m,
            "candles_1h": candles_1h, "forming": forming, "forecasts": forecasts,
            "bundle": self.bundle.version,
            "horizons": [{"h": h, "minutes": minutes_of(h), "model": m.kind,
                          "skill": m.skill, **{k: sel.get(h, {}).get(k) for k in
                                               ("mean_fold_ic", "positive_folds", "ic_t")}}
                         for h, m in self.bundle.models.items()],
            "last_error": self.last_error,
        }
