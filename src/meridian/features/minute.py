"""Minute-resolution features and targets for the multi-horizon forecast models.

This is separate from the hourly feature set (``definitions.py``) that the trading
strategies use, and leaves it unchanged.

Conventions:

* Rows are indexed by **decision time** ``t`` = the close of the latest completed 1m candle
  (candle open time + 1 minute). A feature at ``t`` uses candles that closed at or before
  ``t`` only; an in-progress candle never enters.
* Missing minutes stay missing (NaN), never filled. Short windows (up to 60 minutes) need
  every minute; longer windows tolerate up to ``1 - LONG_WINDOW_COVERAGE`` missing, so one
  exchange outage does not blank a 7-day feature for a week.
* Scale-free only: log returns, ratios, shares, correlations. No raw prices or volumes.
* Targets look forward only, from the close at ``t``:

  - ``fwd_ret_{h}``         log(close[t + h] / close[t]);
  - ``fwd_ret_{h}_voladj``  fwd_ret / (vol_24h(t) x sqrt(h in minutes)): a z-score whose
    scale is comparable across horizons and volatility regimes;
  - ``fwd_rv_{h}_ratio``    log(realized volatility over (t, t+h] / (vol_24h(t) x sqrt(h))):
    the volatility target (is the next period calmer or wilder than recently?).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd

from meridian.ingestion.schema import parse_duration

Wide = pd.DataFrame
MINUTE = pd.Timedelta(minutes=1)
LONG_WINDOW_COVERAGE = 0.95
STRICT_UP_TO = 60                     # windows of at most this many minutes are strict

FIELDS = ("close", "high", "low", "quote_volume", "taker_buy_quote_volume", "trade_count")


@dataclass(frozen=True)
class MinutePanel:
    """Wide 1m data on a complete minute grid (index = decision time, columns = assets)."""

    fields: dict[str, Wide]
    benchmark: str = "BTC"

    def __getitem__(self, name: str) -> Wide:
        return self.fields[name]

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.fields["close"].index

    @property
    def assets(self) -> list[str]:
        return list(self.fields["close"].columns)


def minutes_of(duration: str) -> int:
    m = parse_duration(duration) / MINUTE
    if m < 1 or m != int(m):
        raise ValueError(f"{duration} is not a whole number of minutes")
    return int(m)


def build_panel(one_minute: Mapping[str, pd.DataFrame], benchmark: str = "BTC",
                end: pd.Timestamp | None = None) -> MinutePanel:
    """Stack per-asset 1m candles (``timestamp`` = open time) onto a full minute grid.

    ``end`` (exclusive, on decision time) drops candles that close at or after it.
    """
    frames = {}
    for asset, df in one_minute.items():
        d = df.set_index(pd.DatetimeIndex(df["timestamp"]) + MINUTE)
        frames[asset] = d
    start = min(f.index.min() for f in frames.values())
    stop = max(f.index.max() for f in frames.values())
    if end is not None:
        stop = min(stop, end - MINUTE)
    grid = pd.date_range(start, stop, freq="1min", name="time")
    fields = {name: pd.DataFrame({a: f[name].reindex(grid) for a, f in frames.items()},
                                 index=grid).astype("float64")
              for name in FIELDS}
    return MinutePanel(fields, benchmark)


def _roll(df: Wide | pd.Series, n: int):
    need = n if n <= STRICT_UP_TO else ceil(LONG_WINDOW_COVERAGE * n)
    return df.rolling(n, min_periods=need)


def _clean(df: Wide) -> Wide:
    return df.replace([np.inf, -np.inf], np.nan)


def _broadcast(series: pd.Series, like: Wide) -> Wide:
    return pd.DataFrame({c: series for c in like.columns}, index=like.index)


@dataclass(frozen=True)
class FeatureDef:
    name: str
    group: str
    description: str


CATALOG: list[FeatureDef] = []


def _register(group: str, items: dict[str, str]) -> None:
    CATALOG.extend(FeatureDef(n, group, d) for n, d in items.items())


RETURN_WINDOWS = ("1m", "5m", "15m", "1h", "4h", "24h", "3d", "7d")
VOL_WINDOWS = ("15m", "1h", "4h", "24h", "7d")

# ------------------------------------------------------------------ momentum
_register("momentum", {
    **{f"ret_{w}": f"log return over the last {w}" for w in RETURN_WINDOWS},
    "sma_ratio_1h": "log(close / 1h simple moving average)",
    "sma_ratio_24h": "log(close / 24h simple moving average)",
    "sma_ratio_7d": "log(close / 7d simple moving average)",
})


def momentum(p: MinutePanel) -> dict[str, Wide]:
    c = p["close"]
    lc = np.log(c)
    out = {f"ret_{w}": lc - lc.shift(minutes_of(w)) for w in RETURN_WINDOWS}
    for w in ("1h", "24h", "7d"):
        out[f"sma_ratio_{w}"] = np.log(c / _roll(c, minutes_of(w)).mean())
    return out


# ---------------------------------------------------------------- volatility
_register("volatility", {
    **{f"vol_{w}": f"std of 1m log returns over {w}" for w in VOL_WINDOWS},
    "vol_ratio_1h_24h": "log(vol_1h / vol_24h): short-term volatility burst",
    "vol_ratio_24h_7d": "log(vol_24h / vol_7d): volatility regime change",
    "downside_share_24h": "share of 24h realized variance from falling minutes",
    "skew_24h": "skewness of 1m returns over 24h",
    "range_1h": "log(highest high / lowest low) over 1h, divided by vol_24h x sqrt(60)",
})


def volatility(p: MinutePanel) -> dict[str, Wide]:
    r1 = np.log(p["close"]).diff()
    out = {f"vol_{w}": _roll(r1, minutes_of(w)).std() for w in VOL_WINDOWS}
    out["vol_ratio_1h_24h"] = np.log(out["vol_1h"] / out["vol_24h"])
    out["vol_ratio_24h_7d"] = np.log(out["vol_24h"] / out["vol_7d"])
    n24 = minutes_of("24h")
    r2 = r1 ** 2
    out["downside_share_24h"] = (_roll(r2.where(r1 < 0, 0.0).where(r1.notna()), n24).sum()
                                 / _roll(r2, n24).sum())
    out["skew_24h"] = _roll(r1, n24).skew()
    hi = _roll(p["high"], 60).max()
    lo = _roll(p["low"], 60).min()
    out["range_1h"] = np.log(hi / lo) / (out["vol_24h"] * np.sqrt(60))
    return {k: _clean(v) for k, v in out.items()}


# -------------------------------------------------------------- volume, flow
_register("volume", {
    "rel_volume_15m_24h": "log(mean USDT volume 15m / 24h)",
    "rel_volume_1h_24h": "log(mean USDT volume 1h / 24h)",
    "rel_volume_24h_7d": "log(mean USDT volume 24h / 7d)",
    "taker_imbalance_5m": "taker-buy share of volume over 5m, scaled to [-1, 1]",
    "taker_imbalance_1h": "taker-buy share of volume over 1h, scaled to [-1, 1]",
    "taker_imbalance_24h": "taker-buy share of volume over 24h, scaled to [-1, 1]",
    "illiquidity_ratio_1h_24h": "log(mean |1m return| per USDT traded, 1h / 24h)",
    "trade_size_ratio_1h_24h": "log(average trade size 1h / 24h)",
})


def volume(p: MinutePanel) -> dict[str, Wide]:
    qv = p["quote_volume"].where(p["quote_volume"] > 0)
    tbq = p["taker_buy_quote_volume"].where(qv.notna())
    n = {w: minutes_of(w) for w in ("5m", "15m", "1h", "24h", "7d")}
    mean = {w: _roll(qv, n[w]).mean() for w in ("15m", "1h", "24h", "7d")}
    out = {
        "rel_volume_15m_24h": np.log(mean["15m"] / mean["24h"]),
        "rel_volume_1h_24h": np.log(mean["1h"] / mean["24h"]),
        "rel_volume_24h_7d": np.log(mean["24h"] / mean["7d"]),
    }
    for w in ("5m", "1h", "24h"):
        out[f"taker_imbalance_{w}"] = 2 * _roll(tbq, n[w]).sum() / _roll(qv, n[w]).sum() - 1
    amihud = np.log(p["close"]).diff().abs() / qv
    out["illiquidity_ratio_1h_24h"] = np.log(_roll(amihud, n["1h"]).mean()
                                             / _roll(amihud, n["24h"]).mean())
    trades = p["trade_count"].where(p["trade_count"] > 0)
    size = {w: _roll(qv, n[w]).sum() / _roll(trades, n[w]).sum() for w in ("1h", "24h")}
    out["trade_size_ratio_1h_24h"] = np.log(size["1h"] / size["24h"])
    return {k: _clean(v) for k, v in out.items()}


# ------------------------------------------------------- cross-asset, market
_register("cross_asset", {
    "ret_vs_btc_1h": "1h log return minus BTC's (0 for BTC)",
    "ret_vs_btc_24h": "24h log return minus BTC's (0 for BTC)",
    "corr_btc_24h": "24h correlation of 1m returns with BTC (1 for BTC)",
    "beta_btc_24h": "24h beta of 1m returns to BTC (1 for BTC)",
    "ret_vs_mkt_1h": "1h log return minus the equal-weight market's",
    "ret_vs_mkt_24h": "24h log return minus the equal-weight market's",
})
_register("market", {
    "mkt_ret_1h": "equal-weight market 1h log return (mean of the assets')",
    "mkt_ret_24h": "equal-weight market 24h log return",
    "mkt_vol_24h": "std of the equal-weight market's 1m returns over 24h",
    "breadth_1h": "share of assets up over 1h",
    "breadth_24h": "share of assets up over 24h",
    "dispersion_24h": "cross-sectional std of 24h returns",
})


def cross_asset(p: MinutePanel) -> dict[str, Wide]:
    lc = np.log(p["close"])
    r1 = lc.diff()
    n24 = minutes_of("24h")
    ret = {w: lc - lc.shift(minutes_of(w)) for w in ("1h", "24h")}
    out: dict[str, Wide] = {}
    if p.benchmark in lc.columns:
        b = r1[p.benchmark]
        for w in ("1h", "24h"):
            out[f"ret_vs_btc_{w}"] = ret[w].sub(ret[w][p.benchmark], axis=0)
        out["corr_btc_24h"] = _roll(r1, n24).corr(b)
        out["beta_btc_24h"] = _roll(r1, n24).cov(b).div(_roll(b, n24).var(), axis=0)
    # Market = mean of the assets' 1m log returns (needs every asset's return that minute).
    mkt_r1 = r1.mean(axis=1).where(r1.notna().all(axis=1))
    mkt = {w: _roll(mkt_r1, minutes_of(w)).sum() for w in ("1h", "24h")}
    for w in ("1h", "24h"):
        out[f"ret_vs_mkt_{w}"] = ret[w].sub(mkt[w], axis=0)
    series = {
        "mkt_ret_1h": mkt["1h"], "mkt_ret_24h": mkt["24h"],
        "mkt_vol_24h": _roll(mkt_r1, n24).std(),
        "breadth_1h": (ret["1h"] > 0).astype("float64").where(ret["1h"].notna()).mean(axis=1),
        "breadth_24h": (ret["24h"] > 0).astype("float64").where(ret["24h"].notna()).mean(axis=1),
        "dispersion_24h": ret["24h"].std(axis=1),
    }
    out.update({k: _broadcast(v, lc) for k, v in series.items()})
    return {k: _clean(v) for k, v in out.items()}


# ------------------------------------------------------------------ calendar
_register("calendar", {
    "tod_sin": "sin of time of day (UTC)", "tod_cos": "cos of time of day (UTC)",
    "dow_sin": "sin of day of week (UTC)", "dow_cos": "cos of day of week (UTC)",
    "is_weekend": "1 on Saturday or Sunday (UTC)",
})


def calendar(p: MinutePanel) -> dict[str, Wide]:
    t = p.index
    day = (t.hour * 60 + t.minute) / 1440
    week = (t.day_of_week + day) / 7
    series = {"tod_sin": np.sin(2 * np.pi * day), "tod_cos": np.cos(2 * np.pi * day),
              "dow_sin": np.sin(2 * np.pi * week), "dow_cos": np.cos(2 * np.pi * week),
              "is_weekend": (t.day_of_week >= 5).astype("float64")}
    c = p["close"]
    return {k: _broadcast(pd.Series(np.asarray(v), index=t), c) for k, v in series.items()}


GROUPS: dict[str, Callable[[MinutePanel], dict[str, Wide]]] = {
    "momentum": momentum, "volatility": volatility, "volume": volume,
    "cross_asset": cross_asset, "calendar": calendar,
}
FEATURE_NAMES: list[str] = [f.name for f in CATALOG]


def _long(wides: Mapping[str, Wide], names: Sequence[str]) -> pd.DataFrame:
    """Wide frames (same index and columns) -> long [time, asset, *names] in float32."""
    first = wides[names[0]]
    assets = list(first.columns)
    cols = {"time": first.index.repeat(len(assets)),
            "asset": np.tile(np.asarray(assets, dtype=object), len(first.index))}
    for name in names:
        cols[name] = wides[name][assets].to_numpy(dtype="float32").reshape(-1)
    return pd.DataFrame(cols)


def compute_features(panel: MinutePanel, times: pd.DatetimeIndex | None = None
                     ) -> pd.DataFrame:
    """Every minute feature at ``times`` (default: every minute), long format."""
    wides: dict[str, Wide] = {}
    for fn in GROUPS.values():
        produced = fn(panel)
        if times is not None:
            produced = {k: v.reindex(times) for k, v in produced.items()}
        wides.update(produced)
    return _long(wides, [n for n in FEATURE_NAMES if n in wides])


def target_names(horizons: Sequence[str]) -> list[str]:
    return [n for h in horizons
            for n in (f"fwd_ret_{h}", f"fwd_ret_{h}_voladj", f"fwd_rv_{h}_ratio")]


def compute_targets(panel: MinutePanel, horizons: Sequence[str],
                    times: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Forward-looking targets at ``times``. They use data after ``t``: never features."""
    lc = np.log(panel["close"])
    r1 = lc.diff()
    vol24 = _roll(r1, minutes_of("24h")).std()
    r2_cum = (r1 ** 2).fillna(0.0).cumsum()
    seen = r1.notna().astype("float64").cumsum()
    wides: dict[str, Wide] = {}
    for h in horizons:
        n = minutes_of(h)
        fwd = lc.shift(-n) - lc
        scale = vol24 * np.sqrt(n)
        # Realized variance over (t, t+h]; require at least 95% of those minutes present.
        var = r2_cum.shift(-n) - r2_cum
        count = seen.shift(-n) - seen
        rv = np.sqrt(var.where(count >= ceil(LONG_WINDOW_COVERAGE * n)) * n / count)
        wides[f"fwd_ret_{h}"] = fwd
        wides[f"fwd_ret_{h}_voladj"] = _clean(fwd / scale)
        wides[f"fwd_rv_{h}_ratio"] = _clean(np.log(rv / scale))
    if times is not None:
        wides = {k: v.reindex(times) for k, v in wides.items()}
    return _long(wides, target_names(horizons))


def horizon_of(target: str) -> pd.Timedelta:
    """``fwd_ret_15m_voladj`` -> 15 minutes."""
    return parse_duration(target.split("_")[2])
