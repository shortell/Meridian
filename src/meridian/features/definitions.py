"""Feature definitions.

Every feature is a wide DataFrame (rows = bar open time, columns = assets) whose value at
bar ``t`` uses only information available when that bar closes (``t + interval``).

Rules enforced here and by tests:

* **Point-in-time:** only backward-looking operations (``diff``, ``shift(+k)``, trailing
  ``rolling``/``ewm``). Nothing looks forward.
* **Scale-free:** no raw prices or raw volumes - only log returns, ratios and relative
  measures, so values are comparable across price regimes and assets.
* **Strict windows:** rolling windows require every bar to be present
  (``min_periods == window``); a missing or incomplete bar makes the feature NaN rather
  than being filled. (EMA/RSI skip missing bars instead - documented per feature.)

Feature windows are expressed as durations (``24h``, ``7d``) and converted to bar counts,
so the same definitions work on any decision interval that divides them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from meridian.features.bars import BarPanel
from meridian.features.index import MarketIndex
from meridian.ingestion.schema import parse_duration

Wide = pd.DataFrame


@dataclass(frozen=True)
class FeatureContext:
    panel: BarPanel
    intrabar: dict[str, Wide]      # n_returns, sum_r2, sum_r3, sum_r2_down (wide)
    index: MarketIndex
    expected_returns: int          # base returns in a complete bar (60 for 1h from 1m)
    benchmark: str = "BTC"

    def n(self, duration: str) -> int:
        """Number of bars in ``duration``; the duration must be a whole number of bars."""
        bars = parse_duration(duration) / self.panel.interval_td
        if bars < 1 or bars != int(bars):
            raise ValueError(f"{duration} is not a whole number of {self.panel.interval} bars")
        return int(bars)


@dataclass(frozen=True)
class FeatureDef:
    name: str
    group: str
    description: str


CATALOG: list[FeatureDef] = []


def _register(group: str, items: dict[str, str]) -> None:
    CATALOG.extend(FeatureDef(name, group, desc) for name, desc in items.items())


def _roll(df: Wide, n: int):
    return df.rolling(n, min_periods=n)


def _clean(df: Wide) -> Wide:
    return df.replace([np.inf, -np.inf], np.nan)


def _broadcast(series: pd.Series, like: Wide) -> Wide:
    return pd.DataFrame({c: series for c in like.columns}, index=like.index)


# ------------------------------------------------------------------------- momentum
_register("momentum", {
    "ret_1h": "log return over the last 1h",
    "ret_4h": "log return over the last 4h",
    "ret_24h": "log return over the last 24h",
    "ret_7d": "log return over the last 7 days",
    "sma_ratio_24h": "log(close / 24h simple moving average)",
    "sma_ratio_7d": "log(close / 7d simple moving average)",
    "ema_ratio_24h_7d": "log(24h EMA / 7d EMA) trend measure (EMA skips missing bars)",
    "rsi_14h": "14h Wilder RSI scaled to [0, 1] (skips missing bars)",
})


def momentum(ctx: FeatureContext) -> dict[str, Wide]:
    c = ctx.panel["close"]
    lc = np.log(c)
    out = {f"ret_{d}": lc - lc.shift(ctx.n(d)) for d in ("1h", "4h", "24h", "7d")}
    for d in ("24h", "7d"):
        out[f"sma_ratio_{d}"] = np.log(c / _roll(c, ctx.n(d)).mean())
    fast, slow = ctx.n("24h"), ctx.n("7d")
    ema_fast = c.ewm(span=fast, min_periods=fast, ignore_na=True).mean()
    ema_slow = c.ewm(span=slow, min_periods=slow, ignore_na=True).mean()
    out["ema_ratio_24h_7d"] = np.log(ema_fast / ema_slow).where(c.notna())
    n = ctx.n("14h")
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, min_periods=n, ignore_na=True).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, min_periods=n, ignore_na=True).mean()
    out["rsi_14h"] = (gain / (gain + loss)).where(c.notna())
    return out


# ------------------------------------------------------------------------ volatility
_register("volatility", {
    "vol_24h": "std of bar log returns over 24h",
    "vol_7d": "std of bar log returns over 7d",
    "vol_ratio_24h_7d": "log(vol_24h / vol_7d): volatility regime change",
    "rv_bar": "realized volatility of the bar from 1m returns",
    "rv_24h": "realized volatility over 24h from 1m returns",
    "downside_share_24h": "share of 24h realized variance from falling minutes (semivariance)",
    "realized_skew_24h": "realized skewness of 1m returns over 24h",
    "atr_24h_pct": "24h average true range divided by close",
    "range_bar": "log(high / low) of the bar",
})


def volatility(ctx: FeatureContext) -> dict[str, Wide]:
    p, ib = ctx.panel, ctx.intrabar
    c, h, lo = p["close"], p["high"], p["low"]
    r1 = np.log(c).diff()
    n24, n7d = ctx.n("24h"), ctx.n("7d")
    out = {"vol_24h": _roll(r1, n24).std(), "vol_7d": _roll(r1, n7d).std()}
    out["vol_ratio_24h_7d"] = np.log(out["vol_24h"] / out["vol_7d"])

    complete = ib["n_returns"] == ctx.expected_returns
    s2 = ib["sum_r2"].where(complete)
    s3 = ib["sum_r3"].where(complete)
    sdown = ib["sum_r2_down"].where(complete)
    nret = ib["n_returns"].where(complete)
    s2_24, s3_24 = _roll(s2, n24).sum(), _roll(s3, n24).sum()
    out["rv_bar"] = np.sqrt(s2)
    out["rv_24h"] = np.sqrt(s2_24)
    out["downside_share_24h"] = _roll(sdown, n24).sum() / s2_24
    out["realized_skew_24h"] = np.sqrt(_roll(nret, n24).sum()) * s3_24 / s2_24 ** 1.5

    prev = c.shift(1)
    true_range = np.maximum(np.maximum(h - lo, (h - prev).abs()), (lo - prev).abs())
    out["atr_24h_pct"] = _roll(true_range, n24).mean() / c
    out["range_bar"] = np.log(h / lo)
    return {k: _clean(v) for k, v in out.items()}


# ------------------------------------------------------------------- volume and flow
_register("volume", {
    "rel_volume_24h_7d": "log(mean USDT volume 24h / mean 7d)",
    "volume_z_7d": "z-score of log USDT volume vs the last 7d",
    "taker_imbalance_bar": "taker buy share of volume in the bar, scaled to [-1, 1]",
    "taker_imbalance_24h": "taker buy share of volume over 24h, scaled to [-1, 1]",
    "illiquidity_ratio_24h_7d": "log(Amihud illiquidity 24h / 7d); Amihud = |return| / USDT volume",
    "trade_size_ratio_24h_7d": "log(average trade size 24h / 7d)",
})


def volume(ctx: FeatureContext) -> dict[str, Wide]:
    p = ctx.panel
    qv = p["quote_volume"].where(p["quote_volume"] > 0)
    n24, n7d = ctx.n("24h"), ctx.n("7d")
    out = {"rel_volume_24h_7d": np.log(_roll(qv, n24).mean() / _roll(qv, n7d).mean())}
    lqv = np.log(qv)
    out["volume_z_7d"] = (lqv - _roll(lqv, n7d).mean()) / _roll(lqv, n7d).std()
    tbq = p["taker_buy_quote_volume"]
    out["taker_imbalance_bar"] = 2 * tbq / qv - 1
    out["taker_imbalance_24h"] = 2 * _roll(tbq, n24).sum() / _roll(qv, n24).sum() - 1
    amihud = np.log(p["close"]).diff().abs() / qv
    out["illiquidity_ratio_24h_7d"] = np.log(_roll(amihud, n24).mean() / _roll(amihud, n7d).mean())
    trades = p["trade_count"].where(p["trade_count"] > 0)
    size_24 = _roll(qv, n24).sum() / _roll(trades, n24).sum()
    size_7d = _roll(qv, n7d).sum() / _roll(trades, n7d).sum()
    out["trade_size_ratio_24h_7d"] = np.log(size_24 / size_7d)
    return {k: _clean(v) for k, v in out.items()}


# ------------------------------------------------------------------------ cross-asset
_register("cross_asset", {
    "ret_vs_btc_24h": "24h log return minus BTC's (0 for BTC itself)",
    "corr_btc_7d": "7d correlation of bar returns with BTC (1 for BTC)",
    "beta_btc_7d": "7d beta of bar returns to BTC (1 for BTC)",
    "ret_vs_index_24h": "24h log return minus the market index's",
    "corr_index_7d": "7d correlation of bar returns with the market index",
    "beta_index_7d": "7d beta of bar returns to the market index",
})


def cross_asset(ctx: FeatureContext) -> dict[str, Wide]:
    c = ctx.panel["close"]
    lc = np.log(c)
    r1 = lc.diff()
    n24, n7d = ctx.n("24h"), ctx.n("7d")
    ret24 = lc - lc.shift(n24)
    out: dict[str, Wide] = {}
    if ctx.benchmark in c.columns:
        b = r1[ctx.benchmark]
        out["ret_vs_btc_24h"] = ret24.sub(ret24[ctx.benchmark], axis=0)
        out["corr_btc_7d"] = _roll(r1, n7d).corr(b)
        out["beta_btc_7d"] = _roll(r1, n7d).cov(b).div(_roll(b, n7d).var(), axis=0)
    idx_level = np.log(ctx.index.level)
    idx_r = idx_level.diff()
    out["ret_vs_index_24h"] = ret24.sub(idx_level - idx_level.shift(n24), axis=0)
    out["corr_index_7d"] = _roll(r1, n7d).corr(idx_r)
    out["beta_index_7d"] = _roll(r1, n7d).cov(idx_r).div(_roll(idx_r, n7d).var(), axis=0)
    return {k: _clean(v) for k, v in out.items()}


# ------------------------------------------------------------------------- market
_register("market", {
    "index_ret_24h": "market index 24h log return (same for all assets)",
    "index_ret_7d": "market index 7d log return",
    "index_vol_24h": "market index 24h volatility of bar returns",
    "btc_index_weight": "BTC's current (drifting) weight in the market index",
    "breadth_24h": "share of assets with a positive 24h return",
    "dispersion_24h": "cross-sectional std of assets' 24h returns",
})


def market(ctx: FeatureContext) -> dict[str, Wide]:
    c = ctx.panel["close"]
    lc = np.log(c)
    n24, n7d = ctx.n("24h"), ctx.n("7d")
    idx = np.log(ctx.index.level)
    ret24 = lc - lc.shift(n24)
    series = {
        "index_ret_24h": idx - idx.shift(n24),
        "index_ret_7d": idx - idx.shift(n7d),
        "index_vol_24h": idx.diff().rolling(n24, min_periods=n24).std(),
        "btc_index_weight": (ctx.index.weights[ctx.benchmark]
                             if ctx.benchmark in ctx.index.weights else
                             pd.Series(np.nan, index=c.index)),
        "breadth_24h": (ret24 > 0).astype("float64").where(ret24.notna()).mean(axis=1),
        "dispersion_24h": ret24.std(axis=1),
    }
    return {k: _broadcast(v, c) for k, v in series.items()}


# ----------------------------------------------------------------------- calendar
_register("calendar", {
    "hour_sin": "sin of hour-of-day at decision time (UTC)",
    "hour_cos": "cos of hour-of-day at decision time (UTC)",
    "dow_sin": "sin of day-of-week at decision time (UTC)",
    "dow_cos": "cos of day-of-week at decision time (UTC)",
    "is_weekend": "1 if the decision time falls on Saturday or Sunday (UTC)",
})


def calendar(ctx: FeatureContext) -> dict[str, Wide]:
    c = ctx.panel["close"]
    t = c.index + ctx.panel.interval_td          # decision time = bar close
    hour = t.hour + t.minute / 60
    dow = t.day_of_week + hour / 24
    series = {
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dow / 7), "dow_cos": np.cos(2 * np.pi * dow / 7),
        "is_weekend": (t.day_of_week >= 5).astype("float64"),
    }
    return {k: _broadcast(pd.Series(np.asarray(v), index=c.index), c) for k, v in series.items()}


GROUPS: dict[str, Callable[[FeatureContext], dict[str, Wide]]] = {
    "momentum": momentum,
    "volatility": volatility,
    "volume": volume,
    "cross_asset": cross_asset,
    "market": market,
    "calendar": calendar,
}
FEATURE_NAMES: list[str] = [f.name for f in CATALOG]


def compute_all(ctx: FeatureContext) -> dict[str, Wide]:
    out: dict[str, Wide] = {}
    for fn in GROUPS.values():
        out.update(fn(ctx))
    missing = set(FEATURE_NAMES) - set(out)
    if missing and ctx.benchmark in ctx.panel.assets:
        raise RuntimeError(f"features not computed: {sorted(missing)}")
    return {name: out[name] for name in FEATURE_NAMES if name in out}
