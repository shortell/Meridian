"""S&P-style market index for the trading universe.

Methodology (mirrors S&P index mechanics, with liquidity instead of float-adjusted cap):

* **Constituents:** every asset with a known price and at least ``min_lookback_days`` of
  volume history at the rebalance instant.
* **Weights:** proportional to trailing ``lookback_days`` USDT volume, measured strictly
  *before* the rebalance instant (point-in-time). ``weighting: equal`` gives equal weights.
* **Cap:** no asset above ``max_weight``. Excess weight is redistributed pro rata among
  uncapped assets, repeatedly, until no asset exceeds the cap.
* **Rebalancing:** at the start of each calendar period (quarterly by default, 00:00 UTC
  on 1 Jan/Apr/Jul/Oct). The first rebalance is the first period start with enough history.
* **Divisor:** holdings ``q_i = w_i / P_i`` are fixed at each rebalance, and the divisor is
  reset so the index level is continuous: ``level = sum(q_i * P_i,t) / divisor``.

Weights then drift with prices until the next rebalance, exactly like a cap-weighted index
between share-count updates. The level is NaN for any bar where a constituent's price is
missing (no forward filling). Rebalance prices use the last known price at or before the
rebalance instant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from meridian.config import MarketIndexConfig
from meridian.features.bars import BarPanel

_EPS = 1e-12


@dataclass(frozen=True)
class MarketIndex:
    level: pd.Series            # index level at each bar's close (indexed by bar open)
    weights: pd.DataFrame       # effective (drifting) weights at each bar's close
    target_weights: pd.DataFrame  # weights set at each rebalance instant
    divisor: pd.Series          # divisor in force for each bar

    @property
    def log_return(self) -> pd.Series:
        return np.log(self.level).diff()

    @property
    def rebalances(self) -> pd.DatetimeIndex:
        return self.target_weights.index


def cap_weights(raw: pd.Series, cap: float) -> pd.Series:
    """Normalise ``raw`` to sum to 1 with no element above ``cap`` (pro rata redistribution).

    Falls back to equal weights if the cap is infeasible (``cap * n < 1``) or ``raw`` has no
    positive mass.
    """
    raw = raw.astype("float64").clip(lower=0).fillna(0)
    n = len(raw)
    if n == 0:
        return raw
    if raw.sum() <= 0 or cap * n < 1 - _EPS:
        return pd.Series(1.0 / n, index=raw.index)
    w = raw / raw.sum()
    capped = pd.Series(False, index=raw.index)
    for _ in range(n):
        over = w > cap + _EPS
        if not over.any():
            break
        capped |= over
        free = ~capped
        w[capped] = cap
        remaining = 1.0 - cap * capped.sum()
        free_mass = raw[free].sum()
        w[free] = (raw[free] / free_mass * remaining) if free_mass > 0 else remaining / free.sum()
    return w


def rebalance_dates(
    first_bar: pd.Timestamp, last_close: pd.Timestamp, months: int, min_history: pd.Timedelta
) -> pd.DatetimeIndex:
    """Calendar period starts (UTC midnight) with at least ``min_history`` of data before them."""
    start = (first_bar + min_history).tz_convert("UTC")
    first_month = pd.Timestamp(year=start.year, month=start.month, day=1, tz="UTC")
    candidates = pd.date_range(first_month, last_close.tz_convert(first_month.tz), freq="MS")
    dates = [d for d in candidates if (d.month - 1) % months == 0 and d >= start]
    return pd.DatetimeIndex(dates).as_unit("ms")


def compute_market_index(panel: BarPanel, cfg: MarketIndexConfig) -> MarketIndex:
    close = panel["close"]
    volume = panel["quote_volume"]
    step = panel.interval_td
    bars = close.index
    lookback = pd.Timedelta(days=cfg.lookback_days)
    min_history = pd.Timedelta(days=cfg.min_lookback_days)

    level = pd.Series(np.nan, index=bars, name="level")
    divisor = pd.Series(np.nan, index=bars, name="divisor")
    weights = pd.DataFrame(np.nan, index=bars, columns=close.columns)
    targets: dict[pd.Timestamp, pd.Series] = {}

    dates = rebalance_dates(bars[0], bars[-1] + step, cfg.rebalance_months, min_history)
    known_price = close.ffill()  # last known price, used ONLY to set rebalance holdings
    prev_holdings: pd.Series | None = None
    prev_divisor = 1.0

    for i, r in enumerate(dates):
        # Bars that have closed strictly by the rebalance instant r.
        closed = bars + step <= r
        if not closed.any():
            continue
        last_bar = bars[closed][-1]
        price_r = known_price.loc[last_bar]
        window = closed & (bars >= r - lookback)
        history = volume.loc[window].notna().sum() * step
        eligible = price_r.notna() & (history >= min_history)
        if not eligible.any():
            continue
        if cfg.weighting == "equal":
            raw = pd.Series(1.0, index=close.columns[eligible])
        else:
            raw = volume.loc[window, eligible].sum()
        w = cap_weights(raw, cfg.max_weight).reindex(close.columns).fillna(0.0)
        targets[r] = w

        # Level just before rebalancing (continuity anchor).
        if prev_holdings is None:
            level_before = cfg.base_level
        else:
            level_before = float((prev_holdings * price_r).sum() / prev_divisor)
        holdings = (w / price_r).where(w > 0, 0.0)          # q_i, market value = 1 at r
        new_divisor = 1.0 / level_before                    # level_r = 1 / divisor

        seg_end = dates[i + 1] if i + 1 < len(dates) else bars[-1] + step + step
        seg = (bars + step > r) & (bars + step <= seg_end)
        seg_close = close.loc[seg, w.index[w > 0]]
        values = seg_close * holdings[w > 0]
        mv = values.sum(axis=1, min_count=1)
        mv[seg_close.isna().any(axis=1)] = np.nan            # missing constituent -> NaN
        level.loc[seg] = mv / new_divisor
        divisor.loc[seg] = new_divisor
        weights.loc[seg, :] = 0.0
        weights.loc[seg, w.index[w > 0]] = values.div(mv, axis=0)
        prev_holdings, prev_divisor = holdings, new_divisor

    target_weights = pd.DataFrame(targets).T.reindex(columns=close.columns)
    target_weights.index = pd.DatetimeIndex(target_weights.index, name="rebalance")
    return MarketIndex(level=level, weights=weights, target_weights=target_weights,
                       divisor=divisor)
