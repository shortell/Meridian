"""Path signatures, level 2: the Lévy area of two-dimensional paths.

For a path (X, Y) over a window [s, t], the signed Lévy area

    A = 1/2 * sum_i [(X[i-1] - X[s]) dY[i] - (Y[i-1] - Y[s]) dX[i]]

is positive when X tends to move *before* Y in the same direction, negative when Y
leads. It is the level-2 antisymmetric signature term (Lyons; Gyurkó et al. 2013 on
financial streams) and is computed for every window in O(n) from cumulative sums.

Paths use standardized increments, so areas are scale-free and comparable:
* price vs order flow: X = 1m return / vol_24h, Y = signed taker flow / its 24h std;
* BTC vs this coin: X = BTC's standardized return, Y = this coin's (0 for BTC itself).
Areas are divided by the window length in minutes.
"""

from __future__ import annotations

from math import ceil

import numpy as np
import pandas as pd

from meridian.features.families import Family, register
from meridian.features.minute import (
    LONG_WINDOW_COVERAGE,
    STRICT_UP_TO,
    MinutePanel,
    _broadcast,
    _clean,
    _roll,
    minutes_of,
)

FEATURES = {
    "levy_price_flow_1h": "Lévy area of (price, order flow) over 1h: + = price leads flow",
    "levy_price_flow_24h": "Lévy area of (price, order flow) over 24h",
    "levy_btc_1h": "Lévy area of (BTC, this coin) over 1h: + = BTC leads",
    "levy_btc_4h": "Lévy area of (BTC, this coin) over 4h",
}


def levy_area(dx: pd.DataFrame, dy: pd.DataFrame, n: int) -> pd.DataFrame:
    """Lévy area over trailing windows of ``n`` increments, divided by ``n``."""
    valid = dx.notna() & dy.notna()
    dx0, dy0 = dx.where(valid, 0.0), dy.where(valid, 0.0)
    x, y = dx0.cumsum(), dy0.cumsum()
    inc = x.shift(1, fill_value=0.0) * dy0 - y.shift(1, fill_value=0.0) * dx0
    s = inc.cumsum()
    xs, ys = x.shift(n), y.shift(n)
    area = 0.5 * ((s - s.shift(n)) - xs * (y - ys) + ys * (x - xs))
    need = n if n <= STRICT_UP_TO else ceil(LONG_WINDOW_COVERAGE * n)
    count = valid.astype("float64").rolling(n, min_periods=1).sum()
    return (area / n).where(count >= need)


def compute(p: MinutePanel) -> dict:
    lc = np.log(p["close"])
    r1 = lc.diff()
    n24 = minutes_of("24h")
    dx = r1 / _roll(r1, n24).std()
    qv = p["quote_volume"].where(p["quote_volume"] > 0)
    flow = (2 * p["taker_buy_quote_volume"] - qv) / _roll(qv, n24).mean()
    dy = flow / _roll(flow, n24).std()
    out = {f"levy_price_flow_{w}": levy_area(dx, dy, minutes_of(w)) for w in ("1h", "24h")}
    if p.benchmark in dx.columns:
        b = _broadcast(dx[p.benchmark], dx)
        for w in ("1h", "4h"):
            out[f"levy_btc_{w}"] = levy_area(b, dx, minutes_of(w))
    else:
        out.update({f"levy_btc_{w}": dx * np.nan for w in ("1h", "4h")})
    return {k: _clean(v) for k, v in out.items()}


register(Family("signature", 1, "level-2 path signatures: who leads whom", FEATURES,
                compute, lookback="48h"))
