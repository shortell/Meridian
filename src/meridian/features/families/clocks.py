"""Event clocks: deterministic schedules that move crypto flows (no new data needed).

* Perpetual-futures funding settles at 00:00, 08:00 and 16:00 UTC on major venues; hourly
  crypto volatility patterns have been conjectured to follow it (arXiv 2109.12142).
* US equity session (09:30-16:00 New York time, DST-aware; holidays ignored).
* CME Bitcoin futures: closed Friday 17:00 to Sunday 18:00 New York time, plus a daily
  17:00-18:00 break. The "CME gap" is the move since the last Friday close, in daily
  volatility units.
* Options expiry: Friday 08:00 UTC weekly; the last Friday of the month is the monthly
  expiry and of Mar/Jun/Sep/Dec the quarterly.
* Turn of the month.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from meridian.features.families import Family, register
from meridian.features.minute import MinutePanel, _broadcast, _clean, _roll, minutes_of

NY = "America/New_York"
FEATURES = {
    "funding_sin": "sin of the 8h funding cycle (00/08/16 UTC)",
    "funding_cos": "cos of the 8h funding cycle",
    "us_session": "1 during the US equity session (09:30-16:00 New York, weekdays)",
    "us_open_hour": "1 in the first hour of the US session",
    "cme_closed": "1 while CME Bitcoin futures are closed (weekend or daily break)",
    "cme_gap": "log(close / close at the last CME Friday close), in daily-vol units",
    "expiry_hours": "hours to the next Friday 08:00 UTC options expiry / 168",
    "monthly_expiry_next": "1 if the next Friday expiry is a monthly one",
    "quarterly_expiry_next": "1 if the next Friday expiry is a quarterly one",
    "turn_of_month": "1 on the last day or first two days of a month (UTC)",
}


def next_expiry(t: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The next Friday 08:00 UTC strictly after each time."""
    days = (4 - t.day_of_week) % 7
    cand = t.normalize() + pd.to_timedelta(days, unit="D") + pd.Timedelta(hours=8)
    return cand.where(cand > t, cand + pd.Timedelta(days=7))


def compute(p: MinutePanel) -> dict:
    t = p.index
    c = p["close"]
    utc_min = t.hour * 60 + t.minute
    phase = (utc_min % 480) / 480
    local = t.tz_convert(NY)
    m = local.hour * 60 + local.minute
    wd = local.day_of_week
    weekday = wd < 5
    us = weekday & (m >= 570) & (m < 960)
    closed = (wd == 5) | ((wd == 4) & (m >= 1020)) | ((wd == 6) & (m < 1080)) \
        | ((wd < 4) & (m >= 1020) & (m < 1080))
    nxt = next_expiry(t)
    monthly = (nxt + pd.Timedelta(days=7)).month != nxt.month
    quarterly = monthly & np.isin(nxt.month, (3, 6, 9, 12))
    dom = t.day
    last_day = (t + pd.Timedelta(days=1)).day == 1
    series = {
        "funding_sin": np.sin(2 * np.pi * phase), "funding_cos": np.cos(2 * np.pi * phase),
        "us_session": us, "us_open_hour": weekday & (m >= 570) & (m < 630),
        "cme_closed": closed,
        "expiry_hours": (nxt - t) / pd.Timedelta(hours=168),
        "monthly_expiry_next": monthly, "quarterly_expiry_next": quarterly,
        "turn_of_month": last_day | (dom <= 2),
    }
    out = {k: _broadcast(pd.Series(np.asarray(v, dtype="float64"), index=t), c)
           for k, v in series.items()}
    # CME gap: reference = last close at Friday 17:00 New York (decision time).
    fri_close = pd.Series((wd == 4) & (m == 1020), index=t)
    ref = c.ffill().where(_broadcast(fri_close, c).astype(bool)).ffill()
    vol = _roll(np.log(c).diff(), minutes_of("24h")).std() * np.sqrt(minutes_of("24h"))
    out["cme_gap"] = _clean(np.log(c / ref) / vol)
    return out


register(Family("clocks", 1, "funding, US session, CME gap, options expiry, month turn",
                FEATURES, compute, lookback="7d"))
