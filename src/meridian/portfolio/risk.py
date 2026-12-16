"""Point-in-time risk estimates used by the portfolio manager's exposure overlay.

Portfolio volatility uses a one-factor model built from stored features only:

* each asset's annualized volatility = ``vol_feature`` (std of 1h log returns) x sqrt(8760);
* the correlation of assets i and j = rho_i x rho_j, where rho is each asset's correlation
  with BTC (``corr_feature``; 1 for BTC itself).

The one-factor correlation slightly understates how closely altcoins move together, so the
estimate is a little low; the target is chosen with that in mind (see docs/review-log.md).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HOURS_PER_YEAR = 24 * 365


def portfolio_volatility(weights: pd.Series, features: pd.DataFrame, vol_feature: str,
                         corr_feature: str) -> float | None:
    """Annualized volatility of ``weights`` (fractions of equity; the rest is cash).

    Returns None if a held asset is missing either feature, so callers can fall back.
    """
    w = weights[weights > 0].astype("float64")
    if w.empty:
        return 0.0
    if not set(w.index) <= set(features.index):
        return None
    f = features.loc[w.index, [vol_feature, corr_feature]].astype("float64")
    if not np.isfinite(f.to_numpy()).all():
        return None
    sigma = f[vol_feature].to_numpy() * np.sqrt(HOURS_PER_YEAR)
    rho = f[corr_feature].clip(-1.0, 1.0).to_numpy()
    corr = np.outer(rho, rho)
    np.fill_diagonal(corr, 1.0)
    cov = np.outer(sigma, sigma) * corr
    x = w.to_numpy()
    return float(np.sqrt(max(x @ cov @ x, 0.0)))


def drawdown_scale(drawdown: float, start: float, end: float, floor: float) -> float:
    """1 up to ``start``, falling linearly to ``floor`` at ``end``, ``floor`` beyond."""
    if drawdown <= start:
        return 1.0
    if drawdown >= end or end <= start:
        return floor
    return 1.0 - (1.0 - floor) * (drawdown - start) / (end - start)
