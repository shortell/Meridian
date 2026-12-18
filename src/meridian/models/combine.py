"""Dynamic model averaging (Raftery, Kárný & Ettler 2010) of return forecasts.

Instead of picking one model per horizon from walk-forward results, weight the models
(always including "zero", the no-forecast model) by how well each has predicted
*recently*: weights are proportional to exp(discounted sum of Gaussian log predictive
scores), with a forgetting factor per day. Mixing with "zero" is Bayesian shrinkage:
if every model's live skill fades, the combined forecast falls back towards no change.

Only outcomes that are already known count: a forecast made at ``t`` for horizon ``h``
is scored on the day its target matures (``t + h``), and affects weights from the next
day on. No future information reaches the weights.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logsumexp


def dma_weights(times: pd.Series, preds: pd.DataFrame, target: pd.Series,
                horizon: pd.Timedelta, forget: float = 0.97, var_forget: float = 0.99,
                day_weight: float = 20.0) -> pd.DataFrame:
    """Per-day model weights, from forecasts whose targets matured on earlier days.

    ``preds``: one column per model (z-scored forecasts); ``target``: realized z-score.
    Each day's mean log score counts as ``day_weight`` observations: rows within a day
    share overlapping targets and the same market moves, so they are far from
    independent, and summing them would let one day swing the weights completely.
    ``forget`` discounts old days (0.97/day = a half-life of about 23 days).
    Returns weights indexed by UTC day (one column per model, rows sum to 1).
    """
    models = list(preds.columns)
    ok = target.notna() & preds.notna().all(axis=1)
    mature = (times[ok] + horizon).dt.floor("D")
    err = preds[ok].sub(target[ok], axis=0) ** 2
    daily_sse = err.groupby(mature.to_numpy()).sum()
    daily_n = err.groupby(mature.to_numpy()).count()
    days = pd.date_range(times.min().floor("D"), times.max().floor("D") + pd.Timedelta(days=1),
                         freq="D", tz=times.dt.tz)
    daily_sse = daily_sse.reindex(days, fill_value=0.0)
    daily_n = daily_n.reindex(days, fill_value=0)
    score = np.zeros(len(models))
    sse = np.zeros(len(models))
    cnt = np.zeros(len(models))
    out = np.empty((len(days), len(models)))
    for i, _ in enumerate(days):
        out[i] = np.exp(score - logsumexp(score))      # weights before seeing day i
        s, n = daily_sse.iloc[i].to_numpy(), daily_n.iloc[i].to_numpy()
        if n.sum() > 0:
            var = (sse + s) / np.maximum(cnt + n, 1)     # each model's error variance
            loglik = -0.5 * (n * np.log(2 * np.pi * var) + s / var)
            score = forget * score + day_weight * loglik / np.maximum(n, 1)
        sse, cnt = var_forget * (sse + s), var_forget * (cnt + n)
    return pd.DataFrame(out, index=days, columns=models)


def dma_forecast(times: pd.Series, preds: pd.DataFrame, weights: pd.DataFrame) -> np.ndarray:
    w = weights.reindex(times.dt.floor("D").to_numpy()).to_numpy()
    return (preds.to_numpy() * w).sum(axis=1)
