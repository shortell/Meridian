"""Bayesian and regime families, computed hourly and held until the next hour.

* ``bocpd``        Bayesian online changepoint detection (Adams & MacKay 2007) on hourly
                   returns: how long the current regime has lasted, and the chance that
                   it changed in the last few hours. Causal by construction; no fitting.
* ``hmm``          3-state Gaussian hidden Markov model on (market return, market
                   volatility); *filtered* (forward-only) state probabilities.
* ``jumpmodel``    statistical jump model (Nystrup, Kolm & Lindström): k-means with a
                   penalty for switching, so regimes are persistent; online state and margin.
* ``wasserstein``  Wasserstein k-means regimes (Horvath, Issa & Muguruza 2021). In one
                   dimension the 2-Wasserstein distance between distributions is the L2
                   distance between their quantile functions, so k-means on quantile
                   vectors of the last 24h of 1m market returns is exactly Wasserstein
                   k-means. Features: distance to each regime centroid.
* ``kalman``       Kalman-filtered time-varying beta of each coin to the market, and the
                   standardized surprise of its latest hourly move.

Fitted models (hmm, jumpmodel, wasserstein) are fitted once, on hours before
``FIT_END`` (the first walk-forward test period), so every test fold sees parameters
learned from its past only. If the panel has under 30 days before ``FIT_END`` (tests,
short live windows), the first 30 days are used instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp

from meridian.features.families import Family, register
from meridian.features.minute import MinutePanel, _broadcast, _roll, minutes_of

FIT_END = pd.Timestamp("2022-01-01", tz="UTC")
MIN_FIT = pd.Timedelta(days=30)
HOLD = 59                                  # an hourly value is used for the next 59 minutes


# ------------------------------------------------------------------ hourly data
def hourly(p: MinutePanel) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Hourly log returns per asset, the equal-weight market's, and its 24h 1m volatility,
    at decision times on the hour."""
    lc = np.log(p["close"])
    r1 = lc.diff()
    mkt_r1 = r1.mean(axis=1).where(r1.notna().all(axis=1))
    on_hour = p.index[p.index.minute == 0]
    ret = (lc - lc.shift(60)).reindex(on_hour)
    mkt = _roll(mkt_r1, 60).sum().reindex(on_hour)
    mkt_vol = _roll(mkt_r1, minutes_of("24h")).std().reindex(on_hour)
    return ret, mkt, mkt_vol


def standardize(x, halflife: int = 168):
    """Divide by an EWMA volatility of *previous* hours (point-in-time)."""
    vol = np.sqrt((x ** 2).ewm(halflife=halflife, min_periods=24).mean().shift(1))
    return x / vol


def fit_mask(index: pd.DatetimeIndex) -> np.ndarray:
    end = FIT_END if (FIT_END - index[0]) >= MIN_FIT else index[0] + MIN_FIT
    return np.asarray(index < end)


def to_minutes(frame, p: MinutePanel) -> pd.DataFrame:
    out = frame.reindex(p.index).ffill(limit=HOLD)
    if isinstance(out, pd.Series):
        out = _broadcast(out, p["close"])
    return out


def state_features(x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hourly regime inputs: market return z-score and log market volatility, standardized
    with the fit window's mean and std. Returns (X, valid rows, fit rows)."""
    raw = x.to_numpy(dtype="float64")
    valid = np.isfinite(raw).all(axis=1)
    fit = fit_mask(x.index) & valid
    mean, std = raw[fit].mean(axis=0), raw[fit].std(axis=0)
    return (raw - mean) / np.where(std > 0, std, 1.0), valid, fit


def market_inputs(p: MinutePanel) -> pd.DataFrame:
    _, mkt, mkt_vol = hourly(p)
    return pd.DataFrame({"ret": standardize(mkt), "logvol": np.log(mkt_vol)})


# ------------------------------------------------------------------------ BOCPD
def bocpd(x: np.ndarray, hazard: float = 1 / 168, max_run: int = 1000,
          recent: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Run-length posterior for a Gaussian with unknown mean and variance (Normal-Gamma
    prior: mean 0, unit scale; inputs should be standardized). Returns, per step, the
    expected run length and P(run length < ``recent``). Missing inputs are skipped."""
    n = len(x)
    exp_run = np.full(n, np.nan)
    p_recent = np.full(n, np.nan)
    logp = np.zeros(1)
    mu, kappa, alpha, beta = np.zeros(1), np.ones(1), np.ones(1), np.ones(1)
    lh, l1h = np.log(hazard), np.log1p(-hazard)
    for t in range(n):
        xt = x[t]
        if not np.isfinite(xt):
            continue
        nu = 2 * alpha
        scale2 = beta * (kappa + 1) / (alpha * kappa)
        logpred = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * scale2)
                   - (nu + 1) / 2 * np.log1p((xt - mu) ** 2 / (nu * scale2)))
        joint = logp + logpred
        logp = np.concatenate([[logsumexp(joint) + lh], joint + l1h])
        new_mu = (kappa * mu + xt) / (kappa + 1)
        new_beta = beta + kappa * (xt - mu) ** 2 / (2 * (kappa + 1))
        mu = np.concatenate([[0.0], new_mu])
        beta = np.concatenate([[1.0], new_beta])
        kappa = np.concatenate([[1.0], kappa + 1])
        alpha = np.concatenate([[1.0], alpha + 0.5])
        if len(logp) > max_run:                  # merge the oldest run lengths
            logp = np.concatenate([logp[:max_run - 1], [logsumexp(logp[max_run - 1:])]])
            mu, beta, kappa, alpha = (a[:max_run] for a in (mu, beta, kappa, alpha))
        logp -= logsumexp(logp)
        prob = np.exp(logp)
        exp_run[t] = prob @ np.arange(len(prob))
        p_recent[t] = prob[:recent].sum()
    return exp_run, p_recent


def bocpd_compute(p: MinutePanel) -> dict:
    ret, mkt, _ = hourly(p)
    out = {}
    series = {"mkt": standardize(mkt)}
    zs = standardize(ret)
    run_cols, rec_cols = {}, {}
    for a in zs.columns:
        er, pr = bocpd(zs[a].to_numpy())
        run_cols[a], rec_cols[a] = np.log1p(er), pr
    er, pr = bocpd(series["mkt"].to_numpy())
    idx = zs.index
    out["bocpd_run"] = to_minutes(pd.DataFrame(run_cols, index=idx), p)
    out["bocpd_recent"] = to_minutes(pd.DataFrame(rec_cols, index=idx), p)
    out["bocpd_mkt_run"] = to_minutes(pd.Series(np.log1p(er), index=idx), p)
    out["bocpd_mkt_recent"] = to_minutes(pd.Series(pr, index=idx), p)
    return out


# -------------------------------------------------------------------------- HMM
def fit_hmm(X: np.ndarray, k: int = 3, iters: int = 60):
    """Baum-Welch for a Gaussian HMM with diagonal covariances. Returns
    (start, transition, means, variances), states sorted by volatility (last column)."""
    n = len(X)
    order = np.argsort(X[:, -1])
    means = np.stack([X[order[int((i + 0.5) * n / k)]] for i in range(k)])
    var = np.tile(X.var(axis=0), (k, 1))
    trans = np.full((k, k), 0.02 / (k - 1)) + np.eye(k) * (0.98 - 0.02 / (k - 1))
    start = np.full(k, 1 / k)
    for _ in range(iters):
        logb = _log_emission(X, means, var)
        loga, logbeta = _forward(logb, start, trans), _backward(logb, trans)
        gamma = loga + logbeta
        gamma = np.exp(gamma - logsumexp(gamma, axis=1, keepdims=True))
        xi = (loga[:-1, :, None] + np.log(trans)[None] + (logb[1:] + logbeta[1:])[:, None, :])
        xi = np.exp(xi - logsumexp(xi, axis=(1, 2), keepdims=True)).sum(axis=0)
        trans = xi / xi.sum(axis=1, keepdims=True)
        start = gamma[0] + 1e-6
        start /= start.sum()
        w = gamma.sum(axis=0)
        means = (gamma.T @ X) / w[:, None]
        var = (gamma.T @ X ** 2) / w[:, None] - means ** 2 + 1e-4
    s = np.argsort(means[:, -1])
    return start[s], trans[np.ix_(s, s)], means[s], var[s]


def _log_emission(X, means, var):
    return -0.5 * (np.log(2 * np.pi * var)[None] + (X[:, None, :] - means[None]) ** 2
                   / var[None]).sum(axis=2)


def _forward(logb, start, trans):
    n, k = logb.shape
    la = np.empty((n, k))
    la[0] = np.log(start) + logb[0]
    lt = np.log(trans)
    for t in range(1, n):
        la[t] = logsumexp(la[t - 1][:, None] + lt, axis=0) + logb[t]
    return la


def _backward(logb, trans):
    n, k = logb.shape
    lb = np.zeros((n, k))
    lt = np.log(trans)
    for t in range(n - 2, -1, -1):
        lb[t] = logsumexp(lt + (logb[t + 1] + lb[t + 1])[None], axis=1)
    return lb


def hmm_filter(X: np.ndarray, valid: np.ndarray, model) -> np.ndarray:
    """Filtered state probabilities P(state_t | data up to t); invalid hours carry the
    prediction forward (no observation)."""
    start, trans, means, var = model
    k = len(start)
    out = np.full((len(X), k), np.nan)
    belief = start.copy()
    for t in range(len(X)):
        belief = belief @ trans
        if valid[t]:
            lik = np.exp(_log_emission(X[t:t + 1], means, var)[0])
            post = belief * lik
            belief = post / post.sum() if post.sum() > 0 else belief
            out[t] = belief
    return out


def hmm_compute(p: MinutePanel) -> dict:
    x = market_inputs(p)
    X, valid, fit = state_features(x)
    model = fit_hmm(X[fit])
    prob = hmm_filter(np.nan_to_num(X), valid, model)
    idx = x.index
    return {"hmm_p_calm": to_minutes(pd.Series(prob[:, 0], index=idx), p),
            "hmm_p_wild": to_minutes(pd.Series(prob[:, 2], index=idx), p),
            "hmm_entropy": to_minutes(pd.Series(
                -(prob * np.log(np.clip(prob, 1e-12, 1))).sum(axis=1) / np.log(3),
                index=idx).where(valid), p)}


# ------------------------------------------------------------------- jump model
def fit_jump(X: np.ndarray, k: int = 3, penalty: float = 8.0, iters: int = 20):
    """Statistical jump model: alternate (1) the state path minimizing squared distance to
    the centroids plus ``penalty`` per switch (dynamic programming) and (2) centroids =
    means of their states. Centroids sorted by the volatility input (last column)."""
    n = len(X)
    order = np.argsort(X[:, -1])
    cent = np.stack([X[order[int((i + 0.5) * n / k)]] for i in range(k)])
    for _ in range(iters):
        cost = ((X[:, None, :] - cent[None]) ** 2).sum(axis=2)
        acc = cost[0].copy()
        back = np.zeros((n, k), dtype=int)
        for t in range(1, n):
            stay = acc
            jump = acc.min() + penalty
            back[t] = np.where(stay <= jump, np.arange(k), acc.argmin())
            acc = np.minimum(stay, jump) + cost[t]
        states = np.empty(n, dtype=int)
        states[-1] = acc.argmin()
        for t in range(n - 1, 0, -1):
            states[t - 1] = back[t, states[t]]
        new = np.stack([X[states == j].mean(axis=0) if (states == j).any() else cent[j]
                        for j in range(k)])
        if np.allclose(new, cent):
            break
        cent = new
    return cent[np.argsort(cent[:, -1])], penalty


def jump_filter(X: np.ndarray, valid: np.ndarray, model) -> tuple[np.ndarray, np.ndarray]:
    """Online state: keep the current state unless another centroid is closer by more
    than the switching penalty. Returns (state, margin to the best alternative)."""
    cent, penalty = model
    state = np.full(len(X), np.nan)
    margin = np.full(len(X), np.nan)
    cur = None
    for t in range(len(X)):
        if not valid[t]:
            continue
        d = ((cent - X[t]) ** 2).sum(axis=1)
        if cur is None or d.min() + penalty < d[cur]:
            cur = int(d.argmin())
        state[t] = cur
        others = np.delete(d, cur)
        margin[t] = others.min() - d[cur]
    return state, margin


def jump_compute(p: MinutePanel) -> dict:
    x = market_inputs(p)
    X, valid, fit = state_features(x)
    model = fit_jump(X[fit])
    state, margin = jump_filter(X, valid, model)
    idx = x.index
    return {"jump_state": to_minutes(pd.Series(state, index=idx), p),
            "jump_margin": to_minutes(pd.Series(margin, index=idx), p)}


# ------------------------------------------------------------------ Wasserstein
QUANTILES = np.array([0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
                      0.95, 0.975, 0.99])


def window_quantiles(r1: pd.Series, at: pd.DatetimeIndex, n: int, chunk: int = 2000
                     ) -> np.ndarray:
    """Quantiles of the last ``n`` minute returns at each time in ``at`` (95% coverage)."""
    values = r1.to_numpy(dtype="float64")
    pos = r1.index.get_indexer(at)
    out = np.full((len(at), len(QUANTILES)), np.nan)
    ok = pos >= n - 1
    rows = np.flatnonzero(ok)
    for s in range(0, len(rows), chunk):
        sel = rows[s:s + chunk]
        idx = pos[sel][:, None] - np.arange(n)[None, ::-1]
        win = values[idx]
        enough = np.isfinite(win).sum(axis=1) >= 0.95 * n
        q = np.nanquantile(win[enough], QUANTILES, axis=1).T if enough.any() else None
        if q is not None:
            out[sel[enough]] = q
    return out


def kmeans(X: np.ndarray, k: int, iters: int = 100, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cent = X[rng.choice(len(X), 1)]
    for _ in range(k - 1):                       # k-means++ seeding
        d = ((X[:, None] - cent[None]) ** 2).sum(axis=2).min(axis=1)
        cent = np.vstack([cent, X[rng.choice(len(X), p=d / d.sum())]])
    for _ in range(iters):
        lab = ((X[:, None] - cent[None]) ** 2).sum(axis=2).argmin(axis=1)
        new = np.stack([X[lab == j].mean(axis=0) if (lab == j).any() else cent[j]
                        for j in range(k)])
        if np.allclose(new, cent):
            break
        cent = new
    return cent


def wasserstein_compute(p: MinutePanel, k: int = 4) -> dict:
    lc = np.log(p["close"])
    r1 = lc.diff()
    mkt_r1 = r1.mean(axis=1).where(r1.notna().all(axis=1))
    on_hour = p.index[p.index.minute == 0]
    q = window_quantiles(mkt_r1, on_hour, minutes_of("24h"))
    valid = np.isfinite(q).all(axis=1)
    fit = fit_mask(on_hour) & valid
    cent = kmeans(q[fit], k)
    cent = cent[np.argsort(cent[:, -1] - cent[:, 0])]          # calm -> wild (spread)
    scale = np.sqrt((q[fit] ** 2).mean())
    dist = np.sqrt(((q[:, None, :] - cent[None]) ** 2).mean(axis=2)) / scale
    return {f"wass_dist_{j}": to_minutes(pd.Series(dist[:, j], index=on_hour), p)
            for j in range(k)}


# ----------------------------------------------------------------------- Kalman
def kalman_beta(y: np.ndarray, x: np.ndarray, q: float = 1e-3, r: float = 1.0
                ) -> tuple[np.ndarray, np.ndarray]:
    """Random-walk beta: y_t = beta_t x_t + e_t. Returns the filtered beta after each
    observation and the standardized innovation (surprise) of that observation."""
    beta, var = 1.0, 1.0
    out_b = np.full(len(y), np.nan)
    out_z = np.full(len(y), np.nan)
    for t in range(len(y)):
        var += q
        if not (np.isfinite(y[t]) and np.isfinite(x[t])):
            continue
        s = x[t] ** 2 * var + r
        innov = y[t] - beta * x[t]
        gain = var * x[t] / s
        beta += gain * innov
        var *= 1 - gain * x[t]
        out_b[t], out_z[t] = beta, innov / np.sqrt(s)
    return out_b, out_z


def kalman_compute(p: MinutePanel) -> dict:
    ret, mkt, _ = hourly(p)
    zm = standardize(mkt).to_numpy()
    zs = standardize(ret)
    betas, surprises = {}, {}
    for a in zs.columns:
        betas[a], surprises[a] = kalman_beta(zs[a].to_numpy(), zm)
    idx = zs.index
    return {"kalman_beta": to_minutes(pd.DataFrame(betas, index=idx), p),
            "kalman_surprise": to_minutes(pd.DataFrame(surprises, index=idx), p)}


register(Family("bocpd", 2, "Bayesian online changepoints: regime age, recent change",
                {"bocpd_run": "log(1 + expected hours since this coin's last changepoint)",
                 "bocpd_recent": "P(this coin's regime changed in the last 6 hours)",
                 "bocpd_mkt_run": "log(1 + expected hours since the market's last change)",
                 "bocpd_mkt_recent": "P(the market's regime changed in the last 6 hours)"},
                bocpd_compute, lookback="90d"))
register(Family("hmm", 2, "3-state Gaussian HMM on market return and volatility (filtered)",
                {"hmm_p_calm": "filtered probability of the calm state",
                 "hmm_p_wild": "filtered probability of the high-volatility state",
                 "hmm_entropy": "uncertainty about the state (0-1)"},
                hmm_compute, lookback="30d"))
register(Family("jumpmodel", 2, "statistical jump model regimes (persistent k-means)",
                {"jump_state": "regime 0 (calm) .. 2 (wild), switching penalized",
                 "jump_margin": "how much closer the current regime is than the next best"},
                jump_compute, lookback="30d"))
register(Family("wasserstein", 2, "Wasserstein k-means regimes of 24h return distributions",
                {f"wass_dist_{j}": f"W2 distance of the last 24h to regime {j} (0 calm .. 3 wild)"
                 for j in range(4)}, wasserstein_compute, lookback="24h"))
register(Family("kalman", 2, "Kalman time-varying market beta and surprise",
                {"kalman_beta": "filtered beta of this coin's hourly return to the market",
                 "kalman_surprise": "standardized innovation of the latest hourly move"},
                kalman_compute, lookback="30d"))
