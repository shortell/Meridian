"""Dynamic model averaging and adaptive conformal bands."""

import numpy as np
import pandas as pd

from meridian.models.combine import dma_forecast, dma_weights
from meridian.models.conformal import TARGET, aci_multipliers, coverage_report

H = pd.Timedelta(hours=1)


def frame(days=120, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.Series(pd.date_range("2024-01-01", periods=days * 24, freq="1h", tz="UTC"))
    signal = rng.normal(size=len(t))
    z = 0.3 * signal + rng.normal(size=len(t))
    return t, signal, z


def test_dma_prefers_the_model_that_works_and_follows_a_change():
    t, signal, z = frame()
    half = len(t) // 2
    good = np.r_[0.3 * signal[:half], np.random.default_rng(1).normal(size=len(t) - half)]
    preds = pd.DataFrame({"zero": 0.0, "model": good})
    w = dma_weights(t, preds, pd.Series(z), H)
    assert w.iloc[50]["model"] > 0.8                  # skilful in the first half...
    assert w.iloc[-5]["zero"] > 0.8                   # ...then pure noise: back to zero
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    f = dma_forecast(t, preds, w)
    assert f.shape == (len(t),)


def test_dma_weights_use_only_matured_outcomes():
    t, signal, z = frame(days=60)
    preds = pd.DataFrame({"zero": 0.0, "model": 0.3 * signal})
    w = dma_weights(t, preds, pd.Series(z), H)
    later = pd.Series(z).copy()
    later[t >= pd.Timestamp("2024-02-01", tz="UTC")] *= -5      # rewrite the future
    w2 = dma_weights(t, preds, later, H)
    day = pd.Timestamp("2024-02-01", tz="UTC")
    pd.testing.assert_frame_equal(w.loc[:day], w2.loc[:day])


def test_adaptive_band_restores_coverage_after_a_volatility_shift():
    rng = np.random.default_rng(2)
    t = pd.Series(pd.date_range("2024-01-01", periods=20000, freq="15min", tz="UTC"))
    scale = np.r_[np.full(10000, 1.0), np.full(10000, 2.0)]   # sigma model misses the shift
    scores = pd.Series(np.abs(rng.normal(size=20000) * scale))
    k = aci_multipliers(t, scores, H)
    fixed = coverage_report(t, scores, 1.0)
    late = slice(12000, None)
    adaptive = coverage_report(t[late], scores[late], k[late])
    assert abs(adaptive["coverage"] - TARGET) < 0.03
    assert abs(coverage_report(t[late], scores[late], 1.0)["coverage"] - TARGET) > 0.2
    assert fixed["coverage"] < TARGET
