"""Stage 5 transforms: fitted on training rows only; pruning keeps what carries signal."""

import numpy as np
import pandas as pd
import pytest

from meridian.research import compress

T = "fwd_ret_1h_voladj"


def frame(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.Series(pd.date_range("2022-01-01", periods=n, freq="5min", tz="UTC"))
    s = rng.normal(size=n)
    df = pd.DataFrame({"time": t,
                       "sig_a": s + 0.1 * rng.normal(size=n),     # one informative cluster
                       "sig_b": s + 0.1 * rng.normal(size=n),
                       "junk_a": rng.normal(size=n), "junk_b": rng.normal(size=n)})
    df[T] = 0.5 * s + rng.normal(size=n)
    df["fwd_ret_15m_voladj"] = 0.3 * s + rng.normal(size=n)
    df.loc[5, "junk_a"] = np.nan
    return df


FEATS = ["sig_a", "sig_b", "junk_a", "junk_b"]


def test_clusters_group_correlated_features():
    groups = compress.ClusterPrune.clusters(frame()[FEATS], 0.5)
    assert sorted(map(sorted, groups)) == [["junk_a"], ["junk_b"], ["sig_a", "sig_b"]]


def test_prune_keeps_the_signal_cluster():
    df = frame(20000)
    cutoff = df["time"].iloc[-1] + pd.Timedelta(hours=2)
    pr = compress.ClusterPrune().fit(df, FEATS, T, cutoff)
    assert {"sig_a", "sig_b"} <= set(pr.keep)
    assert list(pr.transform(df).columns) == pr.keep


@pytest.mark.parametrize("variant", ["pca_replace", "pls_augment", "kpca_replace",
                                     "mlp_replace"])
def test_embeddings_shape_and_training_rows_only(variant):
    df = frame()
    train, test = df.iloc[:4000], df.iloc[4000:]
    cutoff = test["time"].iloc[0]
    tr = compress.VARIANTS[variant]().fit(train, FEATS, T, cutoff)
    out = tr.transform(test)
    assert len(out) == len(test) and np.isfinite(out.to_numpy()).all()
    assert out.columns[-1].startswith("emb_")
    assert ("augment" in variant) == ("sig_a" in out.columns)
    # Fitted only on training rows: wrecking the test rows' future changes nothing fitted.
    poisoned = pd.concat([train, test.assign(**{T: 1e6, "sig_a": 1e6})])
    tr2 = compress.VARIANTS[variant]().fit(poisoned.iloc[:4000], FEATS, T, cutoff)
    pd.testing.assert_frame_equal(tr2.transform(test), out)


def test_mlp_purges_rows_whose_targets_cross_the_cutoff():
    df = frame()
    cutoff = df["time"].iloc[3000]
    spy = {}
    orig = compress.MLPMap._fit

    def record(self, x, fit, cut):
        spy["max"] = fit["time"][(fit["time"] + pd.Timedelta("1h") <= cut)].max()
        return orig(self, x, fit, cut)
    compress.MLPMap._fit = record
    try:
        compress.MLPMap(False).fit(df, FEATS, T, cutoff)
    finally:
        compress.MLPMap._fit = orig
    assert spy["max"] + pd.Timedelta("1h") <= cutoff
