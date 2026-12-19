"""Stage 5: feature pruning and dimension-reduction bake-off.

Every variant is a transform fitted inside each walk-forward training window (never on
test rows), then judged by the same lab comparison as a feature family: daily IC versus
the uncompressed features, Newey-West t, folds better, placebo null.

Variants (``VARIANTS``):

* ``prune``   clustered permutation importance (López de Prado): features are grouped by
              |Spearman| > 0.5 (average-linkage clustering), and each cluster's columns
              are shuffled together on the last 15% of the training window (after a gap).
              Clusters whose shuffling does not lower the rank IC are dropped.
* ``pca``     7 principal components (linear, unsupervised; 80% of variance in M2).
* ``pls``     7 partial-least-squares components (linear, supervised by the target).
* ``kpca``    Nyström RBF kernel map (1,000 landmarks) then 10 principal components
              (nonlinear, unsupervised).
* ``umap``    UMAP to 8 dimensions, fitted on 50k rows of the *first* training window
              only (UMAP is too slow to refit per fold; this stays point-in-time for every
              fold) (nonlinear, unsupervised).
* ``mlp``     supervised bottleneck: a one-hidden-layer network (8 tanh units) trained
              to predict every horizon's vol-adjusted return at once; its hidden units are
              the features (Gu, Kelly & Xiu's autoencoder idea, shallow, no torch).

Each compressing variant runs as ``replace`` (embedding only) and ``augment``
(raw features + embedding). Inputs are median-imputed and standardized with
training-window statistics; linear and kernel maps are fitted on a 200k-row sample.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

logger = logging.getLogger(__name__)
FIT_ROWS = 200_000
SEED = 20261216


def _sample(frame: pd.DataFrame, n: int = FIT_ROWS) -> pd.DataFrame:
    return frame.sample(n, random_state=SEED) if len(frame) > n else frame


class _Prep:
    """Median imputation, 0.5/99.5% clipping and standardization, fit on training rows."""

    def fit(self, x: pd.DataFrame) -> _Prep:
        self.cols = list(x.columns)
        self.lo, self.hi = x.quantile(0.005), x.quantile(0.995)
        self.med = x.median()
        z = x.clip(self.lo, self.hi, axis=1).fillna(self.med)
        self.mu, self.sd = z.mean(), z.std().replace(0, 1.0)
        return self

    def __call__(self, x: pd.DataFrame) -> np.ndarray:
        z = x[self.cols].clip(self.lo, self.hi, axis=1).fillna(self.med)
        return ((z - self.mu) / self.sd).fillna(0.0).to_numpy(dtype="float32", copy=True)


class Embedding:
    """Base class: fit a map on a training sample; output ``emb_0..k`` (plus raw)."""

    def __init__(self, augment: bool):
        self.augment = augment

    def fit(self, train, feats, target, cutoff) -> Embedding:
        self.feats, self.target = list(feats), target
        fit = _sample(train)
        self.prep = _Prep().fit(fit[feats])
        self._fit(self.prep(fit[feats]), fit, cutoff)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for start in range(0, len(frame), 250_000):          # bounded memory
            chunk = frame.iloc[start:start + 250_000]
            parts.append(self._map(self.prep(chunk[self.feats])))
        z = np.vstack(parts) if parts else np.empty((0, 0))
        emb = pd.DataFrame(z, index=frame.index,
                           columns=[f"emb_{i}" for i in range(z.shape[1])])
        return pd.concat([frame[self.feats], emb], axis=1) if self.augment else emb

    def _fit(self, x, fit, cutoff):              # pragma: no cover - abstract
        raise NotImplementedError

    def _map(self, x):                           # pragma: no cover - abstract
        raise NotImplementedError


class PCAMap(Embedding):
    k = 7

    def _fit(self, x, fit, cutoff):
        from sklearn.decomposition import PCA
        self.model = PCA(min(self.k, x.shape[1]), random_state=SEED).fit(x)

    def _map(self, x):
        return self.model.transform(x)


class PLSMap(Embedding):
    k = 7

    def _fit(self, x, fit, cutoff):
        from sklearn.cross_decomposition import PLSRegression
        y = fit[self.target].clip(*fit[self.target].quantile([0.005, 0.995])).to_numpy()
        self.model = PLSRegression(min(self.k, x.shape[1]), scale=False).fit(x, y)

    def _map(self, x):
        return self.model.transform(x)


class KernelPCAMap(Embedding):
    k = 10

    def _fit(self, x, fit, cutoff):
        from sklearn.decomposition import PCA
        from sklearn.kernel_approximation import Nystroem
        self.nys = Nystroem(kernel="rbf", gamma=1.0 / x.shape[1], n_components=1000,
                            random_state=SEED).fit(x[:50_000])
        self.pca = PCA(self.k, random_state=SEED).fit(self.nys.transform(x[:50_000]))

    def _map(self, x):
        return self.pca.transform(self.nys.transform(x))


class UMAPMap(Embedding):
    """Fitted once, on the first training window it sees, then reused (see module doc)."""

    k = 8
    _cache: dict = {}

    def _fit(self, x, fit, cutoff):
        key = (tuple(self.feats), self.target.split("_")[2])
        if key not in UMAPMap._cache:
            import umap
            model = umap.UMAP(n_components=self.k, n_neighbors=30, min_dist=0.0,
                              random_state=SEED, low_memory=True).fit(x[:50_000])
            UMAPMap._cache[key] = (self.prep, model)
        self.prep, self.model = UMAPMap._cache[key]

    def _map(self, x):
        return self.model.transform(x)


class MLPMap(Embedding):
    """Hidden layer of a multi-horizon network: features shaped by all targets at once."""

    k = 8

    def _fit(self, x, fit, cutoff):
        from sklearn.neural_network import MLPRegressor
        targets = [c for c in fit.columns if c.startswith("fwd_ret_") and c.endswith("_voladj")]
        horizons = [pd.Timedelta(c.split("_")[2]) for c in targets]
        ok = (fit["time"] + max(horizons) <= cutoff).to_numpy(copy=True)   # purge all
        y = fit[targets].to_numpy(copy=True)
        ok &= np.isfinite(y).all(axis=1)
        y = np.clip(y[ok], -5, 5)
        self.model = MLPRegressor(hidden_layer_sizes=(self.k,), activation="tanh", alpha=1e-3,
                                  early_stopping=True, validation_fraction=0.15,
                                  max_iter=200, random_state=SEED).fit(x[ok], y)

    def _map(self, x):
        return np.tanh(x @ self.model.coefs_[0] + self.model.intercepts_[0])


class ClusterPrune:
    """Keep only the correlation clusters whose joint shuffling hurts validation IC."""

    def __init__(self, threshold: float = 0.5, valid_share: float = 0.15):
        self.threshold, self.valid_share = threshold, valid_share

    @staticmethod
    def clusters(x: pd.DataFrame, threshold: float) -> list[list[str]]:
        rho = x.rank().corr().abs().fillna(0.0).to_numpy(copy=True)
        np.fill_diagonal(rho, 1.0)
        dist = squareform(1 - rho, checks=False).clip(min=0)
        labels = fcluster(linkage(dist, "average"), 1 - threshold, criterion="distance")
        groups: dict[int, list[str]] = {}
        for c, lab in zip(x.columns, labels, strict=True):
            groups.setdefault(int(lab), []).append(c)
        return list(groups.values())

    def fit(self, train, feats, target, cutoff) -> ClusterPrune:
        from meridian.models.forecasters import LGBMForecaster
        from meridian.models.walkforward import rank_ic
        self.groups = self.clusters(_sample(train)[feats], self.threshold)
        times = train["time"]
        split = times.quantile(1 - self.valid_share)
        horizon = pd.Timedelta(target.split("_")[2])
        inner = train[times + horizon <= split]
        valid = train[times >= split]
        model = LGBMForecaster(gap=horizon, calibrate=False).fit(
            inner[feats], inner[target], times=inner["time"])
        real = valid[target].reset_index(drop=True)
        base = rank_ic(pd.Series(model.predict(valid[feats])), real)
        rng = np.random.default_rng(SEED)
        self.drops = {}
        for g in self.groups:
            shuffled = valid[feats].copy()
            perm = rng.permutation(len(valid))
            shuffled[g] = shuffled[g].to_numpy(copy=True)[perm]
            self.drops[tuple(g)] = base - rank_ic(pd.Series(model.predict(shuffled)), real)
        self.keep = [c for g, d in self.drops.items() if d > 0 for c in g] or list(feats)
        logger.info("prune: kept %d of %d features (%d of %d clusters)", len(self.keep),
                    len(feats), sum(d > 0 for d in self.drops.values()), len(self.groups))
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return frame[self.keep]


def _factory(cls, augment: bool) -> Callable[[], Embedding]:
    return lambda: cls(augment)


VARIANTS: dict[str, Callable[[], object]] = {"prune": ClusterPrune}
for _name, _cls in (("pca", PCAMap), ("pls", PLSMap), ("kpca", KernelPCAMap),
                    ("umap", UMAPMap), ("mlp", MLPMap)):
    VARIANTS[f"{_name}_replace"] = _factory(_cls, False)
    VARIANTS[f"{_name}_augment"] = _factory(_cls, True)


# ------------------------------------------------------------------------ runner
def run(settings, variants: list[str], families: list[str], panel: Callable,
        horizons: list[str] | None = None) -> dict:
    """Compare each variant with the uncompressed pool (base + ``families``)."""
    import json
    from datetime import UTC, datetime

    from meridian.features.minute import FEATURE_NAMES
    from meridian.models.dataset import load_dataset
    from meridian.research import lab

    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise KeyError(f"unknown variants {unknown}; known: {sorted(VARIANTS)}")
    hs = list(horizons or settings.research.horizons)
    all_h = sorted(set(hs) | set(settings.research.horizons), key=pd.Timedelta)
    df = load_dataset(settings, all_h)            # every target, for the MLP bottleneck
    feats = list(FEATURE_NAMES)
    for f in families:
        fr = lab.family_features(settings, lab.FAMILIES[f], panel)
        df = df.merge(fr, on=lab.KEYS, how="left", validate="one_to_one")
        feats += lab.FAMILIES[f].names
    cfg = settings.research
    out: dict = {}
    for h in hs:
        pool = lab.walk(df, h, settings, feats, "ret")
        for v in variants:
            cand = lab.walk(df, h, settings, feats, "ret", transform=VARIANTS[v])
            r = lab.compare_returns(pool.predictions, cand.predictions, h)
            out.setdefault(v, {})[h] = {"returns": r}
            logger.info("%s %s: IC %.4f -> %.4f (gain %+.4f, t %.2f, %d/%d folds)", v, h,
                        r["ic_base"], r["ic_cand"], r["ic_gain"], r["t"],
                        r["folds_better"], r["folds"])
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    root = lab.lab_dir(settings) / "compress" / f"{stamp}"
    root.mkdir(parents=True, exist_ok=True)
    verdicts = {}
    for v, rows in out.items():
        gains = [r["returns"]["ic_gain"] for r in rows.values()]
        better = [h for h, r in rows.items() if r["returns"]["t"] >= cfg.hurdle_t
                  and r["returns"]["folds_better"] >= cfg.min_better_folds]
        verdicts[v] = {"non_inferior": min(gains) >= -cfg.max_ic_loss, "better_on": better}
    (root / "result.json").write_text(json.dumps(
        {"pool": feats, "families": families, "rows": out, "verdicts": verdicts,
         "lab_version": lab.LAB_VERSION}, indent=2, default=float), encoding="utf-8")
    return {"rows": out, "verdicts": verdicts, "path": str(root)}
