"""Feature diagnostics: coverage, correlation structure, PCA and predictive strength (IC).

Runs on the research period only, unless explicitly asked to include the hold-out.
IC = Spearman rank correlation between a feature and a future return, pooled across
assets and time. Overlapping horizons and correlated assets inflate apparent
significance, so a rough noise threshold based on an effective sample size is reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from meridian.features.definitions import CATALOG
from meridian.features.targets import horizon_timedelta


@dataclass(frozen=True)
class FeatureReport:
    coverage: pd.DataFrame        # feature -> non-NaN share
    correlated_pairs: pd.DataFrame
    pca_explained: pd.Series
    ic: pd.DataFrame              # feature x target
    ic_by_year: pd.DataFrame      # feature x year (primary target)
    noise_threshold: float
    rows: int
    time_range: tuple[pd.Timestamp, pd.Timestamp]


def build_report(table: pd.DataFrame, feature_cols: list[str], target_cols: list[str],
                 primary_target: str, corr_threshold: float = 0.7) -> FeatureReport:
    x = table[feature_cols]
    ranks = x.rank()
    corr = ranks.corr()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
    pairs = upper[upper.abs() >= corr_threshold].rename("spearman").reset_index()
    pairs.columns = ["feature_a", "feature_b", "spearman"]
    pairs = pairs.reindex(pairs["spearman"].abs().sort_values(ascending=False).index)

    complete = ranks.dropna()
    z = (complete - complete.mean()) / complete.std().replace(0, np.nan)
    z = z.dropna(axis=1)
    eig = np.sort(np.linalg.eigvalsh(np.corrcoef(z.T.values)))[::-1]
    pca = pd.Series(eig / eig.sum(), index=[f"PC{i + 1}" for i in range(len(eig))])

    def ic_for(frame: pd.DataFrame, target: str) -> pd.Series:
        y = frame[target].rank()
        return frame[feature_cols].rank().corrwith(y)

    ic = pd.DataFrame({t: ic_for(table, t) for t in target_cols})
    years = table["time"].dt.year
    ic_year = pd.DataFrame({y: ic_for(table[years == y], primary_target)
                            for y in sorted(years.unique())})
    horizon_bars = max(1, int(horizon_timedelta(primary_target) / pd.Timedelta(hours=1)))
    n = int(table[primary_target].notna().sum())
    n_assets = max(1, table["asset"].nunique())
    # Rough effective sample: overlapping horizons and strongly co-moving assets.
    n_eff = max(1, n // horizon_bars // max(1, n_assets // 2))
    coverage = x.notna().mean().rename("non_nan_share").to_frame()
    return FeatureReport(coverage=coverage, correlated_pairs=pairs.reset_index(drop=True),
                         pca_explained=pca, ic=ic, ic_by_year=ic_year,
                         noise_threshold=2 / np.sqrt(n_eff), rows=len(table),
                         time_range=(table["time"].min(), table["time"].max()))


def format_report(rep: FeatureReport, primary_target: str) -> str:
    groups = {f.name: f.group for f in CATALOG}
    start, end = rep.time_range
    lines = [
        f"Rows: {rep.rows:,}   period: {start:%Y-%m-%d} -> {end:%Y-%m-%d}",
        "",
        "Correlated feature pairs (|Spearman| >= 0.7):",
        rep.correlated_pairs.round(3).to_string(index=False) if len(rep.correlated_pairs)
        else "  none",
        "",
        "PCA on rank-transformed features: " + ", ".join(
            f"{k}={v:.0%}" for k, v in rep.pca_explained.head(5).items()),
    ]
    cum = rep.pca_explained.cumsum()
    lines.append("  components for 80% / 90% / 95% of variance: " + " / ".join(
        str(int((cum < t).sum() + 1)) for t in (0.8, 0.9, 0.95)))
    ic = rep.ic.copy()
    yearly = rep.ic_by_year
    ic["group"] = [groups.get(f, "") for f in ic.index]
    ic["same_sign_every_year"] = np.sign(yearly).nunique(axis=1).eq(1) & yearly.notna().all(axis=1)
    ic = ic.reindex(ic[primary_target].abs().sort_values(ascending=False).index)
    lines += [
        "",
        f"Information coefficient (Spearman with future return), sorted by |IC| vs "
        f"{primary_target}:",
        ic.round(4).to_string(),
        "",
        f"Rough noise level: |IC| below ~{rep.noise_threshold:.3f} is indistinguishable "
        "from zero (overlapping horizons, co-moving assets).",
        "",
        "Coverage (share of rows with a value), lowest first:",
        rep.coverage.sort_values("non_nan_share").head(8).round(4).to_string(),
    ]
    return "\n".join(lines)
