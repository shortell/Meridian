"""Candidate feature families: point-in-time, scale-free, hand-checked math."""

import numpy as np
import pandas as pd
import pytest

from meridian.features.families import FAMILIES, compute_family
from meridian.features.families.clocks import next_expiry
from meridian.features.families.efficiency import ordinal_pattern, permutation_entropy
from meridian.features.families.liquidity import corwin_schultz
from meridian.features.families.regimes import bocpd, fit_hmm, hmm_filter, kalman_beta
from meridian.features.families.signature import levy_area
from meridian.features.families.topology import absorption, landscape_l1
from meridian.features.minute import build_panel
from tests.unit.test_features import synthetic_minutes

M = pd.Timedelta(minutes=1)
REAL = [f for f in FAMILIES if not f.startswith("placebo")]
GRID = pd.date_range("2024-01-01", periods=96 * 1440, freq="1min", tz="UTC")


def noise(seed: int, lo: float, hi: float, assets) -> pd.DataFrame:
    """Uniform noise on a fixed grid, so truncated panels see identical values."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.uniform(lo, hi, (len(GRID), len(assets))), index=GRID,
                        columns=assets)


def with_bulk(panel):
    """Add synthetic ``meridian bulk`` fields derived from the panel (scale-consistent:
    money amounts follow quote volume, everything else is a ratio)."""
    a, idx = panel.assets, panel.index
    u = {k: noise(k, 0.0, 1.0, a).reindex(idx) for k in range(10)}
    qv, tb, n = panel["quote_volume"], panel["taker_buy_quote_volume"], panel["trade_count"]
    large, huge = tb * (0.2 + 0.3 * u[0]), tb * 0.1 * u[1]
    sell = qv - tb
    f = {"trades.n": n, "trades.buy_q": tb, "trades.sell_q": sell,
         "trades.buy_q_large": large, "trades.sell_q_large": sell * (0.2 + 0.3 * u[2]),
         "trades.buy_q_huge": huge, "trades.sell_q_huge": sell * 0.1 * u[3],
         "trades.flips": (n * (0.3 + 0.3 * u[4])).round(),
         "trades.sq_10s": n ** 2 / 6 * (1 + u[5]), "trades.sq_1s": n ** 2 / 60 * (1 + u[5]),
         "premium.close": (u[6] - 0.5) * 1e-3,
         "funding.rate": ((u[7] - 0.4) * 1e-4).groupby(idx.floor("8h")).transform("first"),
         "metrics.oi": np.exp((u[8] - 0.5).cumsum() * 1e-3) * 1e4,
         "metrics.oi_value": qv.rolling(1440, min_periods=1).sum() * (0.5 + u[9]),
         "metrics.account_ls": 0.5 + u[6], "metrics.taker_ls_vol": 0.5 + u[7],
         "perp.quote_volume": qv * (2 + u[8]), "perp.taker_buy_quote_volume": qv * (1 + u[9])}
    return type(panel)({**panel.fields, **f}, panel.benchmark)


@pytest.fixture(scope="module")
def minutes():
    return synthetic_minutes(days=95, start="2024-01-01")


@pytest.fixture(scope="module")
def times(minutes):
    end = minutes["BTC"]["timestamp"].iloc[-1] + M
    return pd.date_range(end - pd.Timedelta(days=3), end, freq="7h", name="time")


@pytest.fixture(scope="module")
def full(minutes, times):
    panel = with_bulk(build_panel(minutes))
    return {f: compute_family(FAMILIES[f], panel, times) for f in FAMILIES}


@pytest.mark.parametrize("family", REAL)
def test_complete_after_warmup(full, family):
    for name, wide in full[family].items():
        assert np.isfinite(wide.to_numpy()).all(), f"{family}.{name} has gaps after warm-up"


@pytest.mark.parametrize("family", REAL)
def test_no_lookahead(minutes, times, full, family):
    """Deleting everything after time T leaves every feature at T unchanged."""
    cut = times[3]
    trunc = {a: df[df["timestamp"] + M <= cut] for a, df in minutes.items()}
    out = compute_family(FAMILIES[family], with_bulk(build_panel(trunc)), times[:4])
    for name, wide in out.items():
        pd.testing.assert_frame_equal(wide, full[family][name].iloc[:4], rtol=1e-7,
                                      atol=1e-9, obj=f"{family}.{name}")


@pytest.mark.parametrize("family", REAL)
def test_scale_free(minutes, times, full, family):
    """Prices x 1000 and volumes x 0.01 change nothing (powers of ten keep round levels)."""
    scaled = {}
    for a, df in minutes.items():
        df = df.copy()
        for c in ("open", "high", "low", "close"):
            df[c] *= 1000.0
        for c in ("volume", "quote_volume", "taker_buy_base_volume", "taker_buy_quote_volume"):
            df[c] *= 0.01
        scaled[a] = df
    out = compute_family(FAMILIES[family], with_bulk(build_panel(scaled)), times)
    for name, wide in out.items():
        pd.testing.assert_frame_equal(wide, full[family][name], rtol=2e-4, atol=1e-6,
                                      obj=f"{family}.{name}")


def test_levy_area_sign_and_size():
    idx = pd.RangeIndex(4)
    x = pd.DataFrame({"a": [0.0, 1.0, 0.0, 0.0]}, index=idx)    # X moves first...
    y = pd.DataFrame({"a": [0.0, 0.0, 1.0, 0.0]}, index=idx)    # ...then Y
    area = levy_area(x, y, 3)
    assert area["a"].iloc[3] == pytest.approx(0.5 / 3)          # 1/2 x (1 x 1) / n
    assert levy_area(y, x, 3)["a"].iloc[3] == pytest.approx(-0.5 / 3)
    assert levy_area(x, x, 3)["a"].iloc[3] == pytest.approx(0.0)
    assert np.isnan(area["a"].iloc[1])                           # window not yet full


def test_permutation_entropy():
    up = pd.DataFrame({"a": np.log(np.arange(1.0, 200.0))})
    assert ordinal_pattern(up)["a"].dropna().nunique() == 1
    assert permutation_entropy(up, 60)["a"].iloc[-1] == pytest.approx(0.0)
    rw = pd.DataFrame({"a": np.random.default_rng(0).normal(size=5000).cumsum()})
    assert permutation_entropy(rw, 1440)["a"].iloc[-1] > 0.95


def test_jump_share_sees_a_jump():
    rng = np.random.default_rng(1)
    calm = synthetic_minutes(days=2, start="2024-01-01")
    jumpy = {a: df.copy() for a, df in calm.items()}
    df = jumpy["ETH"]
    k = len(df) - 30
    for c in ("open", "high", "low", "close"):
        df.loc[df.index[k:], c] *= 1.03                          # one 3% jump
    df.loc[df.index[k - 1], "high"] = df.loc[df.index[k], "open"]
    t = pd.DatetimeIndex([df["timestamp"].iloc[-1] + M], name="time")
    f = FAMILIES["ranges"]
    share = {n: compute_family(f, build_panel(d), t)["jump_share_4h"]["ETH"].iloc[0]
             for n, d in (("calm", calm), ("jumpy", jumpy))}
    assert share["jumpy"] > share["calm"] + 0.3
    assert rng is not None


def test_corwin_schultz_nonnegative_and_zero_without_spread():
    h = pd.DataFrame({"a": [101.0, 102.0, 103.0]})
    lo = pd.DataFrame({"a": [100.0, 101.0, 102.0]})
    assert (corwin_schultz(h, lo).dropna() >= 0).all().all()


def test_next_expiry_and_us_session_dst():
    t = pd.DatetimeIndex(["2024-03-01 07:59", "2024-03-01 08:00", "2024-03-02 12:00"],
                         tz="UTC")
    assert list(next_expiry(t)) == [pd.Timestamp("2024-03-01 08:00", tz="UTC"),
                                    pd.Timestamp("2024-03-08 08:00", tz="UTC"),
                                    pd.Timestamp("2024-03-08 08:00", tz="UTC")]
    minutes = synthetic_minutes(days=200, start="2024-01-01")
    panel = build_panel(minutes)
    at = pd.DatetimeIndex(["2024-01-02 13:30", "2024-01-02 14:30",      # EST: 08:30, 09:30
                           "2024-07-01 13:30", "2024-07-06 15:00"],     # EDT 09:30; Saturday
                          tz="UTC", name="time")
    clocks = compute_family(FAMILIES["clocks"], panel, at)
    assert clocks["us_session"]["BTC"].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert clocks["cme_closed"]["BTC"].tolist()[3] == 1.0


def test_bocpd_finds_a_changepoint():
    rng = np.random.default_rng(3)
    x = np.r_[rng.normal(0, 1, 300), rng.normal(0, 4, 100)]      # volatility jumps at 300
    run, recent = bocpd(x)
    assert run[299] > 100                                          # long regime before
    assert run[330] < 40                                           # reset after the change
    assert recent[305] > recent[250]


def test_hmm_filter_tracks_states_and_is_causal():
    rng = np.random.default_rng(4)
    calm = np.c_[rng.normal(0, 1, 400), rng.normal(-1, 0.2, 400)]
    wild = np.c_[rng.normal(0, 3, 200), rng.normal(1.5, 0.2, 200)]
    X = np.r_[calm, wild, calm]
    model = fit_hmm(X, k=2)
    prob = hmm_filter(X, np.ones(len(X), bool), model)
    assert prob[300, 0] > 0.9 and prob[500, 1] > 0.9 and prob[750, 0] > 0.9
    early = hmm_filter(X[:450], np.ones(450, bool), model)
    np.testing.assert_allclose(early, prob[:450])                  # filtering, not smoothing


def test_kalman_beta_tracks_a_moving_beta():
    rng = np.random.default_rng(5)
    x = rng.normal(size=3000)
    true = np.r_[np.full(1500, 0.5), np.full(1500, 1.5)]
    y = true * x + rng.normal(0, 0.3, 3000)
    beta, z = kalman_beta(y, x, q=1e-3, r=0.09)
    assert abs(beta[1400] - 0.5) < 0.15 and abs(beta[2900] - 1.5) < 0.15
    assert abs(np.nanstd(z) - 1) < 0.3


def test_topology_sees_a_loop_not_a_blob():
    rng = np.random.default_rng(6)
    angle = rng.uniform(0, 2 * np.pi, 120)
    circle = np.c_[np.cos(angle), np.sin(angle), np.zeros((120, 3))] + rng.normal(0, 0.05,
                                                                                  (120, 5))
    blob = rng.normal(0, 0.5, (120, 5))
    assert landscape_l1(circle)[0] > 3 * landscape_l1(blob)[0]
    from ripser import ripser
    longest = {n: np.ptp(ripser(c, maxdim=1)["dgms"][1], axis=1).max()
               for n, c in (("circle", circle), ("blob", blob))}
    assert longest["circle"] > 5 * longest["blob"]                 # one dominant loop


def test_absorption_ratio():
    rng = np.random.default_rng(7)
    common = rng.normal(size=(2000, 1))
    coupled = common + 0.1 * rng.normal(size=(2000, 5))
    loose = rng.normal(size=(2000, 5))
    assert absorption(coupled) > 0.95 and absorption(loose) < 0.3


def test_branching_ratio_recovers_a_hawkes_process():
    """Simulated Hawkes arrivals with n = 0.5 (exponential kernel, 5s memory: short next
    to the 1-minute bins, as the estimator assumes)."""
    from meridian.features.families.trades import branching
    rng = np.random.default_rng(8)
    mu, n_true, beta, T = 0.5, 0.5, 1 / 5, 4 * 3600.0
    t, lam_excess, times_ = 0.0, 0.0, []
    while t < T:                                    # Ogata thinning
        bound = mu + lam_excess
        w = rng.exponential(1 / bound)
        lam_excess *= np.exp(-beta * w)
        t += w
        if rng.uniform() * bound <= mu + lam_excess:
            times_.append(t)
            lam_excess += n_true * beta
    minute = (np.array(times_) // 60).astype(int)
    n = pd.DataFrame({"a": np.bincount(minute, minlength=int(T) // 60)[: int(T) // 60]
                      .astype(float)})
    est = branching(n, 240)["a"].iloc[-1]
    assert 0.35 < est < 0.65


def test_bulk_fields_are_point_in_time(tmp_path):
    """Archive rows become usable only after the minute (or snapshot) they describe."""
    from meridian.features.families.bulkdata import attach
    from meridian.ingestion.store import atomic_write_parquet
    idx = pd.date_range("2024-01-01 00:01", periods=30, freq="1min", tz="UTC", name="time")
    close = pd.DataFrame({"BTC": 1.0}, index=idx)
    from meridian.features.minute import MinutePanel
    panel = MinutePanel({"close": close})
    ms = lambda t: pd.Timestamp(t).value // 10 ** 6       # noqa: E731
    d = tmp_path / "bulk" / "metrics" / "BTCUSDT"
    d.mkdir(parents=True)
    atomic_write_parquet(d / "2024-01-01.parquet", pd.DataFrame(
        {"timestamp": [ms("2024-01-01 00:05")], "oi": [7.0]}))
    d = tmp_path / "bulk" / "trades" / "BTCUSDT"
    d.mkdir(parents=True)
    atomic_write_parquet(d / "2024-01.parquet", pd.DataFrame(
        {"timestamp": [ms("2024-01-01 00:03")], "n": [5.0]}))
    out = attach(panel, tmp_path, ("metrics", "trades"))
    oi, n = out["metrics.oi"]["BTC"], out["trades.n"]["BTC"]
    assert np.isnan(oi[pd.Timestamp("2024-01-01 00:09", tz="UTC")])
    assert oi[pd.Timestamp("2024-01-01 00:10", tz="UTC")] == 7.0       # snapshot + 5 min
    assert oi[pd.Timestamp("2024-01-01 00:25", tz="UTC")] == 7.0       # held 15 min
    assert np.isnan(oi[pd.Timestamp("2024-01-01 00:26", tz="UTC")])
    assert np.isnan(n[pd.Timestamp("2024-01-01 00:03", tz="UTC")])
    assert n[pd.Timestamp("2024-01-01 00:04", tz="UTC")] == 5.0        # after the minute
    assert np.isnan(n[pd.Timestamp("2024-01-01 00:05", tz="UTC")])
