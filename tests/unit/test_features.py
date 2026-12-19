import numpy as np
import pandas as pd
import pytest

from meridian.config import (
    FeaturesConfig,
    IngestionConfig,
    MarketIndexConfig,
    PathsConfig,
    Settings,
)
from meridian.features.build import (
    HoldoutAccessError,
    assert_research_only,
    compute_from_one_minute,
    load_features,
    write_feature_set,
)
from meridian.features.definitions import CATALOG, FEATURE_NAMES
from meridian.features.targets import target_names
from meridian.ingestion.schema import CANDLE_COLUMNS, coerce_frame

ASSETS = ("BTC", "ETH", "SOL", "BNB", "XRP")
CFG = FeaturesConfig(market_index=MarketIndexConfig(lookback_days=10, min_lookback_days=3,
                                                    rebalance_months=1))
H = pd.Timedelta(hours=1)


def synthetic_minutes(days=45, seed=1, start="2024-01-20") -> dict[str, pd.DataFrame]:
    n = days * 1440
    times = pd.date_range(start, periods=n, freq="1min", tz="UTC").as_unit("ms")
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 0.0008, n)
    out = {}
    for k, a in enumerate(ASSETS):
        r = 0.7 * common + rng.normal(0, 0.0006, n)
        close = 100.0 * (k + 1) * np.exp(np.cumsum(r))
        open_ = np.concatenate([[close[0]], close[:-1]])
        wick = np.abs(rng.normal(0, 0.0003, (2, n)))
        volume = rng.lognormal(2, 0.5, n) * (k + 1)
        taker = volume * rng.uniform(0.3, 0.7, n)
        df = pd.DataFrame({
            "timestamp": times, "open": open_, "close": close,
            "high": np.maximum(open_, close) * (1 + wick[0]),
            "low": np.minimum(open_, close) * (1 - wick[1]),
            "volume": volume, "quote_volume": volume * close,
            "trade_count": rng.poisson(50, n) + 1.0,
            "taker_buy_base_volume": taker, "taker_buy_quote_volume": taker * close,
        })
        out[a] = coerce_frame(df, CANDLE_COLUMNS)
    return out


@pytest.fixture(scope="module")
def minutes():
    return synthetic_minutes()


@pytest.fixture(scope="module")
def full(minutes):
    return compute_from_one_minute(minutes, CFG)


def _rows(df, cut=None):
    out = df if cut is None else df[df["time"] <= cut]
    return out.sort_values(["time", "asset"]).reset_index(drop=True)


def test_catalog_and_columns(full):
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == 40
    assert list(full.features.columns) == ["time", "asset", *FEATURE_NAMES]
    assert list(full.targets.columns) == ["time", "asset", *target_names(CFG.target_horizons)]
    assert not set(FEATURE_NAMES) & set(full.targets.columns)
    assert {f.group for f in CATALOG} == {"momentum", "volatility", "volume", "cross_asset",
                                          "market", "calendar"}
    # time is the decision time = bar close (bars open on the hour)
    assert (full.features["time"].dt.minute == 0).all()
    assert full.features["time"].min() == pd.Timestamp("2024-01-20 01:00", tz="UTC")


def test_features_populate_after_warmup(full):
    late = full.features[full.features["time"] >= pd.Timestamp("2024-02-15", tz="UTC")]
    nan_share = late[FEATURE_NAMES].isna().mean()
    assert nan_share.max() == 0, nan_share[nan_share > 0]
    btc = late[late["asset"] == "BTC"]
    assert (btc["ret_vs_btc_24h"] == 0).all()
    np.testing.assert_allclose(btc["corr_btc_7d"], 1.0)
    assert late["rsi_14h"].between(0, 1).all()
    assert late["breadth_24h"].between(0, 1).all()
    assert late["downside_share_24h"].between(0, 1).all()


@pytest.mark.parametrize("cut", ["2024-02-20 13:00", "2024-03-02 10:00"])
def test_no_lookahead_truncation(minutes, full, cut):
    """Features at time T must not change when all data after T is deleted."""
    cut = pd.Timestamp(cut, tz="UTC")
    truncated = {a: df[df["timestamp"] < cut] for a, df in minutes.items()}
    part = compute_from_one_minute(truncated, CFG)
    pd.testing.assert_frame_equal(_rows(part.features, cut), _rows(full.features, cut),
                                  rtol=1e-10, atol=1e-12)


def _scaled(minutes, price=1.0, vol=1.0, only=None):
    out = {}
    for a, df in minutes.items():
        df = df.copy()
        if only is None or a == only:
            for c in ("open", "high", "low", "close"):
                df[c] *= price
            df["volume"] *= vol / (price if only else 1.0)
            df["taker_buy_base_volume"] *= vol / (price if only else 1.0)
            df["quote_volume"] *= vol * (1.0 if only else price)
            df["taker_buy_quote_volume"] *= vol * (1.0 if only else price)
        out[a] = df
    return out


@pytest.mark.parametrize("kwargs", [
    {"price": 1000.0},                    # every price x1000 (USDT volumes scale with price)
    {"vol": 7.0},                         # every volume x7
    {"price": 1000.0, "only": "ETH"},     # one asset's price x1000, same USDT volume
])
def test_features_are_scale_free(minutes, full, kwargs):
    scaled = compute_from_one_minute(_scaled(minutes, **kwargs), CFG)
    pd.testing.assert_frame_equal(_rows(scaled.features), _rows(full.features),
                                  rtol=1e-7, atol=1e-9)


def test_missing_minutes_make_features_nan_not_filled(minutes):
    gap_start = pd.Timestamp("2024-02-20 10:15", tz="UTC")
    holed = {a: df[(df["timestamp"] < gap_start) |
                   (df["timestamp"] >= gap_start + pd.Timedelta(minutes=30))]
             for a, df in minutes.items()}
    fs = compute_from_one_minute(holed, CFG)
    f = fs.features.set_index(["time", "asset"])
    hit = pd.Timestamp("2024-02-20 11:00", tz="UTC")   # decision time of the 10:00 bar
    for col in ("ret_1h", "rv_bar", "range_bar", "vol_24h", "rv_24h", "taker_imbalance_bar"):
        assert f.loc[(hit, "ETH"), col] != f.loc[(hit, "ETH"), col], col  # NaN
    # The missing bar blanks two bar returns (its own and the next, which needs its close),
    # so 24h windows recover 25 bars later; 7d windows are still blank then.
    assert np.isnan(f.loc[(hit + 24 * H, "ETH"), "vol_24h"])
    after = hit + 25 * H
    assert np.isfinite(f.loc[(after, "ETH"), "vol_24h"])
    assert np.isnan(f.loc[(after, "ETH"), "vol_7d"])
    # The incomplete bar is NaN in targets too, and nothing is forward-filled.
    t = fs.targets.set_index(["time", "asset"])
    assert np.isnan(t.loc[(hit, "ETH"), "fwd_ret_1h"])


def test_targets_definitions(full):
    close = full.panel["close"]["ETH"]
    close.index = close.index + H                      # index by decision time
    t = full.targets[full.targets["asset"] == "ETH"].set_index("time")
    f = full.features[full.features["asset"] == "ETH"].set_index("time")
    T = pd.Timestamp("2024-02-25 07:00", tz="UTC")
    assert t.loc[T, "fwd_ret_4h"] == pytest.approx(np.log(close[T + 4 * H] / close[T]))
    future_mean = close.loc[T + H: T + 4 * H].mean()
    assert t.loc[T, "fwd_smooth_4h"] == pytest.approx(np.log(future_mean / close[T]))
    assert t.loc[T, "fwd_ret_4h_voladj"] == pytest.approx(t.loc[T, "fwd_ret_4h"]
                                                          / f.loc[T, "vol_24h"])
    assert t["fwd_ret_24h"].iloc[-24:].isna().all()    # no future data at the end
    assert t["fwd_ret_24h"].iloc[:-24].notna().all()


def test_late_listing_has_no_rows_before_first_bar(minutes):
    late = dict(minutes)
    late["SOL"] = minutes["SOL"][minutes["SOL"]["timestamp"] >= pd.Timestamp("2024-02-01",
                                                                             tz="UTC")]
    fs = compute_from_one_minute(late, CFG)
    sol = fs.features[fs.features["asset"] == "SOL"]
    assert sol["time"].min() == pd.Timestamp("2024-02-01 01:00", tz="UTC")


def test_store_and_holdout_guard(full, tmp_path):
    settings = Settings(
        ingestion=IngestionConfig(assets=list(ASSETS)),
        paths=PathsConfig(data_root=tmp_path),
        features=CFG.model_copy(update={"holdout_start": pd.Timestamp(
            "2024-03-01", tz="UTC").to_pydatetime()}),
    )
    out = write_feature_set(full, settings)
    assert {p.name for p in out.iterdir()} >= {"features.parquet", "targets.parquet",
                                              "market_index.parquet", "manifest.json"}
    holdout = pd.Timestamp("2024-03-01", tz="UTC")

    research = load_features(settings, with_targets=True)
    assert research["time"].max() < holdout
    # Targets that would need hold-out prices are purged; earlier ones are kept.
    near = research[research["time"] > holdout - 24 * H]
    assert near["fwd_ret_24h"].isna().all()
    assert near["fwd_ret_1h"].notna().any()
    assert research.loc[research["time"] < holdout - 25 * H, "fwd_ret_24h"].notna().all()

    everything = load_features(settings, include_holdout=True)
    assert everything["time"].max() > holdout
    with pytest.raises(HoldoutAccessError):
        assert_research_only(everything["time"], settings)
    assert_research_only(research["time"], settings)


def test_cli_features_build_status_report(tmp_path, capsys):
    import yaml

    from meridian import cli
    from meridian.ingestion.store import OhlcvStore

    data_root = tmp_path / "data"
    store = OhlcvStore.processed(data_root / "processed", "binance")
    for asset, df in synthetic_minutes(days=40).items():
        store.upsert("1m", f"{asset}/USDT", df)
    cfg = tmp_path / "settings.yaml"
    cfg.write_text(yaml.safe_dump({
        "ingestion": {"assets": list(ASSETS), "timeframes": ["1m"]},
        "paths": {"data_root": str(data_root)},
        "features": {"holdout_start": "2024-02-20",
                     "market_index": {"lookback_days": 10, "min_lookback_days": 3,
                                      "rebalance_months": 1}},
    }))
    args = ["--config", str(cfg), "--log-level", "WARNING", "features"]
    assert cli.main([*args, "status"]) == 1                       # nothing built yet
    assert cli.main([*args, "build"]) == 0
    assert "x 40 features for 5 assets" in capsys.readouterr().out
    assert cli.main([*args, "status"]) == 0
    assert "cross_asset" in capsys.readouterr().out
    assert cli.main([*args, "report", "--horizon", "4h"]) == 0
    out = capsys.readouterr().out
    assert "Information coefficient" in out and "-> 2024-02-19" in out   # research only
    assert cli.main([*args, "report", "--holdout"]) == 0
    assert "-> 2024-02-29" in capsys.readouterr().out
    assert cli.main([*args, "report", "--horizon", "7d"]) == 2
    # Strategy decisions read the stored features (research rows only by default).
    assert cli.main([*args[:-1], "decide", "--strategy", "momentum",
                     "--at", "2024-02-15T06:00", "--holdings", "BTC=0.5"]) == 0
    out = capsys.readouterr().out
    assert "momentum at 2024-02-15 06:00 UTC" in out and "(cap_breach)" in out
    assert cli.main([*args[:-1], "decide", "--at", "2024-02-25T06:00"]) == 2   # hold-out
    assert cli.main([*args[:-1], "decide", "--json"]) == 0
    assert '"strategy": "equal_weight"' in capsys.readouterr().out
