"""Live predictor and push server: point-in-time forecasts, forming candles, streaming."""

import json
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest

from meridian.config import IngestionConfig, PathsConfig, Settings
from meridian.features.minute import FEATURE_NAMES, build_panel, compute_features
from meridian.ingestion.store import OhlcvStore
from meridian.models.forecasters import LGBMForecaster, RidgeForecaster
from meridian.models.run import Bundle, HorizonModel
from meridian.predict.live import LivePredictor, PredictionLog, forecast_record
from meridian.predict.server import Broadcaster, ForecastServer
from tests.unit.test_features import ASSETS, synthetic_minutes

M = pd.Timedelta(minutes=1)
START = "2024-03-01"
NOW = pd.Timestamp("2024-03-09 12:00:12", tz="UTC")       # 12 s after 12:00 closed


@pytest.fixture(scope="module")
def minutes():
    return synthetic_minutes(days=9, start=START)


@pytest.fixture(scope="module")
def bundle(minutes):
    times = pd.date_range("2024-03-08 01:00", "2024-03-09 00:00", freq="10min", tz="UTC",
                          name="time")
    f = compute_features(build_panel(minutes), times)
    rng = np.random.default_rng(3)
    y = pd.Series(0.3 * f["ret_1h"] / f["vol_24h"] / 8 + rng.normal(size=len(f)))
    X = f[FEATURE_NAMES]
    models = {}
    for h in ("5m", "1h"):
        ridge = RidgeForecaster().fit(X, y)
        vol = LGBMForecaster(params={"n_estimators": 20, "min_child_samples": 20},
                             objective="l2", valid_share=0).fit(X, pd.Series(
                                 rng.normal(scale=0.2, size=len(f))))
        models[h] = HorizonModel(h, "ridge", [ridge], vol, skill=h == "1h")
    return Bundle("test", FEATURE_NAMES, models, {"selection": {}})


class FakeSource:
    """Serves synthetic candles as the exchange would at ``clock()``: candles that have
    opened, the latest one still forming (its close moves until the minute ends)."""

    def __init__(self, minutes, clock):
        self.data = {f"{a}/USDT": df for a, df in minutes.items()}
        self.clock = clock
        self.calls = 0

    def fetch_ohlcv(self, symbol, timeframe, since_ms, limit):
        self.calls += 1
        now = self.clock()
        df = self.data[symbol]
        since = pd.Timestamp(since_ms, unit="ms", tz="UTC")
        rows = df[(df["timestamp"] >= since) & (df["timestamp"] <= now)].head(limit).copy()
        if len(rows) and rows["timestamp"].iloc[-1] + M > now:     # forming: partial close
            rows.loc[rows.index[-1], "close"] *= 1.5
        return rows.reset_index(drop=True)


def make(tmp_path, minutes, bundle, now=NOW, store_until="2024-03-09 06:00"):
    clock = {"now": now}
    settings = Settings(ingestion=IngestionConfig(assets=list(ASSETS), close_grace_seconds=10),
                        paths=PathsConfig(data_root=tmp_path))
    store = OhlcvStore.processed(tmp_path / "processed", "binance")
    cut = pd.Timestamp(store_until, tz="UTC")
    for a, df in minutes.items():
        store.upsert("1m", f"{a}/USDT", df[df["timestamp"] < cut])
    events = []
    p = LivePredictor(settings, store, FakeSource(minutes, lambda: clock["now"]), bundle,
                      publish=lambda e, d: events.append((e, d)), clock=lambda: clock["now"])
    p.warm_up()
    return p, clock, events


def test_poll_backfills_and_keeps_forming_candles_out(tmp_path, minutes, bundle):
    p, _, events = make(tmp_path, minutes, bundle)
    p.poll()                               # store ends 06:00: the gap to 12:00 is fetched
    last_closed = p.closed["ETH"]["timestamp"].iloc[-1]
    assert last_closed == pd.Timestamp("2024-03-09 11:59", tz="UTC")     # closes 12:00
    eth = minutes["ETH"].set_index("timestamp")["close"]
    assert p.closed["ETH"]["close"].iloc[-1] == eth[last_closed]         # final, not partial
    forming = p.forming["ETH"]
    assert forming["t"] == int(pd.Timestamp("2024-03-09 12:00", tz="UTC").timestamp())
    assert not forming["closed"] and forming["c"] == pytest.approx(
        eth[pd.Timestamp("2024-03-09 12:00", tz="UTC")] * 1.5)
    assert any(e == "candle" and not d["closed"] for e, d in events)
    assert (p.closed["ETH"]["timestamp"].diff().dropna() == M).all()     # no gaps, no dups


def test_forecast_matches_a_from_scratch_point_in_time_computation(tmp_path, minutes, bundle):
    p, _, events = make(tmp_path, minutes, bundle)
    p.poll()
    t = p.due()
    assert t == pd.Timestamp("2024-03-09 12:00", tz="UTC")
    records = p.predict(t)
    assert len(records) == len(ASSETS) and p.due() is None             # once per minute
    # Recompute from candles that closed by t only (the forming one is excluded).
    truncated = {a: df[df["timestamp"] + M <= t] for a, df in minutes.items()}
    f = compute_features(build_panel(truncated), pd.DatetimeIndex([t], name="time"))
    f = f.set_index("asset")
    price = float(truncated["ETH"]["close"].iloc[-1])
    want = forecast_record(bundle, t, "ETH", f.loc["ETH", FEATURE_NAMES], price)
    got = next(r for r in records if r["asset"] == "ETH")
    assert got["price"] == pytest.approx(price)
    for g, w in zip(got["horizons"], want["horizons"], strict=True):
        assert g["ret"] == pytest.approx(w["ret"], rel=1e-5)
        assert g["sigma"] == pytest.approx(w["sigma"], rel=1e-5) and g["sigma"] > 0
    # ret = z x vol_24h x sqrt(minutes)
    z = bundle.models["1h"].predict_z(f.loc[["ETH"], FEATURE_NAMES].astype("float64"))[0]
    assert got["horizons"][1]["ret"] == pytest.approx(
        z * f.loc["ETH", "vol_24h"] * np.sqrt(60), rel=1e-4)
    assert sum(e == "forecast" for e, _ in events) == len(ASSETS)
    logged = PredictionLog(tmp_path / "predictions").recent(t - M)
    assert [r["asset"] for r in logged] == [r["asset"] for r in records]


def test_not_due_before_the_grace_period(tmp_path, minutes, bundle):
    p, clock, _ = make(tmp_path, minutes, bundle,
                       now=pd.Timestamp("2024-03-09 12:00:05", tz="UTC"))
    p.poll()
    assert p.due() == pd.Timestamp("2024-03-09 11:59", tz="UTC")       # previous minute
    p.predict(p.due())
    assert p.due() is None
    clock["now"] = pd.Timestamp("2024-03-09 12:00:11", tz="UTC")
    p.poll()
    assert p.due() == pd.Timestamp("2024-03-09 12:00", tz="UTC")


def test_snapshot_and_restart_restore_forecasts(tmp_path, minutes, bundle):
    p, _, _ = make(tmp_path, minutes, bundle)
    p.step()
    snap = p.snapshot("ETH")
    assert snap["candles_1m"] and snap["candles_1h"] and len(snap["forecasts"]) == 1
    assert snap["forming"]["closed"] is False
    assert {h["h"] for h in snap["horizons"]} == {"5m", "1h"}
    json.dumps(snap)                                             # serializable
    with pytest.raises(KeyError):
        p.snapshot("DOGE")
    again, _, _ = make(tmp_path, minutes, bundle)                 # restart: log reloaded
    assert len(again.snapshot("ETH")["forecasts"]) == 1


# ---------------------------------------------------------------------- server
@pytest.fixture
def server():
    b = Broadcaster()
    srv = ForecastServer(lambda a: {"asset": a} if a == "BTC" else (_ for _ in ()).throw(
        KeyError(a)), b, port=0).start()
    yield srv, b
    srv.close()


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def test_server_routes(server):
    srv, _ = server
    assert srv.url.startswith("http://localhost:")
    assert get(srv.url + "api/health")[0] == 200
    status, ctype, body = get(srv.url)
    assert status == 200 and ctype.startswith("text/html") and b"EventSource" in body
    assert json.loads(get(srv.url + "api/snapshot?asset=btc")[2]) == {"asset": "BTC"}
    js = get(srv.url + "static/vendor/lightweight-charts.standalone.production.js")
    assert js[0] == 200 and "javascript" in js[1]
    for bad in ("api/snapshot?asset=DOGE", "static/../live.py", "static/%2e%2e/live.py",
                "nope"):
        with pytest.raises(urllib.error.HTTPError) as err:
            get(srv.url + bad)
        assert err.value.code == 404


def test_stream_pushes_events(server):
    srv, b = server
    with urllib.request.urlopen(srv.url + "api/stream", timeout=5) as r:
        assert r.headers.get("Content-Type") == "text/event-stream"
        assert r.readline() == b"retry: 3000\n"
        r.readline()
        for _ in range(50):                    # wait for the subscription to register
            if b.clients:
                break
            import time
            time.sleep(0.02)
        b.publish("forecast", {"asset": "BTC", "time": 1})
        assert r.readline() == b"event: forecast\n"
        assert json.loads(r.readline().decode().removeprefix("data: ")) == {
            "asset": "BTC", "time": 1}
