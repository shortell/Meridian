import ccxt
import pytest

from meridian.config import ExchangeConfig, RetryConfig
from meridian.ingestion.ccxt_source import (
    CcxtSource,
    build_exchange,
    parse_binance_klines,
    parse_ccxt_ohlcv,
)
from meridian.ingestion.schema import CANDLE_COLUMNS, TIMESTAMP_DTYPE

MIRROR = "https://data-api.binance.vision/api/v3"
KLINE = [1_704_067_200_000, "42283.58", "42554.57", "42261.02", "42475.23", "1271.68108",
         1_704_068_099_999, "53957248.97", 47134, "682.57581", "28957416.82", "0"]


def test_parse_binance_klines():
    df = parse_binance_klines([KLINE])
    assert list(df.columns) == list(CANDLE_COLUMNS)
    assert str(df["timestamp"].dtype) == TIMESTAMP_DTYPE
    row = df.iloc[0]
    assert row["open"] == 42283.58 and row["close"] == 42475.23
    assert row["trade_count"] == 47134
    assert row["taker_buy_quote_volume"] == 28957416.82
    assert parse_binance_klines([]).empty


def test_parse_ccxt_ohlcv_leaves_extras_nan():
    df = parse_ccxt_ohlcv([[1_704_067_200_000, 1.0, 2.0, 0.5, 1.5, 9.0]])
    assert df["quote_volume"].isna().all()


def test_build_exchange_applies_mirror_override_without_credentials():
    ex = build_exchange(ExchangeConfig(id="binance", url_overrides={"public": MIRROR}))
    assert ex.urls["api"]["public"] == MIRROR
    assert not ex.apiKey and not ex.secret


def test_build_exchange_rejects_bad_config():
    with pytest.raises(ValueError, match="Unknown CCXT exchange"):
        build_exchange(ExchangeConfig(id="not_an_exchange"))
    with pytest.raises(ValueError, match="no API url"):
        build_exchange(ExchangeConfig(id="binance", url_overrides={"nope": MIRROR}))


class FakeBinance:
    id = "binance"
    timeframes = {"15m": "15m"}

    def __init__(self, failures: int = 0):
        self.markets: dict = {}
        self.failures = failures
        self.requests: list[dict] = []
        self.load_calls = 0

    def load_markets(self):
        self.load_calls += 1
        self.markets = {"BTC/USDT": {"id": "BTCUSDT"}}

    def market_id(self, symbol):
        return self.markets[symbol]["id"]

    def publicGetKlines(self, request):  # noqa: N802 - mirrors CCXT's implicit API name
        self.requests.append(request)
        if self.failures:
            self.failures -= 1
            raise ccxt.RequestTimeout("timeout")
        return [KLINE]


def _source(fake):
    retry = RetryConfig(max_attempts=3, base_delay_seconds=0)
    return CcxtSource(ExchangeConfig(id="binance"), retry, exchange=fake, sleep=lambda s: None)


def test_fetch_uses_raw_klines_and_retries_transient_errors():
    fake = FakeBinance(failures=2)
    df = _source(fake).fetch_ohlcv("BTC/USDT", "15m", 123, 1000)
    assert len(df) == 1
    assert len(fake.requests) == 3
    assert fake.requests[0] == {"symbol": "BTCUSDT", "interval": "15m",
                                "startTime": 123, "limit": 1000}


def test_fetch_rejects_unknown_symbol_and_timeframe():
    source = _source(FakeBinance())
    with pytest.raises(ValueError, match="not listed"):
        source.fetch_ohlcv("DOGE/USDT", "15m", 0, 10)
    with pytest.raises(ValueError, match="timeframe"):
        source.fetch_ohlcv("BTC/USDT", "1h", 0, 10)


def test_markets_loaded_once():
    fake = FakeBinance()
    source = _source(fake)
    source.fetch_ohlcv("BTC/USDT", "15m", 0, 10)
    source.fetch_ohlcv("BTC/USDT", "15m", 0, 10)
    assert fake.load_calls == 1
