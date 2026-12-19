"""CCXT-backed market-data source (public endpoints only, never authenticated)."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import ccxt
import pandas as pd

from meridian.config import ExchangeConfig, RetryConfig
from meridian.ingestion.retry import call_with_retry
from meridian.ingestion.schema import CANDLE_COLUMNS, coerce_frame, empty_frame

logger = logging.getLogger(__name__)

# Exchanges whose raw kline endpoint returns the extended 12-field format.
_BINANCE_FAMILY = frozenset({"binance", "binanceus"})
_BINANCE_KLINE_FIELDS = (
    "timestamp", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trade_count", "taker_buy_base_volume", "taker_buy_quote_volume",
)
_CREDENTIAL_ATTRS = ("apiKey", "secret", "password", "uid", "privateKey", "walletAddress")


def build_exchange(cfg: ExchangeConfig) -> ccxt.Exchange:
    """Instantiate an unauthenticated CCXT client with configured URL overrides."""
    klass = getattr(ccxt, cfg.id, None)
    if klass is None or not isinstance(klass, type):
        raise ValueError(f"Unknown CCXT exchange id: {cfg.id!r}")
    params: dict[str, Any] = {
        "enableRateLimit": True,
        "timeout": cfg.timeout_ms,
        "options": dict(cfg.ccxt_options),
    }
    if cfg.rate_limit_ms is not None:
        params["rateLimit"] = cfg.rate_limit_ms
    exchange = klass(params)
    api_urls = exchange.urls.get("api")
    for key, url in cfg.url_overrides.items():
        if not isinstance(api_urls, dict) or key not in api_urls:
            raise ValueError(f"{cfg.id} has no API url named {key!r} to override")
        api_urls[key] = url
    # Safety: Meridian's data layer must never hold credentials.
    if any(getattr(exchange, attr, None) for attr in _CREDENTIAL_ATTRS):
        raise RuntimeError("Market-data client unexpectedly has credentials configured")
    return exchange


def parse_binance_klines(rows: list[list[Any]]) -> pd.DataFrame:
    """Binance ``/api/v3/klines`` rows -> canonical candle frame."""
    if not rows:
        return empty_frame(CANDLE_COLUMNS)
    frame = pd.DataFrame([row[: len(_BINANCE_KLINE_FIELDS)] for row in rows],
                         columns=list(_BINANCE_KLINE_FIELDS))
    return coerce_frame(frame, CANDLE_COLUMNS)


def parse_ccxt_ohlcv(rows: list[list[Any]]) -> pd.DataFrame:
    """CCXT unified ``[ts, o, h, l, c, v]`` rows -> canonical candle frame."""
    if not rows:
        return empty_frame(CANDLE_COLUMNS)
    frame = pd.DataFrame([row[:6] for row in rows],
                         columns=["timestamp", "open", "high", "low", "close", "volume"])
    return coerce_frame(frame, CANDLE_COLUMNS)


class CcxtSource:
    """Read-only OHLCV source built on CCXT."""

    def __init__(
        self,
        cfg: ExchangeConfig,
        retry: RetryConfig,
        *,
        exchange: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.exchange_id = cfg.id
        self._cfg = cfg
        self._retry = retry
        self._sleep = sleep
        self._exchange = exchange if exchange is not None else build_exchange(cfg)
        self._markets_loaded = False

    def _call(self, fn: Callable[[], Any], description: str) -> Any:
        return call_with_retry(fn, self._retry, description=description, sleep=self._sleep)

    def _ensure_markets(self) -> None:
        if not self._markets_loaded:
            self._call(self._exchange.load_markets, f"{self.exchange_id} load_markets")
            self._markets_loaded = True

    def fetch_ohlcv(self, symbol: str, timeframe: str, since_ms: int, limit: int) -> pd.DataFrame:
        self._ensure_markets()
        if symbol not in self._exchange.markets:
            raise ValueError(f"{symbol} is not listed on {self.exchange_id}")
        if timeframe not in self._exchange.timeframes:
            raise ValueError(f"{self.exchange_id} does not support timeframe {timeframe}")
        description = f"{self.exchange_id} {symbol} {timeframe} since={since_ms}"

        if self._exchange.id in _BINANCE_FAMILY:
            request = {
                "symbol": self._exchange.market_id(symbol),
                "interval": self._exchange.timeframes[timeframe],
                "startTime": int(since_ms),
                "limit": int(limit),
            }
            rows = self._call(lambda: self._exchange.publicGetKlines(request), description)
            return parse_binance_klines(rows)

        rows = self._call(
            lambda: self._exchange.fetch_ohlcv(symbol, timeframe, int(since_ms), int(limit)),
            description,
        )
        return parse_ccxt_ohlcv(rows)
