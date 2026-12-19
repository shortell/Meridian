"""Retry with capped exponential backoff for transient exchange/network failures."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import ccxt

from meridian.config import RetryConfig

logger = logging.getLogger(__name__)

# ccxt.NetworkError covers RequestTimeout, ExchangeNotAvailable, DDoSProtection and
# RateLimitExceeded. Other ccxt errors (BadSymbol, BadRequest, ...) are permanent.
RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (ccxt.NetworkError,)


def backoff_delay(attempt: int, cfg: RetryConfig) -> float:
    """Delay before retry number ``attempt`` (1-based): base * 2^(attempt-1), capped."""
    return min(cfg.max_delay_seconds, cfg.base_delay_seconds * 2 ** (attempt - 1))


def call_with_retry[T](
    fn: Callable[[], T],
    cfg: RetryConfig,
    *,
    description: str = "request",
    sleep: Callable[[float], None] = time.sleep,
    retryable: tuple[type[BaseException], ...] = RETRYABLE_EXCEPTIONS,
) -> T:
    for attempt in range(1, cfg.max_attempts + 1):
        try:
            return fn()
        except retryable as exc:
            if attempt >= cfg.max_attempts:
                logger.error("%s failed after %d attempts: %s", description, attempt, exc)
                raise
            delay = backoff_delay(attempt, cfg)
            logger.warning(
                "%s failed (attempt %d/%d, %s: %s); retrying in %.1fs",
                description, attempt, cfg.max_attempts, type(exc).__name__, exc, delay,
            )
            sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
