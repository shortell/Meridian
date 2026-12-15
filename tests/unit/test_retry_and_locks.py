import ccxt
import pytest

from meridian.config import RetryConfig
from meridian.ingestion.locks import FileLock, LockTimeout
from meridian.ingestion.retry import backoff_delay, call_with_retry

CFG = RetryConfig(max_attempts=4, base_delay_seconds=1.0, max_delay_seconds=3.0)


def test_backoff_is_exponential_and_capped():
    assert [backoff_delay(i, CFG) for i in (1, 2, 3, 4)] == [1.0, 2.0, 3.0, 3.0]


def test_retries_transient_errors_then_succeeds():
    sleeps, attempts = [], []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise ccxt.RateLimitExceeded("slow down")
        return "ok"

    assert call_with_retry(flaky, CFG, sleep=sleeps.append) == "ok"
    assert sleeps == [1.0, 2.0]


def test_gives_up_after_max_attempts():
    sleeps = []

    def down():
        raise ccxt.ExchangeNotAvailable("down")

    with pytest.raises(ccxt.ExchangeNotAvailable):
        call_with_retry(down, CFG, sleep=sleeps.append)
    assert len(sleeps) == CFG.max_attempts - 1


def test_permanent_errors_are_not_retried():
    sleeps = []

    def bad():
        raise ccxt.BadSymbol("no such market")

    with pytest.raises(ccxt.BadSymbol):
        call_with_retry(bad, CFG, sleep=sleeps.append)
    assert sleeps == []


def test_file_lock_is_exclusive(tmp_path):
    path = tmp_path / "collector.lock"
    first, second = FileLock(path), FileLock(path)
    assert first.acquire()
    assert not second.acquire(timeout=0)
    with pytest.raises(LockTimeout), second.hold(timeout=0):
        pass
    first.release()
    with second.hold():
        assert second.held
    assert not second.held
