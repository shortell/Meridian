"""Inter-process writer lock.

Uses an OS-level lock on an open file handle (``msvcrt`` on Windows, ``flock`` elsewhere),
so the lock is released automatically if the holding process dies - no stale lock files.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

if os.name == "nt":
    import msvcrt

    def _try_lock(fh: IO) -> bool:
        fh.seek(0)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    def _unlock(fh: IO) -> None:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(fh: IO) -> bool:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    def _unlock(fh: IO) -> None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class LockTimeout(RuntimeError):
    pass


class FileLock:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fh: IO | None = None

    @property
    def held(self) -> bool:
        return self._fh is not None

    def acquire(
        self,
        timeout: float = 0.0,
        *,
        poll_interval: float = 0.25,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> bool:
        if self._fh is not None:
            raise RuntimeError("lock already held by this object")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = clock() + timeout
        while True:
            fh = open(self.path, "a+")  # noqa: SIM115 - handle must outlive this call
            if _try_lock(fh):
                fh.seek(0)
                fh.truncate()
                fh.write(str(os.getpid()))
                fh.flush()
                self._fh = fh
                return True
            fh.close()
            if clock() >= deadline:
                return False
            sleep(poll_interval)

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            _unlock(self._fh)
        finally:
            self._fh.close()
            self._fh = None

    @contextmanager
    def hold(self, timeout: float = 0.0) -> Iterator[None]:
        if not self.acquire(timeout):
            raise LockTimeout(
                f"Another Meridian process is writing market data (lock: {self.path}). "
                "Is the live collector running?"
            )
        try:
            yield
        finally:
            self.release()
