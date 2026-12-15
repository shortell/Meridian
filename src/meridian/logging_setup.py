"""Console + rotating file logging with UTC timestamps."""

from __future__ import annotations

import logging
import logging.handlers
import time
from pathlib import Path


def configure_logging(level: str = "INFO", log_dir: Path | None = None,
                      name: str = "meridian") -> None:
    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03dZ %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%dT%H:%M:%S"
    )
    formatter.converter = time.gmtime

    root = logging.getLogger()
    root.setLevel(level.upper())
    for handler in list(root.handlers):
        root.removeHandler(handler)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        # One file per command so concurrent processes (e.g. `live` + `ingest`) never
        # fight over rotating the same file on Windows.
        file_handler = logging.handlers.RotatingFileHandler(
            log_dir / f"{name}.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    for noisy in ("ccxt", "urllib3", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
