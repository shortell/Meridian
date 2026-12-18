"""Bulk research data from Binance's public archive (data.binance.vision), research only.

Downloads monthly/daily zip files, checks each against its published SHA-256, turns it
into a compact per-minute (or per-event) Parquet file, and deletes the zip. Finished
files are skipped on the next run, so a stopped download resumes where it left off.

Datasets (``DATASETS``):

* ``trades``    spot aggTrades -> per-minute order-flow summaries (BTC, ETH by default):
                taker buy/sell quote volume, the same for large and very large trades,
                trade count, sign flips (order-flow persistence), and squared per-second
                and per-10-second trade counts (for a Hawkes branching-ratio estimate).
                "Large"/"very large" = above the previous month's 95th / 99.5th
                percentile of trade size (point-in-time, scale-free; the first month
                uses its own).
* ``premium``   USD-M perp premium index 1m klines (perp vs spot basis).
* ``perp``      USD-M perp 1m klines (volume, taker buys).
* ``funding``   USD-M funding rate settlements.
* ``metrics``   USD-M 5-minute open interest and long/short ratios (daily files).

Only historical files are read. The live futures API is geo-blocked from this PC
(HTTP 451); nothing here tries to work around that.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from meridian.ingestion.store import atomic_write_parquet

logger = logging.getLogger(__name__)
BASE = "https://data.binance.vision/data"
AGG_COLUMNS = ["agg_id", "price", "qty", "first_id", "last_id", "time", "buyer_maker",
               "best_match"]
KLINE_COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                 "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume",
                 "ignore"]


@dataclass(frozen=True)
class Dataset:
    name: str
    url: Callable[[str, str], str]            # (symbol, period) -> path under BASE
    period: str                               # "monthly" or "daily"
    process: Callable[[zipfile.ZipFile, dict], pd.DataFrame]


def _has_header(first_line: bytes) -> bool:
    head = first_line.split(b",")[0].strip()
    try:
        float(head)
        return False
    except ValueError:
        return True


def _read_csv(z: zipfile.ZipFile, names: list[str], **kw) -> Iterator[pd.DataFrame]:
    member = z.namelist()[0]
    with z.open(member) as fh:
        header = _has_header(fh.readline())
    with z.open(member) as fh:
        yield from pd.read_csv(fh, header=0 if header else None, names=names,
                               usecols=range(len(names)),
                               chunksize=kw.pop("chunksize", 5_000_000), **kw)


def _to_ms(t: pd.Series) -> pd.Series:
    """Binance switched spot timestamps to microseconds in 2025; normalize to ms."""
    t = t.astype("int64")
    return t // 1000 if t.iloc[0] > 10 ** 14 else t


# --------------------------------------------------------------- aggTrades
def trades_minutes(z: zipfile.ZipFile, ctx: dict) -> pd.DataFrame:
    """Per-minute order-flow summary of one month of aggTrades, aggregated chunk by chunk.

    ``ctx["thresholds"]`` = (large, huge) trade sizes from the previous month; if absent
    (first month), they come from this month's first chunk. This month's own quantiles
    are returned in ``ctx["own"]`` for the next month.
    """
    minutes, seconds, sample = [], [], []
    last_sign = None
    thr = ctx.get("thresholds")
    for chunk in _read_csv(z, AGG_COLUMNS[:7], dtype={"price": "float64", "qty": "float64"}):
        t = _to_ms(chunk["time"]).to_numpy()
        quote = (chunk["price"] * chunk["qty"]).to_numpy()
        if thr is None:
            thr = (float(np.quantile(quote, 0.95)), float(np.quantile(quote, 0.995)))
        sample.append(quote[::50])
        buy = ~chunk["buyer_maker"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
        sign = np.where(buy, 1, -1)
        flips = np.r_[0 if last_sign is None else int(sign[0] != last_sign),
                      (sign[1:] != sign[:-1]).astype(int)]
        last_sign = sign[-1]
        buy_q = np.where(buy, quote, 0.0)
        sell_q = quote - buy_q
        large, huge = quote >= thr[0], quote >= thr[1]
        frame = pd.DataFrame({
            "n": 1, "buy_q": buy_q, "sell_q": sell_q,
            "buy_q_large": buy_q * large, "sell_q_large": sell_q * large,
            "buy_q_huge": buy_q * huge, "sell_q_huge": sell_q * huge, "flips": flips})
        minutes.append(frame.groupby((t // 60_000) * 60_000).sum())
        seconds.append(pd.Series(1, index=t // 1000).groupby(level=0).sum())
    out = pd.concat(minutes).groupby(level=0).sum()
    per_sec = pd.concat(seconds).groupby(level=0).sum()
    sec_min = (per_sec.index.to_numpy() // 60) * 60_000
    out["sq_1s"] = pd.Series(per_sec.to_numpy() ** 2.0, index=sec_min).groupby(level=0).sum()
    ten = per_sec.groupby(per_sec.index.to_numpy() // 10).sum()
    ten_min = (ten.index.to_numpy() * 10 // 60) * 60_000
    out["sq_10s"] = pd.Series(ten.to_numpy() ** 2.0, index=ten_min).groupby(level=0).sum()
    out = out.fillna(0.0)
    out["large_threshold"], out["huge_threshold"] = thr
    allq = np.concatenate(sample)
    ctx["own"] = (float(np.quantile(allq, 0.95)), float(np.quantile(allq, 0.995)))
    out.index.name = "timestamp"
    return out.reset_index()


# ------------------------------------------------------------------ klines
def klines(z: zipfile.ZipFile, ctx: dict) -> pd.DataFrame:
    df = pd.concat(_read_csv(z, KLINE_COLUMNS))
    df = df.rename(columns={"open_time": "timestamp"})
    df["timestamp"] = _to_ms(df["timestamp"])
    keep = ["timestamp", "open", "high", "low", "close", "quote_volume", "count",
            "taker_buy_quote_volume"]
    return df[keep].astype({c: "float64" for c in keep[1:]})


def funding(z: zipfile.ZipFile, ctx: dict) -> pd.DataFrame:
    df = pd.concat(_read_csv(z, ["calc_time", "interval_hours", "rate"]))
    return pd.DataFrame({"timestamp": _to_ms(df["calc_time"]),
                         "rate": df["rate"].astype("float64")})


def metrics(z: zipfile.ZipFile, ctx: dict) -> pd.DataFrame:
    names = ["create_time", "symbol", "oi", "oi_value", "top_account_ls", "top_position_ls",
             "account_ls", "taker_ls_vol"]
    df = pd.concat(_read_csv(z, names))
    out = pd.DataFrame({"timestamp": pd.to_datetime(df["create_time"], utc=True)
                        .dt.as_unit("ms").astype("int64")})
    for c in names[2:]:
        out[c] = pd.to_numeric(df[c], errors="coerce")
    return out


DATASETS = {
    "trades": Dataset("trades", lambda s, p: f"spot/monthly/aggTrades/{s}/{s}-aggTrades-{p}.zip",
                      "monthly", trades_minutes),
    "premium": Dataset("premium", lambda s, p: f"futures/um/monthly/premiumIndexKlines/{s}/1m/"
                       f"{s}-1m-{p}.zip", "monthly", klines),
    "perp": Dataset("perp", lambda s, p: f"futures/um/monthly/klines/{s}/1m/{s}-1m-{p}.zip",
                    "monthly", klines),
    "funding": Dataset("funding", lambda s, p: f"futures/um/monthly/fundingRate/{s}/"
                       f"{s}-fundingRate-{p}.zip", "monthly", funding),
    "metrics": Dataset("metrics", lambda s, p: f"futures/um/daily/metrics/{s}/"
                       f"{s}-metrics-{p}.zip", "daily", metrics),
}


# ---------------------------------------------------------------- download
def fetch(url: str, retries: int = 5, timeout: float = 120) -> bytes | None:
    """GET with retries; None on 404 (file not published)."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            err = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            err = exc
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"download failed after {retries} tries: {url}: {err}")


def fetch_to(url: str, path: Path, retries: int = 5) -> bool:
    """Stream a large file to ``path``; False on 404."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=300) as r, open(path, "wb") as fh:
                while block := r.read(1 << 22):
                    fh.write(block)
            return True
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            err = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            err = exc
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"download failed after {retries} tries: {url}: {err}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def periods(kind: str, start: str, end: str) -> list[str]:
    if kind == "monthly":
        return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(start, end, freq="D")]


def out_dir(root: Path, dataset: str, symbol: str) -> Path:
    return root / "bulk" / dataset / symbol


def sync(root: Path, dataset: str, symbol: str, start: str, end: str,
         tmp: Path | None = None) -> dict:
    """Download, verify and convert every missing period; returns counts."""
    ds = DATASETS[dataset]
    out = out_dir(root, dataset, symbol)
    out.mkdir(parents=True, exist_ok=True)
    tmp = tmp or (root / "bulk" / "_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    done = missing = 0
    prev_quantiles = None
    for period in periods(ds.period, start, end):
        target = out / f"{period}.parquet"
        sidecar = out / f"{period}.json"
        if target.exists():
            done += 1
            if sidecar.exists():
                prev_quantiles = tuple(json.loads(sidecar.read_text())["own"])
            continue
        url = f"{BASE}/{ds.url(symbol, period)}"
        checksum = fetch(url + ".CHECKSUM")
        if checksum is None:
            missing += 1
            continue
        expected = checksum.decode().split()[0]
        zpath = tmp / f"{dataset}_{symbol}_{period}.zip"
        t0 = time.perf_counter()
        if not fetch_to(url, zpath):
            missing += 1
            continue
        if sha256(zpath) != expected:
            zpath.unlink()
            raise RuntimeError(f"checksum mismatch for {url}")
        ctx: dict = {} if prev_quantiles is None else {"thresholds": prev_quantiles}
        with zipfile.ZipFile(zpath) as z:
            frame = ds.process(z, ctx)
        atomic_write_parquet(target, frame)
        if "own" in ctx:
            sidecar.write_text(json.dumps({"own": ctx["own"]}))
            prev_quantiles = ctx["own"]
        zpath.unlink()
        done += 1
        logger.info("%s %s %s: %d rows (%.0fs)", dataset, symbol, period, len(frame),
                    time.perf_counter() - t0)
    return {"done": done, "missing": missing}


def load(root: Path, dataset: str, symbol: str) -> pd.DataFrame:
    files = sorted(out_dir(root, dataset, symbol).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {dataset} data for {symbol}; run `meridian bulk`")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def unzip_bytes(data: bytes) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BytesIO(data))
