"""Bulk archive processing on hand-made files (no network)."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from meridian.ingestion import bulk

T0 = 1_700_000_040_000          # a minute boundary (ms)


def zipped(text: str, name: str = "x.csv") -> zipfile.ZipFile:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, text)
    buf.seek(0)
    return zipfile.ZipFile(buf)


def trades_csv(header: bool) -> str:
    rows = [  # agg_id, price, qty, first, last, time(ms), buyer_maker, best_match
        (1, 100.0, 1.0, 1, 1, T0 + 100, "False", "True"),     # taker buy 100
        (2, 100.0, 2.0, 2, 2, T0 + 200, "False", "True"),     # taker buy 200 (no flip)
        (3, 100.0, 50.0, 3, 3, T0 + 1500, "True", "True"),    # taker sell 5000 (flip)
        (4, 100.0, 1.0, 4, 4, T0 + 60_500, "False", "True"),  # next minute, buy (flip)
    ]
    lines = ["agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,"
             "is_buyer_maker,is_best_match"] if header else []
    lines += [",".join(map(str, r)) for r in rows]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("header", [True, False])
def test_trades_minutes_hand_checked(header):
    ctx = {"thresholds": (1000.0, 4000.0)}
    out = bulk.trades_minutes(zipped(trades_csv(header)), ctx).set_index("timestamp")
    m0, m1 = out.loc[T0], out.loc[T0 + 60_000]
    assert (m0["n"], m0["buy_q"], m0["sell_q"]) == (3, 300.0, 5000.0)
    assert m0["sell_q_large"] == 5000.0 and m0["sell_q_huge"] == 5000.0
    assert m0["buy_q_large"] == 0.0
    assert m0["flips"] == 1 and m1["flips"] == 1                # flip carried across rows
    assert m0["sq_1s"] == 2 ** 2 + 1 ** 2                       # seconds: 2 trades, 1 trade
    assert m0["sq_10s"] == 3 ** 2
    assert ctx["own"][0] > 0


def test_microsecond_timestamps_are_normalized():
    us = trades_csv(False).replace(str(T0 + 100), str((T0 + 100) * 1000))
    us = us.replace(str(T0 + 200), str((T0 + 200) * 1000))
    us = us.replace(str(T0 + 1500), str((T0 + 1500) * 1000))
    us = us.replace(str(T0 + 60_500), str((T0 + 60_500) * 1000))
    out = bulk.trades_minutes(zipped(us), {"thresholds": (1e3, 4e3)})
    assert out["timestamp"].tolist() == [T0, T0 + 60_000]


def test_klines_funding_metrics_parse():
    kl = bulk.klines(zipped(f"{T0},1,2,0.5,1.5,10,{T0 + 59999},15,3,4,6,0\n"), {})
    assert kl.iloc[0]["close"] == 1.5 and kl.iloc[0]["taker_buy_quote_volume"] == 6
    fr = bulk.funding(zipped(f"calc_time,funding_interval_hours,last_funding_rate\n"
                             f"{T0},8,0.0001\n"), {})
    assert fr.iloc[0]["rate"] == pytest.approx(1e-4)
    me = bulk.metrics(zipped("create_time,symbol,sum_open_interest,sum_open_interest_value,"
                             "count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,"
                             "count_long_short_ratio,sum_taker_long_short_vol_ratio\n"
                             "2023-11-14 22:14:00,BTCUSDT,10,1000,1.1,1.2,1.3,0.9\n"), {})
    assert me.iloc[0]["timestamp"] == pd.Timestamp("2023-11-14 22:14", tz="UTC").value // 10**6
    assert np.isclose(me.iloc[0]["taker_ls_vol"], 0.9)


def test_sync_verifies_checksums_and_resumes(tmp_path, monkeypatch):
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as z:
        z.writestr("f.csv", "calc_time,funding_interval_hours,last_funding_rate\n"
                            f"{T0},8,0.0001\n")
    data = payload.getvalue()
    good = bulk.hashlib.sha256(data).hexdigest()
    calls = []

    def fake_fetch(url, retries=5, timeout=120):
        calls.append(url)
        return f"{good}  f.zip".encode() if "2024-02" not in url else b"0" * 64 + b"  f.zip"

    def fake_fetch_to(url, path, retries=5):
        path.write_bytes(data)
        return True
    monkeypatch.setattr(bulk, "fetch", fake_fetch)
    monkeypatch.setattr(bulk, "fetch_to", fake_fetch_to)
    assert bulk.sync(tmp_path, "funding", "BTCUSDT", "2024-01", "2024-01")["done"] == 1
    n = len(calls)
    assert bulk.sync(tmp_path, "funding", "BTCUSDT", "2024-01", "2024-01")["done"] == 1
    assert len(calls) == n                                       # resumed: nothing fetched
    with pytest.raises(RuntimeError, match="checksum"):
        bulk.sync(tmp_path, "funding", "BTCUSDT", "2024-02", "2024-02")
    assert not list((tmp_path / "bulk" / "_tmp").glob("*.zip"))   # bad file removed
