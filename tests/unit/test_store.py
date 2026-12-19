import pandas as pd

from meridian.ingestion.schema import ms_to_timestamp, timestamps_to_ms
from tests.conftest import T0, TF, TF_MS, make_candles

SYM = "BTC/USDT"


def _raw(df: pd.DataFrame, fetched_ms: int = T0) -> pd.DataFrame:
    df = df.copy()
    df["fetched_at"] = ms_to_timestamp(fetched_ms)
    return df


def test_upsert_splits_by_month_and_reads_back(raw_store):
    candles = make_candles(T0, 300)  # 2024-01-30 .. 2024-02-02
    result = raw_store.upsert(TF, SYM, _raw(candles))
    assert result.inserted == 300
    assert raw_store.months(TF, SYM) == ["2024-01", "2024-02"]
    path = raw_store.month_path(TF, SYM, "2024-01")
    assert "exchange=fake" in path.as_posix()
    assert "symbol=BTC-USDT" in path.as_posix()

    back = raw_store.read(TF, SYM)
    assert len(back) == 300
    assert str(back["timestamp"].dt.tz) == "UTC"
    pd.testing.assert_frame_equal(back[list(candles.columns)], candles)
    first, last = raw_store.bounds(TF, SYM)
    assert first == ms_to_timestamp(T0)
    assert last == ms_to_timestamp(T0 + 299 * TF_MS)
    assert raw_store.list_series() == [(TF, SYM)]
    assert raw_store.row_count(TF, SYM) == 300


def test_upsert_is_idempotent_and_does_not_rewrite(raw_store):
    candles = make_candles(T0, 50)
    raw_store.upsert(TF, SYM, _raw(candles))
    path = raw_store.month_path(TF, SYM, "2024-01")
    mtime = path.stat().st_mtime_ns

    again = raw_store.upsert(TF, SYM, _raw(candles, fetched_ms=T0 + 999_999))
    assert (again.inserted, again.updated, again.unchanged) == (0, 0, 50)
    assert path.stat().st_mtime_ns == mtime
    # The original fetch time is preserved for unchanged candles.
    assert (raw_store.read(TF, SYM)["fetched_at"] == ms_to_timestamp(T0)).all()


def test_upsert_detects_and_applies_revisions(raw_store):
    candles = make_candles(T0, 10)
    raw_store.upsert(TF, SYM, _raw(candles))
    revised = candles.iloc[[3]].copy()
    revised["close"] += 0.5
    revised = pd.concat([revised, make_candles(T0 + 10 * TF_MS, 2)], ignore_index=True)

    result = raw_store.upsert(TF, SYM, _raw(revised, fetched_ms=T0 + 1))
    assert (result.inserted, result.updated, result.conflict_count) == (2, 1, 1)
    conflict = result.conflicts[0]
    assert conflict["new"]["close"] == conflict["old"]["close"] + 0.5
    stored = raw_store.read(TF, SYM)
    assert len(stored) == 12
    assert stored.loc[3, "close"] == candles.loc[3, "close"] + 0.5


def test_read_range_is_half_open(raw_store):
    raw_store.upsert(TF, SYM, _raw(make_candles(T0, 300)))
    start, end = ms_to_timestamp(T0 + 10 * TF_MS), ms_to_timestamp(T0 + 200 * TF_MS)
    part = raw_store.read(TF, SYM, start=start, end=end)
    assert len(part) == 190
    assert part["timestamp"].iloc[0] == start
    assert timestamps_to_ms(part["timestamp"]).max() == T0 + 199 * TF_MS


def test_no_temp_files_left_behind(raw_store):
    raw_store.upsert(TF, SYM, _raw(make_candles(T0, 300)))
    leftovers = [p for p in raw_store.root.rglob("*") if p.name.endswith(".tmp")]
    assert leftovers == []


def test_replace_month(processed_store):
    candles = make_candles(T0, 20)
    assert processed_store.replace_month(TF, SYM, "2024-01", candles) is True
    assert processed_store.replace_month(TF, SYM, "2024-01", candles) is False  # unchanged
    assert processed_store.replace_month(TF, SYM, "2024-01", candles.iloc[0:0]) is True
    assert processed_store.months(TF, SYM) == []


def test_empty_store(raw_store):
    assert raw_store.bounds(TF, SYM) == (None, None)
    assert raw_store.read(TF, SYM).empty
    assert raw_store.list_series() == []
