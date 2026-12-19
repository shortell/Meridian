from meridian.ingestion.process import months_needing_processing, process_series
from meridian.ingestion.schema import PROCESSED_COLUMNS, ms_to_timestamp
from tests.conftest import T0, TF, TF_MS, make_candles

SYM = "BTC/USDT"
NOW = T0 + 1_000 * TF_MS


def _seed(raw_store, n=300, corrupt_index=None):
    df = make_candles(T0, n)
    if corrupt_index is not None:
        df.loc[corrupt_index, "high"] = df.loc[corrupt_index, "low"] - 1
    df["fetched_at"] = ms_to_timestamp(T0)
    raw_store.upsert(TF, SYM, df)
    return df


def test_processing_drops_invalid_rows_and_metadata(raw_store, processed_store):
    _seed(raw_store, corrupt_index=7)
    res = process_series(raw_store, processed_store, TF, SYM, now_ms=NOW)
    assert (res.rows, res.dropped, res.months_written) == (299, 1, 2)
    out = processed_store.read(TF, SYM)
    assert list(out.columns) == list(PROCESSED_COLUMNS)
    assert ms_to_timestamp(T0 + 7 * TF_MS) not in set(out["timestamp"])


def test_processing_is_idempotent(raw_store, processed_store):
    _seed(raw_store)
    process_series(raw_store, processed_store, TF, SYM, now_ms=NOW)
    again = process_series(raw_store, processed_store, TF, SYM, now_ms=NOW)
    assert again.months_written == 0
    assert again.months_checked == 2


def test_months_needing_processing(raw_store, processed_store):
    _seed(raw_store)
    assert months_needing_processing(raw_store, processed_store, TF, SYM) is None
    process_series(raw_store, processed_store, TF, SYM, now_ms=NOW)
    assert months_needing_processing(raw_store, processed_store, TF, SYM) == ["2024-02"]
    assert months_needing_processing(raw_store, processed_store, TF, SYM,
                                     touched={"2024-01"}) == ["2024-01", "2024-02"]
