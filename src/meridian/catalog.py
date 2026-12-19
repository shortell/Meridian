"""DuckDB query layer over the Parquet store.

Uses an in-memory DuckDB connection with views over the Parquet files, so there is no
database file to keep in sync and no file locking between readers and the collector.

Views:
    ohlcv              processed (validated, complete) candles - use this for research
    raw_ohlcv          raw candles as fetched, including ``fetched_at``
    collection_log     ingestion audit log (if any runs have happened)
    validation_issues  latest ``meridian validate`` report (if it has been run)

Candle views expose ``exchange``, ``timeframe``, ``symbol`` (e.g. ``BTC/USDT``) and
``asset`` (e.g. ``BTC``) columns. All timestamps are UTC.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from meridian.ingestion.schema import EXTRA_COLUMNS

_EMPTY_CANDLES_SQL = (
    "SELECT NULL::VARCHAR AS exchange, NULL::VARCHAR AS timeframe, NULL::VARCHAR AS symbol, "
    "NULL::VARCHAR AS asset, NULL::TIMESTAMPTZ AS timestamp, "
    "NULL::DOUBLE AS open, NULL::DOUBLE AS high, NULL::DOUBLE AS low, NULL::DOUBLE AS close, "
    "NULL::DOUBLE AS volume, "
    + ", ".join(f"NULL::DOUBLE AS {c}" for c in EXTRA_COLUMNS)
    + "{extra} WHERE false"
)


def _sql_path(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def _create_candle_view(
    con: duckdb.DuckDBPyConnection, name: str, root: Path, *, raw: bool
) -> None:
    base = root / "ohlcv"
    has_files = base.exists() and any(base.rglob("*.parquet"))
    if not has_files:
        extra = ", NULL::TIMESTAMPTZ AS fetched_at" if raw else ""
        con.execute(f"CREATE OR REPLACE VIEW {name} AS {_EMPTY_CANDLES_SQL.format(extra=extra)}")
        return
    pattern = _sql_path(base / "**" / "*.parquet")
    con.execute(f"""
        CREATE OR REPLACE VIEW {name} AS
        SELECT exchange,
               timeframe,
               replace(symbol, '-', '/') AS symbol,
               split_part(symbol, '-', 1) AS asset,
               * EXCLUDE (exchange, timeframe, symbol, month)
        FROM read_parquet('{pattern}', hive_partitioning = true, hive_types_autocast = false)
    """)


def register_views(con: duckdb.DuckDBPyConnection, data_root: Path) -> None:
    data_root = Path(data_root)
    _create_candle_view(con, "ohlcv", data_root / "processed", raw=False)
    _create_candle_view(con, "raw_ohlcv", data_root / "raw", raw=True)
    log_path = data_root / "meta" / "collection_log.jsonl"
    if log_path.exists() and log_path.stat().st_size > 0:
        con.execute(f"""
            CREATE OR REPLACE VIEW collection_log AS
            SELECT * FROM read_json_auto('{_sql_path(log_path)}', format = 'newline_delimited')
        """)
    report = data_root / "meta" / "validation_issues.parquet"
    if report.exists():
        con.execute(f"CREATE OR REPLACE VIEW validation_issues AS "
                    f"SELECT * FROM read_parquet('{_sql_path(report)}')")


def connect(data_root: Path) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB connection with Meridian's views registered (UTC session)."""
    con = duckdb.connect(":memory:")
    con.execute("SET TimeZone = 'UTC'")
    register_views(con, data_root)
    return con
