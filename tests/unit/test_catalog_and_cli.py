from pathlib import Path

import yaml

from meridian import cli
from meridian.catalog import connect
from meridian.ingestion.sync import run_ingest
from tests.conftest import T0, TF, TF_MS, FakeClock, FakeSource

NOW = T0 + 3 * 96 * TF_MS + 7 * 60_000


def _ingest(settings, raw_store, processed_store):
    return run_ingest(FakeSource(FakeClock(NOW)), raw_store, processed_store,
                      symbols=settings.symbols, timeframes=[TF], now_ms=NOW,
                      page_limit=100, grace_ms=10_000)


def test_views_query_stored_data(settings, raw_store, processed_store):
    _ingest(settings, raw_store, processed_store)
    con = connect(settings.paths.data_root)
    rows = con.sql("""
        SELECT asset, symbol, timeframe, exchange, count(*) AS n, min(timestamp) AS first
        FROM ohlcv GROUP BY ALL ORDER BY asset
    """).fetchall()
    assert [(r[0], r[1], r[2], r[3], r[4]) for r in rows] == [
        ("BTC", "BTC/USDT", "15m", "fake", 288), ("ETH", "ETH/USDT", "15m", "fake", 288)]
    assert str(rows[0][5]) == "2024-01-30 00:00:00+00:00"
    raw_count = con.execute("SELECT count(*) FROM raw_ohlcv WHERE fetched_at IS NOT NULL")
    assert raw_count.fetchone()[0] == 576
    month_cols = [c for c in con.sql("SELECT * FROM ohlcv LIMIT 1").columns if c == "month"]
    assert month_cols == []


def test_views_exist_when_store_is_empty(tmp_path):
    con = connect(tmp_path / "nothing")
    assert con.execute("SELECT count(*) FROM ohlcv").fetchone()[0] == 0
    assert con.execute("SELECT count(*) FROM raw_ohlcv").fetchone()[0] == 0


def _write_config(settings, tmp_path: Path) -> Path:
    cfg = tmp_path / "settings.yaml"
    cfg.write_text(yaml.safe_dump({
        "exchange": {"id": "fake"},
        "ingestion": {"assets": ["BTC", "ETH"], "timeframes": [TF]},
        "paths": {"data_root": str(settings.paths.data_root)},
    }))
    return cfg


def test_cli_validate_status_query(settings, raw_store, processed_store, tmp_path, capsys):
    _ingest(settings, raw_store, processed_store)
    cfg = str(_write_config(settings, tmp_path))

    assert cli.main(["--config", cfg, "validate"]) == 0
    assert "No issues found." in capsys.readouterr().out
    assert settings.paths.validation_report.exists()

    assert cli.main(["--config", cfg, "status"]) == 0
    out = capsys.readouterr().out
    assert "BTC/USDT" in out and "ETH/USDT" in out

    assert cli.main(["--config", cfg, "query", "SELECT count(*) AS n FROM ohlcv"]) == 0
    assert "576" in capsys.readouterr().out

    assert cli.main(["--config", cfg, "process"]) == 0
    assert "0/2 month file(s) rewritten" in capsys.readouterr().out


def test_cli_query_reports_sql_errors_cleanly(settings, tmp_path, capsys):
    cfg = str(_write_config(settings, tmp_path))
    assert cli.main(["--config", cfg, "query", "SELEC nonsense"]) == 2
    assert "SQL error" in capsys.readouterr().err


def test_cli_reports_bad_config(tmp_path, capsys):
    assert cli.main(["--config", str(tmp_path / "missing.yaml"), "status"]) == 2
    assert "could not load settings" in capsys.readouterr().err
