# Meridian

A modular cryptocurrency portfolio research and **paper-trading** system. The project
specification and roadmap live in [`AGENTS.md`](AGENTS.md).

**Status: Milestone 1 - Market Data Foundation.** Meridian currently downloads, validates,
stores and queries OHLCV candles. There is no strategy, model, portfolio or execution code
yet, and the system never places orders.

---

## Quick start

Prerequisites: [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv can install it).
**No exchange account or API keys are needed.**

```powershell
uv sync                         # create .venv and install dependencies
uv run meridian ingest          # download full 15m history for BTC, ETH, SOL, BNB, XRP (~5-10 min)
uv run meridian status          # what is stored, coverage %, how fresh it is
uv run meridian validate        # data-quality report
uv run meridian live            # keep collecting new candles (Ctrl+C to stop)
```

## Data source

| | |
|---|---|
| Exchange | Binance spot, via CCXT |
| Endpoint | `https://data-api.binance.vision` (Binance's official public, market-data-only mirror) |
| Quote currency | USDT (pairs `BTC/USDT`, `ETH/USDT`, ...) |
| Authentication | None |
| History (15m) | BTC/ETH from 2017-08, BNB 2017-11, XRP 2018-05, SOL 2020-08 |

Why this source: Binance's main API (`api.binance.com`) returns HTTP 451 to US users, but
the read-only mirror is reachable and provides the deepest, longest, single-venue history
for all five assets. On Coinbase, BNB-USD only starts in Oct 2025 and is thinly traded.
Kraken's API only serves the last 720 candles. The exchange is a setting, so switching to
another CCXT exchange is a config change (see *Known limitations*).

## Commands

All commands take `--config PATH` (default: `$MERIDIAN_CONFIG`, then `config/settings.yaml`)
and `--log-level`.

| Command | Purpose |
|---|---|
| `meridian ingest [--assets BTC ETH] [--timeframes 15m 1h] [--start 2021-01-01] [--no-process]` | Download history or bring the store up to date. It is restartable and idempotent, so you can run it any time. `--start` earlier than the stored data extends history backwards. |
| `meridian live [--max-cycles N]` | Runs continuously. It wakes 10 s after every candle close and syncs new candles. Its first cycle catches up on anything missed while it was stopped. |
| `meridian process` | Rebuilds the processed layer from raw data. Normally automatic; use it after changing validation rules. |
| `meridian validate [--show N]` | Checks all raw data, prints a summary and saves `data/meta/validation_issues.parquet`. |
| `meridian status` | Candles, first/last timestamp, coverage % and lag per series. `lag_min` is measured from the last candle's *open* time, so 15-30 min is normal for 15m candles. |
| `meridian query "SQL"` | Runs SQL against the DuckDB views (see below). |

### Running the live collector

`uv run meridian live` runs in the foreground; stop it with Ctrl+C. It can safely be stopped
and restarted at any time, because the next start catches up automatically. To keep it
running unattended on Windows, start it from Task Scheduler at log-on. Use
`uv run --directory C:\path\to\Meridian meridian live` as the action and enable *restart on
failure*.

Only one process writes at a time. A writer lock (`data/meta/collector.lock`) makes
`meridian ingest` wait for, or skip around, a running live cycle. Readers (DuckDB,
`status`, `query`) never need the lock.

## Configuration

Everything lives in [`config/settings.yaml`](config/settings.yaml): exchange and endpoint,
assets, timeframes, start date, grace period, retries, page size and the data directory.
Relative paths are resolved against the YAML file's own folder. Unknown keys are rejected
so typos fail loudly.

Environment variables: `MERIDIAN_CONFIG` (optional path to a settings file). No secrets are
used. `.env` is already gitignored for when future milestones need keys.

## How it works

```
CCXT source â”€â”€â–º sync (paging, complete candles only) â”€â”€â–º RAW Parquet â”€â”€â–º process (drop invalid rows) â”€â”€â–º PROCESSED Parquet
   â”‚ retries + backoff                                       â”‚                                              â”‚
   â”‚ rate limiting                                           â””â”€â”€ conflicts / errors â”€â”€â–º collection_log.jsonl â”‚
   â”” read-only, no credentials                                                                              â–¼
                                                                                              DuckDB views (in-memory)
```

Source layout (`src/meridian/`):

| Module | Responsibility |
|---|---|
| `config.py` | Pydantic-validated settings loaded from YAML |
| `ingestion/schema.py` | Canonical candle columns, timeframe grid maths, UTC helpers |
| `ingestion/source.py` | `MarketDataSource` protocol (the only thing the pipeline depends on) |
| `ingestion/ccxt_source.py` | CCXT implementation: mirror URL, Binance extended fields, retries |
| `ingestion/retry.py` | Capped exponential backoff for transient network/rate-limit errors |
| `ingestion/store.py` | Partitioned Parquet store: idempotent upserts, conflict detection, atomic writes |
| `ingestion/sync.py` | Backfill and incremental update (shared by `ingest` and `live`) |
| `ingestion/validation.py` | Data-quality checks and gap detection |
| `ingestion/process.py` | Raw to processed layer |
| `ingestion/live.py` | Candle-boundary scheduler for continuous collection |
| `ingestion/locks.py` | OS-level single-writer lock (auto-released if the process dies) |
| `ingestion/collection_log.py` | Append-only JSON Lines audit log |
| `catalog.py` | DuckDB views over the Parquet files |
| `cli.py` | `meridian` command |

### Correctness guarantees

- **UTC everywhere.** `timestamp` is the candle *open* time as a timezone-aware UTC
  value with millisecond precision. DuckDB sessions are set to UTC.
- **No incomplete candles.** A candle is stored only when `open + interval + grace <= now`
  (grace defaults to 10 s). The forming candle that exchanges return is always discarded.
- **Restartable.** The resume point is the newest candle actually on disk, so there is no
  separate checkpoint to drift. Data is flushed every 20,000 rows and on errors, so an
  interrupted download resumes where it stopped.
- **Idempotent.** Rows are keyed by timestamp. Re-downloading identical candles changes
  nothing on disk (files are not even rewritten).
- **Revisions are audited.** Each update re-fetches the last stored candle
  (`overlap_candles`). If the exchange returns different values for an existing candle,
  the new values are stored and the old/new values are logged as a `conflict` event.
- **Atomic writes.** Files are written to a temp file and swapped in, so readers never
  see half-written data.
- **No fabricated data.** Gaps (exchange outages, listings) are reported by `validate`,
  never filled.
- **Read-only by construction.** The source only exposes `fetch_ohlcv`. The CCXT client
  is created without credentials and refuses to start if any are present.

### Validation checks

| Check | Severity | Effect |
|---|---|---|
| `missing_value`: NaN in OHLCV | error | dropped from processed |
| `non_positive_price`: price <= 0 | error | dropped |
| `inconsistent_high_low`: high < max(open, close), low > min(open, close), or low > high | error | dropped |
| `negative_volume` | error | dropped |
| `misaligned_timestamp`: not on the interval grid | error | dropped |
| `duplicate_timestamp` | error | dropped (last copy kept) |
| `incomplete_candle`: not yet closed | error | dropped |
| `gap`: missing candles between first and last | warning | reported only |

## Data layout

`data/` is gitignored. Partitions are Hive-style, so DuckDB exposes them as columns.

```
data/
â”œâ”€â”€ raw/ohlcv/exchange=binance/timeframe=15m/symbol=BTC-USDT/month=2024-01/part.parquet
â”œâ”€â”€ processed/ohlcv/...            same layout, validated candles, no fetch metadata
â””â”€â”€ meta/
    â”œâ”€â”€ collection_log.jsonl       audit log: runs, per-series results, conflicts, errors
    â”œâ”€â”€ validation_issues.parquet  latest `meridian validate` report
    â”œâ”€â”€ collector.lock             single-writer lock
    â””â”€â”€ logs/<command>.log         rotating text logs (UTC)
```

Columns: `timestamp, open, high, low, close, volume, quote_volume, trade_count,
taker_buy_base_volume, taker_buy_quote_volume`. Raw data adds `fetched_at`. The last
four columns are Binance-specific; other exchanges leave them NaN. Volume is in the base
asset; `quote_volume` is in USDT.

Full 15m history for the five assets is about 1.5 M rows per layer, about 170 MB on disk for
raw and processed together. The first download takes about 6 minutes (about 1,500 requests).

## Querying with DuckDB

Views: `ohlcv` (processed, use this for research), `raw_ohlcv`, `collection_log` and
`validation_issues`. Candle views add `exchange`, `timeframe`, `symbol` (`BTC/USDT`) and
`asset` (`BTC`) columns.

```powershell
uv run meridian query "SELECT asset, count(*) AS candles, min(timestamp) AS first, max(timestamp) AS last FROM ohlcv GROUP BY asset ORDER BY asset"
```

From Python or a notebook:

```python
from meridian.catalog import connect
from meridian.config import load_settings

con = connect(load_settings().paths.data_root)

# Hourly closes for BTC and ETH over the last 30 days
df = con.sql("""
    SELECT time_bucket(INTERVAL 1 HOUR, timestamp) AS hour, asset, last(close ORDER BY timestamp) AS close
    FROM ohlcv
    WHERE asset IN ('BTC', 'ETH') AND timeframe = '15m'
      AND timestamp >= now() - INTERVAL 30 DAY
    GROUP BY ALL ORDER BY hour, asset
""").df()
```

More examples:

```sql
-- Daily OHLCV resampled from 15m candles
SELECT asset, date_trunc('day', timestamp) AS day,
       first(open ORDER BY timestamp) AS open, max(high) AS high,
       min(low) AS low, last(close ORDER BY timestamp) AS close, sum(volume) AS volume
FROM ohlcv WHERE timeframe = '15m' GROUP BY ALL ORDER BY asset, day;

-- Largest data gaps found by the last `meridian validate`
SELECT symbol, timestamp, end_timestamp, count FROM validation_issues
WHERE issue_type = 'gap' ORDER BY count DESC LIMIT 10;

-- Recent collection errors
SELECT ts, symbol, message FROM collection_log WHERE level = 'error' ORDER BY ts DESC LIMIT 20;

-- Plain DuckDB without Meridian (e.g. the duckdb CLI)
SELECT * FROM read_parquet('data/processed/ohlcv/**/*.parquet', hive_partitioning = true)
LIMIT 5;
```

## Tests

```powershell
uv run pytest                    # unit tests: offline, deterministic (fake exchange + fake clock)
uv run pytest -m integration     # end-to-end against the live public Binance mirror
uv run ruff check src tests      # lint
```

Unit tests cover:

- timeframe and UTC maths, and config validation;
- idempotent and conflicting upserts, atomic writes and month partitioning;
- every validation check and gap detection;
- pagination, excluding incomplete candles and the grace period;
- resuming an interrupted download to the same data as an uninterrupted one;
- backward history extension and revision auditing;
- per-series failure isolation;
- live scheduling, failure recovery and lock contention;
- retry/backoff, DuckDB views and the CLI.

Integration tests download two days of real data for all five assets and check:

- pagination, alignment, completeness and Binance extra fields;
- no validation errors, DuckDB views and idempotent re-runs;
- one real live catch-up cycle.

## Known limitations

- **Terms of service:** Binance's terms exclude US persons from its services. Meridian
  only reads public market data from Binance's official read-only mirror and never
  trades, but you should decide whether you are comfortable with this. Switching to
  Coinbase means setting `exchange.id: coinbase`, removing `url_overrides`/`ccxt_options`,
  `quote_currency: USD` and a non-null `ingestion.start`. That shortens BNB/SOL/XRP history.
- **USDT, not USD:** prices are USDT-denominated, so USDT/USD de-pegs are not modelled.
- **Historical gaps:** Binance had maintenance outages that hit all pairs at once. The longest
  was 2018-02-08/09, about 33 hours. Every gap of 2 hours or more falls between 2017 and 2021.
  Coverage is 99.8-99.96% per asset. Gaps appear as `gap` warnings (`meridian validate`) and
  are not filled; the feature pipeline must handle them explicitly.
- **REST polling, not streaming:** live collection fetches each candle about 10 s after
  it closes. Tick and order-book streams are planned for Phase 2.
- **Local clock:** "complete" is judged by this PC's clock. Keep Windows time sync enabled;
  the 10 s grace absorbs small drift.
- **Windows file locks:** a file swap can fail while another program (e.g. Excel or a DuckDB
  CLI session) holds a Parquet file open. Writes retry briefly and then fail; the next run
  catches up.
- **Earliest-history default:** `start: null` means "from the exchange's first candle".
  Binance supports this, but other exchanges may need an explicit `start`.
- **Timeframes** must evenly divide one day (1m ... 1d). Weekly/monthly candles are not supported.

## Roadmap

1. **Market data foundation** (done)
2. Feature pipeline
3. Baseline strategies and portfolio constraints
4. Backtesting engine, metrics and benchmarks
5. Paper broker and live paper-trading loop
6. Streamlit dashboard
7. Predictive models (linear and LightGBM, walk-forward evaluation, MLflow)
