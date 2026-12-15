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
uv run meridian ingest          # download 1m history since 2020-08-11 for BTC, ETH, SOL, BNB, XRP (~1.2 h)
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
| Stored interval | **1 minute** (15m, 1h, 4h, ... are derived from it; see *Other intervals*) |
| History | Fixed start **2020-08-11** (SOL's listing, so all five assets are present), growing forward |
| Research / hold-out | Research through 2024-12-31; **2025-01-01 onward is the final hold-out** (see `AGENTS.md` §11) |

Why this source: Binance's main API (`api.binance.com`) returns HTTP 451 to US users, but
the read-only mirror is reachable and provides deep, complete single-venue history for all
five assets (available back to 2017-2020 if the start date is ever moved earlier). On Coinbase, BNB-USD only starts in Oct 2025 and is thinly traded.
Kraken's API only serves the last 720 candles. The exchange is a setting, so switching to
another CCXT exchange is a config change (see *Known limitations*).

## Commands

All commands take `--config PATH` (default: `$MERIDIAN_CONFIG`, then `config/settings.yaml`)
and `--log-level`.

| Command | Purpose |
|---|---|
| `meridian ingest [--assets BTC ETH] [--timeframes 1m] [--start 2021-01-01] [--no-process]` | Download history or bring the store up to date. It is restartable and idempotent, so you can run it any time. `--start` earlier than the stored data extends history backwards. |
| `meridian live [--max-cycles N]` | Runs continuously. It wakes 10 s after every candle close (every minute for 1m, i.e. 5 small requests a minute) and syncs new candles. Its first cycle catches up on anything missed while it was stopped. |
| `meridian process` | Rebuilds the processed layer from raw data. Normally automatic; use it after changing validation rules. |
| `meridian validate [--show N]` | Checks all raw data, prints a summary and saves `data/meta/validation_issues.parquet`. |
| `meridian status` | Candles, first/last timestamp, coverage % and lag per series. `lag_min` is measured from the last candle's *open* time, so 1-2 min is normal for 1m candles. |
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
CCXT source ──► sync (paging, complete candles only) ──► RAW Parquet ──► process (drop invalid rows) ──► PROCESSED Parquet
   │ retries + backoff                                       │                                              │
   │ rate limiting                                           └── conflicts / errors ──► collection_log.jsonl │
   └ read-only, no credentials                                                                              ▼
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
| `ingestion/resample.py` | Derive 15m/1h/4h bars from 1m, flagging missing minutes |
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
├── raw/ohlcv/exchange=binance/timeframe=1m/symbol=BTC-USDT/month=2024-01/part.parquet
├── processed/ohlcv/...            same layout, validated candles, no fetch metadata
└── meta/
    ├── collection_log.jsonl       audit log: runs, per-series results, conflicts, errors
    ├── validation_issues.parquet  latest `meridian validate` report
    ├── collector.lock             single-writer lock
    └── logs/<command>.log         rotating text logs (UTC)
```

Columns: `timestamp, open, high, low, close, volume, quote_volume, trade_count,
taker_buy_base_volume, taker_buy_quote_volume`. Raw data adds `fetched_at`. The last
four columns are Binance-specific; other exchanges leave them NaN. Volume is in the base
asset; `quote_volume` is in USDT.

1m history since 2020-08-11 for the five assets is about 3.34 M rows per asset (about 16.7 M
in total), about 1.7 GB on disk for raw and processed together. A full download from scratch
takes roughly 1.2 hours (about 17,000 requests); after that, updates fetch only new minutes.

## Other intervals (15m, 1h, 4h, ...)

Only 1m candles are stored. Higher intervals are built from them on demand, so every
interval comes from one source of truth and they can never disagree. An integration test
confirms that derived 15m and 1h bars exactly match Binance's own 15m/1h candles.

```python
from meridian.config import load_settings
from meridian.ingestion.resample import load_candles
from meridian.ingestion.store import OhlcvStore

settings = load_settings()
store = OhlcvStore.processed(settings.paths.processed_dir, settings.exchange.id)
bars = load_candles(store, "BTC/USDT", "1h", start="2025-01-01", end="2025-02-01")
```

Derived bars have the usual candle columns plus three quality columns:

| Column | Meaning |
|---|---|
| `source_candles` | 1m candles that went into the bar (60 for a full 1h bar) |
| `missing_candles` | expected minus actual. Non-zero during exchange outages or a mid-bar listing. |
| `is_complete` | `missing_candles == 0` |

A bar that is **still forming** is never returned: it only appears once all of its minutes
have closed. Bars with missing minutes are kept and flagged, never filled. Downstream code
decides whether to use them.

A bar with **no** minutes at all, for example the 13:00 hour during the 2023-03-24 outage,
is absent rather than present with empty values. Code that needs a regular time grid must
treat a missing timestamp as a gap.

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
    WHERE asset IN ('BTC', 'ETH') AND timeframe = '1m'
      AND timestamp >= now() - INTERVAL 30 DAY
    GROUP BY ALL ORDER BY hour, asset
""").df()
```

More examples:

```sql
-- Quick daily OHLCV for ad-hoc exploration (for research code prefer load_candles,
-- which also flags bars with missing minutes)
SELECT asset, date_trunc('day', timestamp) AS day,
       first(open ORDER BY timestamp) AS open, max(high) AS high,
       min(low) AS low, last(close ORDER BY timestamp) AS close, sum(volume) AS volume,
       count(*) AS minutes
FROM ohlcv WHERE timeframe = '1m' GROUP BY ALL ORDER BY asset, day;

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
- retry/backoff, DuckDB views and the CLI;
- resampling: aggregation rules, flagging missing minutes, dropping forming bars and UTC alignment.

Integration tests download three hours of real 1m data for all five assets and check:

- pagination, alignment, completeness and Binance extra fields;
- no validation errors, DuckDB views and idempotent re-runs;
- derived 15m/1h bars exactly match Binance's native 15m/1h candles;
- one real live catch-up cycle.

## Known limitations

- **Terms of service:** Binance's terms exclude US persons from its services. Meridian
  only reads public market data from Binance's official read-only mirror and never
  trades, but you should decide whether you are comfortable with this. Switching to
  Coinbase means setting `exchange.id: coinbase`, removing `url_overrides`/`ccxt_options`,
  `quote_currency: USD` and a non-null `ingestion.start`. That shortens BNB/SOL/XRP history.
- **USDT, not USD:** prices are USDT-denominated, so USDT/USD de-pegs are not modelled.
- **Historical gaps:** since 2020-08-11 there are 10 gaps (about 24 hours in total), all
  Binance outages that hit every pair at once. Nine are in 2020-21; the longest is about
  4.7 hours (2021-04-25 04:01-08:44 UTC). Since 2022 the only gap is 80 minutes on 2023-03-24.
  Coverage is 99.957% per asset. Gaps appear as `gap` warnings (`meridian validate`) and are
  never filled; the feature pipeline must handle them explicitly.
- **REST polling, not streaming:** live collection fetches each candle about 10 s after
  it closes. Tick and order-book streams are planned for Phase 2.
- **Local clock:** "complete" is judged by this PC's clock. Keep Windows time sync enabled;
  the 10 s grace absorbs small drift.
- **Windows file locks:** a file swap can fail while another program (e.g. Excel or a DuckDB
  CLI session) holds a Parquet file open. Writes retry briefly and then fail; the next run
  catches up.
- **History starts 2020-08-11:** this covers the 2020-21 bull market, the 2022 crash and
  everything after, but not the 2018 crash. Binance has older data for BTC, ETH, BNB and XRP.
  To include it, set an earlier `ingestion.start` (or pass `--start`); `ingest` extends
  history backwards without touching what is already stored.
- **Timeframes** must evenly divide one day (1m ... 1d). Weekly/monthly candles are not supported.

## Roadmap

1. **Market data foundation** (done)
2. Feature pipeline
3. Baseline strategies and portfolio constraints
4. Backtesting engine, metrics and benchmarks
5. Paper broker and live paper-trading loop
6. Streamlit dashboard
7. Predictive models (linear and LightGBM, walk-forward evaluation, MLflow)
