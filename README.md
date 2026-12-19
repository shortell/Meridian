# Meridian

A modular cryptocurrency portfolio research and **paper-trading** system. The project
specification and roadmap live in [`AGENTS.md`](AGENTS.md).

**Status: Milestone 7 - Forecast models.** Meridian downloads, validates and stores OHLCV
candles, and builds point-in-time features, forward-return targets and a volume-weighted
market index. Three baseline strategies turn features into desired weights; a portfolio
manager applies the risk limits and plans trades with a reason for each. A backtester
simulates them over history, and a live paper trader runs the same code every hour on
real prices with simulated fills. A read-only Streamlit dashboard shows the paper
portfolio, live prices and backtest results. Forecast models for 5 minutes to 3 days
re-predict every minute and are drawn on a live chart; they do not trade yet. **Meridian never
places real orders:** it has no exchange credentials and no live broker.
Open questions and assumptions to review are in [`docs/review-log.md`](docs/review-log.md).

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
uv run meridian features build  # features + targets + market index (~15 s)
uv run meridian features report # correlation / PCA / IC diagnostics on research data
uv run meridian decide --strategy momentum --at 2024-06-01T12:00 --holdings BTC=0.4
uv run meridian backtest        # all strategies vs benchmarks, 2020-08 to 2024 (~3 min)
uv run meridian paper run       # live paper trading, one decision per hour (Ctrl+C to stop)
uv run meridian paper status    # paper portfolio: equity, positions, recent fills
uv run meridian dashboard       # dashboard at http://localhost:8501 (+ live forecast chart)
uv run meridian models dataset  # minute features + targets for the forecast models (~1 min)
uv run meridian models evaluate # walk-forward test of every horizon (~15 min)
uv run meridian models train    # final models for live use (~5 min)
uv run meridian predict run     # live forecasts alone (the dashboard starts these for you)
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
| `meridian features build [--assets ...]` | Rebuilds the feature, target and market-index tables from stored 1m candles (full rebuild, about 15 s). |
| `meridian features status` | Shows what the stored feature set contains: range, assets, features by group, targets, build commit. |
| `meridian features report [--horizon 24h] [--start DATE] [--holdout]` | Correlated pairs, PCA and information coefficients per feature. Research period only unless `--holdout` is given (final evaluation only). |
| `meridian backtest [--strategies ...] [--start DATE] [--end DATE] [--label X] [--no-save] [--holdout]` | Simulates the strategies (and each again under every `backtest.variants` setting) over the research period, prints metrics and per-year returns against the benchmarks, and saves everything under `data/backtests/`. `--holdout` evaluates 2025+ instead: do that once, at the very end. |
| `meridian paper run [--max-steps N] [--no-sync]` | Live paper trading: decides once an hour (about 75 s after each hour) on real prices, fills are simulated. Downloads new candles itself, so `meridian live` is not needed alongside it. Restart any time; missed hours are not traded retroactively. |
| `meridian paper step [--no-sync]` | Makes the decision for the latest hour if it hasn't been made (for schedulers such as Windows Task Scheduler). |
| `meridian paper status [--fills N]` | Paper portfolio: equity and P&L at the latest price, cash, positions with average cost and unrealized P&L, risk state, recent fills. |
| `meridian paper reset-kill-switch [--yes]` | After the kill switch halted trading and you have reviewed why: resumes trading and restarts the all-time peak at the current equity. Without `--yes` it only explains what would happen. |
| `meridian models dataset` | Builds the minute-level research dataset (features every 5 minutes, targets for every horizon) from candles before the hold-out. |
| `meridian models evaluate [--horizons ...] [--no-mlflow]` | Walk-forward test of ridge and LightGBM per horizon on 2022-2024; prints metrics on real forward returns and which model each horizon uses; logs to MLflow. |
| `meridian models train` | Refits the selected models on all research data and makes them the live bundle. |
| `meridian models status` | Shows the live bundle and its walk-forward results. |
| `meridian predict run [--port 8765] [--no-store]` | Live forecasts: re-predicts every horizon each minute and pushes candles and forecasts to the local chart. Display only. |
| `meridian dashboard [--port 8501] [--address localhost] [--headless] [--no-forecasts]` | Opens the read-only Streamlit dashboard and, if models are trained, starts the live forecasts in the background (log: `data/meta/logs/forecasts.log`). They stop when the dashboard stops; one already running is reused. It listens on this PC only by default; `--address 0.0.0.0` shares it on your network. |
| `meridian decide [--strategy NAME] [--at TIME] [--holdings BTC=0.3 ...] [--json]` | Shows one decision at a past hour: desired, target and post-trade weights, each trade with its reason, skipped trades and estimated cost. Starts from all cash unless `--holdings` is given. `--json` prints the full audit record. |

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
├── meta/
│   ├── collection_log.jsonl       audit log: runs, per-series results, conflicts, errors
│   ├── validation_issues.parquet  latest `meridian validate` report
│   ├── collector.lock             single-writer lock
│   └── logs/<command>.log         rotating text logs (UTC)
├── features/1h/
│   ├── features.parquet           one row per (time, asset); time = decision time (bar close)
│   ├── targets.parquet            forward returns - FUTURE data, never a model input
│   ├── market_index.parquet       index level, divisor and constituent weights
│   └── manifest.json              config, data range, feature catalog, git commit
├── paper/<portfolio>/
│   ├── state.json                 account, risk state, last committed decision (the commit)
│   ├── equity.parquet             equity, cash and weights at each decision
│   ├── fills.parquet              trade ledger;  rejections.parquet
│   └── decisions.jsonl            audit record of every decision
└── backtests/<UTC time>_research/
    ├── manifest.json              period, config, feature-set version, git commit
    ├── metrics.parquet / .csv     one row per strategy run and benchmark
    ├── periods.parquet            per-year return, Sharpe and drawdown
    ├── benchmarks.parquet         benchmark equity curves
    └── <strategy>/                equity.parquet, fills.parquet (trade ledger),
                                   rejections.parquet, decisions.jsonl.gz (audit trail)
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

## Features (Milestone 2)

`meridian features build` turns 1m candles into a table with one row per asset per hour.

**Timing.** A row's `time` is the *decision time*: the close of the 1h bar it describes.
Every value in that row uses only candles that had closed by then. The 1h bars are derived
from 1m candles; a bar missing any minute counts as incomplete and is blanked (NaN), never
filled. Rolling windows need every bar present, so one missing minute blanks the 24h
features for 25 hours and the 7d ones for 7 days. Before a coin lists there are no rows.

**Scale-free.** Raw prices and raw volumes never appear. Features are log returns, ratios
to moving averages, ranges divided by price, and volumes relative to their own history.
Tests check that multiplying every price by 1000, or every volume by 7, or one coin's price
by 1000, leaves every feature unchanged.

| Group | Features |
|---|---|
| momentum | `ret_1h/4h/24h/7d`, `sma_ratio_24h/7d`, `ema_ratio_24h_7d`, `rsi_14h` |
| volatility | `vol_24h/7d`, `vol_ratio_24h_7d`, `rv_bar`, `rv_24h` (from 1m returns), `downside_share_24h` (semivariance), `realized_skew_24h`, `atr_24h_pct`, `range_bar` |
| volume | `rel_volume_24h_7d`, `volume_z_7d`, `taker_imbalance_bar/24h` (order flow), `illiquidity_ratio_24h_7d` (Amihud), `trade_size_ratio_24h_7d` |
| cross_asset | `ret_vs_btc_24h`, `corr_btc_7d`, `beta_btc_7d`, `ret_vs_index_24h`, `corr_index_7d`, `beta_index_7d` |
| market | `index_ret_24h/7d`, `index_vol_24h`, `btc_index_weight`, `breadth_24h`, `dispersion_24h` |
| calendar | `hour_sin/cos`, `dow_sin/cos`, `is_weekend` (UTC, at decision time) |

Descriptions of every feature are in `manifest.json` and `src/meridian/features/definitions.py`.

**Targets** are stored in a separate file because they contain the future. For each
horizon (1h, 4h, 24h): `fwd_ret_{h}` (the real, tradeable log return), `fwd_ret_{h}_voladj`
(divided by `vol_24h`, known at decision time) and `fwd_smooth_{h}` (log of the average
close over the next h hours against the current close; experiment only).

**Hold-out guard.** `load_features()` and `features report` drop rows from 2025-01-01
onward by default, and blank any target whose horizon reaches past that date (a 24h target
at 2024-12-31 12:00 would otherwise contain 2025 prices). Using hold-out data needs an
explicit `include_holdout=True` / `--holdout`.

**Market index.** An S&P-style benchmark of the five coins:

- Each coin's weight is proportional to its trailing 90-day USDT volume, measured strictly
  before each rebalance.
- It rebalances quarterly (Jan, Apr, Jul and Oct 1, 00:00 UTC).
- No coin may exceed 35%; any excess is shared pro rata among the rest.
- A coin needs 30 days of history to join, so SOL entered in October 2020.
- A divisor keeps the level continuous across rebalances. Between rebalances, weights
  drift with prices.
- The index starts at 100 on 2020-10-01.
- If any constituent's bar is missing, that hour's level is NaN.

Over 2020-10 to 2024 it closed at about 1,319. Its hourly correlation with BTC is 0.91, and
its volatility is 73% a year against BTC's 63%. Equal weighting is a config option.

**Scaling** (`features/scaling.py`) is not applied to stored data. Three interchangeable
options are provided for the model milestone:

- `ModelTypeScaler`: pass-through for tree models; for linear models, percentile clipping
  plus a z-score. It has fitted parameters, so it must be fit on each training window only.
- `RollingZScore`: per-asset, trailing window only.
- `CrossSectionalRank`: ranks the assets against each other at each timestamp, scaled to
  [-1, 1].

**First report** (research data 2020-08 to 2024, 24h horizon):

- The strongest single features have |IC| of about 0.04-0.06.
  - High market volatility and dispersion come before higher returns (+0.064, +0.046).
  - Broad, recent market-wide rallies come before weaker returns: `breadth_24h` -0.058,
    `index_ret_24h` -0.050, `ret_24h` -0.047. This is short-term reversal.
- The rough noise level is about 0.03, so these signals are weak.
- 7-day momentum, calendar and order-flow features show no 24h signal on their own.
- The features fall into a few correlated clusters; PCA needs 13 components for 80% of the
  variance.

## Strategies and portfolio rules (Milestone 3)

**Strategies** (`src/meridian/strategies/`) see only the feature rows of one decision time,
so they cannot use future data. Each returns the weights it wants *as if fully invested*;
it knows nothing about cash reserves, caps or costs.

| Strategy | Rule |
|---|---|
| `equal_weight` | 1/N of every listed asset. |
| `momentum` | Ranks assets by `ret_7d` (configurable). Holds the top 3 at 1/3 each, but only those with a positive score; unfilled slots stay in cash. |
| `volatility_adjusted` | Weights proportional to 1 / `vol_7d` (inverse volatility). |

If a strategy cannot evaluate an asset (a required feature is blank, for example after an
exchange outage), it reports the asset as *unknown*. The portfolio manager then holds that
position unchanged rather than selling it.

Momentum re-ranks once a week (Monday 00:00 UTC, `rerank_every`) and holds its picks in
between, so the portfolio manager only corrects drift. If a scheduled re-rank finds a
missing score, it retries each hour until all scores are present. Momentum is the only
strategy with state (its picks); the backtester resets it before every run.

**Portfolio manager** (`src/meridian/portfolio/manager.py`) is independent of the
strategy. Each hour it:

1. **Checks risk** (details under *Risk layers* below). The kill switch, if tripped,
   sells everything and halts; otherwise the drawdown overlay may shrink the invested
   part.
2. **Sets targets.** Desired weights are scaled to the 90% investable budget (10% USDT
   reserve) and capped at 30% per asset. Excess over a cap goes pro rata to the other
   holdings, and to cash if they are all capped too.
3. **Forces corrections.** Selling always happens for the kill switch, for an asset
   that drifted above 32% (cap plus 2% tolerance), or when cash fell below 8%.
4. **Filters discretionary trades:**
   - Changes smaller than 2% of equity are skipped (a full exit is always allowed).
   - When a model supplies expected returns, a buy needs an expected return above the
     0.9% round-trip cost. The baselines supply none.
   - Discretionary traded value is capped at 50% of equity per hour; trades are scaled
     down together.
   - Orders under 10 USDT are skipped.

So a decision does not imply a trade. Every decision produces an audit record of inputs,
targets, exposure, trades and skipped trades, each with a reason. All limits are in the
`portfolio`, `costs` and `strategies` sections of `config/settings.yaml`.

### Risk layers (Milestone 4b)

Each layer can only reduce exposure and is enforced outside the strategy:

| Layer | Default | What it does |
|---|---|---|
| Drawdown scaling | **on**: 15% -> 35%, floor 50%, 180-day peak | Full size until the drawdown from the highest equity of the last 180 days reaches 15%, then linearly down to half size at 35%. Size grows back as equity recovers. |
| Kill switch | **on**: 75% from the all-time peak | Sells everything and halts. It never resets by itself: run `meridian paper reset-kill-switch --yes` after reviewing. It is meant to catch a broken system, so it sits beyond every drawdown seen in 2020-2024. |
| Volatility targeting | off (target 50%) | Scales the book so its estimated volatility (per-asset `vol_7d`, one-factor correlation through `corr_btc_7d`) stays at or below the target. |
| Legacy circuit breaker | off | The original rule: cash for 7 days at a 15% drawdown, then restart. |

Why: the 15% breaker tripped 32-39 times in 2020-2024 and cut returns 3-4x, because a
15% drawdown is ordinary for crypto. `experiments/risk_overlay.py` tested 12 settings on
all three strategies, chose on 2020-08 to 2022 and checked on 2023-2024. Results and
reasoning are in `docs/review-log.md` (entries 31-37).

## Backtesting (Milestone 4)

`meridian backtest` replays every research hour (2020-08-11 to 2024-12-31) for each
strategy:

1. value the account at the last price at hour T;
2. the strategy decides from the features at T;
3. the portfolio manager plans trades;
4. orders fill through the execution simulator at the **1m close one minute after T**,
   sells first. They never fill at the price the decision was based on, and a missing
   fill price rejects the order rather than using an old price.

The execution simulator (`src/meridian/execution/`) charges 0.05% slippage on the price
and a 0.40% fee on the filled value. It tracks average cost and realized P&L, and will be
reused unchanged by the Milestone 5 paper broker, so backtests and paper trading cannot
disagree on costs.

**Metrics:** total and annualized return, volatility, Sharpe, Sortino, max drawdown,
Calmar, average exposure, trade count, turnover, fees, win rate (share of profitable
sells), and annualized excess return and information ratio against BTC and the market
index. Risk metrics use daily returns annualized over 365 days with a zero risk-free
rate.

**Benchmarks** (fully invested, ignoring the portfolio limits on purpose):

- `btc_hold`: BTC bought once.
- `equal_weight_hold`: 1/N bought once and never rebalanced.
- `market_index`: the S&P-style index, without costs.

**Walk-forward:** the baselines have nothing to fit, so they run continuously and results
are broken down per calendar year (`backtest.period`). `walk_forward_splits()` provides
expanding or rolling train/test windows for Milestone 7's models.

**Variants:** `backtest.variants` names extra runs of every strategy with some portfolio
settings changed, saved as `<strategy>@<variant>`. The default `no_overlay` turns every
risk layer off, so the layers' effect is measured, not assumed. Runs execute in parallel
(`backtest.workers`); the default six take about 4.5 minutes.

**Results with the default risk layers** (research period; hold-out untouched):

| | Total | CAGR | Sharpe | Max DD | Avg exposure |
|---|---|---|---|---|---|
| equal_weight / @no_overlay | +1,927% / +2,327% | 98% / 107% | 1.54 / 1.46 | 64% / 76% | 75% / 89% |
| momentum (weekly) / @no_overlay | +641% / +1,150% | 58% / 78% | 1.17 / 1.32 | 54% / 53% | 50% / 57% |
| volatility_adjusted / @no_overlay | +1,239% / +1,309% | 81% / 83% | 1.43 / 1.30 | 62% / 73% | 76% / 89% |
| btc_hold | +688% | 60% | 1.10 | 77% | |
| equal_weight_hold | +1,256% | 81% | 1.21 | 75% | |
| market_index | +1,222% | 84% | 1.24 | 78% | |

These are in-sample numbers from one bull-bear-bull cycle, not forecasts.

## Paper trading (Milestone 5)

`meridian paper run` trades the strategy in `paper.strategy` (default `equal_weight`) as
the portfolio `paper.portfolio`, starting with 10,000 simulated USDT. About 75 seconds
after each hour (T), it:

1. downloads new 1m candles (same code as `meridian live`);
2. computes features for hour T from the last 400 days of 1m candles, using the same code
   as the research feature store;
3. lets the strategy decide;
4. lets the portfolio manager apply the limits, with its risk state (peak equity, circuit
   breaker) loaded from disk;
5. fills orders through the `PaperBroker` at the 1m close at T + 1 minute.

Steps 3-5 use exactly the same code path as the backtester. A test checks that paper steps
reproduce the backtest's equity and fills exactly.

**Safety.**

- `paper.mode` can only be `paper`.
- The broker has no network code and no credentials.
- A fill can never be dated before its decision.

**Restarts.** Each hour's ledger rows are written first; then `state.json` is replaced
atomically, and that write is the commit.

- If the process dies in between, the uncommitted rows are rolled back on the next
  start and the hour is redone, so trades are never counted twice.
- Hours missed while stopped are not traded retroactively: the trader acts on the latest
  hour only.
- Momentum's weekly picks are rebuilt after a restart by replaying earlier hours.

**Stale data.** If the latest hour's candles aren't available (exchange or network
outage), no decision is made, and the next step tries again.

**Switching strategy** requires a new `paper.portfolio` name; the trader refuses to
continue a portfolio under a different strategy.

`paper.feature_lookback_days` (400) must cover the 7-day feature windows *and* the
market index's 90-day volume lookback before the last two quarterly rebalances
(at least about 200 days).

## Dashboard (Milestone 6)

`meridian dashboard` opens a read-only Streamlit app (`dashboard/app.py`). It reads what
the trading system wrote (paper portfolios, backtest runs, stored candles) through
`src/meridian/dashboard/data.py` and contains no trading logic. Valuation and metrics come
from the same modules the CLI uses.

| Tab | Shows |
|---|---|
| Paper portfolio | Value and P&L, available cash, realized P&L, fees, risk state (with a warning and the reset command if the kill switch halted trading); equity curve and drawdown; allocation incl. cash; daily and cumulative returns; open positions with average cost and unrealized P&L; trade history; every decision with the reason for each trade or skip |
| Live market | When `meridian predict run` is running: the live forecast chart (below). Otherwise the stored 1m prices for a chosen coin |
| Backtests | Pick a saved run: equity curves (log scale) and drawdowns for strategies, variants (e.g. `@no_overlay`) and benchmarks; full metrics table; return by year |

Charts follow a validated colorblind-safe palette:

- Colors follow the entity: BTC is always the same blue, and filtering never repaints
  the remaining series.
- A variant run (`strategy@variant`) shares its strategy's color and is drawn dashed.
- Gains are blue and losses red.
- Every chart has a hover tooltip and a table view.

The live price chart only shows what is stored, so run `meridian paper run` (or
`meridian live`) to keep it current.

## Forecast models (Milestone 7)

Seven horizons, one model set each: **5m, 15m, 30m, 1h, 4h, 24h and 3 days**. They are
display-only: nothing here places or changes a trade (AGENTS.md section 11, decision 2).

**Minute features** (`src/meridian/features/minute.py`, separate from the hourly trading
features). There are 46 scale-free features, recomputed for every closed minute:

- returns over 1m to 7d;
- volatility over 15m to 7d, plus downside share, skew and range;
- volume, taker-buy imbalance, illiquidity and trade size;
- BTC- and market-relative returns and correlation;
- market breadth and dispersion;
- time of day and week.

Only candles that have closed are used. Windows up to 60 minutes need every minute; longer
ones tolerate 5% missing, so one exchange outage doesn't blank a 7-day feature for a week.

**Research families** (added in research Stage 6; see "Research program" below). Return and
volatility models get different extras, because a family can help one and hurt the other.
They are set under `models` in `config/settings.yaml`:

- return models: `fragility` (absorption ratio, market autocorrelation and variance
  trend) at 1h, 4h and 24h; `memory` (30-90 day returns, trend strength, distance to 30-
  and 90-day highs and lows) at 4h. Other horizons use the base set only;
- volatility models, every horizon: `leadlag` (BTC and market lead-lag, idiosyncratic
  moves), `ranges` (Parkinson and Rogers-Satchell volatility, jump share, fat tails) and
  `liquidity` (Corwin-Schultz and Abdi-Ranaldo spread estimates).

**Targets.** Each target looks forward from the close at `t`. Models learn the
**volatility-adjusted** return: the forward log return divided by vol_24h x sqrt(minutes).
That is a z-score, so one model design fits every horizon. A volatility model per horizon
learns how volatile the next period will be relative to the last 24 hours.

**Models** (`src/meridian/models/`):

- ridge (training-window clipping and scaling);
- LightGBM, heavily regularized, with early stopping;
- their average;
- a "predict zero" baseline that all of them must beat.

LightGBM's predictions are calibrated on held-back data at the end of each training
window, so the size of a forecast is honest. Weak-signal models get the order of moves
right but overstate their size. The model's constant average drift is not treated as
skill.

**Walk-forward:** six-month test periods from 2022-01-01 to the hold-out. Each period
trains on every earlier row whose target was already known (an expanding window, purged
by the horizon). Models are scored on **real forward returns**: rank correlation (IC),
cross-sectional IC, hit rate, error vs predicting zero, and per-period stability. Each
horizon uses its best model. It is labelled **skill** only if its IC is positive in most
test periods with a t-stat of at least 2; otherwise "no demonstrated skill". "Best" is the
highest Newey-West t-stat of the daily IC (about 1,000 test days), with days on which a
model forecasts nothing counted as zero, so going quiet when unsure earns nothing
(review-log entry 60). Runs are
saved under `data/models/evaluations/` and logged to MLflow (`data/mlflow.db`; browse with
`uv run mlflow ui --backend-store-uri sqlite:///data/mlflow.db`).

**Walk-forward results** (2022-01 to 2024-12, 7 six-month periods; run
`20261218T023626Z`, with the research families). IC is the rank correlation between
forecast and real forward return; t is the daily-IC t-stat; "hit" is how often a non-zero
forecast had the right sign; "vol corr" is the volatility model's correlation with
realized volatility:

| Horizon | Model used | IC | Positive periods | t-stat | Hit | Vol corr | Label |
|---|---|---|---|---|---|---|---|
| 5m | LightGBM | 0.046 | 7/7 | 28.0 | 52.2% | 0.579 | skill |
| 15m | LightGBM | 0.047 | 6/7 | 22.2 | 52.6% | 0.669 | skill |
| 30m | LightGBM | 0.050 | 6/7 | 22.2 | 52.7% | 0.678 | skill |
| 1h | LightGBM | 0.049 | 5/7 | 15.4 | 53.0% | 0.665 | skill |
| 4h | LightGBM | 0.048 | 4/7 | 10.6 | 53.2% | 0.625 | skill |
| 24h | ridge + LightGBM | 0.020 | 4/7 | 6.1 | 50.9% | 0.616 | skill |
| 3d | LightGBM | 0.039 | 2/7 | 0.6 | 52.5% | 0.640 | no demonstrated skill |

Against the base-feature run (`20261216T050235Z`): IC rose at 1h (0.047 to 0.049, with one
more period active) and at 4h (0.046 to 0.048), and the volatility models improved at
every horizon. The 24h model is new to the "skill" label because the selection statistic
changed, not because it got much better; its IC is still only 0.02.

Read these modestly:

- An IC of 0.04-0.05 is a real but small edge.
- Typical forecasts are 0.01-0.2%, well under the 0.9% round-trip cost. That is why they
  don't trade.
- At 4h, LightGBM's calibration found no usable signal in 3 of the 7 periods (1h: 2) and
  forecast exactly zero there. So "4/7 positive" means 4 periods with signal and 3 with
  no call.
- Ridge is weaker everywhere (IC about 0.01).
- The volatility models work well: correlation 0.57-0.67 with realized volatility, and
  they explain 36-54% more than assuming the last 24 hours repeats.
- The strongest inputs are recent returns (short-term reversal), time of day and week,
  and price versus short moving averages.

**Live chart.** `meridian dashboard` starts it; see the Live market tab, or open
http://localhost:8765 directly. To run it without the dashboard, use `meridian predict run`.

- Every ~2 seconds it polls the latest candles. The candle still forming is shown but
  never used by a model.
- About 10 seconds after each minute closes, it recomputes features and predicts every
  horizon (about 2 s). It keeps 91 days of candles, enough for the longest research
  family (`memory`, 90 days). Each prediction becomes a price forecast with a band from
  the volatility model. The band is scaled per horizon so that it covered 68% of outcomes
  over the last year of walk-forward tests: a plain ±1 sigma covered 65-77% depending on
  the horizon (review-log entry 62). `meridian models status` shows each horizon's
  feature families and band scale.
- Candles and forecasts are **pushed** to the browser (Server-Sent Events), and the chart
  only appends them. Nothing reloads, and zoom and scroll are kept.
- Two forecast panels: the next hour on 1m candles, and the next days on 1h candles. Only
  the newest forecast is drawn, from the latest candle forward.
- **Monte Carlo panel** (between the two): simulated price paths from recursive models,
  one per step size. Choose the step in the **Step** menu: 1m, 5m, 15m, 30m, 1h, 4h,
  24h or 3d. Each model forecasts its next bar from its last few bars, adds a random shock
  sized like its past errors, then feeds that bar back in and repeats. Longer steps reach
  further: by default 1m x 60 = 1 hour, 15m x 32 = 8 hours, 4h x 42 = a week, and
  3d x 20 = two months. Up to 1,000 paths and 240 steps are allowed.
  - Candles are drawn at the step's bar size, aligned to the run, and real candles arrive
    on top as time passes.
  - On the right: a histogram of where the paths end, on the same price axis, with the
    median, the 5th and 95th percentiles, and the live price.
  - Below: the live price's percentile among the paths. A new run starts when the last
    bar closes, and the last 10 runs' end percentiles are listed. If the paths are
    realistic, those percentiles spread evenly from 0 to 100.
  - **How honest the spread is (2022-2024 tests):**
    - 1m: 54 / 81 / 92% of outcomes fell inside the 50 / 80 / 95% ranges.
    - Longer steps: 39-48 / 65-74 / 84-91%, so the ranges are somewhat too narrow.
    - Beyond the first few steps the paths have no directional edge over pure noise.
    - 3d has no forecast skill at all and runs on noise only.
    - A volatility ceiling (2x the starting level; 3x at 4h) stops the few paths that
      used to spiral when big simulated shocks fed on each other.

    Read the panel as a range, not a call (review-log entries 68-73).
  - Train or refresh the path models with the command below (or add `--steps 1m 15m` for
    some), then restart the forecasts:

    ```
    uv run meridian models montecarlo
    ```
- A table shows every horizon's latest forecast, range, walk-forward IC and skill label.
- Every forecast is appended to `data/predictions/<date>.jsonl`, a growing forward-test
  record.
- The server listens on this PC only and is read-only. The chart library is TradingView
  Lightweight Charts 5.4 (Apache-2.0), stored in the repo with its license.

## Trading on forecasts (Milestone 8, research result: not adopted)

`meridian models backtest` backtests three forecast strategies against the baselines and
benchmarks. It uses the walk-forward forecasts of the latest `models evaluate` run: every
forecast in 2022-2024 comes from a model trained only on earlier data, so the backtest is
out-of-sample.

```
uv run --no-sync meridian models backtest
```

- **Forecast feed** (`models/feed.py`): expected 24h return = a non-negative stacking of
  the 1h, 4h and 24h models' forecasts. It is refit each month on outcomes that had
  already happened.
- **Strategies** (`strategies/forecast.py`, settings under `strategies.forecast`), all
  fixed before any result was seen:
  - `forecast_gate` holds coins with a positive forecast and buys only when the forecast
    beats the 0.9% round trip (the spec read literally);
  - `forecast_hold` gates on a smoothed forecast x a 7-day expected hold;
  - `forecast_tilt` is equal weight tilted toward better forecasts;
  - `forecast_tilt_weekly` (added in research Stage 6) is the same tilt, recomputed only
    on Mondays and held between.

Result, 2022-01-01 to 2024-12-30, 0.45% per trade:

| Strategy | Total | Sharpe | Max DD | Fees paid |
|---|---|---|---|---|
| forecast_gate | -28.3% | -0.57 | 36.8% | $5,531 |
| forecast_hold | -7.6% | 0.01 | 44.6% | $2,574 |
| forecast_tilt | -7.3% | 0.15 | 59.0% | $5,383 |
| equal_weight | +76.3% | 0.63 | 59.8% | $316 |
| momentum | +41.5% | 0.49 | 41.8% | $3,481 |
| BTC buy-and-hold | +100.8% | 0.69 | 67.4% | - |

The forecasts carry real information before costs: at zero cost `forecast_tilt` made
+128% against equal weight's +89%. But that value comes from many small, quick trades.
At 0.05% fee + 0.05% slippage (0.2% round trip, about the cheapest retail spot pricing)
the tilt only ties equal weight, and the other two still lose. **No forecast strategy is
used for trading.** Forecasts stay display-only, as in Milestone 7. See review-log
entries 52-54.

**Re-run with the research families** (research Stage 6, backtest `20261218T023412Z`,
same period and costs):

| Strategy | Total | Sharpe | Max DD | Fees paid |
|---|---|---|---|---|
| forecast_gate | -9.5% | -0.11 | 36.2% | $3,310 |
| forecast_hold | +5.4% | 0.18 | 37.8% | $2,703 |
| forecast_tilt | -13.5% | 0.10 | 58.0% | $5,521 |
| forecast_tilt_weekly | +36.7% | 0.45 | 58.2% | $1,623 |
| equal_weight | +76.3% | 0.63 | 59.8% | $316 |

Trading weekly cuts fees by 70% and is the best forecast strategy, but it still trails
equal weight. A cost sweep (diagnostic only, not used to choose anything) shows why:

| Cost per trade (fee + 0.05% slippage) | forecast_tilt | forecast_tilt_weekly | equal_weight |
|---|---|---|---|
| 0.05% (slippage only) | +91.9% | +74.1% | +77.7% |
| 0.10% | +69.8% | +67.5% | +78.4% |
| 0.20% | +38.8% | +59.0% | +81.0% |

The value in the forecasts is short-lived. The hourly tilt beats equal weight only when
trading is almost free, and by Monday's rebalance the 24h forecast is too stale to beat
equal weight at any cost. The better walk-forward ICs also did not turn into more
tradeable value: the hourly tilt made +92% before fees with these forecasts, against +128%
with the base set. **Forecasts remain display-only** (review-log entry 65).

## Research program (feature lab)

A pre-registered search for better inputs (plan and sources: `docs/research-notes.md`;
every result, including failures: `docs/review-log.md` entries 46-65). Every candidate
feature family is judged by one harness on the 2022-2024 walk-forward, never on the 2025+
hold-out:

- the daily IC of base + family against the base set alone, LightGBM averaged over 3
  seeds;
- adopted only if the Newey-West t is at least 3.0 *and* above every one of ten
  pure-noise "placebo" families, better in at least 4 of 7 test periods, and no horizon
  loses more than 0.002 IC.

```
uv run --no-sync meridian research list
uv run --no-sync meridian research run fragility memory
uv run --no-sync meridian research report
```

Other commands:

- `research models` compares dynamic model averaging and conformal bands.
- `research compress` is the pruning and dimension-reduction bake-off.
- `meridian bulk` downloads checksum-verified Binance public data: trades, funding,
  premium index, open interest. It covers research dates only.

Outcome:

- **Adopted for returns:** `fragility`.
- **Adopted for volatility:** `leadlag`, `ranges` and `liquidity`.
- **Adopted at 4h only:** `memory`, after a stricter re-test.
- **Not adopted:** trade-level flow, derivatives positioning, topology (TDA), Bayesian
  changepoints, HMM and jump-model regimes, Wasserstein regimes, Kalman filters, path
  signatures, efficiency gauges and event clocks.
- **Dimension reduction:** every method lost to keeping all features. That includes
  pruning, PCA, PLS, kernel PCA, an MLP bottleneck and UMAP.
- **Model averaging:** dynamic model averaging lost to the single selected model.
- **Uncertainty bands:** conformal bands fixed the band coverage and are used live.

`experiments/stage6_confirm.py` re-tests the winners together before adoption.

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
- resampling: aggregation rules, flagging missing minutes, dropping forming bars and UTC alignment;
- features: no look-ahead (features at T are identical when all data after T is deleted),
  scale invariance, gap handling (NaN, not filled), late listings and target definitions;
- market index: weight capping, quarterly dates, level continuity across rebalances,
  point-in-time weights, missing bars and late listings;
- hold-out guard and target purging, scalers (training-only fit, point-in-time rolling
  z-score, cross-sectional rank) and the `features` CLI;
- strategies: each rule, missing-data handling, output validation, and decisions that do
  not change when future rows change;
- portfolio manager: reserve, caps and redistribution, the rebalance band, turnover
  scaling, forced cap/reserve corrections, frozen assets, the cost gate, minimum order
  value, and the legacy circuit breaker (trip, cooldown, reset, disabled); plus the
  `decide` CLI;
- risk layers: portfolio volatility against hand calculations, the drawdown scale,
  volatility targeting only when above target, the trailing-window peak, the kill switch
  (trip, liquidation, staying halted through a recovery, manual reset), risk state
  surviving the paper state file (including older files), and variant settings merging;
- weekly momentum: re-rank schedule, holding between re-ranks, postponed re-ranks, reset;
- execution: slippage and fees against hand-calculated fills, a 0.90% round trip,
  average cost and realized P&L, partial fills limited by cash or holdings, rejections;
- backtester: fill prices strictly after the decision; cash reconciling exactly with the
  trade ledger; flat prices losing exactly the costs; results up to T unchanged when all
  data after T is altered; rejected orders when a fill price is missing; the circuit
  breaker in a simulated crash; benchmarks; metrics on known curves; walk-forward splits;
  and the `backtest` CLI including the hold-out guard;
- paper trading: steps reproduce the backtest exactly; idempotent steps; missed hours not
  traded; restart with a stateful strategy matching an uninterrupted run; crash rollback;
  stale data; the strategy-switch guard; paper-only guards; and the `paper` CLI;
- dashboard: drawdown and daily series, paper and backtest views, allocation summing to
  100%, colors fixed per entity under filtering, chart specs, and a headless render of
  the whole app with a real paper portfolio and backtest run;
- minute features: hand-checked values, no look-ahead (truncating the future changes
  nothing), scale-free, strict short windows and tolerant long ones around gaps, targets
  forward-only;
- models: calibration, ridge preprocessing fit on training data only, a planted signal
  found and pure noise shrunk to nothing, walk-forward folds and the purge (training rows
  counted exactly), noise not labelled skill, bundle save/load;
- live forecasts: gap backfill, forming candles kept out of the models, a live forecast
  equal to a from-scratch computation on data closed by that minute, the grace period,
  restart restoring forecast trails, and the stream server (routes, path traversal
  blocked, events pushed).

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
2. **Feature pipeline** (done)
3. **Baseline strategies and portfolio constraints** (done)
4. **Backtesting engine, metrics and benchmarks** (done)
5. **Paper broker and live paper-trading loop** (done)
6. **Streamlit dashboard** (done)
7. **Forecast models and live forecast chart** (done; display only)
8. **Trading on forecasts** (done as research: costs erase the edge; not adopted)
9. **Research program: new features and models** (done; four families adopted into the
   forecast models; forecasts still display-only)
