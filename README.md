# Meridian

A modular cryptocurrency portfolio research and **paper-trading** system. The project
specification and roadmap live in [`AGENTS.md`](AGENTS.md).

**Status: Milestone 6 - Dashboard.** Meridian downloads, validates and stores OHLCV
candles, and builds point-in-time features, forward-return targets and a volume-weighted
market index. Three baseline strategies turn features into desired weights; a portfolio
manager applies the risk limits and plans trades with a reason for each. A backtester
simulates them over history, and a live paper trader runs the same code every hour on
real prices with simulated fills. A read-only Streamlit dashboard shows the paper
portfolio, live prices and backtest results. There are no predictive models yet. **Meridian never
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
uv run meridian dashboard       # read-only dashboard at http://localhost:8501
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
| `meridian dashboard [--port 8501] [--address localhost] [--headless]` | Opens the read-only Streamlit dashboard. It listens on this PC only by default; `--address 0.0.0.0` shares it on your network. |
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
| Live market | Latest 1m prices for a chosen coin (6-72 h, refreshes every minute) and data age. Model forecasts (5/15/30/60 min) will be drawn here in Milestone 7, display-only |
| Backtests | Pick a saved run: equity curves (log scale) and drawdowns for strategies, variants (e.g. `@no_overlay`) and benchmarks; full metrics table; return by year |

Charts follow a validated colorblind-safe palette:

- Colors follow the entity: BTC is always the same blue, and filtering never repaints
  the remaining series.
- A variant run (`strategy@variant`) shares its strategy's color and is drawn dashed.
- Gains are blue and losses red.
- Every chart has a hover tooltip and a table view.

The live price chart only shows what is stored, so run `meridian paper run` (or
`meridian live`) to keep it current.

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
  the whole app with a real paper portfolio and backtest run.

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
7. Predictive models (linear and LightGBM, walk-forward evaluation, MLflow)
