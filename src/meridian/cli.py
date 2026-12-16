"""Command-line interface: ``uv run meridian <command>``.

Commands:
    ingest    download history / bring stored data up to date (restartable, idempotent)
    live      collect newly closed candles continuously
    process   rebuild the processed layer from raw data
    validate  run data-quality checks and save a report
    status    show stored coverage per series
    query     run a SQL query against the DuckDB views
    features  build | status | report on the feature and target tables
    decide    show one strategy decision (targets, trades, reasons) at a past time
    backtest  simulate strategies over history and compare them with benchmarks
    paper     live paper trading: run | step | status (simulated fills only)
    dashboard open the read-only Streamlit dashboard
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from meridian.catalog import connect
from meridian.config import Settings, load_settings
from meridian.ingestion.collection_log import CollectionLog
from meridian.ingestion.locks import FileLock, LockTimeout
from meridian.ingestion.process import process_series
from meridian.ingestion.schema import timeframe_to_ms, to_utc_timestamp
from meridian.ingestion.store import OhlcvStore, atomic_write_parquet
from meridian.ingestion.validation import validate_store
from meridian.logging_setup import configure_logging

logger = logging.getLogger("meridian.cli")


@dataclass
class App:
    settings: Settings
    raw: OhlcvStore
    processed: OhlcvStore
    log: CollectionLog
    lock: FileLock

    @classmethod
    def from_settings(cls, settings: Settings) -> App:
        paths, exchange = settings.paths, settings.exchange.id
        return cls(
            settings=settings,
            raw=OhlcvStore.raw(paths.raw_dir, exchange),
            processed=OhlcvStore.processed(paths.processed_dir, exchange),
            log=CollectionLog(paths.collection_log),
            lock=FileLock(paths.lock_file),
        )

    def make_source(self):
        from meridian.ingestion.ccxt_source import CcxtSource  # network client: import lazily

        return CcxtSource(self.settings.exchange, self.settings.retry)

    @property
    def grace_ms(self) -> int:
        return self.settings.ingestion.close_grace_seconds * 1000


def _now_ms() -> int:
    return int(time.time() * 1000)


def _selected(app: App, args: argparse.Namespace) -> tuple[list[str], list[str]]:
    assets = [a.upper() for a in (args.assets or app.settings.ingestion.assets)]
    timeframes = list(args.timeframes or app.settings.ingestion.timeframes)
    for tf in timeframes:
        timeframe_to_ms(tf)
    return [app.settings.symbol_for(a) for a in assets], timeframes


def _fmt_ts(ts: pd.Timestamp | None) -> str:
    return "-" if ts is None else ts.strftime("%Y-%m-%d %H:%M")


# --------------------------------------------------------------------------- commands
def cmd_ingest(app: App, args: argparse.Namespace) -> int:
    from meridian.ingestion.sync import run_ingest

    symbols, timeframes = _selected(app, args)
    start = to_utc_timestamp(args.start) if args.start else app.settings.ingestion.start
    ing = app.settings.ingestion
    app.log.record("ingest_start", exchange=app.raw.exchange, symbols=symbols,
                   timeframes=timeframes, start=start)
    try:
        with app.lock.hold(timeout=app.settings.live.lock_timeout_seconds):
            report = run_ingest(
                app.make_source(), app.raw, None if args.no_process else app.processed,
                symbols=symbols, timeframes=timeframes, now_ms=_now_ms(), start=start,
                page_limit=app.settings.exchange.page_limit, grace_ms=app.grace_ms,
                overlap_candles=ing.overlap_candles, flush_rows=ing.flush_rows, log=app.log,
            )
    except LockTimeout as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"\n{'series':<22}{'new':>9}{'revised':>9}{'first':>19}{'last':>19}")
    for r in report.results:
        print(f"{r.symbol + ' ' + r.timeframe:<22}{r.inserted:>9}{r.updated:>9}"
              f"{_fmt_ts(r.first_timestamp):>19}{_fmt_ts(r.last_timestamp):>19}")
    for err in report.errors:
        print(f"FAILED {err['symbol']} {err['timeframe']}: {err['error']}", file=sys.stderr)
    app.log.record("ingest_end", level="info" if report.ok else "error",
                   inserted=report.inserted, errors=len(report.errors))
    return 0 if report.ok else 1


def cmd_live(app: App, args: argparse.Namespace) -> int:
    from meridian.ingestion.live import LiveCollector

    symbols, timeframes = _selected(app, args)
    collector = LiveCollector(
        app.settings, app.make_source(), raw=app.raw, processed=app.processed,
        log=app.log, lock=app.lock, symbols=symbols, timeframes=timeframes,
    )
    try:
        collector.run(max_cycles=args.max_cycles)
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


def cmd_process(app: App, args: argparse.Namespace) -> int:
    try:
        with app.lock.hold(timeout=app.settings.live.lock_timeout_seconds):
            for tf, symbol in app.raw.list_series():
                res = process_series(app.raw, app.processed, tf, symbol,
                                     now_ms=_now_ms(), grace_ms=app.grace_ms)
                print(f"{symbol} {tf}: {res.rows} rows, {res.dropped} dropped, "
                      f"{res.months_written}/{res.months_checked} month file(s) rewritten")
    except LockTimeout as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_validate(app: App, args: argparse.Namespace) -> int:
    series = app.raw.list_series()
    if not series:
        print("No data stored yet. Run `meridian ingest` first.")
        return 0
    report = validate_store(app.raw, series, _now_ms(), app.grace_ms)
    atomic_write_parquet(app.settings.paths.validation_report, report)
    app.log.record("validate", issues=len(report),
                   errors=int((report["severity"] == "error").sum()),
                   gaps=int((report["issue_type"] == "gap").sum()))

    print(f"Validated {len(series)} series -> {app.settings.paths.validation_report}\n")
    if report.empty:
        print("No issues found.")
        return 0
    summary = (report.groupby(["symbol", "timeframe", "issue_type", "severity"])
               .agg(occurrences=("count", "size"), candles=("count", "sum")).reset_index())
    print(summary.to_string(index=False))
    if args.show:
        print(f"\nLargest {args.show} issue(s):")
        top = report.sort_values("count", ascending=False).head(args.show)
        print(top[["symbol", "timeframe", "issue_type", "timestamp", "end_timestamp", "count"]]
              .to_string(index=False))
    return 0


def cmd_status(app: App, args: argparse.Namespace) -> int:
    con = connect(app.settings.paths.data_root)
    df = con.sql("""
        SELECT symbol, timeframe, count(*) AS candles,
               min(timestamp) AS first, max(timestamp) AS last
        FROM ohlcv GROUP BY ALL ORDER BY timeframe, symbol
    """).df()
    if df.empty:
        print("No processed data yet. Run `meridian ingest` first.")
        return 0
    now = pd.Timestamp.now(tz="UTC")
    df["expected"] = [
        int((last - first) / pd.Timedelta(milliseconds=timeframe_to_ms(tf))) + 1
        for first, last, tf in zip(df["first"], df["last"], df["timeframe"], strict=True)
    ]
    df["coverage_%"] = (100 * df["candles"] / df["expected"]).round(3)
    df["lag_min"] = ((now - df["last"]).dt.total_seconds() / 60).round(1)
    print(df.to_string(index=False))
    print(f"\nData root: {app.settings.paths.data_root}")
    return 0


def cmd_query(app: App, args: argparse.Namespace) -> int:
    import duckdb

    con = connect(app.settings.paths.data_root)
    try:
        relation = con.sql(args.sql)
    except duckdb.Error as exc:
        print(f"SQL error: {exc}", file=sys.stderr)
        return 2
    if relation is not None:
        relation.show(max_rows=args.max_rows, max_width=250)
    return 0


# ---------------------------------------------------------------------------- features
def cmd_features_build(app: App, args: argparse.Namespace) -> int:
    from meridian.features.build import build_from_store, write_feature_set

    assets = [a.upper() for a in (args.assets or app.settings.ingestion.assets)]
    started = time.perf_counter()
    fs = build_from_store(app.processed, app.settings, assets)
    out = write_feature_set(fs, app.settings)
    f = fs.features
    print(f"Built {len(f):,} rows x {f.shape[1] - 2} features for {len(assets)} assets "
          f"({f['time'].min():%Y-%m-%d %H:%M} -> {f['time'].max():%Y-%m-%d %H:%M} UTC) "
          f"in {time.perf_counter() - started:.0f}s")
    print(f"Targets: {', '.join(c for c in fs.targets.columns if c not in ('time', 'asset'))}")
    print(f"Written to {out}")
    return 0


def cmd_features_status(app: App, args: argparse.Namespace) -> int:
    from meridian.features.build import read_manifest

    try:
        m = read_manifest(app.settings)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    print(f"Feature set v{m['feature_set_version']}  built {m['created_at']}  "
          f"commit {str(m['git_commit'])[:10]}")
    print(f"Interval {m['decision_interval']}  assets {', '.join(m['assets'])}  "
          f"rows {m['rows']:,}")
    print(f"Range {m['time_range'][0]} -> {m['time_range'][1]}  "
          f"(hold-out from {m['config']['holdout_start']})")
    groups: dict[str, list[str]] = {}
    for feat in m["features"]:
        groups.setdefault(feat["group"], []).append(feat["name"])
    for group, names in groups.items():
        print(f"  {group:<12} {', '.join(names)}")
    print(f"Targets: {', '.join(m['targets'])}")
    return 0


def cmd_features_report(app: App, args: argparse.Namespace) -> int:
    from meridian.features.build import load_features
    from meridian.features.definitions import FEATURE_NAMES
    from meridian.features.report import build_report, format_report
    from meridian.features.targets import target_names

    if args.holdout:
        print("WARNING: including the hold-out period. Decisions made after looking at "
              "these numbers invalidate the hold-out (AGENTS.md section 11).", file=sys.stderr)
    try:
        table = load_features(app.settings, include_holdout=args.holdout, with_targets=True)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    if args.start:
        table = table[table["time"] >= to_utc_timestamp(args.start)]
    horizons = app.settings.features.target_horizons
    targets = [t for t in target_names(horizons) if t.startswith("fwd_ret_") and
               not t.endswith("_voladj")]
    primary = f"fwd_ret_{args.horizon}"
    if primary not in targets:
        raise ValueError(f"--horizon must be one of {', '.join(horizons)}")
    features = [c for c in FEATURE_NAMES if c in table.columns]
    rep = build_report(table, features, targets, primary)
    print(format_report(rep, primary))
    return 0


# ---------------------------------------------------------------------------- decide
def cmd_decide(app: App, args: argparse.Namespace) -> int:
    """Show one strategy decision (targets, trades, reasons) at a past decision time."""
    import json

    from meridian.features.build import load_features
    from meridian.portfolio import PortfolioManager, PortfolioState
    from meridian.strategies import build_strategy
    from meridian.strategies.base import snapshot_at

    settings = app.settings
    try:
        table = load_features(settings, include_holdout=args.holdout)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    at = to_utc_timestamp(args.at).floor(settings.features.decision_interval) if args.at \
        else table["time"].max()
    if at not in set(table["time"]):
        raise ValueError(f"no feature rows at {at} (research data ends "
                         f"{table['time'].max()}; use --holdout for later times)")
    holdings: dict[str, float] = {}
    for item in args.holdings or []:
        asset, _, weight = item.partition("=")
        holdings[asset.upper()] = float(weight)
    strategy = build_strategy(args.strategy, settings)
    snapshot = snapshot_at(table, at)
    output = strategy.decide(snapshot)
    state = PortfolioState(time=at, equity=settings.portfolio.initial_capital,
                           weights=pd.Series(holdings, dtype="float64"))
    decision = PortfolioManager(settings.portfolio, settings.costs).decide(
        output, state, strategy.name, features=snapshot.features)
    if args.json:
        print(json.dumps(decision.to_record(), indent=2))
        return 0
    frame = pd.DataFrame({"current": decision.current, "desired": decision.desired,
                          "target": decision.target, "after": decision.post_weights})
    print(f"{strategy.name} at {at:%Y-%m-%d %H:%M} UTC, equity {decision.equity:,.0f}, "
          f"cash before {state.cash_weight:.1%} -> after {decision.post_cash_weight:.1%}")
    print((frame * 100).round(2).fillna(0).to_string(), "\n(weights in %)")
    for t in decision.trades:
        print(f"  {t.side.upper():4} {t.asset:<4} {t.value:>9,.2f}  ({t.reason})")
    for s in decision.skipped:
        print(f"  skip {s.asset:<4} {s.delta_weight:+.2%}  ({s.reason})")
    print(f"Turnover {decision.turnover:.1%}, estimated cost {decision.estimated_cost:,.2f}")
    for key, note in decision.notes.items():
        print(f"  {key}: {note}")
    return 0


# --------------------------------------------------------------------------- backtest
def _fmt_metrics(metrics: pd.DataFrame) -> str:
    cols = {"total_return": "total", "cagr": "CAGR", "volatility": "vol", "sharpe": "Sharpe",
            "sortino": "Sortino", "max_drawdown": "maxDD", "calmar": "Calmar",
            "avg_exposure": "exposure", "trades": "trades", "turnover": "turnover/yr",
            "fees": "fees", "win_rate": "win%", "excess_cagr_vs_btc_hold": "vs BTC",
            "excess_cagr_vs_market_index": "vs index", "breaker_trips": "breaker"}
    pct = {"total", "CAGR", "vol", "maxDD", "exposure", "win%", "vs BTC", "vs index"}
    table = metrics[[c for c in cols if c in metrics.columns]].rename(columns=cols)
    out = pd.DataFrame(index=table.index)
    for col in table.columns:
        values = pd.to_numeric(table[col], errors="coerce")
        if col in pct:
            spec = "+.1%" if col.startswith("vs") else ".1%"
            out[col] = values.map(lambda v, spec=spec: "" if pd.isna(v) else format(v, spec))
        elif col in ("trades", "breaker"):
            out[col] = values.map(lambda v: "" if pd.isna(v) else f"{int(v):,}")
        elif col == "fees":
            out[col] = values.map(lambda v: "" if pd.isna(v) else f"{v:,.0f}")
        else:
            out[col] = values.map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    return out.to_string()


def cmd_backtest(app: App, args: argparse.Namespace) -> int:
    from meridian.backtesting import load_market_data
    from meridian.backtesting.run import load_index_level, run_strategies, save_run
    from meridian.features.build import load_features

    settings = app.settings
    holdout_start = pd.Timestamp(settings.features.holdout_start)
    if args.holdout:
        print("WARNING: evaluating the HOLD-OUT period. Do this once, at the end; anything "
              "changed after seeing these results invalidates the hold-out.", file=sys.stderr)
    try:
        features = load_features(settings, include_holdout=args.holdout)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    start = to_utc_timestamp(args.start) if args.start else (
        holdout_start if args.holdout else
        (pd.Timestamp(settings.backtest.start) if settings.backtest.start else None))
    end = to_utc_timestamp(args.end) if args.end else None
    if not args.holdout:
        if start is not None and start >= holdout_start:
            raise ValueError("research backtests must start before the hold-out "
                             f"({holdout_start:%Y-%m-%d}); use --holdout for the final test")
        end = min(end, holdout_start) if end is not None else holdout_start
    assets = sorted(features["asset"].unique())
    print(f"Loading prices for {', '.join(assets)} ...")
    market = load_market_data(app.processed, settings, assets)
    run = run_strategies(settings, args.strategies, features, market,
                         index_level=load_index_level(settings), start=start, end=end,
                         holdout=args.holdout)
    print(f"\n{'HOLD-OUT' if run.holdout else 'Research'} backtest "
          f"{run.start:%Y-%m-%d %H:%M} -> {run.end:%Y-%m-%d %H:%M} UTC, "
          f"capital {settings.portfolio.initial_capital:,.0f}, costs "
          f"{settings.costs.one_way:.2%} per trade ({run.seconds:.0f}s)\n")
    print(_fmt_metrics(run.metrics))
    if len(run.periods):
        table = run.periods.pivot(index="period", columns="name", values="return")
        order = [*run.results, *run.benchmarks.columns]
        table = table[[c for c in order if c in table.columns]]
        print("\nReturn by period:")
        print(table.map(lambda v: "" if pd.isna(v) else f"{v:+.1%}").to_string())
    if not args.no_save:
        print(f"\nSaved to {save_run(run, settings, args.label or '')}")
    return 0


# ------------------------------------------------------------------------------ paper
def _paper_trader(app: App, sync: bool):
    from meridian.ingestion.live import LiveCollector
    from meridian.paper import PaperTrader

    sync_fn = None
    if sync and app.settings.paper.sync_data:
        collector = LiveCollector(app.settings, app.make_source(), raw=app.raw,
                                  processed=app.processed, log=app.log, lock=app.lock,
                                  timeframes=[app.settings.features.base_timeframe])
        sync_fn = lambda: collector.run_cycle(collector.timeframes)  # noqa: E731
    return PaperTrader(app.settings, app.processed, sync=sync_fn)


def cmd_paper_run(app: App, args: argparse.Namespace) -> int:
    trader = _paper_trader(app, sync=not args.no_sync)
    print(f"Paper trading {app.settings.paper.strategy!r} as portfolio "
          f"{app.settings.paper.portfolio!r} (simulated fills only). Ctrl+C to stop.")
    try:
        trader.run(max_steps=args.max_steps)
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


def cmd_paper_step(app: App, args: argparse.Namespace) -> int:
    result = _paper_trader(app, sync=not args.no_sync).step()
    print(f"{result.decision_time:%Y-%m-%d %H:%M} UTC: {result.status} {result.message}")
    for f in result.fills:
        print(f"  {f.side.upper():4} {f.asset:<4} {f.quantity:.6f} @ {f.price:,.4f} "
              f"= {f.notional:,.2f} (fee {f.fee:.2f}, {f.reason})")
    for r in result.rejections:
        print(f"  REJECTED {r.side} {r.asset}: {r.reason}")
    return 0 if result.status != "stale_data" else 1


def cmd_paper_reset_kill_switch(app: App, args: argparse.Namespace) -> int:
    """Manual reset after the kill switch halted trading. Requires --yes."""
    from meridian.paper import PaperStore
    from meridian.paper.valuation import latest_prices, value_account
    from meridian.portfolio.manager import reset_kill_switch

    settings = app.settings
    store = PaperStore(settings.paths.paper_dir / settings.paper.portfolio)
    if not store.exists():
        print(f"No paper portfolio {settings.paper.portfolio!r}.", file=sys.stderr)
        return 1
    # The paper trader reloads state.json at every step, so the reset is picked up next hour.
    state = store.load()
    if state.risk.halted_at is None:
        print("The kill switch is not active; nothing to reset.")
        return 0
    equity = value_account(state.account, latest_prices(
        app.processed, settings, state.account.positions)).equity
    print(f"Kill switch tripped at {state.risk.halted_at}. Resetting resumes trading and "
          f"restarts the all-time peak at the current equity {equity:,.2f}.")
    if not args.yes:
        print("Re-run with --yes to confirm.")
        return 1
    reset_kill_switch(state.risk, equity)
    store.commit(state)
    logger.info("paper kill switch reset by the user for %r", settings.paper.portfolio)
    print("Reset. Trading resumes at the next hourly decision.")
    return 0


def cmd_paper_status(app: App, args: argparse.Namespace) -> int:
    from meridian.paper import PaperStore

    settings = app.settings
    store = PaperStore(settings.paths.paper_dir / settings.paper.portfolio)
    if not store.exists():
        print(f"No paper portfolio {settings.paper.portfolio!r} yet. "
              "Run `meridian paper step` or `meridian paper run`.")
        return 1
    from meridian.paper.valuation import latest_prices, value_account
    from meridian.portfolio.manager import risk_status

    state = store.load()
    acct = state.account
    try:
        val = value_account(acct, latest_prices(app.processed, settings, acct.positions))
    except ValueError as exc:
        print(f"error: cannot value the portfolio: {exc}", file=sys.stderr)
        return 2
    equity = val.equity
    pnl = equity - state.initial_capital
    print(f"Portfolio {state.name!r} ({state.strategy}, paper) created {state.created_at}")
    print(f"Last decision: {state.last_decision_time}   risk: {risk_status(state.risk)}")
    print(f"Equity {equity:,.2f} {settings.exchange.quote_currency} "
          f"({pnl:+,.2f}, {pnl / state.initial_capital:+.2%})   cash {acct.cash:,.2f} "
          f"({acct.cash / equity:.1%})   fees paid {acct.fees_paid:,.2f}   "
          f"realized P&L {acct.realized_pnl:+,.2f}")
    if len(val.positions):
        print(val.positions.round(4).to_string())
    fills = store.fills()
    if len(fills):
        print(f"\nLast {min(args.fills, len(fills))} of {len(fills)} fills:")
        cols = ["time", "side", "asset", "quantity", "price", "notional", "fee", "reason"]
        print(fills[cols].tail(args.fills).to_string(index=False))
    return 0


# -------------------------------------------------------------------------- dashboard
DASHBOARD_APP = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"


def cmd_dashboard(app: App, args: argparse.Namespace) -> int:
    import os
    import subprocess

    from meridian.config import resolve_config_path

    if not DASHBOARD_APP.exists():
        print(f"error: dashboard not found at {DASHBOARD_APP}", file=sys.stderr)
        return 2
    env = dict(os.environ)
    env["MERIDIAN_CONFIG"] = str(resolve_config_path(args.config).resolve())
    cmd = [sys.executable, "-m", "streamlit", "run", str(DASHBOARD_APP),
           "--server.port", str(args.port), "--server.address", args.address,
           "--server.headless", str(args.headless).lower(),
           "--browser.gatherUsageStats", "false"]
    try:
        return subprocess.call(cmd, env=env)
    except KeyboardInterrupt:
        return 0


# ------------------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="meridian", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="settings YAML (default: $MERIDIAN_CONFIG or "
                                         "config/settings.yaml)")
    parser.add_argument("--log-level", help="override logging level (DEBUG, INFO, ...)")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_selection(p: argparse.ArgumentParser) -> None:
        p.add_argument("--assets", nargs="+", metavar="ASSET",
                       help="subset of assets, e.g. BTC ETH (default: config)")
        p.add_argument("--timeframes", nargs="+", metavar="TF",
                       help="subset of timeframes, e.g. 15m 1h (default: config)")

    p = sub.add_parser("ingest", help="download history / update stored data")
    add_selection(p)
    p.add_argument("--start", help="earliest UTC date to hold, e.g. 2021-01-01 (overrides "
                                   "config; extends history backwards if needed)")
    p.add_argument("--no-process", action="store_true",
                   help="only update the raw layer")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("live", help="collect newly closed candles continuously")
    add_selection(p)
    p.add_argument("--max-cycles", type=int, help="stop after N cycles (default: run forever)")
    p.set_defaults(func=cmd_live)

    p = sub.add_parser("process", help="rebuild processed data from raw data")
    p.set_defaults(func=cmd_process)

    p = sub.add_parser("validate", help="run data-quality checks on stored raw data")
    p.add_argument("--show", type=int, default=10, help="list the N largest issues")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("status", help="show stored coverage per series")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("query", help="run SQL against the DuckDB views")
    p.add_argument("sql", help="e.g. \"SELECT * FROM ohlcv WHERE asset = 'BTC' LIMIT 5\"")
    p.add_argument("--max-rows", type=int, default=40)
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("features", help="build and inspect the feature/target tables")
    fsub = p.add_subparsers(dest="features_command", required=True)
    fp = fsub.add_parser("build", help="compute features + targets from stored 1m candles")
    fp.add_argument("--assets", nargs="+", metavar="ASSET", help="subset of assets")
    fp.set_defaults(func=cmd_features_build)
    fp = fsub.add_parser("status", help="show what the stored feature set contains")
    fp.set_defaults(func=cmd_features_status)
    fp = fsub.add_parser("report", help="correlation, PCA and IC diagnostics (research data)")
    fp.add_argument("--horizon", default="24h", help="primary target horizon (default 24h)")
    fp.add_argument("--start", help="only rows from this UTC date, e.g. 2022-01-01")
    fp.add_argument("--holdout", action="store_true",
                    help="also use hold-out data (final evaluation only)")
    fp.set_defaults(func=cmd_features_report)

    p = sub.add_parser("decide", help="show one strategy decision at a past time")
    p.add_argument("--strategy", default="equal_weight",
                   choices=("equal_weight", "momentum", "volatility_adjusted"))
    p.add_argument("--at", help="decision time (UTC), e.g. 2024-06-01T12:00 "
                                "(default: latest research row)")
    p.add_argument("--holdings", nargs="+", metavar="ASSET=WEIGHT",
                   help="current weights, e.g. BTC=0.3 ETH=0.2 (default: all cash)")
    p.add_argument("--holdout", action="store_true", help="allow hold-out times")
    p.add_argument("--json", action="store_true", help="print the full audit record")
    p.set_defaults(func=cmd_decide)

    p = sub.add_parser("backtest", help="simulate strategies over history vs benchmarks")
    p.add_argument("--strategies", nargs="+",
                   default=["equal_weight", "momentum", "volatility_adjusted"],
                   choices=("equal_weight", "momentum", "volatility_adjusted"))
    p.add_argument("--start", help="first decision time (UTC); default: config / data start")
    p.add_argument("--end", help="end (exclusive, UTC); research runs stop at the hold-out")
    p.add_argument("--holdout", action="store_true",
                   help="evaluate the hold-out period (final, one-time evaluation)")
    p.add_argument("--label", help="suffix for the results folder name")
    p.add_argument("--no-save", action="store_true", help="print results only")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("paper", help="live paper trading (simulated fills only)")
    psub = p.add_subparsers(dest="paper_command", required=True)
    pp = psub.add_parser("run", help="decide every hour until stopped")
    pp.add_argument("--max-steps", type=int, help="stop after N hourly steps")
    pp.add_argument("--no-sync", action="store_true", help="don't download new candles")
    pp.set_defaults(func=cmd_paper_run)
    pp = psub.add_parser("step", help="make the decision for the latest hour, if not done")
    pp.add_argument("--no-sync", action="store_true", help="don't download new candles")
    pp.set_defaults(func=cmd_paper_step)
    pp = psub.add_parser("status", help="show the paper portfolio")
    pp.add_argument("--fills", type=int, default=10, help="show the last N fills")
    pp.set_defaults(func=cmd_paper_status)
    pp = psub.add_parser("reset-kill-switch",
                         help="resume trading after the kill switch halted it (after review)")
    pp.add_argument("--yes", action="store_true", help="confirm the reset")
    pp.set_defaults(func=cmd_paper_reset_kill_switch)

    p = sub.add_parser("dashboard", help="open the read-only Streamlit dashboard")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--address", default="localhost",
                   help="interface to listen on (default: this PC only; 0.0.0.0 = your LAN)")
    p.add_argument("--headless", action="store_true", help="don't open a browser")
    p.set_defaults(func=cmd_dashboard)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings(args.config)
    except Exception as exc:
        print(f"error: could not load settings: {exc}", file=sys.stderr)
        return 2
    level = args.log_level or settings.logging.level
    logged = ("ingest", "live", "process", "features", "backtest", "paper")
    log_dir = settings.paths.log_dir if args.command in logged else None
    configure_logging(level, log_dir, name=args.command)
    app = App.from_settings(settings)
    try:
        return args.func(app, args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
