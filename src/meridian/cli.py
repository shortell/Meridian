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
    models    forecast models: dataset | evaluate | train | status
    predict   live forecasts every minute, streamed to a local chart (display only)
    bulk      research-only archives (trades, perp basis, funding, open interest)
    research  feature lab: list | run | report | models | compress (research data)
    dashboard open the read-only Streamlit dashboard
"""

from __future__ import annotations

import argparse
import json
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


def cmd_models_backtest(app: App, args: argparse.Namespace) -> int:
    """Forecast strategies vs baselines over the out-of-sample forecast window."""
    from meridian.backtesting import load_market_data
    from meridian.backtesting.run import load_index_level, run_strategies, save_run
    from meridian.features.build import load_features
    from meridian.models.feed import forecast_table
    from meridian.models.run import latest_evaluation
    from meridian.strategies.baselines import FORECAST_STRATEGY_NAMES, STRATEGY_NAMES

    settings = app.settings
    try:
        ev = latest_evaluation(settings)
        features = load_features(settings, include_holdout=False)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    table, weights = forecast_table(ev)
    for df in (features, table):
        df["time"] = df["time"].astype("datetime64[ns, UTC]")
    features = features.merge(table, on=["time", "asset"], how="left", validate="one_to_one")
    start = table["time"].min()
    end = min(table["time"].max() + pd.Timedelta(hours=1),
              pd.Timestamp(settings.features.holdout_start))
    names = args.strategies or [*FORECAST_STRATEGY_NAMES, *STRATEGY_NAMES]
    market = load_market_data(app.processed, settings, sorted(features["asset"].unique()))
    print(f"Forecasts from evaluation {ev.name} (out-of-sample walk-forward), "
          f"{start:%Y-%m-%d} -> {end:%Y-%m-%d}")
    run = run_strategies(settings, names, features, market,
                         index_level=load_index_level(settings), start=start, end=end)
    print(f"\nResearch backtest {run.start:%Y-%m-%d %H:%M} -> {run.end:%Y-%m-%d %H:%M} UTC, "
          f"costs {settings.costs.one_way:.2%} per trade ({run.seconds:.0f}s)\n")
    print(_fmt_metrics(run.metrics))
    if len(run.periods):
        tab = run.periods.pivot(index="period", columns="name", values="return")
        order = [*run.results, *run.benchmarks.columns]
        tab = tab[[c for c in order if c in tab.columns]]
        print("\nReturn by period:")
        print(tab.map(lambda v: "" if pd.isna(v) else f"{v:+.1%}").to_string())
    if not args.no_save:
        out = save_run(run, settings, "forecast")
        weights.rename_axis("refit").reset_index().to_csv(out / "ensemble_weights.csv",
                                                          index=False)
        (out / "forecast_source.txt").write_text(ev.name, encoding="utf-8")
        print(f"\nSaved to {out}")
    return 0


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


# ----------------------------------------------------------------------------- models
BULK_DEFAULT_SYMBOLS = {"trades": ["BTC", "ETH"]}


def cmd_bulk(app: App, args: argparse.Namespace) -> int:
    from meridian.ingestion import bulk

    holdout = pd.Timestamp(app.settings.features.holdout_start)
    end = pd.Timestamp(args.end) if args.end else holdout - pd.Timedelta(days=1)
    if end.tz is None:
        end = end.tz_localize("UTC")
    if end >= holdout:
        print(f"error: research data must end before the hold-out ({holdout.date()})",
              file=sys.stderr)
        return 2
    datasets = args.datasets or list(bulk.DATASETS)
    for ds in datasets:
        assets = args.assets or BULK_DEFAULT_SYMBOLS.get(ds, app.settings.ingestion.assets)
        for asset in assets:
            symbol = f"{asset.upper()}USDT"
            kind = bulk.DATASETS[ds].period
            start = args.start or ("2020-08" if kind == "monthly" else "2020-08-11")
            stop = end.strftime("%Y-%m") if kind == "monthly" else end.strftime("%Y-%m-%d")
            res = bulk.sync(app.settings.paths.data_root, ds, symbol, start, stop)
            print(f"{ds:<8} {symbol:<8} {res['done']} files ready, {res['missing']} not "
                  f"published", flush=True)
    return 0


def cmd_research_list(app: App, args: argparse.Namespace) -> int:
    from meridian.features.families import FAMILIES

    for fam in sorted(FAMILIES.values(), key=lambda f: (f.stage, f.name)):
        extra = f" (+{', '.join(fam.extra_horizons)})" if fam.extra_horizons else ""
        print(f"stage {fam.stage}  {fam.name:<12} {len(fam.names):>2} features, "
              f"lookback {fam.lookback}{extra}: {fam.description}")
        if args.verbose:
            for name, desc in fam.features.items():
                print(f"             {name:<22} {desc}")
    return 0


def cmd_research_compress(app: App, args: argparse.Namespace) -> int:
    from meridian.models.dataset import research_panel
    from meridian.research import compress

    res = compress.run(app.settings, args.variants, args.families,
                       lambda: research_panel(app.processed, app.settings),
                       horizons=args.horizons)
    print("Compression vs the full feature pool (daily IC gain, t, folds better):")
    for v, rows in res["rows"].items():
        cells = "  ".join(f"{h} {r['returns']['ic_gain']:+.4f} (t {r['returns']['t']:+.1f}, "
                          f"{r['returns']['folds_better']}/{r['returns']['folds']})"
                          for h, r in rows.items())
        vd = res["verdicts"][v]
        tag = ("BETTER " + ",".join(vd["better_on"]) if vd["better_on"] and vd["non_inferior"]
               else "non-inferior" if vd["non_inferior"] else "worse")
        print(f"  {v:<14} {cells}  -> {tag}")
    print(f"Saved to {res['path']}")
    return 0


def cmd_research_run(app: App, args: argparse.Namespace) -> int:
    from meridian.models.dataset import research_panel
    from meridian.research import lab

    groups = [[f] for f in args.families] if not args.together else [args.families]
    for fams in groups:
        res = lab.run(app.settings, fams, lambda: research_panel(app.processed, app.settings),
                      horizons=args.horizons, log_mlflow=not args.no_mlflow)
        _print_lab(lab.table({"label": res.label, "rows": res.rows}), {res.label: res.verdict})
        print(f"Saved to {res.path}\n")
    return 0


def cmd_research_report(app: App, args: argparse.Namespace) -> int:
    from meridian.research import lab

    try:
        tab, verdicts = lab.report(app.settings)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    _print_lab(tab, verdicts)
    return 0


def cmd_research_models(app: App, args: argparse.Namespace) -> int:
    from meridian.research import model_layer

    try:
        results, out = model_layer.run(app.settings)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    print("Dynamic model averaging vs the current per-horizon choice (2022-2024 walk-forward):")
    for h, r in results.items():
        m = r["models"]
        print(f"  {h:>4}: selected={r['selected_model']:<8} daily IC "
              f"{m['selected']['daily_ic']:+.4f} r2 {m['selected']['r2_vs_zero']:+.4f} | DMA "
              f"{m['dma']['daily_ic']:+.4f} r2 {m['dma']['r2_vs_zero']:+.4f} "
              f"(t {r['dma_vs_selected_t']:+.2f}) weights {r['mean_weights']}")
    print("\n68% band coverage (fixed +-1 sd vs adaptive conformal):")
    for h, r in results.items():
        f, a = r["bands"]["fixed_1sd"], r["bands"]["adaptive"]
        print(f"  {h:>4}: fixed {f['coverage']:.1%} (worst month off by "
              f"{f['worst_month_gap']:.1%}) | adaptive {a['coverage']:.1%} (worst month "
              f"{a['worst_month_gap']:.1%}, k ~ {r['bands']['adaptive_k_median']:.2f})")
    print(f"Saved to {out}")
    return 0


def _print_lab(tab: pd.DataFrame, verdicts: dict[str, dict]) -> None:
    cols = ["ic_base", "ic_cand", "ic_gain", "t", "folds_better", "vol_r2_base",
            "vol_r2_cand", "vol_t", "new_gain_share"]
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:.4f}".format):
        print(tab[cols].to_string())
    for label, v in verdicts.items():
        state = "PASSES" if v["passes"] else "fails"
        detail = f"wins at {', '.join(v['winning_horizons'])}" if v["winning_horizons"] \
            else "no horizon clears the hurdle"
        if v["losing_horizons"]:
            detail += f"; loses IC at {', '.join(v['losing_horizons'])}"
        if v["volatility_winning_horizons"]:
            detail += f"; volatility helped at {', '.join(v['volatility_winning_horizons'])}"
        print(f"  {label}: {state} ({detail})")


def cmd_models_dataset(app: App, args: argparse.Namespace) -> int:
    from meridian.models.dataset import build_dataset

    out = build_dataset(app.processed, app.settings)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    print(f"Built {manifest['rows']:,} rows x {len(manifest['features'])} minute features, "
          f"one per asset every {manifest['sample_every']} "
          f"({manifest['time_range'][0][:16]} -> {manifest['time_range'][1][:16]} UTC), "
          f"targets for {', '.join(manifest['horizons'])}, in {manifest['seconds']:.0f}s")
    print(f"Written to {out}")
    return 0


def _print_evaluation(results: dict, selection: dict) -> None:
    from meridian.models.run import metrics_table

    table = metrics_table(results)
    shown = table[["ic", "ic_xs", "hit", "coverage", "r2_vs_zero", "ic_t", "min_fold_ic",
                   "max_fold_ic"]]
    print(shown.to_string(float_format=lambda v: f"{v:.4f}", na_rep="-"))
    print("\nSelected per horizon (live forecasts; under 24h they are display-only):")
    for h, sel in selection.items():
        print(f"  {h:>4}: {sel['model']:<8} mean fold IC {sel['mean_fold_ic']:+.4f}, "
              f"positive in {sel['positive_folds']} folds, t {sel['ic_t']}  "
              f"{'SKILL' if sel['skill'] else 'no demonstrated skill'}")


def cmd_models_evaluate(app: App, args: argparse.Namespace) -> int:
    from meridian.models.dataset import research_panel
    from meridian.models.run import evaluate, rescore

    if args.rescore:
        ev = rescore(app.settings, log_mlflow=not args.no_mlflow)
        print(f"Re-scored {ev.path.name} from its saved predictions:\n")
        _print_evaluation(ev.results, ev.selection)
        return 0
    horizons = args.horizons or app.settings.models.horizons
    unknown = set(horizons) - set(app.settings.models.horizons)
    if unknown:
        print(f"error: horizons not in models.horizons: {sorted(unknown)}", file=sys.stderr)
        return 2
    ev = evaluate(app.settings, horizons, log_mlflow=not args.no_mlflow,
                  panel=lambda: research_panel(app.processed, app.settings))
    print("Walk-forward on research data (2025+ hold-out untouched); metrics on real "
          "forward returns:\n")
    _print_evaluation(ev.results, ev.selection)
    print(f"\nSaved to {ev.path}")
    return 0


def cmd_models_train(app: App, args: argparse.Namespace) -> int:
    from meridian.models.dataset import research_panel
    from meridian.models.run import train_final

    out = train_final(app.settings,
                      panel=lambda: research_panel(app.processed, app.settings))
    print(f"Trained final models on all research data; live bundle {out.name} saved to {out}")
    return 0


def cmd_models_montecarlo(app: App, args: argparse.Namespace) -> int:
    from meridian.models import montecarlo as mc
    from meridian.models.dataset import research_panel

    configured = app.settings.montecarlo.models
    labels = args.steps or list(configured)
    unknown = [s for s in labels if s not in configured]
    if unknown:
        print(f"No settings for step(s) {', '.join(unknown)}: add them under "
              "montecarlo.models in settings.yaml.")
        return 1
    if not labels:
        print("No path models configured (montecarlo.models in settings.yaml).")
        return 1
    print("Loading research minutes (before the hold-out) ...")
    closes = research_panel(app.processed, app.settings)["close"]
    for label in labels:
        cfg = configured[label]
        print(f"Training the {label} path model (lookback {cfg.lookback} bars, {cfg.model}"
              f"{'' if cfg.use_model else ', no drift'}) ...")
        model = mc.train(app.settings, closes, label)
        out = mc.save(model, app.settings)
        m = model.manifest
        print(f"  saved {label} {model.version} to {out} ({m['rows']:,} rows; residual "
              f"mean {m['residual_mean']:+.4f}, sd {m['residual_sd']:.3f})")
    print("Restart `meridian predict run` (or the dashboard) to use them.")
    return 0


def cmd_models_status(app: App, args: argparse.Namespace) -> int:
    from meridian.models.run import latest_evaluation, load_bundle

    try:
        bundle = load_bundle(app.settings)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    m = bundle.manifest
    print(f"Live bundle {bundle.version} (trained {m['created_at']}, data before "
          f"{m['trained_through'][:10]}, evaluation {m['evaluation']}, "
          f"{len(bundle.features)} features)")
    for h, info in m.get("horizon_features", {}).items():
        print(f"  {h:>4}: returns + {', '.join(info['returns']) or 'base only'}; volatility "
              f"+ {', '.join(info['volatility']) or 'base only'}; band x{info['band_scale']}")
    ev = json.loads((latest_evaluation(app.settings).parent / m["evaluation"]
                     / "evaluation.json").read_text(encoding="utf-8"))
    _print_evaluation(ev["results"], ev["selection"])
    return 0


# ---------------------------------------------------------------------------- predict
def cmd_predict_run(app: App, args: argparse.Namespace) -> int:
    from meridian.ingestion.live import LiveCollector
    from meridian.models.run import load_bundle
    from meridian.predict.live import LivePredictor
    from meridian.predict.server import Broadcaster, ForecastServer

    settings = app.settings
    try:
        bundle = load_bundle(settings)
    except FileNotFoundError as exc:
        print(exc)
        return 1
    persist = None
    if not args.no_store:
        collector = LiveCollector(settings, app.make_source(), raw=app.raw,
                                  processed=app.processed, log=app.log, lock=app.lock,
                                  timeframes=["1m"])
        persist = lambda: collector.run_cycle(["1m"])  # noqa: E731
        print("Bringing stored 1m candles up to date ...")
        persist()
    from meridian.models import montecarlo as mc

    path_models = mc.load_all(settings)
    if path_models:
        print(f"Monte Carlo path models: {', '.join(path_models)}")
    else:
        print("Monte Carlo panel off: no path models yet (`meridian models montecarlo`).")
    broadcaster = Broadcaster()
    predictor = LivePredictor(settings, app.processed, app.make_source(), bundle,
                              publish=broadcaster.publish, persist=persist,
                              path_models=path_models)
    predictor.warm_up()
    server = ForecastServer(predictor.snapshot, broadcaster, host=args.address,
                            port=args.port or settings.models.live_port,
                            montecarlo=predictor.montecarlo).start()
    print(f"Live forecasts with model bundle {bundle.version} (display only; no trading).")
    print(f"Chart: {server.url}   (also in the dashboard's Live market tab). Ctrl+C to stop.")
    try:
        predictor.run()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.close()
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
    env.setdefault("PYTHONIOENCODING", "utf-8")
    forecasts = None if args.no_forecasts else _start_forecasts(app, env)
    cmd = [sys.executable, "-m", "streamlit", "run", str(DASHBOARD_APP),
           "--server.port", str(args.port), "--server.address", args.address,
           "--server.headless", str(args.headless).lower(),
           "--browser.gatherUsageStats", "false"]
    try:
        return subprocess.call(cmd, env=env)
    except KeyboardInterrupt:
        return 0
    finally:
        if forecasts is not None:
            _stop_tree(forecasts)


def _stop_tree(proc) -> None:
    """Stop a child process and its children. On Windows the venv's python.exe is a
    launcher that starts the real interpreter, so terminating it alone would orphan it."""
    import subprocess

    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       capture_output=True, check=False)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def _start_forecasts(app: App, env: dict[str, str]):
    """Start ``meridian predict run`` in the background for the dashboard's live chart.

    Skipped if one is already running (e.g. started by hand) or no models are trained.
    Its output goes to a log file so it doesn't mix with the dashboard's.
    """
    import subprocess

    from meridian.predict.server import is_running

    settings = app.settings
    port = settings.models.live_port
    if is_running(port):
        print(f"Live forecasts already running at http://localhost:{port}", flush=True)
        return None
    if not (settings.paths.models_dir / "current.txt").exists():
        print("Live forecasts not started: no trained models (run `meridian models train`).",
              flush=True)
        return None
    log_path = settings.paths.log_dir / "forecasts.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as log:
        proc = subprocess.Popen([sys.executable, "-m", "meridian", "predict", "run"],
                                env=env, stdout=log, stderr=subprocess.STDOUT)
    print(f"Live forecasts starting in the background (chart ready in ~15 s, log: {log_path}).",
          flush=True)
    return proc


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

    p = sub.add_parser("models", help="forecast models: dataset, evaluate, train, status")
    msub = p.add_subparsers(dest="models_command", required=True)
    mp = msub.add_parser("dataset", help="minute features + targets for all horizons")
    mp.set_defaults(func=cmd_models_dataset)
    mp = msub.add_parser("evaluate", help="walk-forward evaluation on research data")
    mp.add_argument("--horizons", nargs="+", metavar="H", help="subset, e.g. 1h 24h")
    mp.add_argument("--no-mlflow", action="store_true", help="don't log to MLflow")
    mp.add_argument("--rescore", action="store_true",
                    help="recompute metrics of the latest evaluation (no retraining)")
    mp.set_defaults(func=cmd_models_evaluate)
    mp = msub.add_parser("train", help="fit the selected models on all research data")
    mp.set_defaults(func=cmd_models_train)
    mp = msub.add_parser("montecarlo", help="train the recursive path models behind the "
                                            "chart's Monte Carlo panel")
    mp.add_argument("--steps", nargs="+", metavar="STEP",
                    help="only these step sizes, e.g. 1m 15m (default: all configured)")
    mp.set_defaults(func=cmd_models_montecarlo)
    mp = msub.add_parser("status", help="show the live model bundle and its evaluation")
    mp.set_defaults(func=cmd_models_status)
    mp = msub.add_parser("backtest", help="forecast strategies vs baselines on the "
                                          "out-of-sample walk-forward forecasts (2022-2024)")
    mp.add_argument("strategies", nargs="*", help="default: the 3 forecast strategies "
                                                  "and the 3 baselines")
    mp.add_argument("--no-save", action="store_true")
    mp.set_defaults(func=cmd_models_backtest)

    p = sub.add_parser("predict", help="live forecasts streamed to a local chart")
    psub2 = p.add_subparsers(dest="predict_command", required=True)
    pp2 = psub2.add_parser("run", help="re-predict every minute until stopped")
    pp2.add_argument("--port", type=int, default=0, help="default: models.live_port (8765)")
    pp2.add_argument("--address", default="127.0.0.1",
                     help="interface to listen on (default: this PC only)")
    pp2.add_argument("--no-store", action="store_true",
                     help="don't save candles to the store (forecasting only)")
    pp2.set_defaults(func=cmd_predict_run)

    p = sub.add_parser("bulk", help="research-only archives from data.binance.vision "
                                    "(trades, perp premium/klines, funding, metrics)")
    p.add_argument("--datasets", nargs="+", choices=("trades", "premium", "perp", "funding",
                                                     "metrics"))
    p.add_argument("--assets", nargs="+", help="default: BTC ETH for trades, else all")
    p.add_argument("--start", help="first month (YYYY-MM) or day (YYYY-MM-DD)")
    p.add_argument("--end", help="last day; must be before the hold-out start")
    p.set_defaults(func=cmd_bulk)

    p = sub.add_parser("research", help="feature lab: test candidate feature families")
    rsub = p.add_subparsers(dest="research_command", required=True)
    rp = rsub.add_parser("list", help="list candidate feature families")
    rp.add_argument("-v", "--verbose", action="store_true", help="list every feature")
    rp.set_defaults(func=cmd_research_list)
    rp = rsub.add_parser("run", help="walk-forward test of families against the base set")
    rp.add_argument("families", nargs="+", help="family names (see `research list`)")
    rp.add_argument("--horizons", nargs="+", metavar="H",
                    help="default: research.horizons (+ each family's extras)")
    rp.add_argument("--together", action="store_true",
                    help="test the families as one candidate instead of one by one")
    rp.add_argument("--no-mlflow", action="store_true", help="don't log to MLflow")
    rp.set_defaults(func=cmd_research_run)
    rp = rsub.add_parser("report", help="latest lab result of every family")
    rp.set_defaults(func=cmd_research_report)
    from meridian.research.compress import VARIANTS
    rp = rsub.add_parser("compress", help="pruning / dimension-reduction bake-off")
    rp.add_argument("variants", nargs="+", choices=sorted(VARIANTS))
    rp.add_argument("--families", nargs="*", default=[],
                    help="candidate families to add to the pool before compressing")
    rp.add_argument("--horizons", nargs="+")
    rp.set_defaults(func=cmd_research_compress)
    rp = rsub.add_parser("models", help="model averaging and conformal bands on the "
                                        "latest walk-forward predictions")
    rp.set_defaults(func=cmd_research_models)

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
    p.add_argument("--no-forecasts", action="store_true",
                   help="don't start the live forecasts in the background")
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
    logged = ("ingest", "live", "process", "features", "backtest", "paper", "models", "predict",
              "research", "bulk")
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
