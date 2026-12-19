"""Meridian dashboard (read-only).

Run:  uv run meridian dashboard      (or: uv run streamlit run dashboard/app.py)

It only reads what the trading system wrote - paper portfolios, backtest runs and stored
candles - and never trades. Configuration comes from $MERIDIAN_CONFIG or
config/settings.yaml, like every other command.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from meridian.config import load_settings
from meridian.dashboard import charts
from meridian.dashboard.data import (
    allocation,
    daily_returns,
    decision_table,
    drawdown,
    list_backtest_runs,
    list_paper_portfolios,
    load_backtest,
    load_paper,
    recent_prices,
)
from meridian.ingestion.store import OhlcvStore
from meridian.portfolio.manager import risk_status

st.set_page_config(page_title="Meridian", layout="wide")


@st.cache_resource
def _settings():
    return load_settings()


settings = _settings()
store = OhlcvStore.processed(settings.paths.processed_dir, settings.exchange.id)
theme = getattr(getattr(st.context, "theme", None), "type", None)
QUOTE = settings.exchange.quote_currency


def pct(value: float | None, signed: bool = False) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:+.1%}" if signed else f"{value:.1%}"


def table_twin(label: str, frame: pd.DataFrame) -> None:
    with st.expander(f"Table: {label}"):
        st.dataframe(frame, width="stretch")


st.title("Meridian")
st.caption("Paper trading only - simulated fills on real market data. No real orders "
           "are ever placed.")
tab_paper, tab_market, tab_backtest = st.tabs(["Paper portfolio", "Live market",
                                               "Backtests"])

# --------------------------------------------------------------------- paper
with tab_paper:
    portfolios = list_paper_portfolios(settings)
    if not portfolios:
        st.info("No paper portfolio yet. Start one with `uv run meridian paper run` "
                f"(strategy: `{settings.paper.strategy}`, portfolio: "
                f"`{settings.paper.portfolio}`).")
    else:
        default = (portfolios.index(settings.paper.portfolio)
                   if settings.paper.portfolio in portfolios else 0)
        name = st.selectbox("Portfolio", portfolios, index=default)
        view = load_paper(settings, name, store)
        state, val = view.state, view.valuation
        st.caption(f"Strategy **{state.strategy}** - created {state.created_at} - last "
                   f"decision {state.last_decision_time or 'none yet'}")
        if val is None:
            st.error("A held asset has no stored price; run `meridian ingest`.")
        else:
            halted = state.risk.halted_at is not None
            c = st.columns(5)
            c[0].metric("Portfolio value", f"{val.equity:,.2f} {QUOTE}",
                        pct(view.total_return, signed=True))
            c[1].metric("Available cash", f"{val.cash:,.2f}", pct(val.cash / val.equity),
                        delta_color="off")
            c[2].metric("Realized P&L", f"{state.account.realized_pnl:+,.2f}")
            c[3].metric("Fees paid", f"{state.account.fees_paid:,.2f}")
            c[4].metric("Risk state", "HALTED" if halted else "Normal",
                        risk_status(state.risk) if halted else None, delta_color="off")
            if halted:
                st.error("The kill switch halted trading: " + risk_status(state.risk)
                         + ". Review, then run `uv run meridian paper reset-kill-switch`.")
            if val.priced_at is not None:
                st.caption(f"Valued at stored prices as of {val.priced_at} UTC.")

            left, right = st.columns([2, 1])
            curve = view.equity_curve()
            with left:
                st.subheader("Equity")
                if len(curve) >= 2:
                    st.altair_chart(charts.line_chart(
                        curve.rename(state.strategy).to_frame(), y_title=f"Equity ({QUOTE})",
                        mode=theme), width="stretch")
                    st.altair_chart(charts.drawdown_chart(drawdown(curve), mode=theme),
                                    width="stretch")
                else:
                    st.info("The equity curve appears after the second hourly decision.")
            with right:
                st.subheader("Allocation")
                weights = allocation(view)
                st.altair_chart(charts.allocation_chart(weights, mode=theme),
                                width="stretch")
                table_twin("allocation", weights.rename("weight").to_frame())

            daily = daily_returns(curve) if len(curve) >= 2 else pd.Series(dtype=float)
            if len(daily):
                st.subheader("Daily and cumulative returns")
                d1, d2 = st.columns(2)
                d1.altair_chart(charts.returns_bar_chart(daily, mode=theme),
                                width="stretch")
                cumulative = (curve / state.initial_capital - 1).rename("cumulative return")
                d2.altair_chart(charts.line_chart(
                    cumulative.to_frame(), y_title="Cumulative return", mode=theme,
                    value_format="+.2%"), width="stretch")
                table_twin("daily returns", daily.rename("return").to_frame())

            metrics = view.metrics()
            if metrics:
                table_twin("performance metrics", pd.Series(metrics, name="value").to_frame())

            st.subheader("Open positions")
            if len(val.positions):
                st.dataframe(val.positions.style.format({
                    "quantity": "{:.6f}", "price": "{:,.4f}", "value": "{:,.2f}",
                    "weight": "{:.1%}", "avg_cost": "{:,.4f}", "unrealized": "{:+,.2f}"}),
                    width="stretch")
            else:
                st.write("No open positions (all cash).")

            st.subheader("Trade history")
            if len(view.fills):
                cols = ["time", "side", "asset", "quantity", "price", "notional", "fee",
                        "realized_pnl", "reason"]
                st.dataframe(view.fills[cols].iloc[::-1], width="stretch",
                             hide_index=True)
            else:
                st.write("No trades yet.")

            st.subheader("Decisions (why each trade was made or skipped)")
            st.dataframe(decision_table(view.decisions), width="stretch",
                         hide_index=True)

# -------------------------------------------------------------------- market
def forecasts_running(port: int) -> bool:
    from meridian.predict.server import is_running
    return is_running(port)


with tab_market:
    port = settings.models.live_port
    if forecasts_running(port):
        st.caption("Live candles and model forecasts, pushed as they happen (no refresh). "
                   "Display only: forecasts never place trades.")
        components.iframe(f"http://localhost:{port}/?theme={theme or 'light'}",
                          height=1280, scrolling=True)
    else:
        st.info("Live forecasts are not running. Start them in a terminal with "
                "`uv run meridian predict run`, then reload this tab. Until then, stored "
                "prices are shown below.")
        st.subheader("Current prices")
        asset = st.selectbox("Asset", settings.ingestion.assets)
        hours = st.select_slider("Window", options=[6, 12, 24, 48, 72], value=24,
                                 format_func=lambda h: f"last {h} h")

        @st.fragment(run_every=60)
        def live_chart() -> None:
            prices = recent_prices(store, settings, asset, hours)
            if prices.empty:
                st.info("No stored candles. Run `meridian ingest` or `meridian paper run`.")
                return
            last = prices.iloc[-1]
            lag = pd.Timestamp.now(tz="UTC") - last["timestamp"]
            st.metric(f"{asset}/{QUOTE}", f"{last['close']:,.4f}",
                      f"data {lag.total_seconds() / 60:.0f} min old", delta_color="off")
            st.altair_chart(charts.price_chart(prices, asset, mode=theme),
                            width="stretch")
            table_twin(f"{asset} 1m closes", prices.set_index("timestamp").iloc[::-1])

        live_chart()

# ------------------------------------------------------------------ backtests
with tab_backtest:
    runs = list_backtest_runs(settings)
    if not runs:
        st.info("No backtest results yet. Run `uv run meridian backtest`.")
    else:
        run_path = st.selectbox("Run", runs, format_func=lambda p: p.name)
        bt = load_backtest(run_path)
        m = bt.manifest
        st.caption(f"{'HOLD-OUT' if m['holdout'] else 'Research'} period "
                   f"{m['period'][0][:10]} to {m['period'][1][:10]} - commit "
                   f"{str(m['git_commit'])[:10]} - costs {m['config']['costs']}")
        names = list(bt.curves.columns)
        default = [n for n in names if not charts.is_variant(n)]
        chosen = st.multiselect("Series", names, default=default)
        if chosen:
            st.altair_chart(charts.line_chart(
                bt.curves[chosen], y_title=f"Equity ({QUOTE}, log scale)", mode=theme,
                log=True), width="stretch")
            dd = pd.DataFrame({n: drawdown(bt.curves[n]) for n in chosen})
            st.altair_chart(charts.line_chart(dd, y_title="Drawdown", mode=theme,
                                              value_format=".1%", height=220),
                            width="stretch")
            table_twin("daily equity", bt.curves[chosen])

        st.subheader("Performance vs benchmarks")
        cols = ["total_return", "cagr", "volatility", "sharpe", "sortino", "max_drawdown",
                "calmar", "avg_exposure", "trades", "turnover", "fees", "win_rate",
                "excess_cagr_vs_btc_hold", "excess_cagr_vs_market_index", "breaker_trips",
                "kill_switch_at"]
        table = bt.metrics[[c for c in cols if c in bt.metrics.columns]]
        percent = ["total_return", "cagr", "volatility", "max_drawdown", "avg_exposure",
                   "win_rate", "excess_cagr_vs_btc_hold", "excess_cagr_vs_market_index"]
        fmt = {c: "{:.1%}" for c in percent if c in table.columns}
        fmt.update({c: "{:.2f}" for c in ("sharpe", "sortino", "calmar", "turnover")
                    if c in table.columns})
        fmt.update({c: "{:,.0f}" for c in ("trades", "fees", "breaker_trips")
                    if c in table.columns})
        st.dataframe(table.style.format(fmt, na_rep="-"), width="stretch")

        st.subheader("Return by period")
        per = bt.periods.pivot(index="period", columns="name", values="return")
        st.dataframe(per[[c for c in names if c in per.columns]].style.format(
            "{:+.1%}", na_rep="-"), width="stretch")
