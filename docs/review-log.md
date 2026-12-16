# Review log: assumptions and choices awaiting your review

Written while working without you (started 2026-12-16, Milestones 4 onward). Each entry
says what I chose, why, and how to change it. Nothing here is committed yet.

Status key: **[open]** = needs your decision; **[default]** = a reasonable default I'd
keep unless you object; **[finding]** = a result you should know about.

---

## Milestone 4 - Backtesting engine

### Execution and accounting

1. **[default] Fill timing.** An order decided at hour T fills at the close of the 1m
   candle ending at T + 1 minute (`execution.fill_delay_minutes: 1`). It never fills at the
   close the decision was based on. If that candle is missing, the order is rejected
   (`no_price`) and retried next hour. It is never filled at a stale price.
2. **[default] Order sizing.** Quantity = weight change x equity / price at T. Sells run
   before buys. A sell whose target weight is 0 sells the whole position, so no dust is
   left. A buy larger than the available cash is reduced to fit.
3. **[default] Cost model.** Slippage moves the fill price (+0.05% on buys, -0.05% on
   sells), and the 0.40% fee is charged on the filled value, in USDT. Realized P&L uses
   average cost, including buy fees. The win rate is the share of sells with positive
   realized P&L.
4. **[default] Valuation.** The portfolio is valued at the last known price. A missing hour
   carries the previous price forward for valuation only. Trades never use carried prices.
5. **[default] Metrics conventions.**
   - Daily returns, annualized with 365 days; risk-free rate 0.
   - Turnover = traded value / average equity, per year.
   - Max drawdown is a positive fraction.
   - The equity curve records value at each hour *before* that hour's trades.

### Benchmarks

6. **[default] Benchmark definitions.**
   - `btc_hold`: all capital into BTC at the first decision, entry costs paid.
   - `equal_weight_hold`: 1/N bought once, never rebalanced, entry costs paid.
   - `market_index`: the index rebased to the starting capital, no costs.
   - Benchmarks are fully invested and ignore the 30% cap and 10% reserve, on purpose.
   - The rules-based `equal_weight` *strategy* is separate: it obeys all limits.

### Walk-forward

7. **[default] Walk-forward for the baselines = per-period reporting.** The baselines have
   nothing to fit, so I run one continuous simulation and report each calendar year
   (`backtest.period: YE`). `walk_forward_splits()` (expanding or rolling train/test
   windows) is built and tested, ready for Milestone 7's models.

### Your decisions, now implemented

8. **Breaker comparison, as you chose.** `backtest.compare_without_breaker: true` runs
   every strategy twice. `portfolio.circuit_breaker: true/false` is the new switch.
9. **Weekly momentum, as you chose.** `strategies.momentum.rerank_every: 7d`, anchored to
   Monday 00:00 UTC.
   - Between re-ranks it holds its picks; the usual drift band still applies.
   - If a scheduled re-rank can't run (a score is missing), it retries each hour.
   - The strategy now keeps state (its picks). The backtester calls `reset()` before every
     run. A test caught state leaking between two runs before I added this.
   - `rerank_every: 1h` restores the old behavior.

### Results (research data 2020-08-11 to 2024-12-31; hold-out untouched)

| Run | Total | CAGR | Sharpe | Max DD | Breaker trips |
|---|---|---|---|---|---|
| equal_weight | +618% | 57% | 1.10 | 64.0% | 39 |
| momentum (weekly) | +431% | 46% | 1.02 | 47.7% | 32 |
| volatility_adjusted | +514% | 51% | 1.06 | 55.7% | 35 |
| equal_weight_no_breaker | +2,327% | 107% | 1.46 | 75.5% | 0 |
| momentum_no_breaker | +1,150% | 78% | 1.32 | 53.5% | 0 |
| volatility_adjusted_no_breaker | +1,309% | 83% | 1.30 | 73.4% | 0 |
| btc_hold | +688% | 60% | 1.10 | 77.2% | |
| equal_weight_hold | +1,256% | 81% | 1.21 | 74.5% | |
| market_index | +1,222% | 84% | 1.24 | 78.1% | |

10. **[finding] The 15% breaker is very costly in this period.**
    - It trips 32-39 times in 4.4 years and cuts returns by roughly 3-4x.
    - It lowers the worst drawdown only modestly (equal-weight 64% vs 75.5%), because
      losses accumulate across episodes.
    - It keeps selling near local lows and re-entering a week later.
    - **[open]** Options:
      - keep it as a live-trading safety net only;
      - raise the threshold (e.g. 25-30%);
      - make it a hard stop that needs your manual reset;
      - replace it with volatility targeting (scale exposure down as volatility rises).
      I'd lean towards volatility targeting as a later experiment, but it's a strategy
      change, so it's your call.
11. **[finding] Rebalanced equal-weight beat buy-and-hold equal-weight** (+2,327% vs
    +1,256%) despite costs and a 10% cash buffer. Most of the gap is 2021. Rebalancing
    topped SOL up after it fell about 50% in late 2020, just before its roughly 100x rise
    in 2021. This is real but period-specific: don't read it as a general edge.
12. **[finding] Weekly momentum is no longer a disaster.** It still trades a lot (38x
    equity per year, about $39k in fees on the no-breaker run). It has the lowest
    drawdowns, because the absolute filter moves it to cash in downtrends; 2022 was -35%
    against BTC's -64%.
13. **[finding] Runtime:** 6 backtests over 38,600 hours each take about 2.5 minutes when
    run in parallel (`backtest.workers: 0` = auto). That's down from 8 minutes for 3,
    after removing per-hour pandas overhead.

---

## Milestone 5 - Paper broker and live paper trading

14. **[default] One code path.** The backtester and the paper trader both run
    strategy -> portfolio manager -> `execute_decision` -> `PaperBroker` -> the execution
    simulator. A test checks that 7 paper steps reproduce the backtest's equity and fills
    exactly.
15. **[default] Timing.** Hour T is decided about 75 s after T: the fill candle closes at
    T + 1 min, then there's the 10 s ingestion grace and a 5 s extra delay
    (`paper.extra_delay_seconds`). The fill uses the 1m close at T + 1 min, as in the
    backtest.
16. **[default] Missed hours are not traded retroactively.** After downtime the trader acts
    on the latest hour only (realistic: you can't trade the past). Equity rows exist only
    for hours that were decided.
17. **[default] Features are recomputed each hour from the last 400 days of 1m data**
    (`paper.feature_lookback_days`), not read from the research feature store. That keeps
    live features independent of when you last ran `features build`. It costs about 6 s
    an hour and gives identical values (tested), as long as the window covers about 200
    days (index rebalance lookback).
18. **[default] The paper trader syncs data itself** (`paper.sync_data: true`), so you
    only run one process. Running `meridian live` as well is safe (shared writer lock) but
    unnecessary.
19. **[default] Stateful strategies are rebuilt on restart** by replaying the window's
    earlier snapshots. Momentum's picks therefore survive restarts without being saved.
20. **[default] Crash safety.**
    - Ledger rows are appended first; the atomic replacement of `state.json` is the commit.
    - Uncommitted rows are rolled back on load.
    - Rejections now record their decision time, as fills do, so rollback treats them the
      same way.
21. **[open] Your `default` paper portfolio has not been started.** Starting it fixes its
    start date and strategy (`equal_weight` by default). I tested on a throwaway
    portfolio, then deleted it. Pick the strategy and run `uv run meridian paper run` when
    you're ready. Note the breaker findings above: `portfolio.circuit_breaker` applies to
    paper trading too.
22. **[default] Valuation in `paper status`** uses the latest stored 1m close for each held
    coin, so it's only as fresh as the last sync.
23. **[finding] Live check:** one real step at 2026-12-16 00:00 UTC synced, computed
    features, decided and filled 5 buys at the 00:01 price in 7.6 s. The first hour put
    50% to work (the turnover cap), 10% per coin.

---

## Milestone 6 - Dashboard

24. **[default] New dependency: Streamlit 1.68** (`uv add streamlit`; listed in the spec's
    stack). Charts use Altair, which comes with Streamlit, so nothing else was added.
    MLflow and LightGBM are not added yet (Milestone 7).
25. **[default] Layout:** the UI is in `dashboard/app.py` (the spec's repo layout).
    Loading and calculations are in `src/meridian/dashboard/` so they can be tested.
    Portfolio valuation moved to `meridian/paper/valuation.py`, shared by
    `paper status` and the dashboard.
26. **[default] Three tabs:** Paper portfolio, Live market, Backtests. They cover all ten
    items in the spec. "Model predictions" is a clearly labelled placeholder on the live
    chart until Milestone 7.
27. **[default] Localhost only.** Streamlit listens on every network interface by default.
    My first test run was reachable on your LAN at 192.168.1.152. `meridian dashboard` now
    binds to localhost; `--address 0.0.0.0` opts in to sharing.
28. **[default] Chart rules** (from the data-viz guidance):
    - colors follow the entity, so BTC is the same blue everywhere and filters never
      repaint;
    - `_no_breaker` runs share their strategy's hue and are dashed (the legend shows the
      dash);
    - one y-axis per chart; backtest equity is on a log scale fitted to the data;
    - every chart has a table view.
    The palette passed the colorblind validator in both modes. Light mode has 4 colors
    below 3:1 contrast, mitigated with legends, direct labels and tables as the guidance
    requires.
29. **[finding] What I could and couldn't verify visually.** I rendered the real charts to
    PNG and checked them: equity, drawdown, daily returns, allocation, and dark-mode data
    colors. Two fixes came out of that (axis range, dashed legend). The full app renders
    with no exceptions in a headless test, and the real server answered its health check.
    I haven't seen the whole page in a browser: please look at layout and dark-mode chart
    styling when you first open it.
30. **[default] Backtest curves are shown as daily points** (last value per day). Hourly
    data would mean about 350k points per chart, too heavy for a browser. Metrics are
    still computed from the hourly data.

---

## Milestone 4b - Risk layers replace the 15% circuit breaker

You approved trying volatility targeting, gradual drawdown de-risking and a hard kill
switch ("try it out and see what works"). Experiment: `experiments/risk_overlay.py`,
results in `experiments/results/risk_overlay_20261216T014940Z.csv`. Settings were chosen
on 2020-08-11 to 2022-12-31 ("select") and checked on 2023-2024 ("check"). 2025+ was not
loaded.

31. **[finding] Legacy breaker: worst option in both windows.** Equal-weight Sharpe 0.97
    vs 1.22 with no risk layer (select) and 1.38 vs 2.08 (check). This confirms entry 10.
32. **[finding] Volatility targeting = de-leveraging, no free lunch.** It cut volatility
    and drawdown, but return fell about as much: equal-weight full-period Sharpe 1.37-1.44
    for targets of 30-60% vs 1.46 without. It made volatility_adjusted and momentum worse.
    The one-factor estimate also runs about 15% low (the 40% target realized 47% in the
    select window). **Built, tested, switched off by default.**
33. **[finding] Drawdown scaling helped in the bear-heavy window, cost a little in the
    bull window.** Select-window Sharpe (equal-weight / volatility-adjusted):
    - no layer: 1.22 / 1.14;
    - 10->25% from the all-time peak: 1.40 / 1.53;
    - 15->35% from the 180-day peak: 1.42 / 1.37.

    In the check window (2023-24 bull, shallow drawdowns) every layer lagged no layer:
    2.08 / 1.76 vs 1.81 / 1.57 for 15->35%, and only 1.70 / 1.42 for the all-time version.
    That one halved the 2023-24 return, because it stayed de-risked long after 2022.
34. **[open] Which drawdown setting: I deviated from my own selection rule.** Strictly by
    the select window, "10->25% from the all-time peak" won. I chose "15->35%, 180-day
    peak" instead:
    - it is nearly as good in select;
    - it costs much less in check;
    - over the full period it is best on Sharpe and Calmar (equal-weight 1.54 / 1.53 vs
      1.46 / 1.41 without; max drawdown 64% vs 76%; CAGR 98% vs 107%).

    Using the check window to choose means it is no longer an unbiased confirmation. The
    2025 hold-out still is. If you want the strict rule, set `start: 0.10, end: 0.25,
    peak_window: ""`.
35. **[finding] Momentum is hurt by every layer** (full Sharpe 1.32 without, 1.05-1.24
    with). It already holds cash when nothing has positive momentum, so the overlay
    de-risks twice. The overlay is global for now; per-strategy settings are a possible
    later change, not done.
36. **[finding -> default] The kill switch cannot be a 35% market stop.** At 35% it
    tripped for every strategy by May 2021 (momentum in Sep 2020), then sat in cash for
    3-4 years. At 50% it still tripped in 2021-22. Its select-window "wins" are luck: it
    happened to be in cash for the 2022 crash. With drawdown scaling on, the worst
    research drawdowns are 54-64%. I set the switch to **75% from the all-time peak**, so
    it never trips in 2020-2024. It is a last resort for a broken system or model, not
    risk management. Reset is manual: `meridian paper reset-kill-switch --yes`, which also
    restarts the all-time peak.
37. **[default] Mechanics:**
    - the layers multiply the invested targets after the 30% cap and 10% reserve, so
      every limit still holds, and they never add exposure;
    - small changes in exposure still pass the 2% rebalance band, so turnover rose only
      modestly (equal-weight 2.2 -> 3.3x a year);
    - the 180-day peak is tracked as daily maxima, stored in the paper `state.json`;
      older state files load with empty values;
    - "breaker on/off" runs are now general variants (`backtest.variants`, named
      `strategy@variant`). Old saved runs with `_no_breaker` still display correctly;
    - the legacy breaker remains available (`circuit_breaker: true`) but defaults off.

---

## Not done yet (waiting for you)

- Milestones 4-6 are committed (f13c454, a2ada86, 9e271bd on `milestone-4-backtest`).
  The risk-layer work (4b) is on `milestone-4b-risk-overlay` and is **not committed**.
- **Milestone 7 (predictive models) not started.** Entry 10 is now answered by 4b.
