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

## Milestone 7 - Forecast models and live forecast chart

38. **[your call] Horizons 5m to 3d**, as you chose. Short horizons stay display-only
    (decision 2). A 3-day horizon is added to the 1h/4h/24h set.
39. **[default] New dependencies:**
    - LightGBM 4.7 and MLflow 3.18 (local sqlite at `data/mlflow.db`; no server).
    - scikit-learn was already present.
    - MLflow pins python-dateutil to 2.9.0.post0 (it was 4.0.0); nothing else depends on
      the newer version.
    - The chart library, TradingView Lightweight Charts 5.4.0 (Apache-2.0), is stored in
      `src/meridian/predict/static/vendor/` with its license. It was checked against the
      npm sha512, so it needs no internet or CDN.
40. **[default] Minute features are separate from the hourly trading features**
    (`features/minute.py`). There are 46, all scale-free.
    - Windows up to 60 minutes need every minute.
    - Longer windows accept up to 5% missing minutes. Otherwise one exchange outage (the
      longest was 4.7 hours) would blank 7-day features for a week.
    - The research dataset samples every 5 minutes. Each horizon trains on a coarser
      grid (5m to 2h apart) so that overlapping targets don't dominate.
41. **[default] Targets and scoring:**
    - Models learn volatility-adjusted forward returns (a z-score), as decision 3 says.
    - They are scored on real forward returns: IC, cross-sectional IC, hit rate, error vs
      zero.
    - Walk-forward uses an expanding window with 180-day test periods from 2022-01-01.
      Training rows are purged so their target ends before the test period starts.
42. **[default] Calibration.** LightGBM's raw forecasts overstated the size of moves, so
    their error was worse than predicting zero. Each training window now holds back its
    last 15%, in two parts separated by the horizon:
    - the first part chooses the number of trees;
    - the second fits a scale factor (0 to 1) for the forecast's variation around its
      mean.

    The model's average drift is dropped: the 2020-21 bull run is not skill. Tests
    caught two problems in the first version (calibrating on the early-stopping data,
    and counting drift as signal). Volatility models are not calibrated this way.
43. **[default] Selection and the "skill" label.** Each horizon uses the model with the
    best mean IC across test periods. It is labelled "skill" only if that mean is
    positive, positive in more than half the periods, and has a t-stat of at least 2.

    **Open point:** at 1h and 4h, LightGBM forecast zero in 3 of 7 periods, because
    calibration found no signal. The ridge/LightGBM average was positive in 7/7 periods
    with a lower IC. I kept the rule as written rather than tune it after seeing the
    results. A rule that prefers consistency is a reasonable alternative.
44. **[default] Live forecasts (`meridian predict run`):**
    - It polls every 2 s. The forming candle is drawn but never fed to a model.
    - It predicts 10 s after each minute closes, from 8 days of stored and fetched
      candles. It also stores new candles, as `meridian live` does; `--no-store`
      turns that off.
    - It pushes events to the browser with Server-Sent Events, the one-way "webhook"
      you asked for. The browser only appends; nothing reloads.
    - The server binds to 127.0.0.1 and is read-only. Static file paths are checked
      against traversal.
    - Forecasts are logged to `data/predictions/<date>.jsonl`.
45. **[your call] Hold-out vs live data.** Watching live 2026 forecasts means looking at
    data from the hold-out era. Proposal: fix the one-time hold-out as 2025-01-01 to
    2026-12-15, evaluated once at the end, and treat everything after that as a
    separate, ongoing forward test, which the prediction log records.

---

## Research program (feature lab), in progress

Plan approved 2026-12-16 (research only; nothing changes in trading or live forecasts
until you review). Everything runs on 2020-08-11 to 2024-12-31; the hold-out is not read.

46. **[default] Feature lab (`meridian research run <family>`).** Each candidate family
    is added to the 46 base features and compared, by walk-forward, with the base alone:
    daily rank IC difference, Newey-West t, folds better, and the volatility model's daily
    squared-error gain. Families are computed once and cached.
47. **[default, revised after a failed control] Lab v2.** The first run included a
    placebo family of pure noise, which must fail. **It did not:** t = 4.0 at 1h with 6/7
    folds better, which would have passed. Cause: each fold's predictions come from one
    fitted model, so randomness in fitting is shared by ~180 days and a day-level t counts
    it as evidence. Changing only the LightGBM seed gave |t| up to 2.2. Extra columns also
    reshuffle the 70% column sampling. Fix, fixed before re-running anything:
    - every lab model averages 3 seeds;
    - no column sampling in the lab (`colsample_bytree` 1.0);
    - three independent placebo draws; a family must beat t >= 3 *and* every placebo's t
      at that horizon, with >= 4/7 folds better.
    The v1 results (seen for 8 families) are discarded; all families are re-run on v2.
    Adoption still goes through the full `models evaluate` (Stage 6), with the production
    settings.
48. **[result] Dynamic model averaging (`meridian research models`): rejected.** Online
    weights for zero/ridge/LightGBM spread almost evenly (about 1/3 each), because
    day-to-day log scores barely separate weak models. Daily IC fell at every horizon
    (for example 4h: 0.081 -> 0.025, t -8.9). Kept as code, not used. This answers entry
    43 partly: averaging the models does not beat picking one.
49. **[result] Adaptive conformal bands: a clear win for the chart's band.** The fixed
    +-1 sigma band covered 65-77% instead of 68%, and some months were off by 12-18
    points at 1h-24h (the volatility model's sigma is too wide on average). Adaptive
    conformal inference (Gibbs & Candes) hit 68.3% at 5m-4h with every month within
    1 point (24h: 67.3%, worst month 4.4 points; 3d: worse, too few independent
    outcomes). Proposed for the live chart in Stage 6: band = forecast +- k x sigma, with
    k updated from matured outcomes (typically 0.8-1.1).
50. **[default] New research data (`meridian bulk`).** From data.binance.vision only, each
    file SHA-256 checked, resumable, stopped at 2024-12-31 (the command refuses later
    dates):
    - spot trades for BTC and ETH, reduced to per-minute order-flow summaries (whale
      size thresholds come from the previous month, so they are point-in-time). One
      month reconciled exactly with the stored candles' volume and taker-buy volume;
    - perp premium index, perp 1m candles, funding, and 5-minute open interest/long-short
      metrics, all coins. Historical test only: the live futures API is geo-blocked here
      (HTTP 451) and we do not work around it. Metrics are treated as known 5 minutes
      after their timestamp.
51. **[default] Hawkes reflexivity estimate.** It uses the Fano factor of 1-minute trade
    counts. With 10-second bins, a unit test on a simulated Hawkes process (true n = 0.5)
    gave 0.11. Bins must be long next to the excitation memory, so the feature is a
    relative gauge, not an exact estimate.

55. **[result] Feature lab v2, all 18 families (2022-2024 walk-forward).**
    - **Return forecasts:** only `fragility` passes, at 1h: t 5.17, 5/7 folds, against
      a noise bar of 3.52, with no loss elsewhere. It is five cheap stress gauges:
      absorption ratio over 24h and 7d and its change, market lag-1 autocorrelation,
      and variance trend. It was added as the control for `topology`; topology itself
      did not pass (larger average gains at 4h-24h but only 3/7 folds).
    - **`memory`** wins at 1h and 4h but loses at 24h and 3d, so it fails as written.
      Each horizon has its own model, so a per-horizon rule would accept it. That is
      your call, and changing the rule after seeing results weakens the test.
    - **Volatility model:** `leadlag` (t 11.7 at 15m), `ranges` (t 12.2 / 8.3 / 4.8 at
      15m / 1h / 4h) and `liquidity` (t 6.2 / 4.1 / 3.3) are clear wins. Noise reached
      at most |t| 2.5.
    - **Fail:** efficiency, signature, clocks, liquidity (for returns), bocpd, hmm,
      jumpmodel, wasserstein, kalman, topology, trades.
    - **`derivatives`** fails: +0.015 at 24h (5/7) but -0.007 at 1h (t -5.4). Open
      interest starts in 2021-12 for 4 of 5 coins; a 2022+-only test would be the fair
      re-check, if you want one.
56. **[default] Ten noise draws.** With three draws, placebo #1 itself "passed" at 1h
    (t 3.52 against the other two). Seven more draws (placebo4-10) were run to estimate
    the null's tail before trusting `fragility`.
57. **[result] Noise null, ten draws.** No draw passes. The largest return gains are
    t 3.52 (placebo #1) and 3.23 (#5), both at 1h. `fragility`'s 5.17 clears every draw,
    so it is treated as real. On volatility, noise reached |t| 3.9 (placebo #8, 1h), so
    volatility gains near t 3.3 (leadlag 1h, liquidity 4h) are not distinguishable from
    chance. The large ones (t 4-12) stand.
58. **[result] Pruning and compression bake-off (base + fragility, 51 features).**
    Each variant was fitted inside every training window
    (`data/research/compress/20261217T051724Z`).
    - **Every "replace" variant is clearly worse at every horizon:** PCA, PLS, kernel PCA,
      MLP bottleneck and UMAP lose 0.01-0.14 IC, with t from -2.5 to -21.
    - **Cluster pruning** is worse at 1h (t -3.4) and 4h. Its +0.029 at 24h holds in
      only 2/7 folds; it kept as few as 6 of 51 features in some folds.
    - **Of the "augment" variants**, only PCA is non-inferior (24h +0.009, t 3.2, but
      3/7 folds). That misses the 4/7 rule, so by the pre-registered rule the simpler
      set wins.
    - **Conclusion:** keep all features. Decision 4 (no dimension reduction) is
      confirmed by evidence.

### Stage 6: adoption (you delegated the choices on 2026-12-17: "pick what you think will
### produce the best edge, but also experiment in case your assumptions are wrong")

59. **[default] Picks, and the rules that can overturn them, fixed before the
    confirmation run** (`experiments/stage6_confirm.py`):
    - **Returns:** add `fragility`, the only family that passed. The lab tested it on
      15m-24h only; it is used at 3d unless it loses more than 0.002 IC there.
    - **`memory`, per horizon:** re-tested on top of fragility. It is adopted at a
      horizon only with t ≥ 3.52 (the highest of ten noise draws, stricter than the
      original 3.0) and at least 4/7 test periods better. Allowing per-horizon adoption
      after seeing results weakens the test; the stricter bar is the price.
    - **Volatility:** `leadlag` + `ranges` + `liquidity` as a separate feature set for
      the volatility model. It is adopted if the combined set has t ≥ 3.9 (the noise
      maximum on volatility) at some horizon and no horizon below t -2. A family stays
      only if dropping it costs t ≥ 2 somewhere. `fragility` is kept out of the
      volatility model because alone it made volatility worse (t -5.7 at 15m).
    - **Not pursued:**
      - `derivatives` on 2022+: it has no live source (the futures API is geo-blocked),
        so even a pass could not be used.
      - `trades`: nothing at any horizon.
      - Topology, regimes and compression: they failed.
60. **[default] Entry 43 resolved: select by the daily-IC t-stat.**
    - Each horizon's return model is now the one with the highest Newey-West t of its
      daily IC, over about 1,000 test days.
    - Days on which a model forecasts nothing count as IC 0. Without that, a model that
      goes silent when unsure looked stronger than it is.
    - A per-period t over only 7 periods was tried first and rejected: on pure noise it
      reached t 11 when the period ICs happened to be similar.
    - On the existing evaluation, LightGBM still wins at 1h and 4h (t 11.4 and 10.2 vs
      6.8 and 2.2 for the average), even counting its silent periods. The new rule keeps
      the old choice for a sound reason.
    - 24h becomes "skill" (ridge/LightGBM average, t 3.9, 5/7 periods positive).
61. **[default] Entry 45 resolved: the hold-out is frozen as 2025-01-01 to 2026-12-15**,
    to be evaluated once at the end. Everything after 2026-12-15 is a separate forward
    test (the live prediction log and paper trading).
62. **[default] Conformal band width in the live chart.** Each horizon's ±band is the
    volatility forecast × a scale: the 68.27% quantile of |actual - forecast| / sigma over
    the last 365 days of walk-forward predictions. A fixed ±1 sigma covered 65-77%. The
    online adaptive version (research model layer) needs matured live outcomes; it is a
    later step.
63. **[default] One new trading rule, fixed before its first run: `forecast_tilt_weekly`.**
    It is the hourly tilt, recomputed only on Mondays 00:00 UTC (as momentum re-ranks)
    and held in between. Entry 54 showed the forecasts carry value at near-zero cost, so
    the question is whether trading about weekly keeps enough of it to beat 0.9% round
    trips. It is judged against equal weight on the same 2022-2024 backtest. The three
    Milestone 8 rules are re-run unchanged on the new forecasts.
64. **[result] Confirmation run** (`experiments/results/stage6_confirm_20261218T022138Z.json`).
    The rules in entry 59 decide:
    - **`fragility` for returns at 15m, 1h, 4h and 24h. Not at 3d,** where it lost
      0.021 IC (t -1.7).
    - **`memory` for returns at 4h only:** +0.012 on top of fragility, t 3.95, 6/7
      periods. Elsewhere it is below the bar (1h t 0.8, 24h t 0.1, 3d t 1.0).
    - **Volatility gets `leadlag` + `ranges` + `liquidity`:** t 16.7 / 10.4 / 4.4 at
      15m / 1h / 4h, and +0.3 / +0.2 at 24h / 3d (no harm).
      - Each family earns its place: dropping leadlag costs t 15.3 at 15m, ranges 9.4,
        liquidity 3.5.
      - `memory` adds little to volatility (t 1.9-2.6), below the 3.9 bar, so it stays
        out.
    - **Untested horizons stay on the base return set:** 5m, 30m and 3d. They get the
      volatility set, which is global; the new evaluation is checked for any loss there.
    - **Cost of `memory`:** the live server now keeps 91 days of candles, and a
      forecast takes about 2 s instead of 0.7 s, within the 10 s it has.
65. **[result] Adopted, re-evaluated, re-traded.**
    - **Full walk-forward** (`data/models/evaluations/20261218T023626Z`): IC rose at 1h
      (0.047 to 0.049, with one more test period active) and at 4h (0.046 to 0.048).
      The volatility models improved at every horizon, including the untested 5m and
      30m.
    - **15m:** in the first full evaluation, fragility *lost* 0.008 IC at 15m (one test
      period went silent). Its lab gain there had been negligible (t 1.5, 1/7). The
      lab's own "no horizon loses > 0.002" rule was applied to this production check, so
      15m is back on the base set. This rule was applied after seeing the result, and is
      recorded as such.
    - **Live bundle:** `20261218T024601Z`, 85 features. Band scales are 0.83-1.10.
    - **Trading** (`data/backtests/20261218T023412Z_research_forecast`, 2022-2024,
      0.45% per trade):
      - gate -9.5% (was -28.3%), hold +5.4% (was -7.6%), tilt -13.5% (was -7.3%);
      - the new `forecast_tilt_weekly` +36.7% (Sharpe 0.45, fees $1,623);
      - equal weight +76.3% (0.63).
      **Nothing beats equal weight; forecasts stay display-only.**
    - **Why** (cost sweep, diagnostic only):
      - at 0.05%/trade the hourly tilt makes +92% against equal weight's +78%, and the
        weekly tilt +74%;
      - at 0.10% the hourly tilt +70%, weekly +68%, equal weight +78%.
      The edge lives in the first hours after a forecast, and a weekly rebalance arrives
      after it is gone. The better ICs gave *less* gross tradeable value than the base
      set (hourly tilt at near-zero cost: +92% vs +128%).
    - **Ways that could still work, each a new pre-registered test:**
      - maker (limit) orders at about 0.1%, where the hourly tilt nearly ties;
      - a forecast-timed entry for trades the baselines make anyway (e.g. delaying
        momentum's Monday buys by a few hours when the 24h forecast is negative), which
        costs no extra turnover.

---

## Milestone 8 - Trading on forecasts (research backtest)

52. **[default] Forecast feed from walk-forward predictions.** Backtests use the
    `models evaluate` out-of-sample predictions (2022-2024), so no backtested decision used
    a model that had seen its future. Expected return = vol-adjusted forecast x per-minute
    24h volatility x sqrt(horizon minutes), the same as the live chart. The 24h trading
    forecast is the "multi-horizon ensemble" of AGENTS.md: non-negative least squares of
    the realized 24h return on the 1h, 4h and 24h forecasts, refit monthly on matured
    outcomes only. It found that the 1h forecast, scaled up 6-13x, helps predict 24h
    returns: the short-term signal persists.
53. **[finding] Calibrated forecasts rarely exceed costs.** The 24h forecast's spread is
    about 0.35% against a 0.9% round trip; only 1.4% of hours forecast more than the
    cost. Decision 1 ("trade only when the expected gain exceeds the cost") therefore
    rarely trades. Three rules were fixed before testing: the literal gate; a gate on
    a smoothed forecast x a 7-day hold; and an equal-weight tilt.
54. **[result] Not adopted.** All three lost money in 2022-2024 at our costs (gate -28%,
    hold -8%, tilt -7%) while equal weight made +76% and BTC +101%. Diagnostics (not
    used to choose anything):
    - at zero cost the forecasts add real value (tilt +128% vs equal weight +89%);
    - at 0.1% per trade, about the cheapest retail spot pricing, the tilt only ties
      equal weight, and the other two still lose.
    The edge exists but is smaller than any realistic cost. Forecasts remain
    display-only. Options to revisit: a slower use (weekly rebalance, or a filter on
    momentum picks), stronger features from the research lab, or lower costs (maker
    orders). Each would be a new, pre-registered test.

---

## Not done yet (waiting for you)

- Milestones 4-6 are committed (f13c454, a2ada86, 9e271bd on `milestone-4-backtest`), and
  4b as e5d1667 on `milestone-4b-risk-overlay`.
- **Milestones 7 and 8 and the research program are on `milestone-7-models` and are not
  committed.** Entries 43 and 45 are resolved (60, 61).
- Still to come for the models: using the 1h/4h/24h forecasts in trading decisions, with
  the cost gate and a turnover penalty. That includes testing hourly vs more frequent
  decisions. Nothing traded on a forecast yet.
