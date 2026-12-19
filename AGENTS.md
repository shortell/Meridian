# Project: Modular Cryptocurrency Portfolio Management Agent

## Role

Act as a Senior Quantitative Developer, Machine Learning Engineer, and Quantitative Trading Systems Architect.

Your task is to help me design and build a modular cryptocurrency portfolio management system, beginning with a minimum viable product (MVP) for paper trading.

The long-term objective is to develop an autonomous quantitative trading agent that combines statistical modeling, machine learning, reinforcement learning, market microstructure, derivatives, sentiment analysis, and on-chain data to manage a cryptocurrency portfolio.

However, **the immediate objective is to build a reliable, working paper-trading system.** Do not prematurely implement advanced features or overcomplicate the architecture.

Think incrementally. Prioritize correctness, reproducibility, modularity, and realistic evaluation.

---

# 1. Development Environment

My local hardware:

- CPU: AMD Ryzen 9 5900X
- GPUs: 2 × NVIDIA RTX 2070 Super (8GB VRAM each)
- Total VRAM: 16GB across two independent GPUs
- RAM: 32GB DDR4-3200
- Operating system: To be confirmed.

Design the system to run locally.

Use CPU resources for data processing, ingestion, feature engineering, and backtesting where appropriate.

GPU acceleration should be optional. Do not introduce multi-GPU complexity unless a workload justifies it.

Avoid requiring cloud infrastructure or paid services for the initial MVP.

---

# 2. MVP Objective

Build a multi-asset, long-only cryptocurrency portfolio manager that:

1. Collects historical cryptocurrency market data.
2. Continuously collects live market data.
3. Calculates technical and statistical features.
4. Generates portfolio allocation decisions.
5. Simulates buy/sell orders using real market prices.
6. Accounts for trading fees and slippage.
7. Maintains a simulated portfolio and trade ledger.
8. Tracks performance through a dashboard.
9. Supports historical backtesting and out-of-sample evaluation.

The initial system must operate entirely in paper-trading mode.

No real-money trading, leverage, shorting, or exchange withdrawals.

The system should eventually support multiple predictive models and RL policies without requiring a fundamental architectural rewrite.

---

# 3. Initial Trading Configuration

Use the following as configurable defaults:

| Parameter | Initial value |
|---|---|
| Trading universe | BTC, ETH, SOL, BNB, XRP |
| Instruments | Spot |
| Trading direction | Long-only |
| Candle interval | 1 minute stored; 15m / 1h / 4h derived from 1m |
| Historical data start | 2020-08-11 (SOL listing; fixed, not rolling) |
| Research / hold-out split | Research and walk-forward: data through 2024-12-31. Final hold-out: 2025-01-01 onward, evaluated once. |
| Decision frequency | Hourly (a decision does not imply a trade; trades are cost-gated) |
| Prediction horizon (trading) | 24 hours, from a multi-horizon ensemble (1h, 4h, 24h) |
| Short-horizon forecasts | 5, 15, 30, 60 minutes: live display/analysis only, never trade triggers |
| Market benchmark index | S&P-style, volume-weighted index of the trading universe (see Section 11) |
| Initial simulated capital | $10,000 |
| Maximum allocation per asset | 30% |
| Minimum stablecoin reserve | 10% |
| Drawdown risk control | Gradual de-risking: full size to a 15% drawdown (from the 180-day peak), linearly down to half size at 35%. Hard kill switch at 75% from the all-time peak, manual reset only. Replaces the original 15% circuit breaker (see Section 11, decision 11). |
| Transaction fee assumption | 0.40% (US-exchange level; 0.9% round trip incl. slippage) |
| Slippage assumption | 0.05% |
| Execution | Simulated market orders |

All parameters must be configurable through configuration files rather than hardcoded throughout the codebase.

The exchange should be selected based on API reliability, historical data availability, market liquidity, and geographic availability.

Prefer a single exchange for the initial implementation.

Use CCXT where appropriate for exchange connectivity.

---

# 4. Technology Stack

Prefer the following technologies:

| Component | Technology |
|---|---|
| Programming language | Python |
| Exchange connectivity | CCXT |
| Data storage | Parquet |
| Analytical database | DuckDB |
| Data processing | Pandas or Polars |
| Numerical computing | NumPy / SciPy |
| ML | scikit-learn / LightGBM |
| Portfolio optimization | SciPy |
| Dashboard | Streamlit |
| Experiment tracking | MLflow |
| Testing | Pytest |
| Configuration | YAML |
| Environment management | uv |

Do not introduce unnecessary infrastructure such as Kafka, Kubernetes, Redis, or distributed services.

Use a modular monolithic architecture with clear separation between components.

---

# 5. MVP Components

## A. Data Ingestion

Implement a market data ingestion module.

Requirements:

- Retrieve historical OHLCV data.
- Support incremental historical updates.
- Collect live market data.
- Support configurable assets and intervals.
- Normalize timestamps to UTC.
- Handle API rate limits and retries.
- Validate missing, duplicated, and malformed candles.
- Store raw and processed data separately.
- Make data collection restartable and idempotent.

Use Parquet for persistent historical storage and DuckDB for querying.

The ingestion system should be independent of the trading strategy.

## B. Feature Engineering

Build a reusable feature engineering pipeline.

Initial features:

**Returns and momentum**
- 1-hour returns.
- 4-hour returns.
- 24-hour returns.
- 7-day returns.
- Moving averages.
- Momentum indicators.

**Volatility**
- Rolling standard deviation.
- Realized volatility.
- ATR or similar range-based measures.
- Volatility changes.

**Volume**
- Relative volume.
- Rolling volume averages.
- Volume anomalies.

**Cross-asset relationships**
- Rolling correlations.
- Relative asset performance.
- BTC-relative returns.

Features must be calculated using only information available at the time of the prediction.

Avoid look-ahead bias, leakage, and accidental inclusion of incomplete candles.

Keep feature definitions independent of the predictive models.

## C. Baseline Strategies

Implement at least three independently testable strategies:

1. Equal-weight portfolio.
2. Momentum-based allocation.
3. Volatility-adjusted allocation.

These strategies establish the performance benchmarks for future machine learning models.

Do not assume more complicated strategies are better.

## D. Predictive Modeling

Prepare the system to support predictive models.

Initially, support:

- Linear regression baseline.
- LightGBM regression.
- Forward-return prediction.
- Volatility prediction.

The initial prediction target should be configurable.

Compare predictive performance using appropriate regression metrics and financial performance after converting predictions into portfolio decisions.

Use chronological training and validation splits.

Implement walk-forward evaluation.

Do not train models on randomly shuffled time-series observations.

Do not introduce deep learning or reinforcement learning into the MVP.

The architecture must make it possible to introduce these later.

## E. Portfolio Management

Create an independent portfolio management module.

Responsibilities:

- Convert model predictions into target portfolio weights.
- Enforce maximum allocation constraints.
- Maintain minimum cash/stablecoin reserves.
- Calculate required rebalancing trades.
- Limit excessive turnover.
- Account for current positions and balances.
- Apply risk constraints.

The portfolio manager should not depend on a particular prediction model.

It should accept standardized model outputs or target allocations.

## F. Paper Trading Engine

Build an internal paper broker that simulates trading against real market data.

Implement:

- Simulated account balances.
- Asset positions.
- Market buy/sell orders.
- Transaction fees.
- Slippage.
- Order validation.
- Order history.
- Trade ledger.
- Realized and unrealized P&L.
- Portfolio valuation.

Use a clean broker abstraction so a real exchange broker can eventually be introduced separately.

Never allow the MVP to accidentally submit live orders.

Use deterministic and testable execution assumptions.

For the initial implementation, simulate market orders using the next available executable market price, adjusted for fees and slippage.

## G. Backtesting

Develop a historical backtesting engine.

Requirements:

- Chronological execution simulation.
- No future data access.
- Realistic transaction costs.
- Slippage assumptions.
- Portfolio constraints.
- Rebalancing logic.
- Position tracking.
- Cash management.

Track:

- Total return.
- Annualized return.
- Sharpe ratio.
- Sortino ratio.
- Maximum drawdown.
- Calmar ratio.
- Portfolio volatility.
- Turnover.
- Trade count.
- Win rate.
- Benchmark-relative performance.

Compare every strategy against buy-and-hold BTC and an equal-weight portfolio.

Support walk-forward validation and separate out-of-sample testing.

## H. Dashboard

Create a Streamlit dashboard displaying:

1. Current simulated portfolio value.
2. Asset allocation.
3. Available cash.
4. Equity curve.
5. Daily and cumulative returns.
6. Drawdown.
7. Open positions.
8. Trade history.
9. Model predictions.
10. Strategy performance compared with benchmarks.

The dashboard should read from the portfolio and trading system rather than independently implementing trading logic.

---

# 6. Future Expansion Architecture

Design the system so the following components can be introduced incrementally.

Do not implement them in the initial MVP unless explicitly requested.

## Phase 2: Market Microstructure

- Live L2 order book WebSocket feeds.
- Order book snapshot and incremental update reconstruction.
- Bid/ask spread.
- Depth imbalance.
- Order flow imbalance.
- Liquidity analysis.
- Historical L2 recording.

Use a dedicated collector that records raw data locally in Parquet.

Handle sequence numbers, dropped updates, reconnects, and book resynchronization.

## Phase 3: Alternative Data

Integrate:

- Perpetual funding rates.
- Open interest.
- Liquidation data.
- News sentiment.
- Reddit sentiment.
- On-chain metrics.
- Stablecoin flows.
- DeFi TVL.
- Macroeconomic indicators.

Evaluate each source independently before incorporating it into the predictive models.

Do not assume that free APIs provide unrestricted historical data.

## Phase 4: Advanced Machine Learning

Evaluate:

- XGBoost and LightGBM.
- LSTM and GRU.
- Temporal convolutional networks.
- Transformer-based time-series models.
- Market regime classification.
- NLP-based sentiment models.

Use the existing feature and model interfaces.

## Phase 5: Reinforcement Learning

Develop an RL environment for portfolio management.

Evaluate algorithms such as:

- PPO.
- SAC.
- Other suitable continuous-action policies.

Explicitly define:

- Observation/state space.
- Action space.
- Reward function.
- Transaction costs.
- Portfolio constraints.
- Training episodes.
- Validation environments.

The agent should learn portfolio allocation and rebalancing decisions.

Evaluate RL against the existing conventional strategies.

Avoid reward functions that encourage excessive turnover or exploit unrealistic simulation assumptions.

Hard risk constraints must remain outside the learned policy.

---

# 7. Engineering and Research Principles

Follow these principles throughout development:

1. **Modularity:** Each major component should have a clearly defined interface.
2. **Reproducibility:** Record configurations, model versions, datasets, and experiments.
3. **Point-in-time correctness:** Features and predictions must only use information available at the decision timestamp.
4. **Testing:** Include unit tests and integration tests for critical financial calculations.
5. **Data integrity:** Validate incoming market data and maintain a record of collection errors.
6. **Realistic simulation:** Include transaction costs, slippage, and execution limitations.
7. **Separation of concerns:** Data ingestion, modeling, portfolio management, and execution must remain independent.
8. **Risk management:** Enforce risk limits independently of the predictive model.
9. **Observability:** Log decisions, predictions, allocations, orders, and portfolio changes.
10. **Simplicity:** Do not introduce unnecessary dependencies or infrastructure.

Maintain an auditable record explaining why each portfolio decision was made.

---

# 8. Repository Structure

Start with a structure similar to:

crypto-agent/
├── config/
├── data/
│   ├── historical/
│   ├── live/
│   └── processed/
├── src/
│   ├── ingestion/
│   ├── features/
│   ├── models/
│   ├── portfolio/
│   ├── execution/
│   ├── backtesting/
│   └── rl/
├── dashboard/
├── experiments/
├── notebooks/
├── tests/
├── pyproject.toml
└── README.md

Modify this structure if there is a clear engineering justification.

---

# 9. Development Workflow

Work incrementally.

Do not attempt to generate the entire application in one response.

For each milestone:

1. Explain the objective.
2. Identify the components being implemented.
3. Explain important design decisions.
4. Implement the code.
5. Explain how to run it.
6. Include appropriate tests.
7. Verify the implementation.
8. Document completion criteria.
9. Identify the next milestone.

Keep documentation current.

Do not silently introduce architectural changes.

If you identify a flaw in the requirements or a better approach, explain it before making a significant change.

Prefer working, tested code over large amounts of unverified generated code.

---

# 10. Immediate Instructions

We are beginning with the MVP only.

Before writing code:

1. Review the requirements.
2. Identify any missing critical decisions.
3. Ask me only the questions necessary to begin implementation.
4. Recommend the exchange and initial data acquisition approach.
5. Present the finalized MVP architecture.
6. Present the development milestones and their dependencies.

Once we agree on the plan, begin with Milestone 1: Market Data Foundation.

**Do not implement future expansion features prematurely.**

The goal is to establish a reliable research and paper-trading foundation that can eventually evolve into a sophisticated machine learning and reinforcement learning cryptocurrency portfolio management system.
---

# 11. Agreed Design Decisions (2026-12-15)

These decisions were made after Milestone 1, based on exploratory analysis of 2022-2024 data
only (2025+ was not examined). They refine the sections above.

## Evidence behind the decisions

- **Horizon vs cost:** median absolute move is 0.04% at 1m, 0.16% at 15m, 0.31% at 1h,
  0.62% at 4h, 1.75% at 24h and 3.2% at 3d. With a 0.9% round trip (0.40% fee + 0.05%
  slippage, each way), only horizons of about 24h or more have typical moves that exceed costs.
- **Signals are small:** the strongest single features have a Spearman IC of about 0.05
  (short-term reversal: 1h/4h/24h returns, RSI and price vs 24h average all have *negative* IC).
  Momentum over 7 days showed no signal at these horizons. Noise level is about |IC| 0.02.
- **Collinearity:** 23 candidate features form about 5 correlated groups (volatility,
  short-term reversal, long trend, activity, relative strength); PCA needs 7 components for
  80% of the variance.
- **Non-stationary price levels:** in 2025-26 prices were outside their 2022-24 range 9-25% of
  the time (BTC 17%, BNB 25%).

## Decisions

1. **Trading:** decide hourly with a 24h prediction horizon. Trade only when the expected
   gain exceeds the cost, under turnover limits. A decision does not imply a trade.
2. **Short-horizon forecasts (5/15/30/60 min):** built for a live chart of current price
   plus each model's predictions (dashboard). They never trigger trades on their own.
3. **Targets:** multi-horizon ensemble (1h, 4h, 24h models), trained on volatility-adjusted
   forward returns. Smoothed (forward rolling-average) targets are an experiment only. Every
   model is evaluated on real, tradeable forward returns. Targets are stored separately from
   features and must only look forward from the decision time.
4. **Features:** no dimension reduction. All features are kept; correlation reports are
   produced; the linear baseline uses ridge regression to cope with collinearity.
   Confirmed by experiment (2026-12-17): cluster pruning, PCA, PLS, kernel PCA, an MLP
   bottleneck and UMAP were all worse than keeping every feature, whether they
   replaced the features or were added to them (docs/review-log.md, entry 58).
   Lookback limits (2026-12-19, review-log entries 66-66b): the 5-minute return model
   uses features up to 4 hours back and the 15-minute one up to 24 hours; the 5-minute
   volatility model up to 24 hours. Every other model keeps all features, because shorter
   windows cost accuracy. Noise augmentation and a market-relative target were tested
   and not adopted (entry 67b).
5. **Scale-free features only:** raw prices never enter a model. Use log returns, ratios to
   moving averages, ranges and ATR divided by price, and volume relative to its own history.
   This is enforced by tests.
6. **Feature scaling:** build three interchangeable options and choose by walk-forward results:
   (a) by model type (none for tree models; percentile clipping plus standardization fit on
   each training window for linear models); (b) a rolling per-asset z-score (past data only);
   (c) a cross-sectional rank across assets per timestamp. Any scaler with fitted parameters
   is fit inside each training window only, never on the full dataset.
7. **Additional features:**
   - up/down semivariance and realized skew from 1m returns;
   - order flow (taker-buy imbalance) and illiquidity (|return| per USDT traded);
   - time of day and day of week;
   - market context (index return and volatility, BTC's index weight);
   - each coin's return relative to BTC and to the market index.
   - research Stage 6 (2026-12-17; review-log entries 59-65). Families that passed the
     feature lab and its confirmation run, configured under `models` in settings.yaml:
     - return models: `fragility` (absorption ratio and market early-warning gauges)
       at 1h, 4h and 24h, plus `memory` (30-90 day returns, trend and distance to
       highs and lows) at 4h only;
     - volatility models: `leadlag` (BTC and market lead-lag), `ranges` (range-based
       volatility, jump share) and `liquidity` (spread estimators) at every horizon.
     Trade-level flow, derivatives positioning, topology, regime models and the others
     tested did not pass and are not used.
8. **Market index (S&P-style, volume-weighted):** follow S&P mechanics with liquidity
   weights:
   - weights proportional to trailing 90-day USDT volume, measured before each rebalance
     (point-in-time);
   - quarterly rebalancing;
   - a single-asset weight cap (about 35%);
   - a divisor so the index level stays continuous across rebalances and constituent changes.

   True float-adjusted market-cap weights were rejected for now: free sources lack the
   history (CoinGecko free = last 365 days) or float data (CoinMetrics free has no SOL or
   BNB, and its XRP supply includes escrow). The index is also a benchmark next to BTC
   buy-and-hold and the equal-weight portfolio.
9. **Costs:** 0.40% fee + 0.05% slippage per trade is the primary assumption (configurable).
10. **Data split:** research and walk-forward on 2020-08-11 to 2024-12-31. Hold-out from
    2025-01-01 is evaluated once, at the end. Anything selected after looking at hold-out
    results invalidates it as a hold-out.
11. **Risk layers replace the 15% circuit breaker (2026-12-15, after Milestone 6).** The
    breaker sold everything at -15% and bought back a week later; in 2020-2024 it tripped
    32-39 times, cut returns 3-4x and lowered the worst drawdown only from 76% to 64%.
    A 15% drawdown is ordinary for crypto, so no model can avoid it. Tested in
    `experiments/risk_overlay.py` (chosen on 2020-08 to 2022, checked on 2023-2024):
    - **drawdown scaling** (on): exposure falls linearly from full at a 15% drawdown to
      half at 35%, measured from the 180-day peak, and grows back as equity recovers;
    - **volatility targeting** (built, off): it lowered return and risk about equally,
      with no risk-adjusted gain for these strategies;
    - **kill switch** (on, 75% from the all-time peak): sells everything and halts until
      a person resets it. It is a last resort for a broken system, not a market-timing
      tool: at 35% or 50% it tripped in ordinary 2021 corrections and then sat in cash
      for years;
    - the legacy cooldown breaker remains available but is off.
    Hard limits stay outside any strategy or model.
