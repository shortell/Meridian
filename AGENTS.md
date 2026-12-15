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
| Historical data start | 2022-01-01 (fixed, not rolling) |
| Decision frequency | Hourly |
| Prediction horizon | 4 hours |
| Initial simulated capital | $10,000 |
| Maximum allocation per asset | 30% |
| Minimum stablecoin reserve | 10% |
| Maximum drawdown circuit breaker | 15% |
| Transaction fee assumption | 0.20% |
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