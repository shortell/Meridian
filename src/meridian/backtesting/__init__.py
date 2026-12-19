"""Historical backtesting: chronological simulation, benchmarks and metrics."""

from meridian.backtesting.engine import BacktestResult, run_backtest
from meridian.backtesting.market_data import MarketData, load_market_data, market_data_from_minutes
from meridian.backtesting.metrics import performance, period_table, walk_forward_splits

__all__ = [
    "BacktestResult",
    "MarketData",
    "load_market_data",
    "market_data_from_minutes",
    "performance",
    "period_table",
    "run_backtest",
    "walk_forward_splits",
]
