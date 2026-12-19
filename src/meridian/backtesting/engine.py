"""Chronological backtest of one strategy.

For each decision time ``T`` (hourly, oldest first):

1. value the account at the last known prices at ``T`` (``MarketData.close``, carried
   forward over missing hours for valuation only);
2. the strategy sees only the feature snapshot at ``T``;
3. the portfolio manager turns its output into planned trades;
4. orders are sized at the ``T`` price and filled through the shared execution simulator
   at ``MarketData.fill`` (a price strictly after ``T``), sells before buys.

The equity curve records the account value at each ``T`` before that hour's trades.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from meridian.backtesting.market_data import MarketData
from meridian.config import Settings
from meridian.execution import Account, Fill, PaperBroker, Rejection
from meridian.execution.orders import execute_decision
from meridian.portfolio import PortfolioManager, PortfolioState
from meridian.strategies import Strategy, iter_snapshots

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    strategy: str
    equity: pd.DataFrame           # index time: equity, cash, invested + one weight per asset
    fills: pd.DataFrame
    rejections: pd.DataFrame
    decisions: list[dict] = field(default_factory=list)
    breaker_trips: int = 0
    halted_at: pd.Timestamp | None = None     # kill switch trip time, if it tripped


def _frame(rows: list, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in rows], columns=columns)


def run_backtest(strategy: Strategy, features: pd.DataFrame, market: MarketData,
                 settings: Settings, *, start: pd.Timestamp | None = None,
                 end: pd.Timestamp | None = None,
                 record_decisions: bool | None = None,
                 label: str | None = None) -> BacktestResult:
    """Run ``strategy`` over decision times in ``[start, end)``; ``label`` names the run
    (default: the strategy's name)."""
    label = label or strategy.name
    if record_decisions is None:
        record_decisions = settings.backtest.record_decisions
    rows = features
    if start is not None:
        rows = rows[rows["time"] >= start]
    if end is not None:
        rows = rows[rows["time"] < end]
    if rows.empty:
        raise ValueError("no feature rows in the requested period")

    reset = getattr(strategy, "reset", None)
    if callable(reset):
        reset()                     # stateful strategies must not carry state between runs
    costs = settings.costs
    account = Account(cash=settings.portfolio.initial_capital)
    broker = PaperBroker(account, costs)
    manager = PortfolioManager(settings.portfolio, costs)
    valuation = market.close.ffill()
    assets = list(market.close.columns)
    valuation_rows = valuation.to_dict("index")      # time -> {asset: price}
    fill_rows = market.fill.to_dict("index")

    curve: list[dict] = []
    fills: list[Fill] = []
    rejections: list[Rejection] = []
    decisions: list[dict] = []
    for snap in iter_snapshots(rows):
        t = snap.time
        prices = valuation_rows.get(t)
        if prices is None:
            raise ValueError(f"no market prices at decision time {t}")
        equity = account.equity(prices)
        weights = account.weights(prices)
        curve.append({"time": t, "equity": equity, "cash": account.cash,
                      **{a: float(weights.get(a, 0.0)) for a in assets}})

        output = strategy.decide(snap)
        decision = manager.decide(output, PortfolioState(t, equity, weights), label,
                                  features=snap.features)
        if record_decisions:
            decisions.append(decision.to_record())

        new_fills, new_rejections = execute_decision(broker, decision, prices, fill_rows[t],
                                                     t + market.fill_delay)
        fills.extend(new_fills)
        rejections.extend(new_rejections)

    equity_frame = pd.DataFrame(curve).set_index("time")
    equity_frame.insert(2, "invested", 1.0 - equity_frame["cash"] / equity_frame["equity"])
    logger.info("%s: %d decisions, %d fills, %d rejections, final equity %.2f",
                label, len(curve), len(fills), len(rejections),
                equity_frame["equity"].iloc[-1])
    return BacktestResult(
        strategy=label,
        equity=equity_frame,
        fills=_frame(fills, list(Fill.__dataclass_fields__)),
        rejections=_frame(rejections, list(Rejection.__dataclass_fields__)),
        decisions=decisions,
        breaker_trips=manager.risk.trips,
        halted_at=manager.risk.halted_at,
    )
