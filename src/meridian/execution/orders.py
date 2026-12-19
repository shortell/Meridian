"""Turn a portfolio decision into orders and submit them. Shared by the backtester and the
live paper trader, so both size and execute trades identically."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from meridian.execution.broker import Broker
from meridian.execution.simulator import Fill, Order, Rejection
from meridian.portfolio import Decision

WEIGHT_EPS = 1e-9


def execute_decision(broker: Broker, decision: Decision, prices: Mapping[str, float],
                     fill_prices: Mapping[str, float], fill_time: pd.Timestamp
                     ) -> tuple[list[Fill], list[Rejection]]:
    """Size each planned trade at the decision-time ``prices`` and fill it at
    ``fill_prices`` (observed after the decision). Sells go first to free cash; a sell to a
    zero target sells the whole position."""
    fills: list[Fill] = []
    rejections: list[Rejection] = []
    account = broker.account
    for trade in sorted(decision.trades, key=lambda tr: tr.side != "sell"):
        if trade.side == "sell" and trade.target_weight <= WEIGHT_EPS:
            qty = account.positions.get(trade.asset, 0.0)
        else:
            qty = abs(trade.delta_weight) * decision.equity / prices[trade.asset]
        if qty <= 0:
            continue
        order = Order(trade.asset, trade.side, qty, decision.time, trade.reason)
        price = float(fill_prices.get(trade.asset, float("nan")))
        result = broker.submit(order, price, fill_time)
        (fills if isinstance(result, Fill) else rejections).append(result)
    return fills, rejections
