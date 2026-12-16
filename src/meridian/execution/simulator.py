"""Deterministic market-order simulation, shared by the backtester and (later) the paper
broker so both always agree on fills and costs.

Cost model (``CostsConfig``):

* slippage moves the fill price against us: buys fill at ``price x (1 + slippage)``,
  sells at ``price x (1 - slippage)``;
* the fee is a fraction of the filled notional, paid in the quote currency: a buy costs
  ``qty x fill_price x (1 + fee)``; a sell returns ``qty x fill_price x (1 - fee)``.

Accounting uses the average-cost method: realized P&L on a sell is
``qty x (fill_price x (1 - fee) - average_cost)``, where the average cost of a position
includes the buy-side fee and slippage. Nothing here can talk to an exchange.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

from meridian.config import CostsConfig

QTY_EPS = 1e-12


@dataclass(frozen=True)
class Order:
    asset: str
    side: str                       # buy | sell
    quantity: float                 # base units, > 0
    decision_time: pd.Timestamp
    reason: str = ""


@dataclass(frozen=True)
class Fill:
    time: pd.Timestamp              # execution time
    decision_time: pd.Timestamp
    asset: str
    side: str
    quantity: float
    reference_price: float          # market price before slippage
    price: float                    # fill price incl. slippage
    notional: float                 # quantity x price
    fee: float
    cash_flow: float                # change in cash (negative for buys)
    realized_pnl: float             # sells only (0 for buys)
    reason: str


@dataclass(frozen=True)
class Rejection:
    time: pd.Timestamp
    decision_time: pd.Timestamp
    asset: str
    side: str
    quantity: float
    reason: str                     # no_price | no_position | insufficient_cash


@dataclass
class Account:
    """Simulated spot account: quote-currency cash plus long-only positions."""

    cash: float
    positions: dict[str, float] = field(default_factory=dict)     # asset -> quantity
    avg_cost: dict[str, float] = field(default_factory=dict)      # asset -> cost per unit
    realized_pnl: float = 0.0
    fees_paid: float = 0.0

    def market_value(self, prices: Mapping[str, float]) -> dict[str, float]:
        values = {}
        for asset, qty in self.positions.items():
            price = prices.get(asset, float("nan"))
            if not price > 0:                       # missing or NaN
                raise ValueError(f"no price to value {asset}")
            values[asset] = qty * float(price)
        return values

    def equity(self, prices: Mapping[str, float]) -> float:
        return self.cash + sum(self.market_value(prices).values())

    def weights(self, prices: Mapping[str, float]) -> pd.Series:
        values = self.market_value(prices)
        equity = self.cash + sum(values.values())
        return pd.Series({a: v / equity for a, v in values.items()}, dtype="float64")


def _reject(order: Order, time: pd.Timestamp, reason: str) -> Rejection:
    return Rejection(time, order.decision_time, order.asset, order.side, order.quantity, reason)


def execute(account: Account, order: Order, reference_price: float, time: pd.Timestamp,
            costs: CostsConfig) -> Fill | Rejection:
    """Fill a market order at ``reference_price`` adjusted for slippage and fees.

    Buys are reduced to what the cash balance can pay for; sells to the quantity held.
    """
    if order.quantity <= 0:
        raise ValueError("order quantity must be positive")
    if order.side not in ("buy", "sell"):
        raise ValueError(f"unknown side {order.side!r}")
    if not (reference_price > 0):                       # also catches NaN
        return _reject(order, time, "no_price")

    qty = order.quantity
    if order.side == "buy":
        price = reference_price * (1 + costs.slippage_rate)
        unit_cost = price * (1 + costs.fee_rate)
        qty = min(qty, account.cash / unit_cost)
        if qty <= QTY_EPS:
            return _reject(order, time, "insufficient_cash")
        notional = qty * price
        fee = notional * costs.fee_rate
        held = account.positions.get(order.asset, 0.0)
        account.avg_cost[order.asset] = (
            (held * account.avg_cost.get(order.asset, 0.0) + notional + fee) / (held + qty))
        account.positions[order.asset] = held + qty
        cash_flow, realized = -(notional + fee), 0.0
    else:
        held = account.positions.get(order.asset, 0.0)
        qty = min(qty, held)
        if qty <= QTY_EPS:
            return _reject(order, time, "no_position")
        price = reference_price * (1 - costs.slippage_rate)
        notional = qty * price
        fee = notional * costs.fee_rate
        cash_flow = notional - fee
        realized = cash_flow - qty * account.avg_cost[order.asset]
        remaining = held - qty
        if remaining <= QTY_EPS * max(1.0, held):
            account.positions.pop(order.asset)
            account.avg_cost.pop(order.asset)
        else:
            account.positions[order.asset] = remaining
    account.cash += cash_flow
    account.fees_paid += fee
    account.realized_pnl += realized
    return Fill(time=time, decision_time=order.decision_time, asset=order.asset,
                side=order.side, quantity=qty, reference_price=reference_price, price=price,
                notional=notional, fee=fee, cash_flow=cash_flow, realized_pnl=realized,
                reason=order.reason)
