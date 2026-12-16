"""Broker abstraction.

Every component that trades goes through a :class:`Broker`. The only implementation is
:class:`PaperBroker`, which fills orders with the deterministic simulator in
``meridian.execution.simulator`` - the same code the backtester uses. It has no network
access and no credentials, so it cannot place a real order. A real exchange broker would be
a separate, explicitly enabled class; none exists in the MVP.
"""

from __future__ import annotations

from typing import Literal, Protocol

import pandas as pd

from meridian.config import CostsConfig
from meridian.execution.simulator import Account, Fill, Order, Rejection, execute


class Broker(Protocol):
    mode: Literal["paper"]

    @property
    def account(self) -> Account: ...

    def submit(self, order: Order, reference_price: float, time: pd.Timestamp
               ) -> Fill | Rejection: ...


class PaperBroker:
    """Simulated broker: market orders fill at a supplied market price plus slippage and
    fees. ``reference_price`` must be a real observed price from after the decision."""

    mode: Literal["paper"] = "paper"

    def __init__(self, account: Account, costs: CostsConfig) -> None:
        self._account = account
        self._costs = costs

    @property
    def account(self) -> Account:
        return self._account

    def submit(self, order: Order, reference_price: float, time: pd.Timestamp
               ) -> Fill | Rejection:
        if time < order.decision_time:
            raise ValueError("an order cannot fill before its decision time")
        return execute(self._account, order, reference_price, time, self._costs)
