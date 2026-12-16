"""Simulated execution. Paper trading only: nothing in this package can place real orders."""

from meridian.execution.broker import Broker, PaperBroker
from meridian.execution.simulator import Account, Fill, Order, Rejection, execute

__all__ = ["Account", "Broker", "Fill", "Order", "PaperBroker", "Rejection", "execute"]
