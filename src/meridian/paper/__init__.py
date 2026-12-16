"""Live paper trading on real market data. Simulated fills only; no real orders exist."""

from meridian.paper.store import PaperState, PaperStore
from meridian.paper.trader import PaperTrader, StepResult

__all__ = ["PaperState", "PaperStore", "PaperTrader", "StepResult"]
