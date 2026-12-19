"""Live paper trading: one decision per hour on real market data, simulated fills.

Each step, for decision time ``T`` (the latest hour whose fill price is already known):

1. optionally sync new candles from the exchange (public data only);
2. compute features from the trailing ``feature_lookback_days`` of 1m candles - the same
   code and the same point-in-time rules as the research feature store;
3. let the strategy decide (stateful strategies are first warmed up by replaying earlier
   snapshots in the window, so a restart reconstructs their state);
4. the portfolio manager applies the limits, using its risk state saved on disk;
5. orders fill through the :class:`PaperBroker` at the 1m price after ``T`` - exactly as
   in the backtester (shared ``execute_decision``);
6. append the ledger rows, then commit the new state atomically.

Hours missed while the trader was stopped are never traded retroactively: the next step
acts on the latest hour only. Nothing here can send an order to an exchange.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from meridian.backtesting.market_data import market_data_from_minutes
from meridian.config import Settings
from meridian.execution import Fill, PaperBroker, Rejection
from meridian.execution.orders import execute_decision
from meridian.features.build import compute_from_one_minute
from meridian.ingestion.schema import parse_duration
from meridian.ingestion.store import OhlcvStore
from meridian.paper.store import PaperState, PaperStore
from meridian.portfolio import PortfolioManager, PortfolioState
from meridian.strategies import build_strategy, iter_snapshots

logger = logging.getLogger(__name__)

MAX_SLEEP_CHUNK_SECONDS = 30.0


@dataclass
class StepResult:
    status: str                  # traded | no_trade | already_done | stale_data
    decision_time: pd.Timestamp
    message: str = ""
    decision: dict | None = None
    fills: list[Fill] = field(default_factory=list)
    rejections: list[Rejection] = field(default_factory=list)


class PaperTrader:
    def __init__(self, settings: Settings, market_store: OhlcvStore, *,
                 sync: Callable[[], object] | None = None,
                 clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.settings = settings
        self.cfg = settings.paper
        self.market_store = market_store
        self.portfolio = PaperStore(settings.paths.paper_dir / self.cfg.portfolio)
        self.strategy = build_strategy(self.cfg.strategy, settings)
        self._sync = sync
        self._clock = clock
        self._sleep = sleep
        self._warm_until: pd.Timestamp | None = None
        self.interval = parse_duration(settings.features.decision_interval)
        self.fill_delay = pd.Timedelta(minutes=settings.execution.fill_delay_minutes)
        self.lag = (max(self.fill_delay, pd.Timedelta(minutes=1))
                    + pd.Timedelta(seconds=settings.ingestion.close_grace_seconds
                                   + self.cfg.extra_delay_seconds))

    # ---------------------------------------------------------------- timing
    def now(self) -> pd.Timestamp:
        return pd.Timestamp(self._clock(), unit="s", tz="UTC")

    def due_time(self, now: pd.Timestamp) -> pd.Timestamp:
        """Latest decision time whose fill candle has closed (plus grace) by ``now``."""
        return (now - self.lag).floor(self.interval)

    # ----------------------------------------------------------------- state
    def load_state(self) -> PaperState:
        if not self.portfolio.exists():
            state = self.portfolio.create(self.cfg.portfolio, self.cfg.strategy,
                                          self.settings.portfolio.initial_capital)
            logger.info("Created paper portfolio %r (%s, %.2f %s)", state.name,
                        state.strategy, state.initial_capital,
                        self.settings.exchange.quote_currency)
            return state
        state = self.portfolio.load()
        if state.strategy != self.cfg.strategy:
            raise ValueError(
                f"paper portfolio {state.name!r} trades {state.strategy!r} but the config "
                f"says {self.cfg.strategy!r}. Use a new paper.portfolio name to switch.")
        return state

    def _load_minutes(self, t: pd.Timestamp) -> dict[str, pd.DataFrame]:
        start = t - pd.Timedelta(days=self.cfg.feature_lookback_days)
        end = t + max(self.fill_delay, pd.Timedelta(minutes=1))   # include the fill candle
        tf = self.settings.features.base_timeframe
        return {a: self.market_store.read(tf, self.settings.symbol_for(a), start, end)
                for a in self.settings.ingestion.assets}

    # ------------------------------------------------------------------ step
    def step(self, now: pd.Timestamp | None = None) -> StepResult:
        now = now or self.now()
        t = self.due_time(now)
        state = self.load_state()
        if state.last_decision_time is not None and state.last_decision_time >= t:
            return StepResult("already_done", t, "decision for this hour already made")
        if self._sync is not None:
            self._sync()

        minutes = self._load_minutes(t)
        if all(df.empty for df in minutes.values()):
            return StepResult("stale_data", t, "no market data in the lookback window")
        fs = compute_from_one_minute(minutes, self.settings.features)
        market = market_data_from_minutes(minutes, self.settings.features.decision_interval,
                                          self.settings.execution.fill_delay_minutes)
        features = fs.features
        if t not in set(features["time"]) or t not in market.close.index:
            latest = features["time"].max()
            return StepResult("stale_data", t, f"no complete data for {t} (latest {latest})")

        # Warm up stateful strategies on earlier snapshots (restart-safe), then decide.
        history = features[features["time"] < t]
        if self._warm_until is None:
            if callable(getattr(self.strategy, "reset", None)):
                self.strategy.reset()
        else:
            history = history[history["time"] > self._warm_until]
        if callable(getattr(self.strategy, "reset", None)):
            for snap in iter_snapshots(history):
                self.strategy.decide(snap)
        snapshot = next(iter_snapshots(features[features["time"] == t]))
        output = self.strategy.decide(snapshot)

        prices = market.close.ffill().loc[t].to_dict()
        fill_prices = market.fill.loc[t].to_dict()
        account = state.account
        equity = account.equity(prices)
        weights = account.weights(prices)
        manager = PortfolioManager(self.settings.portfolio, self.settings.costs,
                                   risk=state.risk)
        decision = manager.decide(output, PortfolioState(t, equity, weights),
                                  self.strategy.name, features=snapshot.features)
        equity_row = {"time": t, "equity": equity, "cash": account.cash,
                      "invested": 1.0 - account.cash / equity,
                      **{a: float(weights.get(a, 0.0)) for a in market.close.columns}}
        fills, rejections = execute_decision(PaperBroker(account, self.settings.costs),
                                             decision, prices, fill_prices,
                                             t + self.fill_delay)
        record = decision.to_record()
        record["fills"] = len(fills)
        record["rejections"] = [r.__dict__ | {"time": r.time.isoformat(),
                                              "decision_time": r.decision_time.isoformat()}
                                for r in rejections]
        self.portfolio.record_step(equity_row, fills, rejections, record)
        state.risk = manager.risk
        state.last_decision_time = t
        self.portfolio.commit(state)
        self._warm_until = t
        status = "traded" if fills else "no_trade"
        logger.info("%s %s: equity %.2f, %d fill(s), %d rejection(s)", t.isoformat(),
                    status, equity, len(fills), len(rejections))
        return StepResult(status, t, decision=record, fills=fills, rejections=rejections)

    # ------------------------------------------------------------------- loop
    def _sleep_until(self, target: pd.Timestamp) -> None:
        while (remaining := (target - self.now()).total_seconds()) > 0:
            self._sleep(min(remaining, MAX_SLEEP_CHUNK_SECONDS))

    def run(self, max_steps: int | None = None) -> int:
        """Step now (catching up to the latest hour), then once per hour until stopped."""
        steps = 0
        logger.info("Paper trader started: portfolio %r, strategy %s", self.cfg.portfolio,
                    self.cfg.strategy)
        while max_steps is None or steps < max_steps:
            try:
                result = self.step()
                logger.info("Step %s: %s %s", result.decision_time, result.status,
                            result.message)
            except Exception:
                logger.exception("Paper step failed; retrying next hour")
            steps += 1
            if max_steps is not None and steps >= max_steps:
                break
            self._sleep_until(self.due_time(self.now()) + self.interval + self.lag)
        return steps
