"""Portfolio manager: turns a strategy's desired weights into constrained target weights
and a list of planned trades, independent of which strategy or model produced them.

Order of operations for one decision:

1. **Risk.** Track peak equity. At a drawdown of ``max_drawdown`` the circuit breaker trips:
   every position is sold and the book stays in cash for ``breaker_cooldown``; afterwards
   trading resumes with the peak reset to current equity.
2. **Targets.** Assets the strategy could not evaluate are frozen at their current weight.
   The others' desired weights (expressed as if fully invested) are scaled to the
   investable fraction ``1 - min_reserve``, reduced further if frozen positions use up
   budget, and capped at ``max_weight`` (excess shared pro rata among uncapped holdings;
   any remainder stays in cash).
3. **Forced trades** always execute: circuit-breaker liquidation, and sells of assets that
   drifted above ``max_weight + limit_tolerance`` or while cash is below
   ``min_reserve - limit_tolerance``.
4. **Discretionary trades** must pass, in order: the rebalance band (skip small changes,
   except full exits), the cost gate (only when the strategy supplies expected returns:
   a buy needs expected return > ``cost_gate_multiplier`` x round-trip cost), the turnover
   cap (all discretionary trades scaled down together) and the minimum order value.

Every decision returns a :class:`Decision` recording inputs, targets, trades and the reason
each trade was made or skipped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from meridian.config import CostsConfig, PortfolioConfig
from meridian.strategies.base import StrategyOutput

EPS = 1e-12


@dataclass(frozen=True)
class PortfolioState:
    time: pd.Timestamp
    equity: float                      # total value in quote currency (USDT)
    weights: pd.Series                 # asset -> market value / equity

    def __post_init__(self) -> None:
        if self.equity <= 0:
            raise ValueError("equity must be positive")
        if (self.weights < -EPS).any():
            raise ValueError("long-only: negative position weight")
        if self.weights.sum() > 1 + 1e-9:
            raise ValueError("position weights exceed equity (negative cash)")

    @property
    def cash_weight(self) -> float:
        return 1.0 - float(self.weights.sum())


@dataclass(frozen=True)
class PlannedTrade:
    asset: str
    side: str                          # buy | sell
    current_weight: float
    target_weight: float
    delta_weight: float                # executed change (may be < full gap if scaled)
    value: float                       # |delta| x equity, quote currency
    reason: str                        # rebalance | cap_breach | reserve_breach | circuit_breaker


@dataclass(frozen=True)
class SkippedTrade:
    asset: str
    delta_weight: float
    reason: str                        # below_band | cost_gate | min_trade_value


@dataclass
class RiskState:
    peak_equity: float | None = None
    breaker_until: pd.Timestamp | None = None
    trips: int = 0


@dataclass(frozen=True)
class Decision:
    time: pd.Timestamp
    strategy: str
    equity: float
    drawdown: float
    breaker_active: bool
    current: pd.Series
    desired: pd.Series
    frozen: tuple[str, ...]
    target: pd.Series
    trades: list[PlannedTrade]
    skipped: list[SkippedTrade]
    post_weights: pd.Series
    turnover: float                    # sum |executed delta weight|
    estimated_cost: float              # turnover x equity x one-way cost
    notes: dict[str, str] = field(default_factory=dict)

    @property
    def post_cash_weight(self) -> float:
        return 1.0 - float(self.post_weights.sum())

    def to_record(self) -> dict[str, Any]:
        """JSON-serializable audit record of the decision."""
        def weights(s: pd.Series) -> dict[str, float]:
            return {k: round(float(v), 6) for k, v in s.items()}
        return {
            "time": self.time.isoformat(),
            "strategy": self.strategy,
            "equity": round(self.equity, 2),
            "drawdown": round(self.drawdown, 6),
            "breaker_active": self.breaker_active,
            "current": weights(self.current),
            "desired": weights(self.desired),
            "frozen": list(self.frozen),
            "target": weights(self.target),
            "post_weights": weights(self.post_weights),
            "trades": [{**t.__dict__, "value": round(t.value, 2)} for t in self.trades],
            "skipped": [t.__dict__ for t in self.skipped],
            "turnover": round(self.turnover, 6),
            "estimated_cost": round(self.estimated_cost, 4),
            "notes": dict(self.notes),
        }


def cap_and_redistribute(weights: pd.Series, cap: float) -> pd.Series:
    """Cap each weight at ``cap``; share the excess pro rata among positive uncapped
    weights (cascading). Whatever cannot be placed is dropped (stays in cash)."""
    w = weights.astype("float64").copy()
    for _ in range(len(w) + 1):
        over = w > cap + EPS
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        free = (w > EPS) & (w < cap - EPS)
        if not free.any():
            break
        w[free] += w[free] / w[free].sum() * excess
    return w.clip(upper=cap)


def constrain_targets(desired: pd.Series, frozen_weight: float, cfg: PortfolioConfig
                      ) -> pd.Series:
    """Fully-invested desired weights -> weights that respect reserve and caps."""
    investable = 1.0 - cfg.min_reserve
    w = desired.astype("float64").clip(lower=0) * investable
    budget = max(0.0, investable - frozen_weight)
    if w.sum() > budget + EPS:
        w = w * (budget / w.sum())
    return cap_and_redistribute(w, cfg.max_weight)


class PortfolioManager:
    def __init__(self, cfg: PortfolioConfig, costs: CostsConfig,
                 risk: RiskState | None = None) -> None:
        self.cfg = cfg
        self.costs = costs
        self.risk = risk or RiskState()

    # ----------------------------------------------------------------- risk
    def _update_risk(self, time: pd.Timestamp, equity: float, notes: dict[str, str]
                     ) -> tuple[float, bool]:
        r = self.risk
        if r.breaker_until is not None and time >= r.breaker_until:
            notes["circuit_breaker"] = "cooldown over: trading resumes, peak reset to equity"
            r.breaker_until = None
            r.peak_equity = equity
        r.peak_equity = max(r.peak_equity or equity, equity)
        drawdown = 1.0 - equity / r.peak_equity
        if not self.cfg.circuit_breaker:
            return drawdown, False
        if r.breaker_until is None and drawdown >= self.cfg.max_drawdown - EPS:
            r.breaker_until = time + self.cfg.cooldown
            r.trips += 1
            notes["circuit_breaker"] = (f"tripped at drawdown {drawdown:.2%}; cash until "
                                        f"{r.breaker_until.isoformat()}")
        return drawdown, r.breaker_until is not None

    # ------------------------------------------------------------- decision
    def decide(self, output: StrategyOutput, state: PortfolioState,
               strategy: str = "") -> Decision:
        cfg, notes = self.cfg, dict(output.notes)
        drawdown, breaker = self._update_risk(state.time, state.equity, notes)

        universe = sorted({*state.weights.index, *output.weights.index, *output.unknown})
        current = state.weights.reindex(universe, fill_value=0.0).astype("float64")
        frozen = tuple(a for a in universe if a in output.unknown)
        active = [a for a in universe if a not in frozen]
        desired = output.weights.reindex(active, fill_value=0.0).astype("float64")

        if breaker:
            target_active = pd.Series(0.0, index=active)
        else:
            target_active = constrain_targets(desired, float(current[list(frozen)].sum()), cfg)
        target = pd.concat([target_active, current[list(frozen)]]).reindex(universe)

        cash = state.cash_weight
        reserve_breach = cash < cfg.min_reserve - cfg.limit_tolerance - EPS
        forced: dict[str, tuple[float, str]] = {}
        discretionary: dict[str, float] = {}
        for a in active:
            delta = float(target[a] - current[a])
            if abs(delta) <= EPS:
                continue
            if breaker:
                forced[a] = (delta, "circuit_breaker")
            elif delta < 0 and current[a] > cfg.max_weight + cfg.limit_tolerance + EPS:
                forced[a] = (delta, "cap_breach")
            elif delta < 0 and reserve_breach:
                forced[a] = (delta, "reserve_breach")
            else:
                discretionary[a] = delta

        skipped: list[SkippedTrade] = []
        round_trip = self.costs.round_trip
        for a, delta in list(discretionary.items()):
            full_exit = target[a] <= EPS and current[a] > EPS
            if abs(delta) < cfg.rebalance_band and not full_exit:
                skipped.append(SkippedTrade(a, delta, "below_band"))
            elif delta > 0 and output.expected_returns is not None:
                er = output.expected_returns.get(a, np.nan)
                if not np.isfinite(er) or er <= cfg.cost_gate_multiplier * round_trip:
                    skipped.append(SkippedTrade(a, delta, "cost_gate"))
                else:
                    continue
            else:
                continue
            del discretionary[a]

        gross = sum(abs(d) for d in discretionary.values())
        if gross > cfg.max_turnover + EPS:
            scale = cfg.max_turnover / gross
            discretionary = {a: d * scale for a, d in discretionary.items()}
            notes["turnover_limit"] = (f"discretionary trades scaled to {scale:.1%} "
                                       f"(gross {gross:.3f} > limit {cfg.max_turnover})")

        trades: list[PlannedTrade] = []
        planned = {**{a: (d, "rebalance") for a, d in discretionary.items()}, **forced}
        for a in sorted(planned):
            delta, reason = planned[a]
            value = abs(delta) * state.equity
            if value < cfg.min_trade_value:
                skipped.append(SkippedTrade(a, delta, "min_trade_value"))
                continue
            trades.append(PlannedTrade(
                asset=a, side="buy" if delta > 0 else "sell",
                current_weight=float(current[a]), target_weight=float(target[a]),
                delta_weight=delta, value=value, reason=reason))

        post = current.copy()
        for t in trades:
            post[t.asset] += t.delta_weight
        turnover = sum(abs(t.delta_weight) for t in trades)
        return Decision(
            time=state.time, strategy=strategy, equity=state.equity, drawdown=drawdown,
            breaker_active=breaker, current=current, desired=desired, frozen=frozen,
            target=target, trades=trades, skipped=sorted(skipped, key=lambda s: s.asset),
            post_weights=post.clip(lower=0), turnover=turnover,
            estimated_cost=turnover * state.equity * self.costs.one_way, notes=notes)
