"""Portfolio manager: turns a strategy's desired weights into constrained target weights
and a list of planned trades, independent of which strategy or model produced them.

Order of operations for one decision:

1. **Risk.** Track equity peaks. Three independent layers (each can be switched off):

   * **kill switch** - at ``kill_switch.max_drawdown`` from the all-time peak, sell
     everything and halt. It stays halted until a person resets it; never automatically;
   * **exposure overlay** - the invested fraction is multiplied by
     ``min(volatility scale, drawdown scale)``: volatility targeting scales the book so its
     estimated volatility is at most ``vol_target.target``; drawdown scaling shrinks it
     linearly between ``drawdown_scaling.start`` and ``end`` (drawdown from the highest
     equity within ``peak_window``). Both only ever reduce exposure; the rest is cash;
   * **legacy circuit breaker** (off by default) - at ``max_drawdown`` sell everything,
     stay in cash for ``breaker_cooldown``, then restart with the peak reset.
2. **Targets.** Assets the strategy could not evaluate are frozen at their current weight.
   The others' desired weights (expressed as if fully invested) are scaled to the
   investable fraction ``1 - min_reserve``, reduced further if frozen positions use up
   budget, and capped at ``max_weight`` (excess shared pro rata among uncapped holdings;
   any remainder stays in cash).
3. **Forced trades** always execute: kill-switch or breaker liquidation, and sells of assets
   that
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
from meridian.ingestion.schema import parse_duration
from meridian.portfolio.risk import drawdown_scale, portfolio_volatility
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
    peak_equity: float | None = None             # legacy breaker (reset after cooldown)
    breaker_until: pd.Timestamp | None = None
    trips: int = 0
    high_water: float | None = None              # all-time peak; reset only by a person
    halted_at: pd.Timestamp | None = None        # kill switch tripped (None = trading)
    # (UTC day, highest equity that day), oldest first, for the trailing-window peak.
    day_peaks: list[tuple[pd.Timestamp, float]] = field(default_factory=list)


def risk_status(risk: RiskState) -> str:
    """One-line human summary of the hard-stop state."""
    if risk.halted_at is not None:
        return f"HALTED by kill switch since {risk.halted_at} (reset needed)"
    if risk.breaker_until is not None:
        return f"breaker ACTIVE until {risk.breaker_until}"
    return "trading normally"


def reset_kill_switch(risk: RiskState, equity: float) -> None:
    """Manual reset after review: trading resumes and the all-time peak restarts here."""
    risk.halted_at = None
    risk.high_water = equity
    risk.day_peaks = []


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
    exposure: float = 1.0              # overlay multiplier applied to the invested targets
    halted: bool = False               # kill switch active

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
            "halted": self.halted,
            "exposure": round(self.exposure, 4),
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
        window = cfg.drawdown_scaling.peak_window
        self._peak_window = parse_duration(window) if window else None

    # ----------------------------------------------------------------- risk
    def _window_peak(self, time: pd.Timestamp, equity: float) -> float:
        """Highest equity over the trailing ``peak_window`` (all-time if unset)."""
        r = self.risk
        day = time.floor("D")
        if r.day_peaks and r.day_peaks[-1][0] == day:
            if equity > r.day_peaks[-1][1]:
                r.day_peaks[-1] = (day, equity)
        else:
            r.day_peaks.append((day, equity))
        if self._peak_window is not None:
            cutoff = day - self._peak_window
            while r.day_peaks and r.day_peaks[0][0] < cutoff:
                r.day_peaks.pop(0)
        else:
            r.day_peaks = [(day, max(p for _, p in r.day_peaks))]
        return max(p for _, p in r.day_peaks)

    def _kill_switch(self, time: pd.Timestamp, equity: float, notes: dict[str, str]
                     ) -> bool:
        r, ks = self.risk, self.cfg.kill_switch
        r.high_water = max(r.high_water or equity, equity)
        if r.halted_at is not None:
            notes["kill_switch"] = (f"HALTED since {r.halted_at.isoformat()}: holding cash "
                                    "until a person resets it")
            return True
        if not ks.enabled:
            return False
        dd = 1.0 - equity / r.high_water
        if dd >= ks.max_drawdown - EPS:
            r.halted_at = time
            notes["kill_switch"] = (f"TRIPPED at drawdown {dd:.2%} from the all-time peak "
                                    f"{r.high_water:,.2f}; selling everything and halting")
            return True
        return False

    def _exposure(self, equity: float, peak: float, target: pd.Series,
                  features: pd.DataFrame | None, notes: dict[str, str]) -> float:
        """Multiplier in [0, 1] for the invested part of ``target``."""
        cfg, scales = self.cfg, []
        dds = cfg.drawdown_scaling
        if dds.enabled:
            dd = 1.0 - equity / peak
            k = drawdown_scale(dd, dds.start, dds.end, dds.floor)
            scales.append(k)
            if k < 1.0:
                notes["drawdown_scaling"] = (f"drawdown {dd:.1%} from the "
                                             f"{dds.peak_window or 'all-time'} peak: "
                                             f"exposure x{k:.2f}")
        vt = cfg.vol_target
        if vt.enabled:
            vol = (portfolio_volatility(target, features, vt.vol_feature, vt.corr_feature)
                   if features is not None else None)
            if vol is None:
                notes["vol_target"] = "volatility estimate unavailable: no scaling"
            elif vol > vt.target:
                k = max(vt.min_exposure, vt.target / vol)
                scales.append(k)
                notes["vol_target"] = (f"estimated volatility {vol:.0%} > target "
                                       f"{vt.target:.0%}: exposure x{k:.2f}")
        return min(scales, default=1.0)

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
               strategy: str = "", features: pd.DataFrame | None = None) -> Decision:
        """``features`` (index = asset) feeds the volatility estimate; without it volatility
        targeting does nothing."""
        cfg, notes = self.cfg, dict(output.notes)
        halted = self._kill_switch(state.time, state.equity, notes)
        window_peak = self._window_peak(state.time, state.equity)
        drawdown, breaker = self._update_risk(state.time, state.equity, notes)
        liquidate = halted or breaker

        universe = sorted({*state.weights.index, *output.weights.index, *output.unknown})
        current = state.weights.reindex(universe, fill_value=0.0).astype("float64")
        frozen = tuple(a for a in universe if a in output.unknown)
        active = [a for a in universe if a not in frozen]
        desired = output.weights.reindex(active, fill_value=0.0).astype("float64")

        exposure = 0.0 if liquidate else 1.0
        if liquidate:
            target_active = pd.Series(0.0, index=active)
        else:
            target_active = constrain_targets(desired, float(current[list(frozen)].sum()), cfg)
            exposure = self._exposure(state.equity, window_peak, target_active, features,
                                      notes)
            target_active = target_active * exposure
        target = pd.concat([target_active, current[list(frozen)]]).reindex(universe)

        cash = state.cash_weight
        reserve_breach = cash < cfg.min_reserve - cfg.limit_tolerance - EPS
        forced: dict[str, tuple[float, str]] = {}
        discretionary: dict[str, float] = {}
        for a in active:
            delta = float(target[a] - current[a])
            if abs(delta) <= EPS:
                continue
            if liquidate:
                forced[a] = (delta, "kill_switch" if halted else "circuit_breaker")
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
            estimated_cost=turnover * state.equity * self.costs.one_way, notes=notes,
            exposure=exposure, halted=halted)
