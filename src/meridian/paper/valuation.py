"""Value a paper portfolio at the latest stored prices (shared by the CLI and dashboard)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from meridian.config import Settings
from meridian.execution import Account
from meridian.ingestion.store import OhlcvStore


def latest_prices(store: OhlcvStore, settings: Settings, assets: Iterable[str]
                  ) -> dict[str, tuple[float, pd.Timestamp | None]]:
    """Latest stored 1m close and its candle open time per asset (NaN if none)."""
    tf = settings.features.base_timeframe
    out = {}
    for asset in assets:
        symbol = settings.symbol_for(asset)
        _, last_open = store.bounds(tf, symbol)
        if last_open is None:
            out[asset] = (float("nan"), None)
            continue
        last = store.read(tf, symbol, start=last_open)
        out[asset] = (float(last["close"].iloc[-1]), last_open)
    return out


@dataclass(frozen=True)
class Valuation:
    equity: float
    cash: float
    positions: pd.DataFrame        # asset -> quantity, price, value, weight, avg_cost, unrealized
    priced_at: pd.Timestamp | None  # oldest price time used (staleness indicator)


def value_account(account: Account, prices: dict[str, tuple[float, pd.Timestamp | None]]
                  ) -> Valuation:
    px = {a: p for a, (p, _) in prices.items()}
    equity = account.equity(px)                    # raises if a held asset has no price
    rows = [{"asset": a, "quantity": q, "price": px[a], "value": q * px[a],
             "weight": q * px[a] / equity, "avg_cost": account.avg_cost[a],
             "unrealized": q * (px[a] - account.avg_cost[a])}
            for a, q in sorted(account.positions.items())]
    columns = ["quantity", "price", "value", "weight", "avg_cost", "unrealized"]
    positions = (pd.DataFrame(rows).set_index("asset") if rows
                 else pd.DataFrame(columns=columns).rename_axis("asset"))
    times = [t for a, (_, t) in prices.items() if a in account.positions and t is not None]
    return Valuation(equity=equity, cash=account.cash, positions=positions,
                     priced_at=min(times) if times else None)
