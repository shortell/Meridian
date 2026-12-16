"""Persistent state of a paper portfolio (``data/paper/<name>/``).

Files::

    state.json          account, risk state and the last committed decision time
    equity.parquet      one row per decision: equity, cash, invested, weights
    fills.parquet       trade ledger
    rejections.parquet  rejected orders
    decisions.jsonl     one audit record per decision

**Commit protocol.** Each hourly step appends its rows to the ledger files first and then
atomically replaces ``state.json``, which records ``last_decision_time``. That state write
is the commit. On load, ledger rows newer than the committed decision time come from an
interrupted step and are removed, so a crash can never double-count a trade.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from meridian.execution import Account, Fill, Rejection
from meridian.ingestion.store import atomic_write_parquet
from meridian.portfolio import RiskState

STATE_VERSION = 1
FILL_COLUMNS = list(Fill.__dataclass_fields__)
REJECTION_COLUMNS = list(Rejection.__dataclass_fields__)


@dataclass
class PaperState:
    name: str
    strategy: str
    initial_capital: float
    created_at: str
    account: Account
    risk: RiskState = field(default_factory=RiskState)
    last_decision_time: pd.Timestamp | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "version": STATE_VERSION,
            "mode": "paper",
            "name": self.name,
            "strategy": self.strategy,
            "initial_capital": self.initial_capital,
            "created_at": self.created_at,
            "account": asdict(self.account),
            "risk": {
                "peak_equity": self.risk.peak_equity,
                "breaker_until": _iso(self.risk.breaker_until),
                "trips": self.risk.trips,
                "high_water": self.risk.high_water,
                "halted_at": _iso(self.risk.halted_at),
                "day_peaks": [[d.isoformat(), p] for d, p in self.risk.day_peaks],
            },
            "last_decision_time": _iso(self.last_decision_time),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> PaperState:
        if data.get("version") != STATE_VERSION or data.get("mode") != "paper":
            raise ValueError("unsupported paper state file")
        risk = data["risk"]
        return cls(
            name=data["name"], strategy=data["strategy"],
            initial_capital=float(data["initial_capital"]), created_at=data["created_at"],
            account=Account(**data["account"]),
            risk=RiskState(peak_equity=risk["peak_equity"],
                           breaker_until=_ts(risk["breaker_until"]), trips=risk["trips"],
                           high_water=risk.get("high_water"),
                           halted_at=_ts(risk.get("halted_at")),
                           day_peaks=[(_ts(d), float(p)) for d, p in risk.get("day_peaks", [])]),
            last_decision_time=_ts(data["last_decision_time"]),
        )


def _iso(ts: pd.Timestamp | None) -> str | None:
    return None if ts is None else ts.isoformat()


def _ts(value: str | None) -> pd.Timestamp | None:
    return None if value is None else pd.Timestamp(value).tz_convert("UTC")


class PaperStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    @property
    def state_path(self) -> Path:
        return self.root / "state.json"

    def exists(self) -> bool:
        return self.state_path.exists()

    def create(self, name: str, strategy: str, capital: float) -> PaperState:
        if self.exists():
            raise FileExistsError(f"paper portfolio already exists: {self.root}")
        self.root.mkdir(parents=True, exist_ok=True)
        state = PaperState(name=name, strategy=strategy, initial_capital=capital,
                           created_at=datetime.now(UTC).isoformat(timespec="seconds"),
                           account=Account(cash=capital))
        self.commit(state)
        return state

    def load(self) -> PaperState:
        state = PaperState.from_json(json.loads(self.state_path.read_text(encoding="utf-8")))
        self._roll_back_uncommitted(state.last_decision_time)
        return state

    # ------------------------------------------------------------------ ledger
    def _read(self, name: str, columns: list[str] | None = None) -> pd.DataFrame:
        path = self.root / name
        if path.exists():
            return pd.read_parquet(path)
        return pd.DataFrame(columns=columns or [])

    def equity(self) -> pd.DataFrame:
        return self._read("equity.parquet")

    def fills(self) -> pd.DataFrame:
        return self._read("fills.parquet", FILL_COLUMNS)

    def rejections(self) -> pd.DataFrame:
        return self._read("rejections.parquet", REJECTION_COLUMNS)

    def decisions(self, last: int | None = None) -> list[dict]:
        path = self.root / "decisions.jsonl"
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
        return [json.loads(x) for x in (lines[-last:] if last else lines) if x.strip()]

    def _append(self, name: str, rows: pd.DataFrame) -> None:
        if rows.empty:
            return
        existing = self._read(name)
        combined = rows if existing.empty else pd.concat([existing, rows], ignore_index=True)
        atomic_write_parquet(self.root / name, combined)

    def record_step(self, equity_row: dict, fills: list[Fill],
                    rejections: list[Rejection], decision: dict) -> None:
        """Append one step's rows. Not visible as committed until :meth:`commit`."""
        self._append("equity.parquet", pd.DataFrame([equity_row]))
        self._append("fills.parquet", pd.DataFrame([f.__dict__ for f in fills],
                                                   columns=FILL_COLUMNS))
        self._append("rejections.parquet", pd.DataFrame([r.__dict__ for r in rejections],
                                                        columns=REJECTION_COLUMNS))
        with open(self.root / "decisions.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(decision) + "\n")

    def commit(self, state: PaperState) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state.to_json(), indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _roll_back_uncommitted(self, committed: pd.Timestamp | None) -> None:
        def keep(df: pd.DataFrame, col: str) -> pd.DataFrame:
            if df.empty or committed is None:
                return df.iloc[0:0] if committed is None else df
            return df[df[col] <= committed]

        for name, col in (("equity.parquet", "time"), ("fills.parquet", "decision_time"),
                          ("rejections.parquet", "decision_time")):
            path = self.root / name
            if not path.exists():
                continue
            df = pd.read_parquet(path)
            kept = keep(df, col)
            if len(kept) != len(df):
                atomic_write_parquet(path, kept.reset_index(drop=True))
        path = self.root / "decisions.jsonl"
        if path.exists():
            lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
            kept_lines = [x for x in lines if committed is not None
                          and pd.Timestamp(json.loads(x)["time"]) <= committed]
            if len(kept_lines) != len(lines):
                path.write_text("".join(x + "\n" for x in kept_lines), encoding="utf-8")
