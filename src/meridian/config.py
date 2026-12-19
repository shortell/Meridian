"""Typed, validated settings loaded from YAML.

Every tunable parameter lives in ``config/settings.yaml``; nothing is hardcoded in modules.
Relative paths inside the YAML are resolved against the YAML file's own directory, so
commands behave the same regardless of the current working directory.
"""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from meridian.ingestion.schema import parse_duration, timeframe_to_ms, to_utc_timestamp

CONFIG_ENV_VAR = "MERIDIAN_CONFIG"
DEFAULT_CONFIG_PATH = Path("config") / "settings.yaml"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ExchangeConfig(_Model):
    id: str = "binance"
    quote_currency: str = "USDT"
    url_overrides: dict[str, str] = Field(default_factory=dict)
    ccxt_options: dict[str, Any] = Field(default_factory=dict)
    rate_limit_ms: int | None = Field(default=None, ge=0)
    timeout_ms: int = Field(default=20_000, gt=0)
    page_limit: int = Field(default=1000, gt=0, le=5000)


class RetryConfig(_Model):
    max_attempts: int = Field(default=6, ge=1)
    base_delay_seconds: float = Field(default=1.0, ge=0)
    max_delay_seconds: float = Field(default=60.0, ge=0)


class IngestionConfig(_Model):
    assets: list[str] = Field(min_length=1)
    timeframes: list[str] = Field(default_factory=lambda: ["15m"], min_length=1)
    start: datetime | None = None
    close_grace_seconds: int = Field(default=10, ge=0)
    overlap_candles: int = Field(default=1, ge=0)
    flush_rows: int = Field(default=20_000, gt=0)

    @field_validator("assets")
    @classmethod
    def _check_assets(cls, assets: list[str]) -> list[str]:
        cleaned = [a.strip().upper() for a in assets]
        if any(not a or "/" in a or "-" in a for a in cleaned):
            raise ValueError("assets must be bare base symbols such as 'BTC'")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("assets must be unique")
        return cleaned

    @field_validator("timeframes")
    @classmethod
    def _check_timeframes(cls, timeframes: list[str]) -> list[str]:
        for tf in timeframes:
            timeframe_to_ms(tf)  # raises ValueError on bad input
        if len(set(timeframes)) != len(timeframes):
            raise ValueError("timeframes must be unique")
        return timeframes

    @field_validator("start", mode="before")
    @classmethod
    def _parse_start(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        return to_utc_timestamp(value).to_pydatetime()


class MarketIndexConfig(_Model):
    """S&P-style market index over the trading universe (see AGENTS.md section 11)."""

    weighting: Literal["volume", "equal"] = "volume"
    lookback_days: int = Field(default=90, gt=0)
    min_lookback_days: int = Field(default=30, gt=0)
    rebalance_months: Literal[1, 3, 6, 12] = 3
    max_weight: float = Field(default=0.35, gt=0, le=1)
    base_level: float = Field(default=100.0, gt=0)


class FeaturesConfig(_Model):
    base_timeframe: str = "1m"
    decision_interval: str = "1h"
    # Data at or after this instant is the final hold-out: research tooling refuses it.
    holdout_start: datetime = datetime(2025, 1, 1, tzinfo=UTC)
    target_horizons: list[str] = Field(default_factory=lambda: ["1h", "4h", "24h"],
                                       min_length=1)
    benchmark_asset: str = "BTC"
    market_index: MarketIndexConfig = Field(default_factory=MarketIndexConfig)

    @field_validator("base_timeframe", "decision_interval")
    @classmethod
    def _check_tf(cls, tf: str) -> str:
        timeframe_to_ms(tf)
        return tf

    @field_validator("holdout_start", mode="before")
    @classmethod
    def _parse_holdout(cls, value: Any) -> Any:
        return to_utc_timestamp(value).to_pydatetime()


class CostsConfig(_Model):
    """Execution cost assumptions, charged on every trade (each way)."""

    fee_rate: float = Field(default=0.004, ge=0, lt=0.1)
    slippage_rate: float = Field(default=0.0005, ge=0, lt=0.1)

    @property
    def one_way(self) -> float:
        return self.fee_rate + self.slippage_rate

    @property
    def round_trip(self) -> float:
        return 2 * self.one_way


class VolTargetConfig(_Model):
    """Scale total exposure so the portfolio's estimated volatility stays near a target."""

    enabled: bool = False
    target: float = Field(default=0.40, gt=0)          # annualized
    vol_feature: str = "vol_7d"                        # per-asset std of 1h log returns
    corr_feature: str = "corr_btc_7d"                  # one-factor correlation estimate
    min_exposure: float = Field(default=0.0, ge=0, le=1)


class DrawdownScalingConfig(_Model):
    """Shrink exposure linearly as drawdown deepens; grows back as equity recovers."""

    enabled: bool = False
    start: float = Field(default=0.10, ge=0, lt=1)     # full exposure up to this drawdown
    end: float = Field(default=0.25, gt=0, lt=1)       # exposure reaches `floor` here
    floor: float = Field(default=0.5, ge=0, le=1)
    # Drawdown is measured from the highest equity in this trailing window ("" = all-time).
    peak_window: str = "180d"

    @field_validator("peak_window")
    @classmethod
    def _check_window(cls, value: str) -> str:
        if value:
            parse_duration(value)
        return value


class KillSwitchConfig(_Model):
    """Hard stop: at this drawdown from the all-time peak, sell everything and halt until a
    person resets it (``meridian paper reset-kill-switch``). Never resets by itself."""

    enabled: bool = False
    max_drawdown: float = Field(default=0.35, gt=0, lt=1)


class PortfolioConfig(_Model):
    """Hard portfolio limits and rebalancing rules, independent of any strategy."""

    initial_capital: float = Field(default=10_000.0, gt=0)
    max_weight: float = Field(default=0.30, gt=0, le=1)
    min_reserve: float = Field(default=0.10, ge=0, lt=1)
    # Drift allowed above max_weight / below min_reserve before a forced correction.
    limit_tolerance: float = Field(default=0.02, ge=0, lt=1)
    # Discretionary trades smaller than this (absolute weight change) are skipped.
    rebalance_band: float = Field(default=0.02, ge=0, lt=1)
    # Cap on discretionary traded value per decision, as a fraction of equity (sum |dw|).
    max_turnover: float = Field(default=0.5, gt=0, le=2)
    min_trade_value: float = Field(default=10.0, ge=0)
    # With expected returns, a buy needs expected return > multiplier x round-trip cost.
    cost_gate_multiplier: float = Field(default=1.0, ge=0)
    # Legacy cooldown breaker (sell all at max_drawdown, wait, restart). Off by default.
    circuit_breaker: bool = False
    max_drawdown: float = Field(default=0.15, gt=0, lt=1)
    breaker_cooldown: str = "7d"
    vol_target: VolTargetConfig = Field(default_factory=VolTargetConfig)
    drawdown_scaling: DrawdownScalingConfig = Field(default_factory=DrawdownScalingConfig)
    kill_switch: KillSwitchConfig = Field(default_factory=KillSwitchConfig)

    @field_validator("breaker_cooldown")
    @classmethod
    def _check_cooldown(cls, value: str) -> str:
        parse_duration(value)
        return value

    @property
    def cooldown(self):
        return parse_duration(self.breaker_cooldown)


class MomentumConfig(_Model):
    score_feature: str = "ret_7d"
    top_k: int = Field(default=3, ge=1)
    require_positive: bool = True     # absolute-momentum filter: hold cash otherwise
    # Re-rank on this schedule (anchored to Monday 00:00 UTC); hold the picks in between.
    rerank_every: str = "7d"

    @field_validator("rerank_every")
    @classmethod
    def _check_rerank(cls, value: str) -> str:
        parse_duration(value)
        return value


class VolatilityConfig(_Model):
    vol_feature: str = "vol_7d"


class ForecastConfig(_Model):
    """Forecast-driven allocation (Milestone 8), fixed before any backtest result.

    ``gate``  the spec read literally: hold a coin while its 24h forecast is positive;
              buy only if the forecast beats the round-trip cost.
    ``hold``  the same, on the forecast smoothed over ``smooth_halflife_hours`` and
              scaled by ``hold_days``: a position is held for days, so the cost is
              compared with the expected gain over the expected holding period.
    ``tilt``  equal weight tilted toward better forecasts: (1/N) x clip(1 + strength x
              cross-sectional z, 0, 2), no cost gate (the manager's band and turnover
              limit still apply).
    ``tilt_weekly`` (research Stage 6, fixed before its first run) the same tilt, set
              only at each ``rerank_every`` slot (Mondays 00:00 UTC, as momentum) and
              held in between, so it trades about weekly instead of hourly.
    """

    mu_column: str = "mu_24h"
    smooth_halflife_hours: float = Field(default=24.0, gt=0)
    hold_days: float = Field(default=7.0, gt=0)
    exit_below: float = 0.0
    tilt_strength: float = Field(default=0.5, ge=0)
    rerank_every: str = "7d"     # tilt_weekly: how often the tilt is recomputed


class StrategiesConfig(_Model):
    momentum: MomentumConfig = Field(default_factory=MomentumConfig)
    volatility_adjusted: VolatilityConfig = Field(default_factory=VolatilityConfig)
    forecast: ForecastConfig = Field(default_factory=ForecastConfig)


class ExecutionConfig(_Model):
    # Orders decided at time T fill at the price this many minutes later: the close of the
    # 1m candle ending at T + delay (0 = the open of the candle starting at T).
    fill_delay_minutes: int = Field(default=1, ge=0, le=59)


class BacktestConfig(_Model):
    # First decision time; null = first feature row. Research runs end at the hold-out start.
    start: datetime | None = None
    # Calendar periods for walk-forward / per-period reporting (pandas offset alias).
    period: Literal["YE", "QE", "ME"] = "YE"
    record_decisions: bool = True
    # Extra runs of every strategy with portfolio settings changed, named
    # "<strategy>@<variant>", e.g. {"no_overlay": {"vol_target": {"enabled": false}}}.
    variants: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @field_validator("variants")
    @classmethod
    def _check_variants(cls, value: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        for name in value:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError(f"variant name {name!r}: use letters, digits, _ or -")
        return value
    # Parallel worker processes (0 = one per run, up to the CPU count; 1 = sequential).
    workers: int = Field(default=0, ge=0)

    @field_validator("start", mode="before")
    @classmethod
    def _parse_start(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        return to_utc_timestamp(value).to_pydatetime()


HORIZONS = ["5m", "15m", "30m", "1h", "4h", "24h", "3d"]


class ModelsConfig(_Model):
    """Multi-horizon forecast models (Milestone 7). Forecasts under 24h are display-only."""

    horizons: list[str] = Field(default_factory=lambda: list(HORIZONS), min_length=1)
    # Spacing of research dataset rows (features are computed every minute, then sampled).
    sample_every: str = "5m"
    # Training-row spacing per horizon: longer horizons overlap heavily, so fewer rows.
    train_every: dict[str, str] = Field(default_factory=lambda: {
        "5m": "5m", "15m": "5m", "30m": "10m", "1h": "15m", "4h": "30m", "24h": "1h",
        "3d": "2h"})
    # Walk-forward: first test period starts here; each test period is this long.
    walk_forward_start: datetime = datetime(2022, 1, 1, tzinfo=UTC)
    test_period: str = "180d"
    # Research families adopted into the models (research Stage 6; see
    # features/families). Return and volatility models use separate sets: a family that
    # helps one can hurt the other. ``return_families_by_horizon`` adds families for
    # single horizons only (each horizon has its own model).
    return_families: list[str] = Field(default_factory=list)
    return_families_by_horizon: dict[str, list[str]] = Field(default_factory=dict)
    volatility_families: list[str] = Field(default_factory=list)
    # Longest history a horizon's features may read, per horizon (e.g. 5m: 1h); features
    # with longer windows are left out of that horizon's model. Unset = no limit.
    max_lookback: dict[str, str] = Field(default_factory=dict)
    volatility_max_lookback: dict[str, str] = Field(default_factory=dict)
    # Live: trailing 1m history used to compute features each minute (7d window + margin).
    # Raised automatically to cover the longest adopted family's lookback.
    live_lookback: str = "8d"
    live_poll_seconds: float = Field(default=2.0, ge=0.5, le=60)   # forming-candle refresh
    live_port: int = Field(default=8765, ge=1024, le=65535)        # local forecast stream

    @field_validator("horizons")
    @classmethod
    def _check_horizons(cls, value: list[str]) -> list[str]:
        for h in value:
            parse_duration(h)
        return value

    @field_validator("walk_forward_start", mode="before")
    @classmethod
    def _parse_wf(cls, value: Any) -> Any:
        return to_utc_timestamp(value).to_pydatetime()


class StepModelConfig(_Model):
    """One recursive path model: bars of the step size named by its key in
    ``montecarlo.models`` (e.g. ``15m``). Set from the step experiments."""

    lookback: int = Field(ge=2, le=480)             # bars of returns the model sees
    model: Literal["ridge", "lgbm"] = "ridge"
    use_model: bool = True            # False: no forecast skill, paths are noise only
    noise: Literal["bootstrap", "gaussian"] = "bootstrap"   # step noise: model residuals
    noise_scale: float = Field(default=1.0, gt=0, le=3)
    window_noise: bool = False        # perturb the lookback window (Roll noise)
    sig_cap: float = Field(default=0.0, ge=0)   # volatility ceiling, x starting; 0 = none
    train_every: str = "5min"         # decision-time spacing of training rows
    default_steps: int = Field(default=60, ge=1)    # how far a run reaches, in steps


class MonteCarloConfig(_Model):
    """Recursive path models and the chart's Monte Carlo panel (display only; review-log
    entries 68-70). One model per step size; the chart's Step menu lists those trained."""

    models: dict[str, StepModelConfig] = Field(default_factory=dict)
    default_paths: int = Field(default=100, ge=1)
    max_paths: int = Field(default=1000, ge=1)
    max_steps: int = Field(default=240, ge=1)

    @field_validator("models")
    @classmethod
    def _steps_are_durations(cls, v: dict[str, StepModelConfig]) -> dict[str, StepModelConfig]:
        import pandas as pd

        minute = pd.Timedelta(minutes=1)
        for label, cfg in v.items():
            step = parse_duration(label) / minute
            every = pd.Timedelta(cfg.train_every) / minute
            if step < 1 or step != int(step):
                raise ValueError(f"montecarlo.models.{label}: the step must be whole minutes")
            if every < 1 or every != int(every) or (every < step and step % int(every)):
                raise ValueError(f"montecarlo.models.{label}: train_every must be whole "
                                 "minutes that divide the step")
        return v


class PaperConfig(_Model):
    """Live paper trading. ``mode`` can only be ``paper``: the MVP has no real broker."""

    mode: Literal["paper"] = "paper"
    portfolio: str = Field(default="default", pattern=r"^[A-Za-z0-9_-]+$")
    strategy: Literal["equal_weight", "momentum", "volatility_adjusted"] = "equal_weight"
    # Trailing 1m history used to compute features each hour (must cover the 7d windows
    # and the market index's rebalance lookback; see README).
    feature_lookback_days: int = Field(default=400, ge=1)
    # Download new candles before each decision (no separate `meridian live` needed).
    sync_data: bool = True
    # Extra wait after the fill candle closes, on top of the ingestion grace period.
    extra_delay_seconds: int = Field(default=5, ge=0)


class LiveConfig(_Model):
    lock_timeout_seconds: float = Field(default=30.0, ge=0)


class PathsConfig(_Model):
    data_root: Path

    @property
    def raw_dir(self) -> Path:
        return self.data_root / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_root / "processed"

    @property
    def meta_dir(self) -> Path:
        return self.data_root / "meta"

    @property
    def log_dir(self) -> Path:
        return self.meta_dir / "logs"

    @property
    def collection_log(self) -> Path:
        return self.meta_dir / "collection_log.jsonl"

    @property
    def validation_report(self) -> Path:
        return self.meta_dir / "validation_issues.parquet"

    @property
    def lock_file(self) -> Path:
        return self.meta_dir / "collector.lock"

    @property
    def features_dir(self) -> Path:
        return self.data_root / "features"

    @property
    def backtests_dir(self) -> Path:
        return self.data_root / "backtests"

    @property
    def models_dir(self) -> Path:
        return self.data_root / "models"

    @property
    def predictions_dir(self) -> Path:
        return self.data_root / "predictions"

    @property
    def paper_dir(self) -> Path:
        return self.data_root / "paper"


class LoggingConfig(_Model):
    level: str = "INFO"


class ResearchConfig(_Model):
    """Feature-lab test (``meridian research``), pre-registered before any results.

    A candidate family is adopted only if, for at least one horizon, the daily IC gain over
    the base features has a Newey-West t-stat >= ``hurdle_t`` (Harvey, Liu & Zhu 2016: a
    t > 3 hurdle when many ideas are tried) and is positive in >= ``min_better_folds``
    folds, and on no horizon does it lose more than ``max_ic_loss`` of IC.

    Revised 2026-12-16 (lab v2) after the v1 placebo (pure noise) reached t = 4.0: a
    day-level t-stat counts refit randomness as evidence (seed changes alone gave
    |t| up to 2.2). Every walk now averages ``seeds`` LightGBM seeds, uses no column
    subsampling (``colsample``), and the t-stat must also beat every placebo draw's t at
    that horizon (an empirical null).
    """

    horizons: list[str] = Field(default_factory=lambda: ["15m", "1h", "4h", "24h"],
                                min_length=1)
    hurdle_t: float = Field(default=3.0, gt=0)
    min_better_folds: int = Field(default=4, ge=1)
    max_ic_loss: float = Field(default=0.002, ge=0)
    seeds: int = Field(default=3, ge=1)
    colsample: float = Field(default=1.0, gt=0, le=1)

    @field_validator("horizons")
    @classmethod
    def _check_horizons(cls, value: list[str]) -> list[str]:
        for h in value:
            parse_duration(h)
        return value


class Settings(_Model):
    exchange: ExchangeConfig = Field(default_factory=ExchangeConfig)
    retry: RetryConfig = Field(default_factory=RetryConfig)
    ingestion: IngestionConfig
    live: LiveConfig = Field(default_factory=LiveConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    costs: CostsConfig = Field(default_factory=CostsConfig)
    portfolio: PortfolioConfig = Field(default_factory=PortfolioConfig)
    strategies: StrategiesConfig = Field(default_factory=StrategiesConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    paper: PaperConfig = Field(default_factory=PaperConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    montecarlo: MonteCarloConfig = Field(default_factory=MonteCarloConfig)
    paths: PathsConfig
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    def symbol_for(self, asset: str) -> str:
        return f"{asset.upper()}/{self.exchange.quote_currency}"

    @property
    def symbols(self) -> list[str]:
        return [self.symbol_for(a) for a in self.ingestion.assets]


def resolve_config_path(path: str | Path | None = None) -> Path:
    return Path(path or os.environ.get(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH)


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from ``path``, ``$MERIDIAN_CONFIG`` or ``config/settings.yaml``."""
    config_path = resolve_config_path(path)
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Config file not found: {config_path.resolve()} "
            f"(pass --config or set {CONFIG_ENV_VAR})"
        )
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    paths = dict(raw.get("paths") or {})
    data_root = Path(paths.get("data_root", "../data"))
    if not data_root.is_absolute():
        data_root = (config_path.resolve().parent / data_root).resolve()
    paths["data_root"] = data_root
    raw["paths"] = paths
    return Settings.model_validate(raw)
