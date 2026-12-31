"""Typed configuration. Layers merge in order: base.toml, <mode>.toml, local.toml."""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any

import msgspec

from bot.types.base import Frozen, InstrumentId, Slug, require, require_positive
from bot.types.instruments import FeeSchedule
from bot.types.mode import ExecutionMode
from bot.types.risk import RiskLimits

# How far an account may fall from its peak before the full stop, only with fake money. Every other
# account stops at 15%. The models fell 46% and more in their backtests, and perp-momentum 27% (lab
# tried perp), so with 15% the test would end too soon. The owner chose 50% and 40%.
_MOST = Decimal("0.15")
_MOST_WITH_FAKE_MONEY = {"model": Decimal("0.50"), "perp-momentum": Decimal("0.40")}


class AccountConfig(Frozen, frozen=True, kw_only=True):
    account_id: Slug
    initial_cash_usd: Decimal


class PathsConfig(Frozen, frozen=True, kw_only=True):
    state_dir: str
    market_data_dir: str
    control_socket: str


class OrderStyle(StrEnum):
    LIMIT_ONLY = "LIMIT_ONLY"
    LIMIT_THEN_MARKET = "LIMIT_THEN_MARKET"
    MARKET = "MARKET"  # at once, so close to the price of the decision


class StrategyConfig(Frozen, frozen=True, kw_only=True):
    strategy_id: Slug
    instruments: tuple[InstrumentId, ...]
    bar_interval_minutes: int
    decision_interval_minutes: int
    lookback_bars: int
    target_annual_volatility: Decimal
    max_weight_per_instrument: Decimal
    rebalance_threshold: Decimal
    order_style: OrderStyle
    limit_rest_minutes: int
    model: str = ""  # of the lab; only for the strategy "model"

    def __post_init__(self) -> None:
        require(len(self.instruments) > 0, "at least one instrument is required")
        for name in ("bar_interval_minutes", "decision_interval_minutes"):
            minutes = getattr(self, name)
            require(minutes > 0 and 1440 % minutes == 0, f"{name} must divide one day evenly")
        require(
            self.decision_interval_minutes % self.bar_interval_minutes == 0,
            "decision interval must be a multiple of the bar interval",
        )
        require(
            0 < self.limit_rest_minutes <= self.decision_interval_minutes,
            "limit_rest_minutes must be above zero and within one decision interval",
        )
        require(self.lookback_bars > 1, "lookback_bars must be above one")
        require_positive("target_annual_volatility", self.target_annual_volatility)


class SimulatorConfig(Frozen, frozen=True, kw_only=True):
    root_seed: int
    latency_ms_min: int
    latency_ms_max: int
    slippage_bps: Decimal
    max_volume_participation: Decimal
    reject_probability: float
    disconnect_probability_per_hour: float

    def __post_init__(self) -> None:
        require(0 <= self.latency_ms_min <= self.latency_ms_max, "latency range is invalid")
        require(self.slippage_bps >= 0, "slippage_bps must be zero or more")
        require(0 < self.max_volume_participation <= 1, "participation must be above 0, at most 1")
        require(0 <= self.reject_probability < 1, "reject_probability must be in [0, 1)")
        require(0 <= self.disconnect_probability_per_hour < 1, "disconnect rate must be in [0, 1)")


class AppConfig(Frozen, frozen=True, kw_only=True):
    mode: ExecutionMode
    account: AccountConfig
    paths: PathsConfig
    risk: RiskLimits
    strategy: StrategyConfig
    simulator: SimulatorConfig
    fees: dict[str, FeeSchedule]  # keyed by VENUE.ASSET_CLASS

    def __post_init__(self) -> None:
        fake = self.mode is ExecutionMode.PAPER_SIM
        name = self.strategy.strategy_id
        most = _MOST_WITH_FAKE_MONEY.get(name, _MOST) if fake else _MOST
        require(
            self.risk.max_total_drawdown <= most,
            f"drawdown is locked at {most:.0%} or less for {name} in {self.mode}",
        )


def merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        current = result.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            result[key] = merge(current, value)
        else:
            result[key] = value
    return result


def load_config(paths: Sequence[Path]) -> AppConfig:
    """The last path may be missing (local.toml). Any other missing file is an error."""
    data: dict[str, Any] = {}
    for index, path in enumerate(paths):
        if index == len(paths) - 1 and not path.exists():
            continue
        data = merge(data, tomllib.loads(path.read_text(encoding="utf-8")))
    return msgspec.convert(data, AppConfig, strict=True)
