"""Limits the risk of the whole portfolio. Every step can only lower a weight."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from decimal import ROUND_DOWN, Decimal
from enum import StrEnum
from itertools import pairwise

from msgspec.structs import replace

from bot.types.base import Frozen
from bot.types.config import StrategyConfig
from bot.types.instruments import AssetClass
from bot.types.portfolio import TargetWeight

MIN_RETURNS = 20
TOLERANCE = 0.0001
UNSCALED_STRATEGY = "buy-and-hold"  # the market comparison
_STEP = Decimal("0.000001")


class PortfolioStep(StrEnum):
    INSTRUMENT_CAP = "INSTRUMENT_CAP"
    VOLATILITY = "VOLATILITY"
    GROSS_CAP = "GROSS_CAP"


class PortfolioResult(Frozen, frozen=True, kw_only=True):
    targets: tuple[TargetWeight, ...]
    estimated_volatility: Decimal | None  # before scaling, annual
    applied: tuple[tuple[PortfolioStep, Decimal], ...]  # step and its scale factor


def construct(
    targets: Sequence[TargetWeight],
    closes: Mapping[str, Sequence[Decimal]],
    config: StrategyConfig,
    *,
    correlation_floor: float = 0.5,
    gross_cap: Decimal = Decimal("0.99"),
) -> PortfolioResult:
    """closes holds consecutive daily closes, oldest first."""
    if config.bar_interval_minutes > 1440:
        raise ValueError("bars longer than one day are not supported")
    # Only perps can go short.
    wanted = {
        t.instrument_id: float(t.weight) if _can_short(t.instrument_id) else max(float(t.weight), 0)
        for t in targets
    }
    applied: list[tuple[PortfolioStep, Decimal]] = []

    cap = float(config.max_weight_per_instrument)
    weights = {i: math.copysign(min(abs(w), cap), w) for i, w in wanted.items()}
    if weights != wanted:
        lowest = min(weights[i] / w for i, w in wanted.items() if abs(w) > cap)
        applied.append((PortfolioStep.INSTRUMENT_CAP, _down(lowest)))

    estimate = None
    if config.strategy_id != UNSCALED_STRATEGY:
        returns = {i: _returns(closes.get(i, ())) for i, w in weights.items() if w}
        for instrument_id, found in returns.items():
            if len(found) < MIN_RETURNS:
                weights[instrument_id] = 0.0
        used = {i: r for i, r in returns.items() if len(r) >= MIN_RETURNS}
        if used:
            volatility = _volatility(weights, used, correlation_floor)
            estimate = _down(volatility)
            target = float(config.target_annual_volatility)
            if volatility > target + TOLERANCE:
                factor = target / volatility
                weights = {i: w * factor for i, w in weights.items()}
                applied.append((PortfolioStep.VOLATILITY, _down(factor)))

    total = sum(abs(w) for w in weights.values())
    if total > float(gross_cap):
        factor = float(gross_cap) / total
        weights = {i: w * factor for i, w in weights.items()}
        applied.append((PortfolioStep.GROSS_CAP, _down(factor)))
    return PortfolioResult(
        targets=tuple(
            replace(t, weight=_down(weights[t.instrument_id]))
            for t in sorted(targets, key=lambda t: t.instrument_id)
        ),
        estimated_volatility=estimate,
        applied=tuple(applied),
    )


def _can_short(instrument_id: str) -> bool:
    return instrument_id.split(".")[1] == AssetClass.PERP.value


def _down(value: float) -> Decimal:
    return Decimal(str(value)).quantize(_STEP, ROUND_DOWN)


def _returns(closes: Sequence[Decimal]) -> list[float]:
    return [math.log(b / a) for a, b in pairwise(float(c) for c in closes)]


def _volatility(
    weights: Mapping[str, float], returns: Mapping[str, Sequence[float]], floor: float
) -> float:
    """Annual volatility from the sample covariance, over the days that all instruments share."""
    days = min(len(r) for r in returns.values())
    recent = {i: r[-days:] for i, r in returns.items()}
    risk = {i: abs(weights[i]) * statistics.stdev(r) for i, r in recent.items()}
    variance = 0.0
    for a, risk_a in risk.items():
        for b, risk_b in risk.items():
            if a == b:
                variance += risk_a * risk_a
            elif risk_a and risk_b:
                correlation = statistics.correlation(recent[a], recent[b])
                if weights[a] * weights[b] > 0:
                    variance += risk_a * risk_b * max(correlation, floor)
                else:  # a long and a short offset each other only as far as they move together
                    variance -= risk_a * risk_b * correlation
    if min(weights.values()) < 0:  # an offset never hides the larger single risk
        variance = max(variance, max(risk.values()) ** 2)
    return math.sqrt(variance * 365)
