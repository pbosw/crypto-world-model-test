"""Long when the lookback return is positive, sized by inverse volatility."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from decimal import Decimal
from itertools import pairwise

from bot.types.base import NS_PER_DAY, NS_PER_MINUTE
from bot.types.config import StrategyConfig
from bot.types.interfaces import StrategyContext
from bot.types.market import BarEvent
from bot.types.portfolio import TargetWeight


class BaselineMomentum:
    def __init__(self, config: StrategyConfig, *, parts: int | None = None) -> None:
        self._config = config
        self._parts = parts or len(config.instruments)  # that share the target volatility

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def decision_interval_ns(self) -> int:
        return self._config.decision_interval_minutes * NS_PER_MINUTE

    def decide(self, context: StrategyContext) -> tuple[TargetWeight, ...]:
        config = self._config
        interval_ns = config.bar_interval_minutes * NS_PER_MINUTE
        targets = []
        for instrument_id in config.instruments:
            bars = context.bars(instrument_id, interval_ns, config.lookback_bars + 1)
            if len(bars) != config.lookback_bars + 1 or any(b.close is None for b in bars):
                continue  # no opinion without a full history
            targets.append(
                TargetWeight(
                    strategy_id=self.strategy_id,
                    instrument_id=instrument_id,
                    weight=self._weight(bars, interval_ns),
                    ts_decision=context.now_ns,
                )
            )
        return tuple(targets)

    def _weight(self, bars: Sequence[BarEvent], interval_ns: int) -> Decimal:
        closes = [float(b.close) for b in bars if b.close is not None]
        if closes[-1] <= closes[0]:
            return Decimal(0)
        return self._size(closes, interval_ns)

    def _size(self, closes: Sequence[float], interval_ns: int) -> Decimal:
        returns = [math.log(b / a) for a, b in pairwise(closes)]
        volatility = statistics.stdev(returns) * math.sqrt(365 * NS_PER_DAY / interval_ns)
        if volatility <= 0:
            return Decimal(0)
        config = self._config
        weight = min(
            float(config.max_weight_per_instrument),
            float(config.target_annual_volatility) / (volatility * self._parts),
        )
        return Decimal(str(round(weight, 6)))
