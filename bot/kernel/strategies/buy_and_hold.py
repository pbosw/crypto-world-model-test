"""Equal weight in every configured instrument."""

from __future__ import annotations

from decimal import ROUND_DOWN, Decimal

from bot.types.base import NS_PER_MINUTE
from bot.types.config import StrategyConfig
from bot.types.interfaces import StrategyContext
from bot.types.portfolio import TargetWeight


class BuyAndHold:
    def __init__(self, config: StrategyConfig) -> None:
        self._config = config

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def decision_interval_ns(self) -> int:
        return self._config.decision_interval_minutes * NS_PER_MINUTE

    def decide(self, context: StrategyContext) -> tuple[TargetWeight, ...]:
        instruments = self._config.instruments
        equal = (Decimal(1) / len(instruments)).quantize(Decimal("0.000001"), ROUND_DOWN)
        return tuple(
            TargetWeight(
                strategy_id=self.strategy_id,
                instrument_id=instrument_id,
                weight=min(equal, self._config.max_weight_per_instrument),
                ts_decision=context.now_ns,
            )
            for instrument_id in instruments
        )
