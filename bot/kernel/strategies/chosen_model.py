"""Trades what a model of the lab wants. The model runs once a day in another process."""

from __future__ import annotations

from decimal import Decimal

from bot.types.base import NS_PER_MINUTE
from bot.types.config import StrategyConfig
from bot.types.interfaces import StrategyContext
from bot.types.portfolio import TargetWeight

MODEL_STRATEGY = "model"


class ChosenModel:
    partial_history = True  # the kernel need not wait for coins that are new or gone
    waits_for_wish = True  # the kernel decides when the answer for the day has come

    def __init__(self, config: StrategyConfig) -> None:
        self._config = config

    @property
    def strategy_id(self) -> str:
        return self._config.strategy_id

    @property
    def decision_interval_ns(self) -> int:
        return self._config.decision_interval_minutes * NS_PER_MINUTE

    def decide(self, context: StrategyContext) -> tuple[TargetWeight, ...]:
        if context.wish is None:
            return ()
        wanted = dict(context.wish.weights)
        held = {p.instrument_id for p in context.account.positions if p.quantity > 0}
        interval_ns = self._config.bar_interval_minutes * NS_PER_MINUTE
        targets = []
        for instrument_id in self._config.instruments:
            weight = wanted.get(instrument_id, Decimal(0))
            if weight is None or context.quote(instrument_id) is None:
                continue
            if weight == 0 and instrument_id not in held:
                continue
            if weight > 0:  # without its history the risk is unknown, so nothing changes
                count = self._config.lookback_bars + 1
                bars = context.bars(instrument_id, interval_ns, count)
                if len(bars) < count or any(b.close is None for b in bars):
                    continue
            targets.append(
                TargetWeight(
                    strategy_id=self.strategy_id,
                    instrument_id=instrument_id,
                    weight=weight,
                    ts_decision=context.now_ns,
                )
            )
        return tuple(targets)
