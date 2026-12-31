"""Built-in strategies, chosen by strategy_id."""

from bot.kernel.strategies.baseline_momentum import BaselineMomentum
from bot.kernel.strategies.buy_and_hold import BuyAndHold
from bot.kernel.strategies.chosen_model import MODEL_STRATEGY, ChosenModel
from bot.kernel.strategies.perp_momentum import PerpMomentum
from bot.types.config import StrategyConfig
from bot.types.interfaces import Strategy


def make_strategy(config: StrategyConfig) -> Strategy:
    if config.strategy_id == "buy-and-hold":
        return BuyAndHold(config)
    if config.strategy_id == "baseline-momentum":
        return BaselineMomentum(config)
    if config.strategy_id == "perp-momentum":
        if not all(i.split(".")[1] == "PERP" for i in config.instruments):
            raise ValueError("perp-momentum can go short, so it needs perps")
        return PerpMomentum(config)
    if config.strategy_id == MODEL_STRATEGY:
        return ChosenModel(config)
    raise ValueError(f"unknown strategy {config.strategy_id}")


__all__ = [
    "MODEL_STRATEGY",
    "BaselineMomentum",
    "BuyAndHold",
    "ChosenModel",
    "PerpMomentum",
    "make_strategy",
]
