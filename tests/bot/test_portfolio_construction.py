import math
from decimal import Decimal as D
from pathlib import Path

import pytest
from msgspec.structs import replace

from bot.kernel.portfolio_construction import PortfolioStep, construct
from bot.types.config import load_config
from bot.types.portfolio import TargetWeight

ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_config([ROOT / "config/base.toml", ROOT / "none"]).strategy
BTC, ETH = CONFIG.instruments
DAYS = 28
# Two series with mean 0, sample variance 1 and correlation 0.
SCALE = math.sqrt((DAYS - 1) / DAYS)
ONE = [SCALE * (1 if n % 2 else -1) for n in range(DAYS)]
TWO = [SCALE * (1 if n % 4 < 2 else -1) for n in range(DAYS)]


def closes(correlation: float) -> dict[str, list[D]]:
    def path(volatility: float, returns: list[float]) -> list[D]:
        level, found = 0.0, [D(100)]
        for value in returns:
            level += value * volatility / math.sqrt(365)
            found.append(D(str(100 * math.exp(level))))
        return found

    other = math.sqrt(1 - correlation**2)
    mixed = [correlation * a + other * b for a, b in zip(ONE, TWO, strict=True)]
    return {BTC: path(0.6, ONE), ETH: path(0.8, mixed)}


def targets(btc: str, eth: str) -> list[TargetWeight]:
    return [
        TargetWeight(strategy_id="s", instrument_id=i, weight=D(w), ts_decision=1)
        for i, w in ((ETH, eth), (BTC, btc))
    ]


@pytest.mark.parametrize(
    ("correlation", "volatility", "factor", "weight"),
    [(0.8, "0.664831", "0.300828", "0.150414"), (0.1, "0.608276", "0.328798", "0.164398")],
)
def test_worked_examples(correlation: float, volatility: str, factor: str, weight: str) -> None:
    result = construct(targets("0.5", "0.5"), closes(correlation), CONFIG)
    assert result.estimated_volatility is not None
    assert abs(result.estimated_volatility - D(volatility)) <= D("0.000001")
    ((step, applied),) = result.applied
    assert step is PortfolioStep.VOLATILITY
    assert abs(applied - D(factor)) <= D("0.000001")
    assert [(t.instrument_id, t.weight) for t in result.targets] == [
        (BTC, D(weight)),
        (ETH, D(weight)),
    ]


def test_weights_never_rise_and_short_history_means_zero() -> None:
    history = closes(0.8)
    small = construct(targets("0.01", "0.02"), history, CONFIG)
    assert [t.weight for t in small.targets] == [D("0.01"), D("0.02")]
    assert small.applied == ()
    history[ETH] = history[ETH][-20:]  # 19 returns
    result = construct(targets("0.1", "0.9"), history, CONFIG)
    assert [t.weight for t in result.targets] == [D("0.1"), D(0)]


def test_market_comparison_is_only_capped() -> None:
    config = replace(CONFIG, strategy_id="buy-and-hold")
    result = construct(targets("0.5", "0.7"), {}, config)
    assert [t.weight for t in result.targets] == [D("0.495"), D("0.495")]
    assert [s for s, _ in result.applied] == [
        PortfolioStep.INSTRUMENT_CAP,
        PortfolioStep.GROSS_CAP,
    ]
    assert result.estimated_volatility is None
