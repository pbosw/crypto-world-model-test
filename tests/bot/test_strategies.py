"""The decisions of the real strategy, against numbers worked out by hand."""

from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest

from bot.kernel.context import BarStore, KernelContext
from bot.kernel.strategies import make_strategy
from bot.types.base import NS_PER_DAY, NS_PER_HOUR, NS_PER_SECOND
from bot.types.config import load_config
from bot.types.market import BarEvent, BarStatus, DataOrigin

ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_config([ROOT / "config/base.toml", ROOT / "none"])
BTC, ETH = CONFIG.strategy.instruments
END = 1_798_761_600 * NS_PER_SECOND
UP = [D("1.04"), D("0.98")] * 14


def closes(moves: list[D]) -> list[D | None]:
    prices = [D(50_000)]
    for move in moves:
        prices.append(prices[-1] * move)
    return list(prices)


def weights(btc: list[D | None], eth: list[D | None], now: int = END + 5 * NS_PER_SECOND) -> Any:
    """The target weights at now. A price lasts one day, and the last day ends at END.
    None is MISSING.
    """
    stores = {}
    for name, prices in ((BTC, btc), (ETH, eth)):
        stores[name] = BarStore(NS_PER_DAY, 40)
        for back, price in zip(range(len(prices) - 1, -1, -1), prices, strict=True):
            for hour in range(24):
                close = END - back * NS_PER_DAY - hour * NS_PER_HOUR
                stores[name].add(
                    BarEvent(
                        instrument_id=name,
                        ts_event=close,
                        ts_available=close + 2 * NS_PER_SECOND,
                        origin=DataOrigin.LIVE,
                        interval_ns=NS_PER_HOUR,
                        status=BarStatus.MISSING if price is None else BarStatus.TRADED,
                        open=price,
                        high=price,
                        low=price,
                        close=price,
                        volume=D(0 if price is None else 1),
                        trade_count=0 if price is None else 1,
                    )
                )
    account: Any = None  # this strategy does not look at the account
    context = KernelContext(now, account, {}, stores, {})
    return {t.instrument_id: t.weight for t in make_strategy(CONFIG.strategy).decide(context)}


def test_momentum_weights() -> None:
    # Daily log returns are ln 1.04 and ln 0.98, 14 of each. Their sample deviation is
    # (0.03922071 + 0.02020271) / 2 * sqrt(28 / 27) = 0.03025692, or 0.57805638 in a year.
    # Half of the 20% target for each instrument: 0.10 / 0.57805638 = 0.172993.
    down = [D("0.98"), D("1.01")] * 14
    found = weights(closes(UP), closes(down))
    assert found == {BTC: pytest.approx(D("0.172993"), abs=D("0.000002")), ETH: D(0)}
    # A price that ends where it began is no rise. A calm rise stops at the cap of 50%.
    flat = closes([D("1.25"), D("0.8")] * 14)
    calm = closes([D("1.001"), D("1.0005")] * 14)
    assert flat[0] == flat[-1]
    assert weights(flat, calm) == {BTC: D(0), ETH: D("0.5")}


def test_no_opinion_without_the_full_history() -> None:
    full = closes(UP)
    assert len(full) == CONFIG.strategy.lookback_bars + 1
    assert set(weights(full[1:], full)) == {ETH}  # one day too short
    assert set(weights([*full[:9], None, *full[10:]], full)) == {ETH}
    # The last bar arrives 2 seconds after its close. Before that, nobody may use it.
    assert weights(full, full, END + 2 * NS_PER_SECOND - 1) == {}
