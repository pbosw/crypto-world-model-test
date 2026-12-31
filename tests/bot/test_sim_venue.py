from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest
from msgspec.structs import replace

from bot.kernel.changes import KernelChanges
from bot.kernel.kernel import TradingKernel
from bot.kernel.risk_engine import StandardRiskEngine
from bot.kernel.sim_venue import SimVenue
from bot.kernel.strategies import make_strategy
from bot.replay import run_replay
from bot.types.base import NS_PER_MINUTE, NS_PER_SECOND, decode
from bot.types.config import load_config
from bot.types.determinism import SeededRngFactory
from bot.types.instruments import InstrumentSpec
from bot.types.market import AnyMarketEvent, BarEvent, BarStatus, DataOrigin, QuoteEvent
from bot.types.mode import ExecutionMode
from bot.types.orders import (
    Fill,
    OrderEventKind,
    OrderIntent,
    OrderOrigin,
    OrderType,
    Side,
    TimeInForce,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = replace(
    load_config([ROOT / "config/base.toml", ROOT / "none"]).simulator,
    reject_probability=0.0,
    disconnect_probability_per_hour=0.0,
)
SPEC = decode(
    (ROOT / "tests/fixtures/instruments.jsonl").read_text().splitlines()[0], InstrumentSpec
)
T0 = 1_798_761_600 * NS_PER_SECOND
FAR = T0 + 100 * NS_PER_MINUTE


def venue() -> SimVenue:
    sim = SimVenue(CONFIG, [SPEC], SeededRngFactory(1))
    sim.on_market(
        QuoteEvent(
            instrument_id=SPEC.instrument_id,
            ts_event=T0,
            ts_available=T0,
            origin=DataOrigin.FIXTURE,
            bid_price=D("99999.5"),
            bid_quantity=D("0.002"),
            ask_price=D("100000.5"),
            ask_quantity=D("0.002"),
        )
    )
    return sim


def order(side: Side = Side.BUY, limit: str | None = None) -> OrderIntent:
    fields: dict[str, Any] = {
        "client_order_id": "00000000-0000-4000-8000-000000000001",
        "mode": ExecutionMode.PAPER_SIM,
        "strategy_id": "test",
        "instrument_id": SPEC.instrument_id,
        "side": side,
        "order_type": OrderType.LIMIT if limit else OrderType.MARKET,
        "quantity": D("0.004"),
        "limit_price": D(limit) if limit else None,
        "time_in_force": TimeInForce.GTC if limit else TimeInForce.IOC,
        "ts_expire": None,
        "reduce_only": False,
        "origin": OrderOrigin.STRATEGY,
        "ts_decision": T0,
        "decision_price": D(100000),
    }
    return OrderIntent(**fields)


def bar(minute: int, low: str, high: str = "100001", volume: str = "1") -> BarEvent:
    close = T0 + minute * NS_PER_MINUTE
    return BarEvent(
        instrument_id=SPEC.instrument_id,
        ts_event=close,
        ts_available=close + 2 * NS_PER_SECOND,
        origin=DataOrigin.FIXTURE,
        interval_ns=NS_PER_MINUTE,
        status=BarStatus.TRADED,
        open=D(100000),
        high=D(high),
        low=D(low),
        close=D(100000),
        volume=D(volume),
        trade_count=1,
    )


def fills(sim: SimVenue) -> list[Fill]:
    return [r.fill for r in sim.due_reports(FAR) if r.fill is not None]


def test_worked_example_and_repeated_submit() -> None:
    sim = venue()
    sim.submit(order(), T0)
    sim.submit(order(), T0)
    reports = sim.due_reports(FAR)
    assert [r.kind for r in reports] == [
        OrderEventKind.ACK,
        OrderEventKind.PARTIAL_FILL,
        OrderEventKind.FULL_FILL,
    ]
    got = [r.fill for r in reports if r.fill is not None]
    assert [(f.quantity, f.price) for f in got] == [
        (D("0.002"), D("100020.6")),
        (D("0.002"), D("100040.6")),
    ]
    assert got[0].fee_amount == D("1.6003296")  # 200.0412 USD at 80 basis points
    sim.submit(order(), T0)
    assert sim.due_reports(FAR) == ()


@pytest.mark.parametrize(
    ("side", "touch", "through"),
    [(Side.BUY, "99990", "99989.9"), (Side.SELL, "100010", "100010.1")],
)
def test_a_touch_does_not_fill(side: Side, touch: str, through: str) -> None:
    def run(extreme: str, minute: int) -> list[Fill]:
        sim = venue()
        sim.submit(order(side, touch), T0)
        low, high = (extreme, "100001") if side is Side.BUY else ("99999", extreme)
        sim.on_market(bar(minute, low, high))
        return fills(sim)

    assert run(touch, 2) == []
    assert run(through, 1) == []  # the order arrived after this bar had started
    assert [f.price for f in run(through, 2)] == [D(touch)]


def test_bar_volume_caps_limit_fills() -> None:
    sim = venue()
    sim.submit(order(limit="99990"), T0)
    sim.on_market(bar(2, "99000", volume="0.05"))
    assert [f.quantity for f in fills(sim)] == [D("0.0025")]


def test_market_buys_through_a_thin_book_never_overdraw_cash() -> None:
    config = load_config([ROOT / "config/base.toml", ROOT / "config/smoke.toml", ROOT / "none"])
    lines = (ROOT / "tests/fixtures/instruments.jsonl").read_text().splitlines()[:2]
    specs = [decode(line, InstrumentSpec) for line in lines]
    events: list[AnyMarketEvent] = []
    for line in (ROOT / "tests/fixtures/normal.jsonl").read_text().splitlines():
        event: AnyMarketEvent = decode(line, AnyMarketEvent)  # type: ignore[arg-type]
        if isinstance(event, QuoteEvent):
            size = D("0.0006") if event.instrument_id.startswith("BTC") else D("0.015")
            event = replace(event, ask_quantity=size)
        events.append(event)
    engine = StandardRiskEngine(config.risk)
    lowest = [config.account.initial_cash_usd]

    class Watched(TradingKernel):
        def take_changes(self) -> KernelChanges:
            lowest.append(self.snapshot().cash_usd)
            return super().take_changes()

    kernel = Watched(config, specs, make_strategy(config.strategy), engine, T0)
    result = run_replay(events[:200], kernel, SimVenue(CONFIG, specs, SeededRngFactory(1)))
    assert result.fill_count > 50
    assert min(lowest) >= 0
