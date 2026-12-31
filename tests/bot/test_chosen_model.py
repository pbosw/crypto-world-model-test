"""A model of the lab decides, and the kernel trades it within its limits."""

import asyncio
from collections.abc import Mapping
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest
from msgspec.structs import replace

from bot.kernel.kernel import TradingKernel
from bot.kernel.risk_engine import StandardRiskEngine
from bot.kernel.strategies import make_strategy
from bot.live.shell import NotYet
from bot.types.base import NS_PER_DAY, NS_PER_HOUR, NS_PER_MINUTE, NS_PER_SECOND, decode, encode
from bot.types.config import load_config
from bot.types.instruments import InstrumentSpec
from bot.types.kernel import (
    AnyKernelInput,
    IncidentEffect,
    MarketInput,
    SubmitEffect,
    TimerInput,
    Wish,
    WishInput,
)
from bot.types.market import BarEvent, BarStatus, DataOrigin, QuoteEvent
from bot.types.orders import TimeInForce

ROOT = Path(__file__).resolve().parents[2]
BASE = load_config([ROOT / "config/base.toml", ROOT / "config/model.toml", ROOT / "none"])
KRAKEN = decode(
    (ROOT / "tests/fixtures/instruments.jsonl").read_bytes().splitlines()[0], InstrumentSpec
)
MIDNIGHT = 20_000 * NS_PER_DAY
START = MIDNIGHT + 3 * NS_PER_HOUR


def spec(coin: str) -> InstrumentSpec:
    name = f"{coin}-USD.SPOT.BINANCEUS"
    return replace(
        KRAKEN,
        instrument_id=name,
        venue="BINANCEUS",
        venue_symbol=f"{coin}USDT",
        base_asset=coin,
        quantity_increment=D("0.00001"),
        min_quantity=D("0.00001"),
        min_notional=D(1),
        price_increment=D("0.01"),
    )


SPECS = tuple(spec(c) for c in ("BTC", "ETH", "NEW"))
BTC, ETH, NEW = (s.instrument_id for s in SPECS)


def kernel(names: tuple[InstrumentSpec, ...] = SPECS, start: int = START) -> TradingKernel:
    ids = tuple(s.instrument_id for s in names)
    config = replace(BASE, strategy=replace(BASE.strategy, instruments=ids, model="gru"))
    return TradingKernel(
        config, names, make_strategy(config.strategy), StandardRiskEngine(config.risk), start
    )


class Run:
    def __init__(self) -> None:
        self.kernel, self.now, self.seq = kernel(), START, 0
        self.orders: list[Any] = []
        self.incidents: list[str] = []
        for name in (BTC, ETH):  # NEW has no history yet
            for hour in range(29 * 24, 0, -1):
                price = D(100) + (hour // 24) % 2  # it moves a little every day
                self.market(self.bar(name, MIDNIGHT - (hour - 1) * NS_PER_HOUR, price))

    def bar(self, name: str, close: int, price: D, every: int = NS_PER_HOUR) -> BarEvent:
        return BarEvent(
            instrument_id=name, ts_event=close, ts_available=self.now, origin=DataOrigin.BACKFILL,
            interval_ns=every, status=BarStatus.TRADED, open=price, high=price, low=price,
            close=price, volume=D(1), trade_count=1,
        )  # fmt: skip

    def give(self, make: type[AnyKernelInput], **fields: Any) -> None:
        self.seq += 1
        for effect in self.kernel.handle(make(seq=self.seq, ts=self.now, **fields)):  # type: ignore[arg-type]
            if isinstance(effect, SubmitEffect):
                self.orders.append(effect.intent)
            elif isinstance(effect, IncidentEffect):
                self.incidents.append(effect.detail)
        self.kernel.take_changes()

    def market(self, event: Any) -> None:
        self.give(MarketInput, event=event)

    def step(self, seconds: int = 1) -> None:
        for _ in range(seconds):
            self.now += NS_PER_SECOND
            for name in (BTC, ETH, NEW):
                self.market(
                    QuoteEvent(
                        instrument_id=name,
                        ts_event=self.now,
                        ts_available=self.now,
                        origin=DataOrigin.LIVE,
                        bid_price=D("99.99"),
                        bid_quantity=D(50),
                        ask_price=D("100.01"),
                        ask_quantity=D(50),
                    )
                )
                if self.now % NS_PER_MINUTE == 0:
                    bar = self.bar(name, self.now, D(100), NS_PER_MINUTE)
                    self.market(replace(bar, origin=DataOrigin.LIVE))
            self.give(TimerInput, clock_drift_ns=0)

    def wish(self, boundary: int, **shares: Any) -> None:
        weights = tuple((f"{c}-USD.SPOT.BINANCEUS", w) for c, w in shares.items())
        self.give(WishInput, wish=Wish(boundary=boundary, weights=weights))


def test_it_waits_for_the_model_and_then_buys_what_it_wants() -> None:
    run = Run()
    run.step(70)
    assert not run.orders and run.kernel.wish_due(run.now) == MIDNIGHT
    run.wish(MIDNIGHT, BTC=D("0.2"), NEW=D("0.2"))
    run.step(3)
    assert run.kernel.wish_due(run.now) is None
    # Not NEW, because its risk is unknown without a history. ETH was never held.
    assert {o.instrument_id for o in run.orders} == {BTC}
    bought = sum(o.quantity * D(100) for o in run.orders)
    assert D(1500) < bought <= D(2000)  # a fifth of $10,000, and never more
    # At once, for at most a little more than the price now, and never waiting for a better one.
    order = run.orders[0]
    assert order.time_in_force is TimeInForce.IOC and order.ts_expire is None
    assert order.limit_price > D("100.01")
    run.step(5)
    assert len(run.orders) == 1  # one answer is traded once


def test_a_purchase_waits_for_the_first_live_bar_after_a_start() -> None:
    run = Run()
    run.step(20)
    run.wish(MIDNIGHT, BTC=D("0.2"))
    run.step(30)
    assert not run.orders and not run.incidents  # and it was not refused either
    run.step(15)  # past the minute, so there is a bar
    assert {o.instrument_id for o in run.orders} == {BTC}
    assert run.kernel.orders()[0].state.value != "REJECTED"


def test_an_answer_for_another_day_is_not_traded() -> None:
    run = Run()
    run.step(70)
    run.wish(MIDNIGHT - NS_PER_DAY, BTC=D("0.2"))
    run.step(3)
    assert not run.orders and run.kernel.wish_due(run.now) == MIDNIGHT
    run.now = MIDNIGHT + 6 * NS_PER_HOUR
    run.step(2)
    assert sum("has not answered" in x for x in run.incidents) == 1


def test_the_answer_survives_a_restart_and_a_new_coin_can_join() -> None:
    run = Run()
    run.step(70)
    run.wish(MIDNIGHT, BTC=D("0.2"))
    state = run.kernel.export_state()
    again = kernel()
    again.import_state(state)
    assert again.state_sha256() == run.kernel.state_sha256()
    more = kernel((*SPECS, spec("SOL")))
    more.import_state(state)
    assert more.wish_due(run.now) is None and more.orders() == run.kernel.orders()
    with pytest.raises(ValueError, match="instruments differ"):
        kernel(SPECS[:2]).import_state(state)


@pytest.mark.parametrize("shares", [{"BTC": D("0.6"), "ETH": D("0.5")}, {"BTC": D("-0.1")}])
def test_an_impossible_wish_is_refused(shares: dict[str, D]) -> None:
    with pytest.raises(ValueError, match=r"more than the account|zero or more"):
        Wish(boundary=1, weights=tuple((spec(c).instrument_id, w) for c, w in shares.items()))


def test_an_input_with_a_wish_can_be_written_and_read() -> None:
    wish = Wish(boundary=5, weights=((BTC, None), (ETH, D("0.25"))))
    item = WishInput(seq=1, ts=2, wish=wish)
    assert decode(encode(item), AnyKernelInput) == item  # type: ignore[arg-type]


def test_the_shell_asks_again_after_a_problem_and_tells_it_once(
    build: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("bot.live.shell.WISH_RETRY_SECONDS", 0.001)
    monkeypatch.setattr("bot.live.shell.WISH_LOOK_SECONDS", 0.001)
    shell = build(tmp_path)[0]
    answers = [NotYet(), RuntimeError("no card"), RuntimeError("no card"), None]
    asked: list[int] = []

    class Slow:
        async def ask(self, boundary_ns: int, held: Mapping[str, D]) -> Wish:
            asked.append(boundary_ns)
            answer = answers.pop(0)
            if answer is not None:
                raise answer
            return Wish(boundary=boundary_ns, weights=())

    monkeypatch.setattr(shell, "_mostly_live", lambda: True)
    monkeypatch.setattr(shell.kernel, "wish_due", lambda now: 7 if answers else None)

    async def play() -> list[Any]:
        task = asyncio.create_task(shell._pump_wishes(Slow()))
        found = [await asyncio.wait_for(shell._queue.get(), 5) for _ in range(2)]
        task.cancel()
        return found

    problem, wish = asyncio.run(play())
    assert "no card" in problem.detail and wish == Wish(boundary=7, weights=())
    assert asked == [7] * 4
