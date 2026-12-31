import asyncio
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest
from msgspec.structs import replace

from bot.kernel.costs import trade_costs
from bot.kernel.tax_lots import TaxLotBook
from bot.types.base import NS_PER_SECOND
from bot.types.mode import ExecutionMode
from bot.types.orders import (
    Fill,
    Liquidity,
    Order,
    OrderIntent,
    OrderOrigin,
    OrderState,
    OrderType,
    Side,
    TimeInForce,
)

BTC = "BTC-USD.SPOT.KRAKEN"
SIZES = {BTC: D(1)}
ORDER = "00000000-0000-0000-0000-00000000000{}"


def fill(n: int, side: Side, quantity: str, price: str, fee: str, maker: bool = False) -> Fill:
    return Fill(
        fill_id=f"f{n}",
        client_order_id=ORDER.format(1),
        instrument_id=BTC,
        side=side,
        price=D(price),
        quantity=D(quantity),
        liquidity=Liquidity.MAKER if maker else Liquidity.TAKER,
        fee_asset="USD",
        fee_amount=D(fee),
        ts_event=n,
        ts_available=n,
    )


def order(n: int, quantity: str, limit: str | None = None) -> Order:
    return Order(
        intent=OrderIntent(
            client_order_id=ORDER.format(n),
            mode=ExecutionMode.PAPER_SIM,
            strategy_id="test",
            instrument_id=BTC,
            side=Side.BUY,
            order_type=OrderType.LIMIT if limit else OrderType.MARKET,
            quantity=D(quantity),
            limit_price=D(limit) if limit else None,
            time_in_force=TimeInForce.GTC if limit else TimeInForce.IOC,
            ts_expire=None,
            reduce_only=False,
            origin=OrderOrigin.STRATEGY,
            ts_decision=1,
            decision_price=D(100_000),
        ),
        state=OrderState.CANCELLED,
        venue_order_id=None,
        filled_quantity=D(0),
        average_fill_price=None,
        ts_created=1,
        ts_updated=1,
    )


def test_worked_example_for_lots() -> None:
    book = TaxLotBook((), ())
    first = fill(1, Side.BUY, "0.01", "100000", "8.00")
    (a,), _ = book.apply_fill(first, "KRAKEN")
    assert book.apply_fill(first, "KRAKEN") == ((), ())
    (b,), _ = book.apply_fill(fill(2, Side.BUY, "0.01", "110000", "8.80"), "KRAKEN")
    assert (a.cost_usd, b.cost_usd) == (D(1008), D("1108.80"))
    sale = fill(3, Side.SELL, "0.015", "120000", "14.40")
    lots, closed = TaxLotBook((b, a), ()).apply_fill(sale, "KRAKEN")  # any order, also reloaded
    assert [(c.lot_id, c.quantity, c.proceeds_usd, c.cost_usd) for c in closed] == [
        (a.lot_id, D("0.01"), D("1190.40"), D(1008)),
        (b.lot_id, D("0.005"), D("595.20"), D("554.40")),
    ]
    rest = TaxLotBook(lots[1:], closed)
    with pytest.raises(ValueError, match="larger"):
        rest.apply_fill(fill(4, Side.SELL, "0.006", "1", "0"), "KRAKEN")
    _, (last,) = rest.apply_fill(fill(5, Side.SELL, "0.005", "120000", "0"), "KRAKEN")
    assert last.cost_usd == D("554.40")


def test_no_cent_is_lost_in_thirds() -> None:
    book = TaxLotBook((), ())
    book.apply_fill(fill(1, Side.BUY, "3", "33.333333337", "0"), "KRAKEN")
    parts = [book.apply_fill(fill(n, Side.SELL, "1", "40", "0"), "KRAKEN")[1][0] for n in (2, 3, 4)]
    assert sum(p.cost_usd for p in parts) == 3 * D("33.333333337")
    assert book.open_lots(BTC) == ()


def test_worked_examples_for_costs() -> None:
    market = [
        fill(1, Side.BUY, "0.002", "100020.6", "1.6003296"),
        fill(2, Side.BUY, "0.002", "100040.6", "1.6006496"),
    ]
    (cost,) = trade_costs([order(1, "0.004")], market, SIZES)
    assert (cost.slippage_usd, cost.fees_usd) == (D("0.1224"), D("3.2009792"))
    assert (cost.total_usd, cost.total_bps) == (D("3.3233792"), D("83.08448"))
    (cost,) = trade_costs(
        [order(1, "0.01", "99999.5")],
        [fill(1, Side.BUY, "0.01", "99999.5", "3.99998", maker=True)],
        SIZES,
    )
    assert (cost.slippage_usd, cost.total_usd) == (D("-0.005"), D("3.99498"))
    assert (cost.total_bps, cost.maker_share) == (D("39.9498"), D(1))
    # The follow-up order is not new demand.
    capped = order(2, "0.006", "102000")
    capped = replace(capped, intent=replace(capped.intent, time_in_force=TimeInForce.IOC))
    for follow_up in (order(2, "0.006"), capped):
        (cost,) = trade_costs([order(1, "0.01", "99999.5"), follow_up], market, SIZES)
        assert cost.unfilled_quantity == D("0.006")


def test_store_writes_lots_with_fills_and_rebuilds_them(
    tmp_path: Path, build: Any, events: list[Any]
) -> None:
    shell, store, adapter, clock, _ = build(tmp_path)

    async def play() -> None:
        for _ in range(300):
            clock.advance_to(clock.now_ns() + NS_PER_SECOND)
            while events and events[0].ts_available <= clock.now_ns():
                await shell.on_event(events.pop(0))
            for report in adapter._venue.due_reports(clock.now_ns()):
                await shell.on_report(report)
            await shell.on_timer()

    asyncio.run(play())
    lots = store._book.open_lots(BTC)
    assert sum(x.remaining_quantity for x in lots) == shell.kernel._account.quantity(BTC) > 0
    assert store._load_book().open_lots(BTC) == lots
    store._db.execute("PRAGMA foreign_keys = OFF")
    store._db.execute("DELETE FROM lot_closures")
    store._db.execute("DELETE FROM tax_lots")
    assert store._load_book().open_lots(BTC) == lots
