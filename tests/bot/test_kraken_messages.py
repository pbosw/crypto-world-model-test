import asyncio
import json
from decimal import Decimal as D
from typing import Any

import pytest

from bot.types.determinism import LogicalClock, SeededRngFactory
from bot.types.instruments import FeeSchedule, InstrumentSpec, InstrumentStatus
from bot.types.market import (
    AnyMarketEvent,
    DataOrigin,
    FeedState,
    FeedStatusEvent,
    QuoteEvent,
    TradeEvent,
)
from bot.venues.feed import EventQueue
from bot.venues.kraken_instruments import parse_instruments
from bot.venues.kraken_market import KrakenMarketData
from bot.venues.messages import MalformedMessage, decode_message

T0 = 1_798_761_600_000_000_000  # 2027-01-01T00:00:00Z
FEES = FeeSchedule(
    maker_bps=D(40), taker_bps=D(80), source_url="https://x.example", retrieved_on="2026-12-24"
)
PAIRS = (
    '{"channel":"instrument","type":"snapshot","data":{"assets":[],"pairs":[{"symbol":"BTC/USD",'
    '"base":"BTC","quote":"USD","status":"%s","price_increment":0.1,"qty_increment":1e-08,'
    '"qty_min":0.00005,"cost_min":0.5}]}}'
)


def spec(status: str = "online") -> InstrumentSpec:
    return parse_instruments(decode_message(PAIRS % status), ["BTC/USD"], FEES, T0)[0]


async def feed() -> tuple[KrakenMarketData, list[AnyMarketEvent]]:
    data = KrakenMarketData(LogicalClock(T0), SeededRngFactory(1), "ws://127.0.0.1:1")
    await data.connect([spec()])
    assert data._task is not None
    data._task.cancel()
    out: list[AnyMarketEvent] = []
    data._queue.put = lambda event, *, force=False: out.append(event) or True  # type: ignore[method-assign,func-returns-value]
    return data, out


def give(data: KrakenMarketData, message: dict[str, Any], ts: int = T0) -> None:
    data.handle(decode_message(json.dumps(message)), ts)


def trade_row(number: int, second: int) -> dict[str, Any]:
    return {
        "symbol": "BTC/USD",
        "side": "buy",
        "price": 100000.1,
        "qty": 0.5,
        "ord_type": "market",
        "trade_id": number,
        "timestamp": f"2027-01-01T00:00:{second:02d}.000001Z",
    }


def subscribe(data: KrakenMarketData, trades: list[dict[str, Any]], ts: int) -> None:
    give(data, {"channel": "status", "type": "update", "data": [{"system": "online"}]}, ts)
    for channel in ("ticker", "trade"):
        result = {"channel": channel, "symbol": "BTC/USD", "snapshot": True}
        give(data, {"method": "subscribe", "result": result, "success": True}, ts)
    give(data, {"channel": "trade", "type": "snapshot", "data": trades}, ts)


def test_instrument_values_are_exact() -> None:
    got = spec()
    assert str(got.quantity_increment) == "1E-8"
    assert (got.price_increment, got.min_quantity) == (D("0.1"), D("0.00005"))
    assert got.status is InstrumentStatus.ACTIVE
    assert spec("post_only").status is InstrumentStatus.HALTED
    with pytest.raises(ValueError, match="does not list"):
        parse_instruments(decode_message(PAIRS % "online"), ["XYZ/USD"], FEES, T0)


async def run_messages() -> None:
    data, out = await feed()
    subscribe(data, [trade_row(1, 0), trade_row(2, 1)], T0 + 2 * 10**9)
    assert [e.state for e in out if isinstance(e, FeedStatusEvent)] == [FeedState.HEALTHY]
    assert len(out) == 1  # the first snapshot is older than our observation
    ticker = (
        '{"channel":"ticker","type":"update","data":[{"symbol":"BTC/USD","bid":100000,'
        '"bid_qty":1e-08,"ask":100000.1,"ask_qty":2,"last":1.5,'
        '"timestamp":"2027-01-01T00:00:03.000000Z"}]}'
    )
    data.handle(decode_message(ticker), T0 + 3 * 10**9 - 5)  # our clock is slightly behind
    quote = out[-1]
    assert isinstance(quote, QuoteEvent)
    assert (str(quote.bid_quantity), quote.bid_price) == ("1E-8", D(100000))
    assert quote.ts_available == quote.ts_event
    assert data.min_latency_ns() == -5
    give(data, {"channel": "trade", "type": "update", "data": [trade_row(3, 4)]}, T0 + 5 * 10**9)
    assert isinstance(out[-1], TradeEvent)
    assert out[-1].price == D("100000.1")

    assert isinstance(data._clock, LogicalClock)
    data._clock.advance_to(T0 + 15 * 10**9)
    # Reconnect: a snapshot that reaches back to trade 3 proves that nothing was lost.
    for oldest, start in ((3, T0 + 6 * 10**9), (9, T0 + 20 * 10**9)):
        data._last_message_ns = T0 + 6 * 10**9
        data._mark_all(FeedState.DISCONNECTED, "test")
        data._begin_session()
        out.clear()
        subscribe(data, [trade_row(oldest, 5), trade_row(oldest + 1, 7)], T0 + 20 * 10**9)
        healthy = out[0]
        assert isinstance(healthy, FeedStatusEvent)
        assert (healthy.state, healthy.ts_event) == (FeedState.HEALTHY, start)
        assert [e.venue_trade_id for e in out[1:] if isinstance(e, TradeEvent)] == (
            ["4"] if oldest == 3 else []
        )

    give(data, {"channel": "something_new"})
    give(data, {"channel": "heartbeat"})
    assert data.unknown_messages == 1
    with pytest.raises(MalformedMessage):
        give(data, {"channel": "trade", "type": "update", "data": [{"symbol": "BTC/USD"}]})


def test_messages_and_reconnect() -> None:
    asyncio.run(run_messages())


def test_full_queue_drops_quotes_first() -> None:
    queue = EventQueue(limit=2)
    base = {"instrument_id": spec().instrument_id, "ts_event": 1, "ts_available": 1}
    trade = TradeEvent(
        **base,  # type: ignore[arg-type]
        origin=DataOrigin.LIVE,
        venue_trade_id="1",
        price=D(1),
        quantity=D(1),
    )
    quote = QuoteEvent(
        **base,  # type: ignore[arg-type]
        origin=DataOrigin.LIVE,
        bid_price=D(1),
        bid_quantity=D(1),
        ask_price=D(2),
        ask_quantity=D(1),
    )
    assert queue.put(quote)
    assert queue.put(trade)
    assert queue.put(trade)
    assert not queue.put(trade)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="after a second drop during recovery, a minute with lost trades counts as complete",
)
def test_known_defect_a_second_drop_does_not_hide_the_trades_lost_in_the_first() -> None:
    async def run(unfinished: int) -> int:
        """One lost connection, and then so many that broke before the feed was whole again."""
        data, out = await feed()
        subscribe(data, [trade_row(1, 0), trade_row(2, 1)], T0 + 2 * 10**9)
        assert isinstance(data._clock, LogicalClock)
        data._clock.advance_to(T0 + 15 * 10**9)
        data._last_message_ns = T0 + 6 * 10**9
        after = [trade_row(90, 9)]  # trades 3 to 89 are lost, and nothing gives them back
        for _ in range(unfinished):
            data._mark_all(FeedState.DISCONNECTED, "test")
            data._begin_session()
            give(data, {"channel": "trade", "type": "snapshot", "data": after}, T0 + 10 * 10**9)
        data._mark_all(FeedState.DISCONNECTED, "test")
        data._begin_session()
        out.clear()
        subscribe(data, after, T0 + 20 * 10**9)
        assert isinstance(out[0], FeedStatusEvent)
        return out[0].ts_event

    now = T0 + 20 * 10**9
    if asyncio.run(run(0)) != now:
        pytest.fail("one lost connection goes wrong already, so this is another defect")
    assert asyncio.run(run(1)) == now  # the start of the outage would mean that nothing is lost
