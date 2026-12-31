"""Messages of Binance.US, as its documentation shows them."""

import asyncio
from decimal import Decimal as D
from typing import Any

import pytest

from bot.types.base import NS_PER_HOUR, NS_PER_SECOND
from bot.types.determinism import LogicalClock, SeededRngFactory
from bot.types.instruments import FeeSchedule, InstrumentStatus
from bot.types.market import BarStatus, FeedState, FeedStatusEvent, QuoteEvent, TradeEvent
from bot.venues.binance_us_market import BinanceUsMarketData, parse_bars, parse_rules, tradable
from bot.venues.feed import Reconnect, Subscription
from bot.venues.messages import MalformedMessage

NOW = 1_800_000_000 * NS_PER_SECOND
FEES = FeeSchedule(
    maker_bps=D(0), taker_bps=D(2), source_url="https://x.example", retrieved_on="2026-12-26"
)


def pair(coin: str, quote: str, status: str = "TRADING") -> dict[str, Any]:
    return {
        "symbol": coin + quote, "baseAsset": coin, "quoteAsset": quote, "status": status,
        "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": "0.01000000"},
            {"filterType": "LOT_SIZE", "stepSize": "0.00001000", "minQty": "0.00001000"},
            {"filterType": "MIN_NOTIONAL", "minNotional": "1.00000000"},
        ],
    }  # fmt: skip


RULES = parse_rules(
    {"symbols": [
        pair("BTC", "USD"), pair("BTC", "USDT"), pair("ETH", "USDT", "BREAK"), pair("ETH", "USD"),
        pair("OLD", "USDT", "BREAK"), pair("ETH", "BTC"),
    ]}, FEES, NOW,
)  # fmt: skip


def market() -> BinanceUsMarketData:
    found = BinanceUsMarketData(LogicalClock(NOW), SeededRngFactory(1))
    found._feeds = {}
    for coin in ("BTC", "ETH"):
        found._feeds[RULES[coin].venue_symbol] = Subscription(RULES[coin].instrument_id)
    found._begin_session()
    return found


def events(m: BinanceUsMarketData) -> list[Any]:
    found = list(m._queue._items)
    m._queue._items.clear()
    return found


def test_each_coin_uses_the_pair_that_is_traded_now() -> None:
    assert {c: s.venue_symbol for c, s in RULES.items()} == {
        "BTC": "BTCUSDT", "ETH": "ETHUSD", "OLD": "OLDUSDT",
    }  # fmt: skip
    btc = RULES["BTC"]
    assert (btc.instrument_id, btc.price_increment) == ("BTC-USD.SPOT.BINANCEUS", D("0.01"))
    assert (btc.min_quantity, btc.min_notional) == (D("0.00001"), D(1))
    assert RULES["OLD"].status is InstrumentStatus.HALTED
    assert [s.base_asset for s in tradable(RULES.values())] == ["BTC", "ETH"]


def test_candles_that_are_not_finished_or_had_no_trades() -> None:
    hour = NS_PER_HOUR // 10**6
    first = NOW // 10**6 // hour * hour - 2 * hour
    rows = [
        [first, "10", "12", "9", "11", "5", 0, "0", 3, "0", "0", "0"],
        [first + hour, "11", "11", "11", "11", "0", 0, "0", 0, "0", "0", "0"],
        [first + 2 * hour, "11", "13", "11", "12", "1", 0, "0", 1, "0", "0", "0"],
    ]
    bars = parse_bars(rows, RULES["BTC"], NS_PER_HOUR, NOW)
    assert [b.status for b in bars] == [BarStatus.TRADED, BarStatus.NO_TRADE]
    assert bars[0].high == D(12) and bars[1].volume == 0
    with pytest.raises(MalformedMessage):
        parse_bars([[1, 2]], RULES["BTC"], NS_PER_HOUR, NOW)


def test_a_quiet_quote_is_told_again_and_a_busy_one_not_more_often() -> None:
    m = market()
    quote = {"u": 1, "s": "BTCUSDT", "b": "99", "B": "1", "a": "101", "A": "2"}
    m.handle(quote, NOW)
    m.handle(quote | {"b": "98"}, NOW + 2 * NS_PER_SECOND)
    assert [e.bid_price for e in events(m)] == [D(99)]
    m._waiting = {1}  # still busy with the start
    m.handle({"result": [], "id": 1000}, NOW + 11 * NS_PER_SECOND)  # any message shows it lives
    found = [e for e in events(m) if isinstance(e, QuoteEvent)]
    assert [(e.bid_price, e.ts_available) for e in found] == [(D(98), NOW + 11 * NS_PER_SECOND)]
    m.handle(quote | {"b": "101"}, NOW + 30 * NS_PER_SECOND)  # crossed: no usable price
    assert not events(m)


def test_trades_come_once_and_the_feed_is_healthy_after_every_answer() -> None:
    m = market()
    m._waiting = {1, 2}

    async def answers() -> None:
        m.handle({"result": None, "id": 1}, NOW)
        assert not events(m)
        m.handle({"result": None, "id": 2}, NOW)

    asyncio.run(answers())
    states = [e for e in events(m) if isinstance(e, FeedStatusEvent)]
    assert [s.state for s in states] == [FeedState.HEALTHY] * 2
    trade = {"e": "trade", "E": 1, "s": "ETHUSD", "t": 7, "p": "3.5", "q": "2", "T": NOW // 10**6}
    m.handle(trade, NOW)
    m.handle(trade, NOW)
    found = [e for e in events(m) if isinstance(e, TradeEvent)]
    assert [(e.price, e.quantity, e.venue_trade_id) for e in found] == [(D("3.5"), D(2), "7")]


def test_a_refusal_connects_again_and_a_wrong_message_is_an_error() -> None:
    with pytest.raises(Reconnect, match="refused"):
        market().handle({"error": {"code": 2}, "id": 1}, NOW)
    with pytest.raises(MalformedMessage):
        market().handle({"e": "trade", "s": "BTCUSDT", "t": "x", "T": 1}, NOW)
    with pytest.raises(MalformedMessage):
        market().handle({"u": 1, "s": "OTHER", "b": "1", "B": "1", "a": "2", "A": "1"}, NOW)
