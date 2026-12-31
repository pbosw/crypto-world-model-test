import asyncio
import copy
import json
from decimal import Decimal as D
from typing import Any

import pytest

from bot.kernel.bar_builder import MinuteBarBuilder
from bot.types.base import NS_PER_DAY, NS_PER_HOUR, NS_PER_MINUTE, NS_PER_SECOND
from bot.types.determinism import LogicalClock, SeededRngFactory
from bot.types.instruments import FeeSchedule
from bot.types.market import (
    AnyMarketEvent,
    BarStatus,
    DataOrigin,
    FeedState,
    FeedStatusEvent,
    FundingEvent,
    QuoteEvent,
    TradeEvent,
)
from bot.venues.coinbase_instruments import make_spec, parse_product
from bot.venues.coinbase_market import CoinbaseMarketData
from bot.venues.coinbase_rest import bars_from_candles, parse_candles
from bot.venues.feed import Reconnect
from bot.venues.messages import decode_message

T0 = 1_798_761_600 * NS_PER_SECOND  # 2027-01-01T00:00:00Z
BTC, SYMBOL = "BTC-USD.PERP.COINBASE", "BIP-20DEC30-CDE"
FEES = FeeSchedule(
    maker_bps=D(1), taker_bps=D(10), source_url="https://x.example", retrieved_on="2026-12-25"
)
# Made up, in the format of a real reply.
PRODUCT: dict[str, Any] = {
    "product_id": SYMBOL,
    "price": "100000",
    "price_increment": "5",
    "quote_increment": "0.01",
    "base_increment": "1",
    "quote_currency_id": "USD",
    "is_disabled": False,
    "trading_disabled": False,
    "view_only": False,
    "cancel_only": False,
    "auction_mode": False,
    "fcm_trading_session_details": {
        "is_session_open": True,
        "close_time": "2027-01-01T01:00:00Z",
    },
    "future_product_details": {
        "contract_code": "BIP",
        "contract_size": "0.01",
        "contract_root_unit": "BTC",
        "funding_interval": "3600s",
        "funding_rate": "-0.000012",
        "funding_time": "2027-01-01T00:00:00Z",
        "overnight_margin_rate": {"long_margin_rate": "0.21", "short_margin_rate": "0.25"},
    },
}


def changed(section: str, **values: Any) -> dict[str, Any]:
    found = copy.deepcopy(PRODUCT)
    found[section].update(values)
    return found


def test_terms_are_exact_and_a_changed_contract_is_refused() -> None:
    spec = make_spec(BTC, parse_product(PRODUCT, BTC), FEES, T0)
    assert spec.perp is not None
    assert (spec.price_increment, spec.multiplier) == (D(5), D("0.01"))
    assert spec.perp.initial_margin_rate == spec.perp.maintenance_margin_rate == D("0.25")
    # $0.15 on a contract of $1,000 is 1.5 bps.
    assert (spec.fees.maker_bps, spec.fees.taker_bps) == (D("1.5"), D(10))
    for name, value in (("contract_size", "0.1"), ("funding_interval", "28800s")):
        with pytest.raises(ValueError, match="terms changed"):
            parse_product(changed("future_product_details", **{name: value}), BTC)


class Rest:
    def __init__(self) -> None:
        self.reply = PRODUCT
        self.asked = 0

    async def product(self, product_id: str) -> dict[str, Any]:
        self.asked += 1
        return self.reply

    async def candles(self, *_: Any) -> dict[int, Any]:
        return {T0: (D(1), D(1), D(1), D("99995"), D(1))}

    async def close(self) -> None: ...


async def run_messages() -> None:
    clock, rest = LogicalClock(T0 + NS_PER_SECOND), Rest()
    data = CoinbaseMarketData(clock, SeededRngFactory(1), "ws://127.0.0.1:1", rest)  # type: ignore[arg-type]
    out: list[AnyMarketEvent] = []
    data._queue.put = lambda event, *, force=False: out.append(event) or True  # type: ignore[method-assign,func-returns-value]
    await data.connect([make_spec(BTC, parse_product(PRODUCT, BTC), FEES, T0)])
    assert data._task is not None
    data._task.cancel()
    await asyncio.sleep(0.01)  # one poll
    funding = out.pop()
    assert isinstance(funding, FundingEvent)
    assert (funding.rate, funding.mark_price) == (D("-0.000012"), D(99995))
    assert (funding.ts_event, funding.ts_available) == (T0, T0 + NS_PER_SECOND)

    number = -1

    def give(channel: str, second: int, *events: dict[str, Any], skip: int = 0) -> None:
        nonlocal number
        number += 1 + skip
        stamp = f"2027-01-01T{second // 3600:02d}:{second // 60 % 60:02d}:{second % 60:02d}.5Z"
        message = {
            "channel": channel,
            "timestamp": stamp,
            "sequence_num": number,
            "events": events,
        }
        data.handle(decode_message(json.dumps(message)), T0 + (second + 1) * NS_PER_SECOND)

    def quote(bid: str) -> dict[str, Any]:
        row = {
            "product_id": SYMBOL,
            "best_bid": bid,
            "best_ask": "100005",
            "best_bid_quantity": "3",
            "best_ask_quantity": "7",
        }
        return {"type": "update", "tickers": [row]}

    def trade(trade_id: str) -> dict[str, Any]:
        row = {
            "product_id": SYMBOL,
            "trade_id": trade_id,
            "price": "100000",
            "size": "2",
            "time": "2027-01-01T00:00:03.123456Z",
        }
        return {"type": "snapshot" if trade_id == "1" else "update", "trades": [row]}

    active = {"ticker": [SYMBOL], "market_trades": [SYMBOL]}
    give("subscriptions", 2, {"subscriptions": active})
    give("market_trades", 3, trade("1"))
    (healthy,) = out
    assert isinstance(healthy, FeedStatusEvent)
    assert healthy.state is FeedState.HEALTHY
    give("ticker", 4, quote("100000"))
    give("ticker", 4, quote("100005"))  # locked, so it has no usable price
    give("market_trades", 5, trade("2"))
    _, first, second = out
    assert isinstance(first, QuoteEvent)
    assert (first.bid_price, first.ask_quantity) == (D(100000), D(7))
    assert first.ts_event == T0 + 4_500_000_000
    assert isinstance(second, TradeEvent)
    assert (second.price, second.quantity) == (D(100000), D(2))
    assert second.ts_event == T0 + 3_123_456_000

    # The session ends at 01:00. No later quote is used, whatever a cached reply says.
    give("heartbeats", 3600)
    give("ticker", 3601, quote("100000"))
    assert isinstance(out[-1], FeedStatusEvent)
    assert out[-1].state is FeedState.MAINTENANCE
    with pytest.raises(Reconnect, match="lost"):
        give("heartbeats", 3602, skip=1)
    await data.close()


def test_messages_hours_and_lost_messages() -> None:
    asyncio.run(run_messages())


def test_a_closed_hour_has_no_trade_but_a_lost_connection_is_missing() -> None:
    def candle(ts: int) -> dict[str, str]:
        row = dict.fromkeys(("open", "high", "low", "close"), "100000")
        return {**row, "start": str((ts - NS_PER_HOUR) // NS_PER_SECOND), "volume": "5"}

    hours = [T0, T0 + NS_PER_HOUR, T0 + 3 * NS_PER_HOUR, T0 + 30 * NS_PER_HOUR]
    candles = parse_candles({"candles": [candle(h) for h in reversed(hours)]}, NS_PER_HOUR)
    bars = bars_from_candles(BTC, candles, NS_PER_HOUR, T0, T0 + 5 * NS_PER_HOUR, T0 + NS_PER_DAY)
    # Hours 4 and 5 are in a gap of more than 12 hours, so nobody knows what happened.
    assert [b.status for b in bars] == [BarStatus.TRADED, BarStatus.NO_TRADE, BarStatus.TRADED]
    assert bars_from_candles(BTC, {}, NS_PER_HOUR, T0, T0 + NS_PER_HOUR, T0) == ()

    builder = MinuteBarBuilder(BTC, DataOrigin.LIVE)
    builder.on_feed_state(FeedState.HEALTHY, T0)
    builder.on_feed_state(FeedState.MAINTENANCE, T0 + NS_PER_SECOND)
    (bar,) = builder.on_time(T0 + NS_PER_MINUTE + 5 * NS_PER_SECOND)
    assert bar.status is BarStatus.MISSING  # until the candles prove the closure
