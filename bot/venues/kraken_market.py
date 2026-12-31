"""Kraken public WebSocket v2: quotes, trades and feed health. No account is needed."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from websockets.asyncio.client import ClientConnection

from bot.types.determinism import Clock, RngFactory
from bot.types.instruments import InstrumentSpec
from bot.types.market import BarEvent, DataOrigin, FeedState, QuoteEvent
from bot.venues.feed import LiveFeed, Reconnect, make_trade
from bot.venues.kraken_instruments import PUBLIC_URL
from bot.venues.kraken_rest import KrakenRest, backfill, hourly_bars
from bot.venues.messages import MalformedMessage, number, parse_time, rows, text


class KrakenMarketData(LiveFeed):
    rng_stream = "kraken.reconnect"
    ping_message = '{"method":"ping"}'

    def __init__(
        self, clock: Clock, rng: RngFactory, url: str = PUBLIC_URL, rest: KrakenRest | None = None
    ) -> None:
        super().__init__(clock, rng, url)
        self._rest = rest or KrakenRest()

    async def backfill(
        self, instrument: InstrumentSpec, start_ns: int, end_ns: int
    ) -> Sequence[BarEvent]:
        return await backfill(self._rest, self._clock, instrument, start_ns, end_ns)

    async def hourly_bars(self, instrument: InstrumentSpec) -> Sequence[BarEvent]:
        return await hourly_bars(self._rest, self._clock, instrument)

    async def close(self) -> None:
        await super().close()
        await self._rest.close()

    async def _subscribe(self, socket: ClientConnection) -> None:
        symbols = list(self._feeds)
        ticker = {
            "channel": "ticker",
            "symbol": symbols,
            "event_trigger": "bbo",
            "snapshot": True,
        }
        trade = {"channel": "trade", "symbol": symbols, "snapshot": True}
        for params in (ticker, trade):
            await socket.send(json.dumps({"method": "subscribe", "params": params}))

    def handle(self, message: dict[str, Any], arrived_ns: int) -> None:
        channel = message.get("channel")
        if channel == "ticker":
            self._on_ticker(message, arrived_ns)
        elif channel == "trade":
            self._on_trades(message, arrived_ns)
        elif channel == "status":
            for row in rows(message.get("data"), "status data"):
                self._system = text(row, "system")
            self._publish_states(arrived_ns)
        elif message.get("method") == "subscribe":
            self._on_subscribed(message, arrived_ns)
        elif channel != "heartbeat" and message.get("method") != "pong":
            self.unknown_messages += 1

    def _on_subscribed(self, message: dict[str, Any], arrived_ns: int) -> None:
        if message.get("success") is not True:
            raise Reconnect(FeedState.DISCONNECTED, f"subscription refused: {message.get('error')}")
        result = message.get("result")
        if not isinstance(result, dict):
            raise MalformedMessage("subscription result is missing")
        feed = self._feed(text(result, "symbol"))
        if result.get("channel") == "ticker":
            feed.ticker_ok = True
        elif result.get("channel") == "trade":
            feed.trades_ok = True
        self._publish_states(arrived_ns)

    def _on_ticker(self, message: dict[str, Any], arrived_ns: int) -> None:
        for row in rows(message.get("data"), "ticker data"):
            feed = self._feed(text(row, "symbol"))
            ts = parse_time(text(row, "timestamp"))
            if message.get("type") == "update":
                self._latencies.append((arrived_ns, arrived_ns - ts))
            bid, ask = number(row, "bid"), number(row, "ask")
            if not 0 < bid < ask:
                continue  # a one-sided or crossed book has no usable price
            self._tell_quote(
                QuoteEvent(
                    instrument_id=feed.instrument_id,
                    ts_event=ts,
                    ts_available=max(arrived_ns, ts),
                    origin=DataOrigin.LIVE,
                    bid_price=bid,
                    bid_quantity=number(row, "bid_qty"),
                    ask_price=ask,
                    ask_quantity=number(row, "ask_qty"),
                )
            )

    def _on_trades(self, message: dict[str, Any], arrived_ns: int) -> None:
        snapshot = message.get("type") == "snapshot"
        found = []
        for row in rows(message.get("data"), "trade data"):
            symbol = text(row, "symbol")
            feed = self._feed(symbol)
            trade_id = row.get("trade_id")
            if not isinstance(trade_id, int):
                raise MalformedMessage("trade_id is not an integer")
            ts = parse_time(text(row, "timestamp"))
            if not snapshot:
                self._latencies.append((arrived_ns, arrived_ns - ts))
            price, quantity = number(row, "price"), number(row, "qty")
            found.append(
                (symbol, trade_id, make_trade(feed, trade_id, ts, arrived_ns, price, quantity))
            )
        self._tell_trades(found, arrived_ns, snapshot=snapshot)
