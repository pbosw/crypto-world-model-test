"""Coinbase public WebSocket and polling: quotes, trades, funding and trading hours of US perps.
No account is needed."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any

from websockets.asyncio.client import ClientConnection

from bot.types.base import NS_PER_HOUR, NS_PER_MINUTE
from bot.types.determinism import Clock, RngFactory
from bot.types.instruments import InstrumentSpec, InstrumentStatus
from bot.types.market import BarEvent, DataOrigin, FeedState, FundingEvent, QuoteEvent
from bot.venues.coinbase_instruments import Product, parse_product
from bot.venues.coinbase_rest import CoinbaseRest, fetch_bars
from bot.venues.feed import LiveFeed, Reconnect, make_trade
from bot.venues.messages import MalformedMessage, decimal, parse_time, rows, text

PUBLIC_URL = "wss://advanced-trade-ws.coinbase.com"
CHANNELS = ("heartbeats", "ticker", "market_trades")
POLL_SECONDS = 60.0
HISTORY_DAYS = 40
MARK_LOOK_BACK_NS = 10 * NS_PER_MINUTE


class CoinbaseMarketData(LiveFeed):
    rng_stream = "coinbase.reconnect"

    def __init__(
        self,
        clock: Clock,
        rng: RngFactory,
        url: str = PUBLIC_URL,
        rest: CoinbaseRest | None = None,
    ) -> None:
        super().__init__(clock, rng, url)
        self._rest = rest or CoinbaseRest()
        self._specs: dict[str, InstrumentSpec] = {}
        self._products: dict[str, Product] = {}
        self._sequence = -1
        self._funded: dict[str, int] = {}
        self._poller: asyncio.Task[None] | None = None
        self._notes: list[tuple[str, str]] = []
        self._noted: set[tuple[str, str]] = set()

    async def connect(self, instruments: Sequence[InstrumentSpec]) -> None:
        self._specs = {s.venue_symbol: s for s in instruments}
        await super().connect(instruments)
        self._poller = asyncio.create_task(self._poll(), name="coinbase-poll")

    async def close(self) -> None:
        if self._poller is not None:
            self._poller.cancel()
            await asyncio.gather(self._poller, return_exceptions=True)
        await super().close()
        await self._rest.close()

    def take_notes(self) -> tuple[tuple[str, str], ...]:
        """Problems for the operator since the last call: instrument and text."""
        notes, self._notes = tuple(self._notes), []
        return notes

    # History

    async def backfill(
        self, instrument: InstrumentSpec, start_ns: int, end_ns: int
    ) -> Sequence[BarEvent]:
        bars = await fetch_bars(
            self._rest, self._clock, instrument, NS_PER_MINUTE, start_ns, end_ns
        )
        if len(bars) * NS_PER_MINUTE != end_ns - start_ns:
            raise ConnectionError(f"{instrument.instrument_id}: candles are not complete yet")
        return bars

    async def hourly_bars(self, instrument: InstrumentSpec) -> Sequence[BarEvent]:
        return await self._latest(instrument, NS_PER_HOUR, HISTORY_DAYS * 24)

    async def _latest(
        self, instrument: InstrumentSpec, interval_ns: int, count: int
    ) -> Sequence[BarEvent]:
        end = self._clock.now_ns() // interval_ns * interval_ns
        start = end - count * interval_ns
        return await fetch_bars(self._rest, self._clock, instrument, interval_ns, start, end)

    # Terms, trading hours and funding

    async def _poll(self) -> None:
        while True:
            for symbol, spec in self._specs.items():
                name = spec.instrument_id
                try:
                    product = parse_product(await self._rest.product(symbol), name)
                    self._check_terms(spec, product)
                    self._products[symbol] = product
                    await self._fund(spec, product)
                except OSError:
                    continue  # the next minute tries again; the kernel reports a missing hour
                except ValueError as error:
                    self._note(name, str(error))
            await asyncio.sleep(POLL_SECONDS)

    def _check_terms(self, spec: InstrumentSpec, product: Product) -> None:
        assert spec.perp is not None
        if product.margin_rate > spec.perp.initial_margin_rate:
            detail = f"margin rose to {product.margin_rate}; it counts from the next start"
            self._note(spec.instrument_id, detail)
        if product.price_increment != spec.price_increment:
            self._note(spec.instrument_id, f"the price step is now {product.price_increment}")
        if product.status is not InstrumentStatus.ACTIVE:
            self._note(spec.instrument_id, "Coinbase does not accept orders now")

    def _note(self, instrument_id: str, detail: str) -> None:
        note = instrument_id, detail
        if note not in self._noted:
            self._noted.add(note)
            self._notes.append(note)

    async def _fund(self, spec: InstrumentSpec, product: Product) -> None:
        """Coinbase publishes only the newest rate without a key, so a lost hour stays lost."""
        hour = product.funding_ns
        if hour <= self._funded.get(spec.instrument_id, 0) or hour > self._clock.now_ns():
            return
        # The reply has no mark price. The last trade before the hour stands in for it.
        candles = await self._rest.candles(
            spec.venue_symbol, NS_PER_MINUTE, hour - MARK_LOOK_BACK_NS, hour
        )
        if not candles:
            self._note(spec.instrument_id, f"no price for the funding of {hour}")
            return
        self._funded[spec.instrument_id] = hour
        event = FundingEvent(
            instrument_id=spec.instrument_id,
            ts_event=hour,
            ts_available=max(self._clock.now_ns(), hour),
            origin=DataOrigin.LIVE,
            rate=product.funding_rate,
            mark_price=candles[max(candles)][3],
        )
        self._queue.put(event, force=True)

    # Messages

    def _begin_session(self) -> None:
        super()._begin_session()
        self._sequence = -1

    async def _subscribe(self, socket: ClientConnection) -> None:
        for channel in CHANNELS:
            message = {"type": "subscribe", "channel": channel, "product_ids": list(self._feeds)}
            await socket.send(json.dumps(message))

    def handle(self, message: dict[str, Any], arrived_ns: int) -> None:
        if message.get("type") == "error":
            raise Reconnect(FeedState.DISCONNECTED, f"Coinbase refused: {message.get('message')}")
        number = message.get("sequence_num")
        if number != self._sequence + 1:
            raise Reconnect(FeedState.DISCONNECTED, "a message was lost")
        self._sequence = number
        self._check_hours(arrived_ns)
        channel, sent = message.get("channel"), parse_time(text(message, "timestamp"))
        events = rows(message.get("events"), "events")
        if channel == "ticker":
            for event in events:
                if event.get("type") == "update":
                    self._latencies.append((arrived_ns, arrived_ns - sent))
                for row in rows(event.get("tickers"), "tickers"):
                    self._on_quote(row, sent, arrived_ns)
        elif channel == "market_trades":
            for event in events:
                self._on_trades(event, arrived_ns)
        elif channel == "subscriptions":
            for event in events:
                self._on_subscriptions(event.get("subscriptions"), arrived_ns)
        elif channel != "heartbeats":
            self.unknown_messages += 1

    def _on_subscriptions(self, active: Any, arrived_ns: int) -> None:
        if not isinstance(active, dict):
            raise MalformedMessage("subscriptions is not an object")
        for symbol, feed in self._feeds.items():
            feed.ticker_ok |= symbol in active.get("ticker", ())
            feed.trades_ok |= symbol in active.get("market_trades", ())
        self._publish_states(arrived_ns)

    def _check_hours(self, now_ns: int) -> None:
        """Every message, at least one a second, so that a closed hour starts on time."""
        if len(self._products) < len(self._feeds):
            return  # the trading hours are not known yet, so the feed is not healthy yet
        is_open = all(
            p.session_open and now_ns < p.session_close_ns for p in self._products.values()
        )
        state = "online" if is_open else "the session is closed"
        if state != self._system:
            self._system = state
            self._publish_states(now_ns)

    def _on_quote(self, row: dict[str, Any], sent: int, arrived_ns: int) -> None:
        feed = self._feed(text(row, "product_id"))
        if self._system != "online" or not row.get("best_bid") or not row.get("best_ask"):
            return  # closed, or one side of the book is empty
        bid, ask = decimal(row, "best_bid"), decimal(row, "best_ask")
        if not 0 < bid < ask:
            return
        self._tell_quote(
            QuoteEvent(
                instrument_id=feed.instrument_id,
                ts_event=sent,
                ts_available=max(arrived_ns, sent),
                origin=DataOrigin.LIVE,
                bid_price=bid,
                bid_quantity=decimal(row, "best_bid_quantity"),
                ask_price=ask,
                ask_quantity=decimal(row, "best_ask_quantity"),
            )
        )

    def _on_trades(self, event: dict[str, Any], arrived_ns: int) -> None:
        snapshot = event.get("type") == "snapshot"
        found = []
        for row in rows(event.get("trades"), "trades"):
            symbol, number = text(row, "product_id"), text(row, "trade_id")
            feed = self._feed(symbol)
            if not number.isdecimal():
                raise MalformedMessage("trade_id is not a number")
            ts, trade_id = parse_time(text(row, "time")), int(number)
            if not snapshot:
                self._latencies.append((arrived_ns, arrived_ns - ts))
            price, quantity = decimal(row, "price"), decimal(row, "size")
            found.append(
                (symbol, trade_id, make_trade(feed, trade_id, ts, arrived_ns, price, quantity))
            )
        self._tell_trades(found, arrived_ns, snapshot=snapshot)
