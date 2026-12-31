"""What the live prices of every exchange share: the connection, its health, and the queue.

An exchange adds how to subscribe, how to read its messages, and where its history is."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, ClassVar

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException

from bot.types.base import NS_PER_SECOND
from bot.types.determinism import Clock, RngFactory
from bot.types.instruments import InstrumentSpec
from bot.types.market import (
    AnyMarketEvent,
    BarEvent,
    DataOrigin,
    FeedState,
    FeedStatusEvent,
    QuoteEvent,
    TradeEvent,
)
from bot.venues.messages import MAX_MESSAGE_BYTES, MalformedMessage, decode_message

QUEUE_LIMIT = 10_000
SILENCE_SECONDS = 10.0
PING_SECONDS = 30.0
RETRY_SECONDS = (5, 10, 20, 40, 60)
RESET_AFTER_SECONDS = 300.0
LATENCY_WINDOW_NS = 60 * NS_PER_SECOND


class Reconnect(Exception):
    """Leave this connection and open a new one."""

    def __init__(self, state: FeedState, detail: str) -> None:
        super().__init__(detail)
        self.state, self.detail = state, detail


class EventQueue:
    """Bounded. Under pressure it gives up the oldest quote, never a trade."""

    def __init__(self, limit: int = QUEUE_LIMIT) -> None:
        self._limit = limit
        self._items: deque[AnyMarketEvent] = deque()
        self._ready = asyncio.Event()

    def __len__(self) -> int:
        return len(self._items)

    def put(self, event: AnyMarketEvent, *, force: bool = False) -> bool:
        if len(self._items) >= self._limit and not force:
            index = next((i for i, e in enumerate(self._items) if isinstance(e, QuoteEvent)), None)
            if index is None:
                return False
            del self._items[index]
        self._items.append(event)
        self._ready.set()
        return True

    async def get(self) -> AnyMarketEvent:
        while not self._items:
            self._ready.clear()
            await self._ready.wait()
        return self._items.popleft()


@dataclass
class Subscription:
    """One instrument in the feed."""

    instrument_id: str
    ticker_ok: bool = False
    trades_ok: bool = False
    snapshot_seen: bool = False
    covered: bool = False  # the trade snapshot reached back to the last trade we had
    last_trade_id: int | None = None
    state: FeedState | None = None
    outage_since_ns: int | None = None


class LiveFeed(ABC):
    """Implements MarketDataSource."""

    rng_stream: ClassVar[str]  # its name decides the waiting times, so never change one
    ping_message: ClassVar[str | None] = None

    def __init__(self, clock: Clock, rng: RngFactory, url: str) -> None:
        self._clock = clock
        self._rng = rng.stream(self.rng_stream)
        self._url = url
        self._feeds: dict[str, Subscription] = {}
        self._queue = EventQueue()
        self._latencies: deque[tuple[int, int]] = deque()
        self._task: asyncio.Task[None] | None = None
        self._system: str | None = None
        self._last_message_ns = 0
        self._healthy_since: float | None = None
        self.unknown_messages = 0
        self.reconnects = 0
        self.quote_counts: dict[str, int] = {}
        self.trade_counts: dict[str, int] = {}

    # What each exchange does in its own way

    @abstractmethod
    async def _subscribe(self, socket: ClientConnection) -> None: ...

    @abstractmethod
    def handle(self, message: dict[str, Any], arrived_ns: int) -> None: ...

    @abstractmethod
    async def backfill(
        self, instrument: InstrumentSpec, start_ns: int, end_ns: int
    ) -> Sequence[BarEvent]: ...

    @abstractmethod
    async def hourly_bars(self, instrument: InstrumentSpec) -> Sequence[BarEvent]: ...

    # What the bot uses

    async def connect(self, instruments: Sequence[InstrumentSpec]) -> None:
        self._feeds = {s.venue_symbol: Subscription(s.instrument_id) for s in instruments}
        self._last_message_ns = self._clock.now_ns()
        self._task = asyncio.create_task(self._run(), name="market-feed")

    async def events(self) -> AsyncIterator[AnyMarketEvent]:
        while True:
            getter = asyncio.create_task(self._queue.get())
            assert self._task is not None
            try:
                await asyncio.wait({getter, self._task}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                if not getter.done():
                    getter.cancel()
            if not getter.done() or getter.cancelled():
                await self._task  # raises if the connection loop failed
                return
            yield getter.result()

    def min_latency_ns(self) -> int | None:
        oldest = self._clock.now_ns() - LATENCY_WINDOW_NS
        while self._latencies and self._latencies[0][0] < oldest:
            self._latencies.popleft()
        return min((raw for _, raw in self._latencies), default=None)

    def queue_length(self) -> int:
        return len(self._queue)

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    # Connection loop

    async def _run(self) -> None:
        attempt = 0
        while True:
            self._healthy_since = None
            try:
                async with connect(
                    self._url, open_timeout=10, ping_interval=None, max_size=MAX_MESSAGE_BYTES
                ) as socket:
                    await self._session(socket)
            except Reconnect as reason:
                self._mark_all(reason.state, reason.detail)
            except (OSError, WebSocketException, MalformedMessage) as error:
                self._mark_all(FeedState.DISCONNECTED, f"{type(error).__name__}: {error}")
            since = self._healthy_since
            if since is not None and asyncio.get_running_loop().time() - since >= (
                RESET_AFTER_SECONDS
            ):
                attempt = 0
            delay = RETRY_SECONDS[min(attempt, len(RETRY_SECONDS) - 1)]
            attempt += 1
            self.reconnects += 1
            await asyncio.sleep(delay * (1 + self._rng.uniform(0, 0.2)))

    def _begin_session(self) -> None:
        self._system = None
        for feed in self._feeds.values():
            feed.ticker_ok = feed.trades_ok = feed.snapshot_seen = feed.covered = False

    async def _session(self, socket: ClientConnection) -> None:
        self._begin_session()
        await self._subscribe(socket)
        loop = asyncio.get_running_loop()
        heard = next_ping = loop.time()
        while True:
            now = loop.time()
            if now >= next_ping:
                if self.ping_message is not None:
                    await socket.send(self.ping_message)
                next_ping = now + PING_SECONDS
            if now >= heard + SILENCE_SECONDS:
                raise Reconnect(FeedState.STALE, "no message for 10 seconds")
            try:
                async with asyncio.timeout_at(min(next_ping, heard + SILENCE_SECONDS)):
                    raw = await socket.recv()
            except TimeoutError:
                continue
            heard = loop.time()
            self._last_message_ns = arrived = self._clock.now_ns()
            self.handle(decode_message(raw), arrived)

    # Quotes and trades

    def _feed(self, symbol: Any) -> Subscription:
        feed = self._feeds.get(symbol) if isinstance(symbol, str) else None
        if feed is None:
            raise MalformedMessage(f"unexpected symbol {symbol}")
        return feed

    def _tell_quote(self, quote: QuoteEvent) -> None:
        name = quote.instrument_id
        self.quote_counts[name] = self.quote_counts.get(name, 0) + 1
        self._emit(quote)

    def _tell_trade(self, trade: TradeEvent) -> None:
        name = trade.instrument_id
        self.trade_counts[name] = self.trade_counts.get(name, 0) + 1
        self._emit(trade)

    def _tell_trades(
        self, found: Sequence[tuple[str, int, TradeEvent]], arrived_ns: int, *, snapshot: bool
    ) -> None:
        """Symbol, number and trade. A snapshot also fills the gap of an outage, if it reaches back
        to the last trade we had."""
        by_symbol: dict[str, list[tuple[int, TradeEvent]]] = {}
        for symbol, trade_id, trade in found:
            by_symbol.setdefault(symbol, []).append((trade_id, trade))
        for symbol, trades in by_symbol.items():
            feed = self._feeds[symbol]
            trades.sort(key=lambda t: t[0])
            last = feed.last_trade_id
            if snapshot:
                feed.snapshot_seen = True
                feed.covered = last is not None and trades[0][0] <= last
            usable = feed.covered or not snapshot
            if snapshot:
                self._publish_states(arrived_ns)  # before the trades that fill the gap
            for trade_id, trade in trades:
                if usable and (last is None or trade_id > last):
                    self._tell_trade(trade)
            feed.last_trade_id = max(trades[-1][0], last or 0)

    def _emit(self, event: AnyMarketEvent) -> None:
        if not self._queue.put(event):
            raise Reconnect(FeedState.STALE, "the event queue is full")

    # Health

    def _publish_states(self, now_ns: int) -> None:
        for feed in self._feeds.values():
            if self._system is not None and self._system != "online":
                self._set_state(feed, FeedState.MAINTENANCE, now_ns, now_ns, self._system)
            elif (
                self._system == "online"
                and feed.ticker_ok
                and feed.trades_ok
                and feed.snapshot_seen
            ):
                # Dating the recovery to the start of the outage tells the bar builder that
                # the snapshot returned every trade we missed.
                since = feed.outage_since_ns
                start = since if feed.covered and since is not None else now_ns
                self._set_state(feed, FeedState.HEALTHY, start, now_ns, "online")
                if self._healthy_since is None:
                    self._healthy_since = asyncio.get_running_loop().time()

    def _mark_all(self, state: FeedState, detail: str) -> None:
        now = self._clock.now_ns()
        for feed in self._feeds.values():
            self._set_state(feed, state, min(self._last_message_ns, now), now, detail)

    def _set_state(
        self, feed: Subscription, state: FeedState, ts_event: int, now_ns: int, detail: str
    ) -> None:
        if feed.state is state:
            return
        if state is FeedState.HEALTHY:
            feed.outage_since_ns = None
        elif feed.state is FeedState.HEALTHY:
            feed.outage_since_ns = ts_event
        feed.state = state
        event = FeedStatusEvent(
            instrument_id=feed.instrument_id,
            ts_event=ts_event,
            ts_available=max(now_ns, ts_event),
            origin=DataOrigin.LIVE,
            state=state,
            detail=detail,
        )
        self._queue.put(event, force=True)


def make_trade(
    feed: Subscription, trade_id: int, ts: int, arrived_ns: int, price: Decimal, quantity: Decimal
) -> TradeEvent:
    try:
        return TradeEvent(
            instrument_id=feed.instrument_id,
            ts_event=ts,
            ts_available=max(arrived_ns, ts),
            origin=DataOrigin.LIVE,
            venue_trade_id=str(trade_id),
            price=price,
            quantity=quantity,
        )
    except ValueError as error:
        raise MalformedMessage(f"trade: {error}") from None
