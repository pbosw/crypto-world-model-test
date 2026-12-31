"""Binance.US: trading rules, live prices and recent history. No account or key is needed.

Most coins trade in USDT there. A USDT counts as one dollar, as in the lab. The stream tells every
change of a quote, but not its time, so the time is that of arrival."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable, Sequence
from decimal import Decimal
from typing import Any

import httpx
from websockets.asyncio.client import ClientConnection

from bot.types.base import NS_PER_HOUR, NS_PER_MINUTE, NS_PER_SECOND
from bot.types.determinism import Clock, RngFactory
from bot.types.instruments import (
    AssetClass,
    CalendarId,
    FeeSchedule,
    InstrumentSpec,
    InstrumentStatus,
)
from bot.types.market import BarEvent, BarStatus, DataOrigin, FeedState, QuoteEvent
from bot.venues.binance_history import get_bytes
from bot.venues.binance_us_history import API
from bot.venues.feed import LiveFeed, Reconnect, make_trade
from bot.venues.messages import MalformedMessage, decimal, text

VENUE = "BINANCEUS"
STREAM = "wss://stream.binance.us:9443/ws"
QUOTES = ("USDT", "USD", "USDC")  # the first of these in which a coin is traded now
QUOTE_EVERY_NS = 10 * NS_PER_SECOND  # for each coin, also if nothing changed
_LOOK_EVERY_NS = NS_PER_SECOND
_MOST = 1000  # candles in one answer
_TOGETHER = 100  # streams in one request
_NS_PER_MS = 10**6


def instrument_id_of(coin: str) -> str:
    return f"{coin}-USD.SPOT.{VENUE}"


def parse_rules(info: Any, fees: FeeSchedule, now_ns: int) -> dict[str, InstrumentSpec]:
    """Every coin with a pair in dollars, also those that are not traded now."""
    if not isinstance(info, dict) or not isinstance(info.get("symbols"), list):
        raise MalformedMessage("the trading rules have no symbols")
    pairs: dict[str, dict[str, dict[str, Any]]] = {}
    for row in info["symbols"]:
        if row["quoteAsset"] in QUOTES:
            pairs.setdefault(row["baseAsset"], {})[row["quoteAsset"]] = row
    found = {}
    for coin, by_quote in sorted(pairs.items()):
        rows = [by_quote[q] for q in QUOTES if q in by_quote]
        row = next((r for r in rows if r["status"] == "TRADING"), rows[0])
        rules = {f["filterType"]: f for f in row["filters"]}
        least = rules.get("MIN_NOTIONAL") or rules.get("NOTIONAL")
        if least is None or "PRICE_FILTER" not in rules or "LOT_SIZE" not in rules:
            continue
        trading = row["status"] == "TRADING"
        try:
            found[coin] = InstrumentSpec(
                instrument_id=instrument_id_of(coin),
                asset_class=AssetClass.SPOT,
                venue=VENUE,
                venue_symbol=row["symbol"],
                base_asset=coin,
                quote_asset="USD",
                price_increment=decimal(rules["PRICE_FILTER"], "tickSize").normalize(),
                quantity_increment=decimal(rules["LOT_SIZE"], "stepSize").normalize(),
                min_quantity=decimal(rules["LOT_SIZE"], "minQty").normalize(),
                min_notional=decimal(least, "minNotional").normalize(),
                fees=fees,
                calendar=CalendarId.CRYPTO_24_7,
                status=InstrumentStatus.ACTIVE if trading else InstrumentStatus.HALTED,
                valid_from=now_ns,
            )
        except MalformedMessage:
            raise
        except ValueError:
            continue  # a name or a rule that no order of ours can meet
    return found


class BinanceUsRest:
    def __init__(self, url: str = API, client: httpx.AsyncClient | None = None) -> None:
        self._url, self._client = url, client or httpx.AsyncClient(timeout=20)

    async def get(self, query: str) -> Any:
        try:
            return json.loads(await get_bytes(self._client, self._url + query))
        except json.JSONDecodeError as error:
            raise MalformedMessage(f"not JSON: {error}") from None

    async def close(self) -> None:
        await self._client.aclose()


async def fetch_rules(
    fees: FeeSchedule, now_ns: int, rest: BinanceUsRest | None = None
) -> dict[str, InstrumentSpec]:
    rest = rest or BinanceUsRest()
    try:
        return parse_rules(await rest.get("exchangeInfo"), fees, now_ns)
    finally:
        await rest.close()


def parse_bars(rows: Any, spec: InstrumentSpec, interval_ns: int, now_ns: int) -> list[BarEvent]:
    """The candles that are finished."""
    if not isinstance(rows, list):
        raise MalformedMessage("the candles are not a list")
    bars = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 12:
            raise MalformedMessage("a candle does not have 12 fields")
        end = int(row[0]) * _NS_PER_MS + interval_ns
        if end > now_ns:
            continue
        first, high, low, close, volume = (Decimal(c) for c in row[1:6])
        traded = bool(row[8]) and volume > 0
        if not traded:
            first = high = low = close
        bars.append(
            BarEvent(
                instrument_id=spec.instrument_id,
                ts_event=end,
                ts_available=now_ns,
                origin=DataOrigin.BACKFILL,
                interval_ns=interval_ns,
                status=BarStatus.TRADED if traded else BarStatus.NO_TRADE,
                open=first,
                high=high,
                low=low,
                close=close,
                volume=volume if traded else Decimal(0),
                trade_count=int(row[8]) if traded else 0,
            )
        )
    return bars


class BinanceUsMarketData(LiveFeed):
    rng_stream = "binance-us.reconnect"
    ping_message = '{"method":"LIST_SUBSCRIPTIONS","id":1000}'  # so that a quiet market answers

    def __init__(
        self,
        clock: Clock,
        rng: RngFactory,
        url: str = STREAM,
        rest: BinanceUsRest | None = None,
    ) -> None:
        super().__init__(clock, rng, url)
        self._rest = rest or BinanceUsRest()
        self._waiting: set[int] = set()  # requests without an answer
        self._book: dict[str, dict[str, Any]] = {}  # the newest quote of each pair
        self._told: dict[str, int] = {}  # when it was passed on
        self._looked = 0

    async def close(self) -> None:
        await super().close()
        await self._rest.close()

    # History

    async def _candles(self, spec: InstrumentSpec, interval: str, more: str) -> Any:
        query = f"klines?symbol={spec.venue_symbol}&interval={interval}&limit={_MOST}{more}"
        return await self._rest.get(query)

    async def backfill(
        self, instrument: InstrumentSpec, start_ns: int, end_ns: int
    ) -> Sequence[BarEvent]:
        bars: list[BarEvent] = []
        for start in range(start_ns, end_ns, _MOST * NS_PER_MINUTE):
            end = min(start + _MOST * NS_PER_MINUTE, end_ns)
            more = f"&startTime={start // _NS_PER_MS}&endTime={end // _NS_PER_MS - 1}"
            rows = await self._candles(instrument, "1m", more)
            bars += parse_bars(rows, instrument, NS_PER_MINUTE, self._clock.now_ns())
        if len(bars) * NS_PER_MINUTE != end_ns - start_ns:
            raise ConnectionError(f"{instrument.instrument_id}: candles are not complete yet")
        return bars

    async def hourly_bars(self, instrument: InstrumentSpec) -> Sequence[BarEvent]:
        rows = await self._candles(instrument, "1h", "")
        return parse_bars(rows, instrument, NS_PER_HOUR, self._clock.now_ns())

    # Messages

    def _begin_session(self) -> None:
        super()._begin_session()
        self._system = "online"
        self._waiting = set()
        self._book, self._told = {}, {}

    async def _subscribe(self, socket: ClientConnection) -> None:
        streams = [f"{s.lower()}@{kind}" for s in self._feeds for kind in ("bookTicker", "trade")]
        parts = [streams[n : n + _TOGETHER] for n in range(0, len(streams), _TOGETHER)]
        self._waiting = set(range(1, len(parts) + 1))
        for number, part in enumerate(parts, start=1):
            await socket.send(json.dumps({"method": "SUBSCRIBE", "params": part, "id": number}))
            await asyncio.sleep(0.3)  # five requests a second are allowed
        # A quiet pair sends nothing until its quote changes, so ask once for all of them.
        self._take_quotes(await self._rest.get("ticker/bookTicker"))

    def _take_quotes(self, found: Any) -> None:
        if not isinstance(found, list):
            raise MalformedMessage("the quotes are not a list")
        names = {"b": "bidPrice", "B": "bidQty", "a": "askPrice", "A": "askQty"}
        for row in found:
            if row.get("symbol") in self._feeds:
                self._book.setdefault(row["symbol"], {k: row[v] for k, v in names.items()})

    def handle(self, message: dict[str, Any], arrived_ns: int) -> None:
        if "error" in message or "code" in message:
            raise Reconnect(FeedState.DISCONNECTED, f"subscription refused: {message}")
        if "id" in message:
            self._on_answer(message["id"], arrived_ns)
        elif message.get("e") == "trade":
            self._on_trade(message, arrived_ns)
        elif "b" in message and "a" in message and "e" not in message:
            self._feed(message.get("s"))  # an unexpected one is refused
            self._book[text(message, "s")] = message
        else:
            self.unknown_messages += 1
        if arrived_ns - self._looked >= _LOOK_EVERY_NS:
            self._looked = arrived_ns
            self._pass_on(arrived_ns)

    def _on_answer(self, number: Any, arrived_ns: int) -> None:
        self._waiting.discard(number)
        if not self._waiting:
            for feed in self._feeds.values():
                feed.ticker_ok = feed.trades_ok = feed.snapshot_seen = True
            self._publish_states(arrived_ns)

    def _on_trade(self, message: dict[str, Any], arrived_ns: int) -> None:
        feed = self._feed(message.get("s"))
        number, ms = message.get("t"), message.get("T")
        if not isinstance(number, int) or not isinstance(ms, int):
            raise MalformedMessage("a trade has no number or no time")
        ts = ms * _NS_PER_MS
        self._latencies.append((arrived_ns, arrived_ns - ts))
        if feed.last_trade_id is not None and number <= feed.last_trade_id:
            return
        feed.last_trade_id = number
        price, quantity = decimal(message, "p"), decimal(message, "q")
        self._tell_trade(make_trade(feed, number, ts, arrived_ns, price, quantity))

    def _pass_on(self, now_ns: int) -> None:
        """A quote that did not change is still the quote of now, as long as messages arrive."""
        for symbol, row in self._book.items():
            if now_ns - self._told.get(symbol, 0) < QUOTE_EVERY_NS:
                continue
            bid, ask = decimal(row, "b"), decimal(row, "a")
            if not 0 < bid < ask:
                continue  # nobody buys or nobody sells
            self._told[symbol] = now_ns
            self._tell_quote(
                QuoteEvent(
                    instrument_id=self._feeds[symbol].instrument_id,
                    ts_event=now_ns,
                    ts_available=now_ns,
                    origin=DataOrigin.LIVE,
                    bid_price=bid,
                    bid_quantity=decimal(row, "B"),
                    ask_price=ask,
                    ask_quantity=decimal(row, "A"),
                )
            )


def tradable(specs: Iterable[InstrumentSpec]) -> list[InstrumentSpec]:
    return [s for s in specs if s.status is InstrumentStatus.ACTIVE]
