"""Kraken public REST: one request per second, and longer waits when Kraken asks for them."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

import httpx

from bot.types.base import NS_PER_HOUR, NS_PER_MINUTE, NS_PER_SECOND
from bot.types.determinism import Clock
from bot.types.instruments import InstrumentSpec
from bot.types.market import BarEvent, BarStatus, DataOrigin
from bot.venues.messages import MalformedMessage, decode_message

REST_URL = "https://api.kraken.com/0/public"
SECONDS_BETWEEN = 1.0
BUSY_SECONDS = (5, 10, 20, 40, 60)
MAX_PAGES = 500
LOOK_BACK_NS = 10 * NS_PER_MINUTE  # finds the close before a range that starts without trades
SETTLED_NS = 5 * NS_PER_SECOND


class TooManyPages(RuntimeError):
    """Trying again cannot help. The operator must import a history file."""


class KrakenRest:
    def __init__(self, url: str = REST_URL) -> None:
        self._url = url
        self._lock = asyncio.Lock()
        self._next = 0.0
        self._client: httpx.AsyncClient | None = None

    async def get(self, path: str, **params: str) -> list[Any] | tuple[list[Any], str]:
        """The rows of the one pair in the reply, with `last` for the Trades path."""
        loop = asyncio.get_running_loop()
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=30)
        async with self._lock:
            for wait in (0, *BUSY_SECONDS):
                await asyncio.sleep(max(self._next - loop.time(), wait))
                self._next = loop.time() + SECONDS_BETWEEN
                try:
                    reply = await self._client.get(f"{self._url}/{path}", params=params)
                    reply.raise_for_status()
                except httpx.HTTPError as error:
                    raise ConnectionError(f"Kraken REST: {type(error).__name__}") from error
                message = decode_message(reply.content)
                errors = message.get("error")
                if not errors:
                    return _rows(message)
                if not any("Rate limit" in e or "Too many requests" in e for e in errors):
                    break
        raise ConnectionError(f"Kraken refused: {errors}")

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()


def _rows(message: dict[str, Any]) -> list[Any] | tuple[list[Any], str]:
    result = message.get("result")
    lists = [v for v in result.values() if isinstance(v, list)] if isinstance(result, dict) else []
    if len(lists) != 1:
        raise MalformedMessage("the reply does not hold exactly one pair")
    last = result.get("last") if isinstance(result, dict) else None
    return (lists[0], last) if isinstance(last, str) else lists[0]


async def hourly_bars(
    rest: KrakenRest, clock: Clock, instrument: InstrumentSpec
) -> tuple[BarEvent, ...]:
    """The latest 720 finished hours."""
    return await _candles(rest, clock, instrument, NS_PER_HOUR)


async def _candles(
    rest: KrakenRest, clock: Clock, instrument: InstrumentSpec, interval_ns: int
) -> tuple[BarEvent, ...]:
    minutes = str(interval_ns // NS_PER_MINUTE)
    rows = await rest.get("OHLC", pair=instrument.venue_symbol, interval=minutes)
    now = clock.now_ns()
    bars = []
    for row in rows[:-1]:  # the last candle is still open
        if not isinstance(row, list) or len(row) != 8:
            raise MalformedMessage("a candle does not have 8 fields")
        count = int(row[7])
        bars.append(
            BarEvent(
                instrument_id=instrument.instrument_id,
                ts_event=int(row[0]) * NS_PER_SECOND + interval_ns,
                ts_available=now,
                origin=DataOrigin.BACKFILL,
                interval_ns=interval_ns,
                status=BarStatus.TRADED if count else BarStatus.NO_TRADE,
                open=Decimal(row[1]),
                high=Decimal(row[2]),
                low=Decimal(row[3]),
                close=Decimal(row[4]),
                volume=Decimal(row[6]),
                trade_count=count,
            )
        )
    return tuple(bars)


Trade = tuple[int, int, Decimal, Decimal]  # trade_id, ts, price, quantity


async def backfill(
    rest: KrakenRest, clock: Clock, instrument: InstrumentSpec, start_ns: int, end_ns: int
) -> tuple[BarEvent, ...]:
    """Closed bars with start_ns < ts_event <= end_ns, or nothing if coverage is not proven."""
    trades: dict[int, Trade] = {}
    since = str(max(start_ns - LOOK_BACK_NS, 0))
    for _ in range(MAX_PAGES):
        reply = await rest.get("Trades", pair=instrument.venue_symbol, since=since, count="1000")
        if not isinstance(reply, tuple):
            raise MalformedMessage("the trades reply has no position")
        rows, since = reply
        page = [_trade(r) for r in rows]
        fresh = [t for t in page if t[0] not in trades]
        trades.update((t[0], t) for t in fresh)
        if any(t[1] > end_ns for t in page) or (
            not fresh and clock.now_ns() >= end_ns + SETTLED_NS
        ):
            ordered = [t for _, t in sorted(trades.items())]
            return build_bars(instrument.instrument_id, ordered, start_ns, end_ns, clock.now_ns())
        if not fresh:
            return ()
    raise TooManyPages(f"{instrument.instrument_id} needs more than {MAX_PAGES} pages of trades")


def _trade(row: Any) -> Trade:
    if not isinstance(row, list) or len(row) != 7:
        raise MalformedMessage("a trade does not have 7 fields")
    ts = Decimal(row[2]) * NS_PER_SECOND
    return int(row[6]), int(ts), Decimal(row[0]), Decimal(row[1])


def build_bars(
    instrument_id: str, trades: Sequence[Trade], start_ns: int, end_ns: int, now_ns: int
) -> tuple[BarEvent, ...]:
    """The rules of MinuteBarBuilder for a range in which every trade is known."""
    minutes: dict[int, list[Trade]] = {}
    for trade in trades:
        minutes.setdefault(-(-trade[1] // NS_PER_MINUTE) * NS_PER_MINUTE, []).append(trade)
    earlier = [t for t in trades if t[1] <= start_ns]
    previous = max(earlier, key=lambda t: (t[1], t[0]))[2] if earlier else None
    bars = []
    for close in range(start_ns + NS_PER_MINUTE, end_ns + 1, NS_PER_MINUTE):
        inside = sorted(minutes.get(close, ()), key=lambda t: (t[1], t[0]))
        if inside:
            prices = [t[2] for t in inside]
            opened, high, low, previous = prices[0], max(prices), min(prices), prices[-1]
        elif previous is None:
            continue  # nobody knows the price yet, so the minute stays MISSING
        else:
            opened = high = low = previous
        bars.append(
            BarEvent(
                instrument_id=instrument_id,
                ts_event=close,
                ts_available=now_ns,
                origin=DataOrigin.BACKFILL,
                interval_ns=NS_PER_MINUTE,
                status=BarStatus.TRADED if inside else BarStatus.NO_TRADE,
                open=opened,
                high=high,
                low=low,
                close=previous,
                volume=sum((t[3] for t in inside), Decimal(0)),
                trade_count=len(inside),
            )
        )
    return tuple(bars)
