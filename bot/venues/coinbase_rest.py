"""Coinbase public REST: contract terms and candles. Replies can come from a cache."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from decimal import Decimal
from itertools import pairwise
from typing import Any

import httpx

from bot.types.base import NS_PER_DAY, NS_PER_HOUR, NS_PER_MINUTE, NS_PER_SECOND
from bot.types.determinism import Clock
from bot.types.instruments import InstrumentSpec
from bot.types.market import BarEvent, BarStatus, DataOrigin
from bot.venues.messages import decimal, decode_message, rows, text

REST_URL = "https://api.coinbase.com/api/v3/brokerage/market/products"
SECONDS_BETWEEN = 0.2
BUSY_SECONDS = (1, 2, 5, 10, 20)
PAGE = 350
SETTLED_NS = 30 * NS_PER_SECOND  # a candle can still change just after its end
MAX_CLOSED_NS = 12 * NS_PER_HOUR  # the longest closure since July 2025 was 11 hours
GRANULARITY = {NS_PER_MINUTE: "ONE_MINUTE", NS_PER_HOUR: "ONE_HOUR", NS_PER_DAY: "ONE_DAY"}

Candle = tuple[Decimal, Decimal, Decimal, Decimal, Decimal]  # open, high, low, close, volume


class CoinbaseRest:
    def __init__(self, url: str = REST_URL) -> None:
        self._url = url
        self._lock = asyncio.Lock()
        self._next = 0.0
        self._client: httpx.AsyncClient | None = None

    async def _get(self, path: str, **params: str) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=30, headers={"Cache-Control": "no-cache"})
        async with self._lock:
            for wait in (0, *BUSY_SECONDS):
                await asyncio.sleep(max(self._next - loop.time(), wait))
                self._next = loop.time() + SECONDS_BETWEEN
                try:
                    reply = await self._client.get(f"{self._url}/{path}", params=params)
                    if reply.status_code == httpx.codes.TOO_MANY_REQUESTS:
                        continue
                    reply.raise_for_status()
                except httpx.HTTPError as error:
                    raise ConnectionError(f"Coinbase REST: {type(error).__name__}") from error
                return decode_message(reply.content)
        raise ConnectionError("Coinbase REST: too many requests")

    async def product(self, product_id: str) -> dict[str, Any]:
        return await self._get(product_id)

    async def candles(
        self, product_id: str, interval_ns: int, start_ns: int, end_ns: int
    ) -> dict[int, Candle]:
        """Keyed by close time, for start_ns < close <= end_ns. Quiet intervals are absent."""
        found: dict[int, Candle] = {}
        low = start_ns
        while low < end_ns:
            high = min(low + (PAGE - 1) * interval_ns, end_ns)
            message = await self._get(
                f"{product_id}/candles",
                start=str(low // NS_PER_SECOND),
                end=str(high // NS_PER_SECOND),
                granularity=GRANULARITY[interval_ns],
                limit=str(PAGE),
            )
            found.update(parse_candles(message, interval_ns))
            low = high
        return {t: c for t, c in found.items() if start_ns < t <= end_ns}

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()


def parse_candles(message: dict[str, Any], interval_ns: int) -> dict[int, Candle]:
    return {
        int(text(row, "start")) * NS_PER_SECOND + interval_ns: (
            decimal(row, "open"),
            decimal(row, "high"),
            decimal(row, "low"),
            decimal(row, "close"),
            decimal(row, "volume"),
        )
        for row in rows(message.get("candles"), "candles")
    }


async def fetch_bars(
    rest: CoinbaseRest,
    clock: Clock,
    instrument: InstrumentSpec,
    interval_ns: int,
    start_ns: int,
    end_ns: int,
) -> tuple[BarEvent, ...]:
    """Finished bars with start_ns < ts_event <= end_ns, without those that are not proven."""
    now = clock.now_ns()
    last = min(end_ns, (now - SETTLED_NS) // interval_ns * interval_ns)
    # A little more on both sides shows whether trading went on around a silent interval.
    before = min(PAGE - 1, MAX_CLOSED_NS // interval_ns)
    settled = (now - SETTLED_NS) // interval_ns * interval_ns
    after = min(end_ns + MAX_CLOSED_NS, settled)
    candles = await rest.candles(
        instrument.venue_symbol, interval_ns, max(start_ns - before * interval_ns, 0), after
    )
    return bars_from_candles(
        instrument.instrument_id, candles, interval_ns, start_ns, last, clock.now_ns()
    )


def bars_from_candles(
    instrument_id: str,
    candles: Mapping[int, Candle],
    interval_ns: int,
    start_ns: int,
    end_ns: int,
    now_ns: int,
) -> tuple[BarEvent, ...]:
    """An interval without a candle had no trade if Coinbase has candles on both sides of it, not
    more than 12 hours apart. Anything else stays unknown and is left out."""
    closes: Sequence[int] = sorted(candles)
    quiet = {
        ts: candles[a][3]
        for a, b in pairwise(closes)
        if b - a <= MAX_CLOSED_NS + interval_ns
        for ts in range(a + interval_ns, b, interval_ns)
    }
    bars = []
    for ts in range(start_ns // interval_ns * interval_ns + interval_ns, end_ns + 1, interval_ns):
        candle = candles.get(ts)
        if candle is None:
            if ts not in quiet:
                continue
            candle = (quiet[ts], quiet[ts], quiet[ts], quiet[ts], Decimal(0))
        opened, high, low, close, volume = candle
        bars.append(
            BarEvent(
                instrument_id=instrument_id,
                ts_event=ts,
                ts_available=now_ns,
                origin=DataOrigin.BACKFILL,
                interval_ns=interval_ns,
                status=BarStatus.TRADED if ts in candles else BarStatus.NO_TRADE,
                open=opened,
                high=high,
                low=low,
                close=close,
                volume=volume,
                trade_count=1 if ts in candles else 0,  # at least one; the number is not given
            )
        )
    return tuple(bars)
