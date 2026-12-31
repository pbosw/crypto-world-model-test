"""Daily candles of Binance.US, also of the pairs that ended. No account or key is needed."""

from __future__ import annotations

import json
from typing import Any, NamedTuple

import httpx

from bot.venues.binance_history import get_bytes
from bot.venues.messages import HistoryError

API = "https://api.binance.us/api/v3/"
_MOST = 1000  # candles in one answer
_BEFORE_IT_BEGAN_MS = 1_546_300_800_000  # 2019-01-01


class Pair(NamedTuple):
    symbol: str
    base: str
    quote: str


async def _ask(client: httpx.AsyncClient, query: str) -> Any:
    return json.loads(await get_bytes(client, API + query))


async def list_pairs(client: httpx.AsyncClient) -> list[Pair]:
    found = (await _ask(client, "exchangeInfo"))["symbols"]
    return sorted(Pair(s["symbol"], s["baseAsset"], s["quoteAsset"]) for s in found)


async def fetch_days(client: httpx.AsyncClient, symbol: str, now_ms: int) -> str:
    """The days that are over, as lines like those in the files of Binance (parse_candles)."""
    lines, start = [], _BEFORE_IT_BEGAN_MS
    while True:
        query = f"klines?symbol={symbol}&interval=1d&startTime={start}&limit={_MOST}"
        rows = await _ask(client, query)
        for row in rows:
            if len(row) != 12:
                raise HistoryError(f"{symbol}: unexpected candle {row}")
            if row[6] < now_ms:
                lines.append(",".join(str(cell) for cell in row) + "\n")
        if len(rows) < _MOST:
            return "".join(lines)
        start = rows[-1][0] + 1
