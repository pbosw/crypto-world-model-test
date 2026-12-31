"""Daily candles of data.binance.vision. No account or key is needed.

The data is CC BY-NC-SA 4.0, with extra terms (version of December 21, 2026): non-commercial
research and trading with your own money are allowed, hosting the files for others is not. Credit
Binance Vision when you publish results. Nothing is ever traded at Binance."""

from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from collections.abc import Iterator
from decimal import Decimal
from urllib.parse import quote
from xml.etree import ElementTree

import httpx

from bot.types.base import Frozen
from bot.venues.messages import HistoryError

FILES = "https://data.binance.vision/"
LISTING = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FOLDER = "data/spot/monthly/klines/"
DAYS = "data/spot/daily/klines/"
_S3 = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_MONTH = re.compile(r"-1d-(\d{4}-\d\d)\.zip$")
_DATE = re.compile(r"-1d-(\d{4}-\d\d-\d\d)\.zip$")
_DAY_MS = 86_400_000
_TRIES = 4


class Candle(Frozen, frozen=True, kw_only=True):
    day: int  # days since 1970
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    trades: int


async def get_bytes(client: httpx.AsyncClient, url: str) -> bytes:
    for attempt in range(_TRIES):
        try:
            reply = await client.get(url)
            reply.raise_for_status()
            return reply.content
        except httpx.HTTPError as error:
            if attempt == _TRIES - 1:
                raise ConnectionError(f"{url}: {type(error).__name__}") from error
    raise AssertionError


async def _pages(
    client: httpx.AsyncClient, query: str, marker: str = ""
) -> list[ElementTree.Element]:
    found = []
    while True:
        url = f"{LISTING}?{query}&marker={quote(marker)}"
        page = ElementTree.fromstring(await get_bytes(client, url))
        found.append(page)
        if page.findtext(f"{_S3}IsTruncated") != "true":
            return found
        keys = [k.text or "" for k in page.iter(f"{_S3}Key")]
        marker = page.findtext(f"{_S3}NextMarker") or keys[-1]


async def list_symbols(client: httpx.AsyncClient) -> list[str]:
    """Also the pairs that ended."""
    pages = await _pages(client, f"delimiter=/&prefix={FOLDER}")
    found = (p for page in pages for p in page.iter(f"{_S3}CommonPrefixes"))
    names = (p.findtext(f"{_S3}Prefix") or "" for p in found)
    return sorted(n.removeprefix(FOLDER).rstrip("/") for n in names)


async def list_months(client: httpx.AsyncClient, symbol: str, before: str) -> list[tuple[str, str]]:
    """The file and its MD5 for each month before YYYY-MM. Later months are never requested."""
    found = []
    for page in await _pages(client, f"prefix={quote(f'{FOLDER}{symbol}/1d/')}"):
        for item in page.iter(f"{_S3}Contents"):
            key = item.findtext(f"{_S3}Key") or ""
            month = _MONTH.search(key)
            if month and month[1] < before:
                found.append((key, (item.findtext(f"{_S3}ETag") or "").strip('"')))
    return sorted(found)


async def list_days(client: httpx.AsyncClient, symbol: str, after: str) -> list[tuple[str, str]]:
    """The file and its MD5 for each day after YYYY-MM-DD. The newest one appears about three hours
    after the day ended."""
    folder, found = f"{DAYS}{symbol}/1d/", []
    for page in await _pages(client, f"prefix={quote(folder)}", f"{folder}{symbol}-1d-{after}.zip"):
        for item in page.iter(f"{_S3}Contents"):
            key = item.findtext(f"{_S3}Key") or ""
            day = _DATE.search(key)
            if day and day[1] > after:
                found.append((key, (item.findtext(f"{_S3}ETag") or "").strip('"')))
    return sorted(found)


async def fetch_month(client: httpx.AsyncClient, key: str, md5: str) -> bytes:
    """The CSV inside the zip."""
    data = await get_bytes(client, FILES + quote(key))
    if hashlib.md5(data, usedforsecurity=False).hexdigest() != md5:
        raise HistoryError(f"{key} is damaged")
    with zipfile.ZipFile(io.BytesIO(data)) as opened:
        names = opened.namelist()
        if len(names) != 1:
            raise HistoryError(f"{key} holds {len(names)} files")
        return opened.read(names[0])


def parse_candles(text: str, name: str) -> Iterator[Candle]:
    """Times are in milliseconds, and in microseconds from 2025. A day without trades stays absent,
    and so does one whose volume became negative because it was too large for their field. A line
    that is there twice counts once, but two different lines for one day are refused."""
    previous, last = 0, [""]
    for cells in csv.reader(io.StringIO(text)):
        if cells == last or (cells and cells[0] == "open_time"):
            continue
        if len(cells) != 12 or not cells[0].isdigit() or not cells[8].isdigit():
            raise HistoryError(f"{name}: unexpected line {cells}")
        if cells[8] == "0" or cells[5].startswith("-"):
            continue
        opened = int(cells[0])
        if opened > 10**14:
            opened, rest = divmod(opened, 1000)
            if rest:
                raise HistoryError(f"{name}: unexpected time {cells[0]}")
        prices = [Decimal(c) for c in cells[1:6]]
        first, high, low, close, volume = prices
        if opened % _DAY_MS or not all(p.is_finite() for p in prices):
            raise HistoryError(f"{name}: unexpected line {cells}")
        if low <= 0 or volume < 0 or low > min(first, close) or high < max(first, close):
            raise HistoryError(f"{name}: impossible prices on line {cells}")
        day = opened // _DAY_MS
        if day <= previous:
            raise HistoryError(f"{name}: time does not increase")
        previous, last = day, cells
        yield Candle(
            day=day, open=first, high=high, low=low, close=close, volume=volume,
            trades=int(cells[8]),
        )  # fmt: skip
