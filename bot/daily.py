"""sq build-daily, import-binance and import-binance-us: the daily bars that the lab tests with."""

from __future__ import annotations

import asyncio
import gzip
import re
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import httpx
from msgspec.structs import replace

from bot.coins import CONFIG, NOT_COINS
from bot.history import save_gaps
from bot.storage.daily_store import DailyStore, daily_bars
from bot.storage.files import replacing
from bot.types.base import NS_PER_DAY, NS_PER_MINUTE, NS_PER_SECOND
from bot.types.market import BarEvent, BarStatus, DataOrigin
from bot.venues.binance_history import (
    Candle,
    fetch_month,
    list_days,
    list_months,
    list_symbols,
    parse_candles,
)
from bot.venues.binance_us_history import fetch_days, list_pairs
from bot.venues.kraken_history import long_gaps, read_kraken_csv, rows_to_bars
from bot.venues.messages import HistoryError

_AVAILABLE_AFTER_NS = 2 * NS_PER_SECOND
_AT_ONCE = 24  # requests
# Follow a currency, gold or another coin at Binance, beside those that Kraken has.
# PAXG follows gold, but it stays in: the paper of CryptoGAT has it among its 66 coins.
_NOT_COINS = (NOT_COINS - {"PAXG"}) | {
    "BUSD", "USDS", "USDSB", "PAX", "TUSDB", "SUSD", "BFUSD", "XUSD", "USDP", "AEUR", "EURI",
    "BKRW", "BIDR", "IDRT", "BVND", "NGN", "RUB", "TRY", "UAH", "BRL", "ZAR", "ARS", "MXN", "PLN",
    "RON", "CZK", "COP", "WBETH", "BETH", "BNSOL", "RENBTC", "BTCB", "FRAX", "U", "KGST",
}  # fmt: skip


def build_coin(market: Path, archive: Path, csv_name: str, instrument_id: str) -> str:
    gaps = long_gaps(read_kraken_csv(archive, csv_name))
    rows = read_kraken_csv(archive, csv_name)
    minutes = rows_to_bars(rows, instrument_id, NS_PER_MINUTE, whole_days=True)
    bars = list(daily_bars(minutes))
    DailyStore(market).write(instrument_id, bars)
    save_gaps(market, instrument_id, gaps)
    return f"{instrument_id}: {sum(b.interval_ns == NS_PER_DAY for b in bars)} days"


def build_daily(market: Path, archive: Path, workers: int, config: Path = CONFIG) -> int:
    coins = tomllib.loads((config / "coins.toml").read_text(encoding="utf-8"))["coins"]
    failed = 0
    with ProcessPoolExecutor(workers) as pool:
        jobs = {
            c["instrument_id"]: pool.submit(
                build_coin, market, archive, c["csv"], c["instrument_id"]
            )
            for c in coins
        }
        for name, job in jobs.items():
            try:
                print(job.result(), flush=True)
            except (HistoryError, OSError) as error:
                failed += 1
                print(f"{name}: nothing was written: {error}", flush=True)
    print(f"{len(jobs) - failed} of {len(jobs)} coins are ready for learning")
    return 1 if failed else 0


# Binance


def coin_of(symbol: str, every: frozenset[str]) -> str | None:
    """The coin of a pair in USDT. None for other pairs, and for what is not a coin, such as
    leveraged tokens."""
    base = symbol.removesuffix("USDT")
    if base == symbol or not re.fullmatch(r"[A-Z0-9]{1,16}", base) or base in _NOT_COINS:
        return None
    for end in ("UP", "DOWN", "BULL", "BEAR"):
        of = base.removesuffix(end)
        if base.endswith(end) and (not of or f"{of}USDT" in every):
            return None
    return base


def traded_days(instrument_id: str, candles: Iterable[Candle]) -> list[BarEvent]:
    """Only the pair in USDT, as in the paper of CryptoGAT: a pair in BTC does not tell the high,
    the low and the volume in dollars. A day without trades stays absent."""
    return [
        BarEvent(
            instrument_id=instrument_id,
            ts_event=(c.day + 1) * NS_PER_DAY,
            ts_available=(c.day + 1) * NS_PER_DAY + _AVAILABLE_AFTER_NS,
            origin=DataOrigin.HISTORICAL_FILE,
            interval_ns=NS_PER_DAY,
            status=BarStatus.TRADED,
            open=c.open,
            high=c.high,
            low=c.low,
            close=c.close,
            volume=c.volume,
            trade_count=c.trades,
        )
        for c in sorted(candles, key=lambda c: c.day)
        if c.trades and c.volume
    ]


async def _download(raw: Path, symbols: Sequence[str], before: str) -> list[str]:
    """One file for each pair. A pair that is stored already is not requested again."""
    limit, failed = asyncio.Semaphore(_AT_ONCE), []
    limits = httpx.Limits(max_connections=_AT_ONCE)
    async with httpx.AsyncClient(timeout=30, limits=limits) as client:

        async def one(key: str, md5: str) -> bytes:
            async with limit:
                return await fetch_month(client, key, md5)

        async def pair(symbol: str) -> None:
            path = raw / f"{symbol}.csv.gz"
            if path.exists():
                return
            try:
                async with limit:
                    months = await list_months(client, symbol, before)
                parts = await asyncio.gather(*(one(k, m) for k, m in months))
            except (HistoryError, OSError) as error:
                failed.append(f"{symbol}: {error}")
                return
            with replacing(path) as new:
                new.write_bytes(gzip.compress(b"".join(p.rstrip() + b"\n" for p in parts)))

        await asyncio.gather(*(pair(s) for s in symbols))
    return failed


async def _symbols() -> list[str]:
    async with httpx.AsyncClient(timeout=30) as client:
        return await list_symbols(client)


def import_binance(market: Path, now_ns: int) -> int:
    # This month is not over yet, and the files hold whole months.
    month = f"{datetime.fromtimestamp(now_ns // NS_PER_SECOND, UTC):%Y-%m}"
    every = asyncio.run(_symbols())
    names = frozenset(every)
    coins = {coin: symbol for symbol in every if (coin := coin_of(symbol, names)) is not None}
    raw = market / f"binance-raw-{month}"
    raw.mkdir(parents=True, exist_ok=True)
    print(f"{len(coins)} coins, up to the month before {month}")
    failed = asyncio.run(_download(raw, list(coins.values()), month))
    for line in failed:
        print(f"  failed: {line}")
    if failed:
        print("Nothing was built. Run the command again: it continues where it stopped.")
        return 1

    store, days, built = DailyStore(market), 0, 0
    for base, symbol in sorted(coins.items()):
        name = f"{base}-USD.SPOT.BINANCE"
        text = gzip.decompress((raw / f"{symbol}.csv.gz").read_bytes()).decode("ascii")
        try:
            bars = traded_days(name, parse_candles(text, symbol))
        except HistoryError as error:
            print(f"  {base} is left out: {error}")
            continue
        if bars:
            store.write(name, bars)
            days, built = days + len(bars), built + 1
    print(f"{built} coins with {days} days are ready for learning")
    return 0


# Binance.US

# Where a price comes from: the first of these that traded that day. USD4 is the old USD.
_QUOTES = ("USDT", "USD", "USDC", "BUSD")
_APART = Decimal("0.01")  # in July 2023 a dollar at Binance.US was worth up to 17% less than a USDT


def off_days(btc: Mapping[str, Sequence[Candle]]) -> dict[str, set[int]]:
    """The days on which bitcoin had another price in this money than in USDT."""
    right = {c.day: c.close for c in btc["USDT"]}
    return {
        quote: {c.day for c in days if c.day in right and abs(c.close / right[c.day] - 1) > _APART}
        for quote, days in btc.items()
    }


def one_coin(pairs: Mapping[str, Sequence[Candle]], off: Mapping[str, set[int]]) -> list[Candle]:
    """One candle a day: the prices of one pair, and the trading of all of them together."""
    found: dict[int, Candle] = {}
    for quote in _QUOTES:
        for candle in pairs.get(quote, ()):
            if candle.day in off.get(quote, ()):
                continue
            first = found.get(candle.day)
            if first is None:
                found[candle.day] = candle
                continue
            volume, trades = first.volume + candle.volume, first.trades + candle.trades
            found[candle.day] = replace(first, volume=volume, trades=trades)
    return [found[day] for day in sorted(found)]


async def _pairs_us(raw: Path, now_ns: int) -> tuple[dict[str, dict[str, str]], list[str]]:
    """The files for each coin and quote. Every pair is requested again: its days are never whole
    months. If one fails, its older file stays, and nothing is built."""
    limit, failed = asyncio.Semaphore(_AT_ONCE // 3), []
    async with httpx.AsyncClient(timeout=30) as client:
        pairs = await list_pairs(client)
        names = frozenset(f"{p.base}USDT" for p in pairs)
        coins: dict[str, dict[str, str]] = {}
        # USD4 is a copy of the older part of USD, so it only serves a coin that has no USD.
        for p in sorted(pairs, key=lambda p: p.quote == "USD4"):
            quote = "USD" if p.quote == "USD4" else p.quote
            if quote in _QUOTES and coin_of(f"{p.base}USDT", names) is not None:
                coins.setdefault(p.base, {}).setdefault(quote, p.symbol)

        async def one(symbol: str) -> None:
            path = raw / f"{symbol}.csv.gz"
            try:
                async with limit:
                    text = await fetch_days(client, symbol, now_ns // 10**6)
            except (HistoryError, OSError) as error:
                failed.append(f"{symbol}: {error}")
                return
            with replacing(path) as new:
                new.write_bytes(gzip.compress(text.encode("ascii")))

        await asyncio.gather(*(one(s) for of in coins.values() for s in of.values()))
    return coins, failed


def import_binance_us(market: Path, now_ns: int) -> int:
    raw = market / "binance-us-raw"
    raw.mkdir(parents=True, exist_ok=True)
    coins, failed = asyncio.run(_pairs_us(raw, now_ns))
    for line in failed:
        print(f"  failed: {line}")
    if failed:
        print("Nothing was built. Wait a minute and run the command again.")
        return 1

    def read(symbol: str) -> list[Candle]:
        text = gzip.decompress((raw / f"{symbol}.csv.gz").read_bytes()).decode("ascii")
        return list(parse_candles(text, symbol))

    off = off_days({quote: read(symbol) for quote, symbol in coins["BTC"].items()})
    store, days, built = DailyStore(market), 0, 0
    for base, pairs in sorted(coins.items()):
        name = f"{base}-USD.SPOT.BINANCEUS"
        try:
            bars = traded_days(name, one_coin({q: read(s) for q, s in pairs.items()}, off))
        except HistoryError as error:
            print(f"  {base} is left out: {error}")
            continue
        if bars:
            store.write(name, bars)
            days, built = days + len(bars), built + 1
    print(f"{built} coins of Binance.US with {days} days are ready for the lab")
    return 0


# The newest days for the paper bot. It has its own copy, so the prices of the lab never change.

NOT_YET = 75  # the exit status while the files of yesterday are not published
US, GLOBAL = "-USD.SPOT.BINANCEUS", "-USD.SPOT.BINANCE"


def _last_day(bars: Sequence[BarEvent]) -> str:
    return f"{datetime.fromtimestamp(bars[-1].ts_event // NS_PER_SECOND - 1, UTC):%Y-%m-%d}"


async def _add_days(store: DailyStore, seed: DailyStore, coins: Sequence[str]) -> list[str]:
    """Continues the global prices of these coins from the last day that is stored."""
    limit, failed = asyncio.Semaphore(_AT_ONCE), []
    limits = httpx.Limits(max_connections=_AT_ONCE)
    async with httpx.AsyncClient(timeout=30, limits=limits) as client:

        async def one(coin: str) -> None:
            name, symbol = f"{coin}{GLOBAL}", f"{coin}USDT"
            from_store = store if store.path(name).exists() else seed
            old = list(from_store.read(name, 0, 2**62))

            async def fetch(key: str, md5: str) -> bytes:
                async with limit:
                    return await fetch_month(client, key, md5)

            try:
                async with limit:
                    days = await list_days(client, symbol, _last_day(old))
                parts = await asyncio.gather(*(fetch(k, m) for k, m in days))
                text = b"".join(p.rstrip() + b"\n" for p in parts).decode("ascii")
                new = traded_days(name, parse_candles(text, symbol))
            except (HistoryError, OSError) as error:
                failed.append(f"{symbol}: {error}")
                return
            if new or from_store is seed:
                store.write(name, [*old, *new])

        await asyncio.gather(*(one(c) for c in coins))
    return failed


def update_days(own: Path, seed: Path, now_ns: int) -> int:
    today = now_ns // NS_PER_DAY * NS_PER_DAY
    store, first = DailyStore(own), DailyStore(seed)

    def ends(coin: str) -> int:
        path = store.path(coin)
        return (
            max((b.ts_event for b in store.read(coin, 0, 2**62)), default=0) if path.exists() else 0
        )

    for line in asyncio.run(_add_days(store, first, ["BTC"])):
        print(f"  failed: {line}")
        return 1
    if ends(f"BTC{GLOBAL}") < today:
        print("global Binance has not published yesterday yet")
        return NOT_YET
    if ends(f"BTC{US}") < today and (code := import_binance_us(own, now_ns)):
        return code
    ours = {n.removesuffix(US) for n in store.instruments() if n.endswith(US)}
    known = {n.removesuffix(GLOBAL) for n in first.instruments() if n.endswith(GLOBAL)}
    coins = sorted(c for c in ours & known if ends(f"{c}{GLOBAL}") < today)
    failed = asyncio.run(_add_days(store, first, coins))
    for line in failed:
        print(f"  failed: {line}")
    print(f"{len(ours & known)} coins have prices up to yesterday")
    return 1 if failed else 0
