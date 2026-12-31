"""sq import-history and sq check-history."""

from __future__ import annotations

import asyncio
import sys
import zipfile
from pathlib import Path

from msgspec.structs import replace

from bot.kernel.bar_builder import aggregate_bars
from bot.storage.files import replacing
from bot.storage.market_store import MarketStore, day_text
from bot.types.base import NS_PER_DAY, NS_PER_MINUTE, NS_PER_SECOND, decode, encode
from bot.types.market import BarEvent, BarStatus, DataOrigin
from bot.venues.coinbase_instruments import CONTRACTS
from bot.venues.coinbase_rest import CoinbaseRest, bars_from_candles
from bot.venues.kraken_history import (
    HistoryRow,
    LongGap,
    fetch_candles,
    long_gaps,
    minute_files,
    read_kraken_csv,
    rows_to_bars,
)
from bot.venues.kraken_rest import KrakenRest
from bot.venues.messages import HistoryError

EXIT_NOT_CHECKED = 3
COINBASE_START_NS = 1_752_796_800 * NS_PER_SECOND  # 2025-07-18, the first candle
SHOWN = 10


def venue_symbol(instrument_id: str) -> str:
    symbol, asset_class, venue = instrument_id.split(".")
    if (asset_class, venue) != ("SPOT", "KRAKEN"):
        raise ValueError(f"{instrument_id} is not a Kraken spot pair")
    return symbol.replace("-", "/")


def download_coinbase(root: Path, instrument_id: str, now_ns: int) -> int:
    """Finished days of one-minute candles, from the listing or the last stored day."""
    store, product = MarketStore(root), CONTRACTS[instrument_id][0]
    covered = store.coverage(instrument_id, NS_PER_MINUTE)
    first = covered[1] // NS_PER_DAY * NS_PER_DAY if covered else COINBASE_START_NS
    last = now_ns // NS_PER_DAY * NS_PER_DAY

    async def fetch() -> int:
        rest, written = CoinbaseRest(), 0
        try:
            for day in range(first, last, NS_PER_DAY):
                low, high = day - NS_PER_DAY // 2, min(day + 3 * NS_PER_DAY // 2, now_ns)
                found = await rest.candles(product, NS_PER_MINUTE, low, high)
                bars = bars_from_candles(
                    instrument_id, found, NS_PER_MINUTE, day, day + NS_PER_DAY, now_ns
                )
                written += store.write_bars(
                    replace(
                        b,
                        origin=DataOrigin.HISTORICAL_FILE,
                        ts_available=b.ts_event + 2 * NS_PER_SECOND,
                    )
                    for b in bars
                )
        finally:
            await rest.close()
        return written

    print(f"{instrument_id}: {asyncio.run(fetch())} bars written")
    covered = store.coverage(instrument_id, NS_PER_MINUTE)
    if covered:
        print(f"Stored from {day_text(covered[0])} to {day_text(covered[1])} UTC")
    print("Funding has no public history. Only hours that the core recorded itself are stored.")
    return 0 if covered else 1


def import_history(
    root: Path, archive: Path | None, csv_name: str | None, instrument_id: str, now_ns: int
) -> int:
    if instrument_id in CONTRACTS:
        return download_coinbase(root, instrument_id, now_ns)
    if archive is None:
        print("A Kraken import needs --archive", file=sys.stderr)
        return 2
    choices = minute_files(archive, venue_symbol(instrument_id))
    if csv_name not in choices:
        print("Choose one of these with --csv:", *choices or ("(no file fits)",), sep="\n  ")
        return 2
    store = MarketStore(root)
    try:
        # First read everything, so that a bad line near the end imports nothing.
        gaps = long_gaps(read_kraken_csv(archive, csv_name, now_ns=now_ns))
        rows = read_kraken_csv(archive, csv_name, now_ns=now_ns)
        written = store.write_bars(rows_to_bars(rows, instrument_id, NS_PER_MINUTE))
    except (HistoryError, zipfile.BadZipFile) as error:
        print(f"Nothing was imported: {error}", file=sys.stderr)
        return 1
    covered = store.coverage(instrument_id, NS_PER_MINUTE)
    assert covered is not None
    save_gaps(root, instrument_id, gaps)
    print(f"{instrument_id}: {written} bars written")
    print(f"Stored from {day_text(covered[0])} to {day_text(covered[1])} UTC")
    print(f"{len(gaps)} runs of more than 60 minutes without trades")
    for gap in gaps:
        print(f"  {day_text(gap.start_ns)} to {day_text(gap.end_ns)}, {gap.minutes} minutes")
    print(f"{len(store.corrections)} stored bars were replaced by different values")
    for _, _, ts in store.corrections[:SHOWN]:
        print(f"  {day_text(ts)}")
    return 0


def save_gaps(root: Path, instrument_id: str, gaps: tuple[LongGap, ...]) -> None:
    path = root / "reports" / f"{instrument_id}-long-gaps.json"
    old = decode(path.read_bytes(), tuple[LongGap, ...]) if path.exists() else ()
    merged = {g.start_ns: g for g in (*old, *gaps)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with replacing(path) as new:
        new.write_bytes(encode([g for _, g in sorted(merged.items())]) + b"\n")


def check_history(root: Path, instrument_id: str) -> int:
    if instrument_id in CONTRACTS:
        print("Not checked: the stored bars are Coinbase's own candles")
        return EXIT_NOT_CHECKED

    async def fetch() -> dict[int, tuple[HistoryRow, ...]]:
        found = {}
        rest = KrakenRest()
        try:
            for minutes in (1, 60, 1440):
                found[minutes] = await fetch_candles(rest, venue_symbol(instrument_id), minutes)
        finally:
            await rest.close()
        return found

    candles = asyncio.run(fetch())
    store = MarketStore(root)
    compared, different = 0, []
    for minutes, rows in candles.items():
        for row in rows:
            interval = minutes * NS_PER_MINUTE
            bar = stored_bar(store, instrument_id, row.start_ns, interval)
            if bar is None:
                continue
            compared += 1
            if not same(bar, row):
                different.append(
                    f"{minutes} min bar from {day_text(row.start_ns)}: {differences(bar, row)}"
                )
    if not compared:
        print("Not checked: stored bars and Kraken's recent candles do not overlap")
        return EXIT_NOT_CHECKED
    print(f"{compared} candles compared, {len(different)} different")
    for line in different[:SHOWN]:
        print(f"  {line}")
    return 1 if different else 0


def stored_bar(
    store: MarketStore, instrument_id: str, start_ns: int, interval_ns: int
) -> BarEvent | None:
    """None when a minute is absent or MISSING, because then there is nothing to compare."""
    end = start_ns + interval_ns
    bars = list(store.read_bars(instrument_id, NS_PER_MINUTE, start_ns, end))
    if len(bars) * NS_PER_MINUTE != interval_ns:
        return None
    if any(b.status is BarStatus.MISSING for b in bars):
        return None
    return aggregate_bars(bars, interval_ns)


def differences(bar: BarEvent, row: HistoryRow) -> str:
    """Stored minus Kraken. No prices."""
    names = ("open", "high", "low", "close", "volume", "trade_count")
    pairs = [(n, getattr(bar, n), getattr(row, n)) for n in names]
    return ", ".join(f"{n} {a - b:+f}" for n, a, b in pairs if a != b)


def same(bar: BarEvent, row: HistoryRow) -> bool:
    if bar.trade_count == row.trade_count == 0:
        return bar.close == row.close
    return (bar.open, bar.high, bar.low, bar.close, bar.volume, bar.trade_count) == (
        row.open,
        row.high,
        row.low,
        row.close,
        row.volume,
        row.trade_count,
    )
