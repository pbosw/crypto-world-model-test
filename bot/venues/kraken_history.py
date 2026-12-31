"""Kraken's free OHLCVT archives and REST candles. Nothing is unpacked or guessed.

The archive holds volumes such as 0.0033333700000000004: noise from adding floats. Only that noise
is removed. A larger difference is an error, and prices are never changed."""

from __future__ import annotations

import csv
import io
import zipfile
from collections.abc import Iterable, Iterator, Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path

from bot.types.base import NS_PER_DAY, NS_PER_MINUTE, NS_PER_SECOND, Frozen
from bot.types.market import BarEvent, BarStatus, DataOrigin
from bot.venues.kraken_rest import KrakenRest
from bot.venues.messages import HistoryError, MalformedMessage

FIRST_SECOND = 1_293_840_000  # 2011-01-01
AVAILABLE_AFTER_NS = 2 * NS_PER_SECOND
LONG_GAP_MINUTES = 60
_LOT = Decimal("1e-8")  # Kraken's smallest quantity
_FLOAT_STEP = Decimal(2) ** -52  # largest relative error of one float addition, doubled
_SMALLEST_PRICE = Decimal("1e-18")  # what the store can hold
_OTHER_NAMES = {"BTC": "XBT", "DOGE": "XDG"}


class HistoryRow(Frozen, frozen=True, kw_only=True):
    start_ns: int
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    trade_count: int


class LongGap(Frozen, frozen=True, kw_only=True):
    """Minutes without any row, by bar close time. Possibly an outage."""

    start_ns: int
    end_ns: int
    minutes: int


def minute_files(archive: Path, venue_symbol: str) -> tuple[str, ...]:
    """One-minute files whose name fits the symbol."""
    base, quote = venue_symbol.split("/")
    names = {f"{b}{quote}_1.csv" for b in (base, _OTHER_NAMES.get(base, base))}
    with zipfile.ZipFile(archive) as opened:
        return tuple(n for n in opened.namelist() if n.rsplit("/", 1)[-1] in names)


def read_kraken_csv(
    archive: Path, csv_name: str, *, now_ns: int | None = None
) -> Iterator[HistoryRow]:
    """Streams the file from inside the zip and checks every row."""
    previous = 0
    with zipfile.ZipFile(archive) as opened, opened.open(csv_name) as raw:
        for line, cells in enumerate(csv.reader(io.TextIOWrapper(raw, encoding="ascii")), 1):
            try:
                row = _row(cells)
            except (HistoryError, InvalidOperation, ValueError) as error:
                raise HistoryError(f"{csv_name} line {line}: {error}") from None
            if row.start_ns <= previous:
                raise HistoryError(f"{csv_name} line {line}: time does not increase")
            if now_ns is not None and row.start_ns > now_ns:
                raise HistoryError(f"{csv_name} line {line}: time is in the future")
            previous = row.start_ns
            yield row


def _row(cells: Sequence[str]) -> HistoryRow:
    if len(cells) != 7:
        raise HistoryError(f"expected 7 columns, found {len(cells)}")
    if not cells[0].isdigit() or not cells[6].isdigit():
        raise HistoryError("timestamp and trades must be whole numbers")
    seconds, count = int(cells[0]), int(cells[6])
    if seconds % 60 != 0 or seconds < FIRST_SECOND:
        raise HistoryError(f"unexpected timestamp {cells[0]}")
    opened, high, low, close, volume = (Decimal(c) for c in cells[1:6])
    if not all(v.is_finite() for v in (opened, high, low, close, volume)):
        raise HistoryError("a number is not finite")
    if min(opened, high, low, close) <= 0 or volume < 0 or count == 0:
        raise HistoryError("prices and trades must be above zero, volume at least zero")
    if low > min(opened, close) or high < max(opened, close):
        raise HistoryError("high or low is impossible")
    if any(v % _SMALLEST_PRICE != 0 for v in (opened, high, low, close)):
        raise HistoryError("a price has more than 18 decimals")
    return HistoryRow(
        start_ns=seconds * NS_PER_SECOND,
        open=opened,
        high=high,
        low=low,
        close=close,
        volume=_without_noise(volume, count),
        trade_count=count,
    )


def _without_noise(volume: Decimal, trades: int) -> Decimal:
    """Noise grows with the volume and with the number of trades that were added."""
    exact = volume.quantize(_LOT)
    if exact == volume:
        return volume
    if abs(exact - volume) > volume * (trades + 1) * _FLOAT_STEP:
        raise HistoryError(f"volume {volume} is finer than Kraken's smallest quantity")
    return exact


def rows_to_bars(
    rows: Iterable[HistoryRow], instrument_id: str, interval_ns: int, *, whole_days: bool = False
) -> Iterator[BarEvent]:
    """A minute without a row had no trades, so it becomes a flat bar at the previous close. With
    whole_days also after the last row, until 00:00: the archive holds only days that ended."""

    def quiet(last: HistoryRow, end_ns: int) -> Iterator[BarEvent]:
        flat = HistoryRow(
            start_ns=0,
            open=last.close,
            high=last.close,
            low=last.close,
            close=last.close,
            volume=Decimal(0),
            trade_count=0,
        )
        for start in range(last.start_ns + interval_ns, end_ns, interval_ns):
            yield _bar(flat, instrument_id, interval_ns, start)

    last: HistoryRow | None = None
    for row in rows:
        if last is not None:
            yield from quiet(last, row.start_ns)
        yield _bar(row, instrument_id, interval_ns, row.start_ns)
        last = row
    if last is not None and whole_days:
        yield from quiet(last, (last.start_ns // NS_PER_DAY + 1) * NS_PER_DAY)


def _bar(row: HistoryRow, instrument_id: str, interval_ns: int, start_ns: int) -> BarEvent:
    close_ns = start_ns + interval_ns
    return BarEvent(
        instrument_id=instrument_id,
        ts_event=close_ns,
        ts_available=close_ns + AVAILABLE_AFTER_NS,
        origin=DataOrigin.HISTORICAL_FILE,
        interval_ns=interval_ns,
        status=BarStatus.TRADED if row.trade_count else BarStatus.NO_TRADE,
        open=row.open,
        high=row.high,
        low=row.low,
        close=row.close,
        volume=row.volume,
        trade_count=row.trade_count,
    )


def long_gaps(rows: Iterable[HistoryRow]) -> tuple[LongGap, ...]:
    """Reads every row, so it also proves that the whole file is valid."""
    found = []
    last = None
    for row in rows:
        if last is not None:
            absent = (row.start_ns - last) // NS_PER_MINUTE - 1
            if absent > LONG_GAP_MINUTES:
                found.append(
                    LongGap(start_ns=last + 2 * NS_PER_MINUTE, end_ns=row.start_ns, minutes=absent)
                )
        last = row.start_ns
    if last is None:
        raise HistoryError("the file is empty")
    return tuple(found)


async def fetch_candles(
    rest: KrakenRest, venue_symbol: str, minutes: int
) -> tuple[HistoryRow, ...]:
    """Finished candles, oldest first. A candle without trades has a count of zero."""
    rows = await rest.get("OHLC", pair=venue_symbol, interval=str(minutes))
    found = []
    for row in rows[:-1]:  # the last candle is still open
        if not isinstance(row, list) or len(row) != 8:
            raise MalformedMessage("a candle does not have 8 fields")
        found.append(
            HistoryRow(
                start_ns=int(row[0]) * NS_PER_SECOND,
                open=Decimal(row[1]),
                high=Decimal(row[2]),
                low=Decimal(row[3]),
                close=Decimal(row[4]),
                volume=Decimal(row[6]),
                trade_count=int(row[7]),
            )
        )
    return tuple(found)
