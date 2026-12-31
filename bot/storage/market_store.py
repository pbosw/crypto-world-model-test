"""Parquet bars, one folder per instrument and UTC day. Finished files are never edited."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, localcontext
from itertools import groupby
from pathlib import Path
from typing import Any

import polars as pl

from bot.storage.files import fsync, replacing
from bot.types.base import NS_PER_DAY, NS_PER_MINUTE, NS_PER_SECOND
from bot.types.kernel import AnyKernelInput, MarketInput
from bot.types.market import BarEvent, BarStatus, DataOrigin, FundingEvent, QuoteEvent

_NUMBER = pl.Decimal(38, 18)
_SMALLEST = Decimal("1e-18")
BAR_SCHEMA: dict[str, Any] = {
    "instrument_id": pl.String,
    "interval_ns": pl.Int64,
    "ts_event": pl.Int64,
    "ts_available": pl.Int64,
    "origin": pl.String,
    "status": pl.String,
    "open": _NUMBER,
    "high": _NUMBER,
    "low": _NUMBER,
    "close": _NUMBER,
    "volume": _NUMBER,
    "trade_count": pl.Int64,
}
_QUOTES: dict[str, Any] = {
    "instrument_id": pl.String,
    "ts_event": pl.Int64,
    "ts_available": pl.Int64,
    "origin": pl.String,
    "bid_price": _NUMBER,
    "bid_quantity": _NUMBER,
    "ask_price": _NUMBER,
    "ask_quantity": _NUMBER,
}
_FUNDING: dict[str, Any] = {
    "instrument_id": pl.String,
    "ts_event": pl.Int64,
    "ts_available": pl.Int64,
    "origin": pl.String,
    "rate": _NUMBER,
    "mark_price": _NUMBER,
}
_LIVE = (DataOrigin.LIVE, DataOrigin.BACKFILL, DataOrigin.FIXTURE)
_EPOCH = date(1970, 1, 1)


def _day(ts_event: int) -> int:
    """Days since 1970. A bar that closes at 00:00 belongs to the day it describes."""
    return (ts_event - 1) // NS_PER_DAY


def _content(bar: BarEvent) -> tuple[object, ...]:
    return (bar.status, bar.open, bar.high, bar.low, bar.close, bar.volume, bar.trade_count)


class MarketStore:
    def __init__(self, root: Path) -> None:
        self._root = root
        self.corrections: list[tuple[str, int, int]] = []  # instrument, interval, ts_event

    def write_bars(self, bars: Iterable[BarEvent]) -> int:
        """Returns how many bars were new or different. Bars of one day must be adjacent."""
        written = 0
        for (instrument_id, day), group in groupby(
            bars, key=lambda b: (b.instrument_id, _day(b.ts_event))
        ):
            folder = self._folder(instrument_id, day)
            stored = self._read_day(folder)
            fresh: dict[tuple[int, int], BarEvent] = {}
            for bar in group:
                key = (bar.interval_ns, bar.ts_event)
                old = fresh.get(key) or stored.get(key)
                if old is not None:
                    if bar.status is BarStatus.MISSING or _content(old) == _content(bar):
                        continue
                    if old.status is not BarStatus.MISSING:
                        self.corrections.append((instrument_id, *key))
                fresh[key] = bar
            if fresh:
                rows = [b for _, b in sorted(fresh.items(), key=lambda i: i[0])]
                self._write_part(folder, BAR_SCHEMA, rows)
                written += len(fresh)
        return written

    def write_quotes(self, quotes: Iterable[QuoteEvent]) -> int:
        """Returns how many quotes were new. A stored quote never changes."""
        written = 0
        for (instrument_id, day), group in groupby(
            quotes, key=lambda q: (q.instrument_id, q.ts_event // NS_PER_DAY)
        ):
            folder = self._folder(instrument_id, day, "quotes")
            stored = {row["ts_event"] for row in self._read_rows(folder)}
            fresh = {q.ts_event: q for q in group if q.ts_event not in stored}
            if fresh:
                self._write_part(folder, _QUOTES, [q for _, q in sorted(fresh.items())])
                written += len(fresh)
        return written

    def write_funding(self, events: Iterable[FundingEvent]) -> int:
        """Returns how many rates were new. A stored rate never changes."""
        written = 0
        for (instrument_id, day), group in groupby(
            events, key=lambda e: (e.instrument_id, e.ts_event // NS_PER_DAY)
        ):
            folder = self._folder(instrument_id, day, "funding")
            stored = {row["ts_event"] for row in self._read_rows(folder)}
            fresh = {e.ts_event: e for e in group if e.ts_event not in stored}
            if fresh:
                self._write_part(folder, _FUNDING, [e for _, e in sorted(fresh.items())])
                written += len(fresh)
        return written

    def export_day(self, inputs: Iterable[AnyKernelInput], utc_date: str) -> int:
        """Our own one-minute bars, quotes and funding of one day. Later repairs replace
        MISSING bars."""
        day = (date.fromisoformat(utc_date) - _EPOCH).days
        bars: dict[tuple[str, int], BarEvent] = {}
        quotes: dict[tuple[str, int], QuoteEvent] = {}
        funding: dict[tuple[str, int], FundingEvent] = {}
        for item in inputs:
            event = item.event if isinstance(item, MarketInput) else None
            if event is None or event.origin not in _LIVE:
                continue
            key = (event.instrument_id, event.ts_event)
            if isinstance(event, QuoteEvent) and event.ts_event // NS_PER_DAY == day:
                quotes[key] = event
            elif isinstance(event, FundingEvent) and event.ts_event // NS_PER_DAY == day:
                funding.setdefault(key, event)
            elif (
                isinstance(event, BarEvent)
                and event.interval_ns == NS_PER_MINUTE
                and _day(event.ts_event) == day
            ):
                old = bars.get(key)
                if old is None or old.status is BarStatus.MISSING:
                    bars[key] = event
        return (
            self.write_bars(b for _, b in sorted(bars.items(), key=lambda i: i[0]))
            + self.write_quotes(q for _, q in sorted(quotes.items(), key=lambda i: i[0]))
            + self.write_funding(f for _, f in sorted(funding.items(), key=lambda i: i[0]))
        )

    def read_bars(
        self, instrument_id: str, interval_ns: int, start_ns: int, end_ns: int
    ) -> Iterator[BarEvent]:
        """Bars with start_ns < ts_event <= end_ns, oldest first."""
        for day in self._days(instrument_id):
            if _day(start_ns + 1) <= day <= _day(end_ns):
                rows = self._read_day(self._folder(instrument_id, day))
                for (interval, ts), bar in sorted(rows.items(), key=lambda i: i[0]):
                    if interval == interval_ns and start_ns < ts <= end_ns:
                        yield bar

    def coverage(self, instrument_id: str, interval_ns: int) -> tuple[int, int] | None:
        """Close times of the first and last stored bar. There can be gaps between them."""
        days = self._days(instrument_id)

        def closes(order: Iterable[int]) -> list[int]:
            for day in order:
                rows = self._read_day(self._folder(instrument_id, day))
                found = sorted(ts for interval, ts in rows if interval == interval_ns)
                if found:
                    return found
            return []

        first = closes(days)
        return (first[0], closes(reversed(days))[-1]) if first else None

    def _folder(self, instrument_id: str, day: int, dataset: str = "bars") -> Path:
        name = (_EPOCH + timedelta(days=day)).isoformat()
        return self._root / dataset / f"instrument_id={instrument_id}" / f"date={name}"

    def _days(self, instrument_id: str, dataset: str = "bars") -> list[int]:
        folder = self._root / dataset / f"instrument_id={instrument_id}"
        return sorted(
            (date.fromisoformat(p.name.removeprefix("date=")) - _EPOCH).days
            for p in folder.glob("date=*")
        )

    @staticmethod
    def _read_rows(folder: Path) -> Iterator[dict[str, Any]]:
        for path in sorted(folder.glob("part-*.parquet")):
            for row in pl.read_parquet(path, hive_partitioning=False).iter_rows(named=True):
                row["origin"] = DataOrigin(row["origin"])
                yield row

    @classmethod
    def _read_day(cls, folder: Path) -> dict[tuple[int, int], BarEvent]:
        """The highest part number wins."""
        found: dict[tuple[int, int], BarEvent] = {}
        for row in cls._read_rows(folder):
            row["status"] = BarStatus(row["status"])
            found[row["interval_ns"], row["ts_event"]] = BarEvent(**row)
        return found

    @staticmethod
    def _write_part(
        folder: Path, schema: dict[str, Any], events: Sequence[BarEvent | QuoteEvent | FundingEvent]
    ) -> None:
        columns: dict[str, list[Any]] = {}
        for name, kind in schema.items():
            values = [getattr(e, name) for e in events]
            if kind == _NUMBER:
                with localcontext(prec=60):  # billions of a cheap coin are traded in a minute
                    wrong = [v for v in values if v is not None and v % _SMALLEST != 0]
                if wrong:
                    raise ValueError(f"{wrong[0]} has more than 18 decimals")
            elif kind == pl.String:
                values = [str(v) for v in values]
            columns[name] = values
        folder.mkdir(parents=True, exist_ok=True)
        numbers = [int(p.name[5:9]) for p in folder.glob("part-*.parquet")]
        target = folder / f"part-{max(numbers, default=-1) + 1:04d}.parquet"
        with replacing(target) as path:
            pl.DataFrame(columns, schema=schema).write_parquet(path, compression="zstd")
        fsync(folder)


def day_text(ts_ns: int) -> str:
    return datetime.fromtimestamp(ts_ns // NS_PER_SECOND, UTC).strftime("%Y-%m-%d %H:%M")
