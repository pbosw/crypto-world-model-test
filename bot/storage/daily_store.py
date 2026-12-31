"""Daily bars for models, one Parquet file for each coin. Minute bars take too long to read when a
model learns from hundreds of coins. The files are made from an archive and can be made again."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Sequence
from itertools import groupby
from pathlib import Path

import polars as pl

from bot.kernel.bar_builder import aggregate_bars
from bot.storage.files import replacing
from bot.storage.market_store import BAR_SCHEMA
from bot.types.base import NS_PER_DAY, NS_PER_MINUTE, require
from bot.types.market import BarEvent, BarStatus, DataOrigin


def daily_bars(minutes: Iterable[BarEvent]) -> Iterator[BarEvent]:
    """The bar of each complete day."""
    for _, group in groupby(minutes, key=lambda b: (b.ts_event - 1) // NS_PER_DAY):
        day = list(group)
        if len(day) == NS_PER_DAY // NS_PER_MINUTE:  # an incomplete day never becomes a bar
            yield aggregate_bars(day, NS_PER_DAY)


class DailyStore:
    def __init__(self, market: Path) -> None:
        self._root = market / "daily"

    def path(self, instrument_id: str) -> Path:
        return self._root / f"instrument_id={instrument_id}" / "bars.parquet"

    def instruments(self) -> tuple[str, ...]:
        found = (p.parent.name for p in self._root.glob("instrument_id=*/bars.parquet"))
        return tuple(sorted(n.removeprefix("instrument_id=") for n in found))

    def write(self, instrument_id: str, bars: Sequence[BarEvent]) -> None:
        """Replaces the whole file."""
        require(all(b.instrument_id == instrument_id for b in bars), "bars of another coin")
        columns = {
            name: [str(v) if kind == pl.String else v for v in (getattr(b, name) for b in bars)]
            for name, kind in BAR_SCHEMA.items()
        }
        target = self.path(instrument_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        with replacing(target) as path:
            pl.DataFrame(columns, schema=BAR_SCHEMA).write_parquet(path, compression="zstd")

    def read(self, instrument_id: str, start_ns: int, end_ns: int) -> Iterator[BarEvent]:
        """Bars with start_ns < ts_event <= end_ns, oldest first."""
        rows = pl.read_parquet(self.path(instrument_id), hive_partitioning=False).filter(
            pl.col("ts_event") > start_ns, pl.col("ts_event") <= end_ns
        )
        for row in rows.sort("ts_event").iter_rows(named=True):
            row["origin"], row["status"] = DataOrigin(row["origin"]), BarStatus(row["status"])
            yield BarEvent(**row)

    def sha256(self, instrument_id: str) -> str:
        return hashlib.sha256(self.path(instrument_id).read_bytes()).hexdigest()
