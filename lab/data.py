"""Daily prices: from files, or random ones in which there is nothing to find."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl

from .plug import Floats

_DAY_NS = 86_400 * 10**9
_JUMP, _ABSENT = 10.0, 3  # times, and days: together a new coin under an old name
_LATE_NS = 5 * 10**9  # a price that came later than this after the close was not known in time


@dataclass(frozen=True)
class Prices:
    names: tuple[str, ...]
    first: date  # the first row
    close: Floats  # days x coins; NaN where unknown
    usd: Floats
    real: bool
    renamed: frozenset[str] = frozenset()  # holders got a new coin when the prices ended
    ohl: Floats | None = None  # days x coins x 3: open, high and low, for models that need them
    # Only if the models learn from the prices of another exchange than the one where we trade:
    fill: Floats | None = None  # days x coins: the closes where we trade
    traded: Floats | None = None  # and the dollars traded there

    @property
    def ours(self) -> Floats:
        """The closes where we trade."""
        return self.close if self.fill is None else self.fill

    @property
    def dollars(self) -> Floats:
        """What is traded where we trade."""
        return self.usd if self.traded is None else self.traded

    def day(self, row: int) -> date:
        return self.first + timedelta(days=row % len(self.close))


def _files(folder: Path, venue: str) -> dict[str, Path]:
    end = f"-USD.SPOT.{venue}"
    found = {
        p.parent.name.removeprefix("instrument_id=").removesuffix(end): p
        for p in sorted(folder.glob(f"instrument_id=*{end}/bars.parquet"))
    }
    if not found:
        raise ValueError(f"no daily prices of {venue} in {folder}")
    return found


def fingerprint(folder: Path, venue: str) -> str:
    """Changes when any file changes. Reads bytes, not prices."""
    total = hashlib.sha256()
    for name, path in _files(folder, venue).items():
        total.update(name.encode() + hashlib.sha256(path.read_bytes()).digest())
    return total.hexdigest()


def _split(name: str, bars: pl.DataFrame) -> list[tuple[str, pl.DataFrame]]:
    """Binance gives a new coin the old name, or makes 1 out of 1000, after some days of silence.
    The prices before that are another coin. The newest part keeps the name."""
    bars = bars.sort("day")
    close, day = bars["close"].to_numpy(), bars["day"].to_numpy()
    ratio = close[1:] / close[:-1]
    new = (np.diff(day) >= _ABSENT) & ((ratio >= _JUMP) | (ratio <= 1 / _JUMP))
    cuts = [0, *(np.flatnonzero(new) + 1).tolist(), len(close)]
    parts = [bars[a:b] for a, b in pairwise(cuts)]
    last = [date(1970, 1, 1) + timedelta(days=int(p["day"][-1])) for p in parts if p.height]
    names = [f"{name} until {d}" for d in last[:-1]] + [name]
    return [(n, p.with_columns(pl.lit(n).alias("coin"))) for n, p in zip(names, parts, strict=True)]


def read_prices(folder: Path, venue: str, renamed: Iterable[str] = ()) -> Prices:
    files, ended = _files(folder, venue), set(renamed)
    names: list[str] = []
    parts = []
    for name, path in files.items():
        bars = pl.read_parquet(path, hive_partitioning=False).filter(
            pl.col("interval_ns") == _DAY_NS
        )
        if (bars["ts_event"] % _DAY_NS != 0).any() or bars["ts_event"].is_duplicated().any():
            raise ValueError(
                f"{name} has two prices for one day, or a day that ends at an odd time"
            )
        if (bars["ts_available"] < bars["ts_event"]).any():
            raise ValueError(f"{name} has a price from before its day had ended")
        found = bars.filter(
            pl.col("close").cast(pl.Float64).is_between(0, float("inf"), closed="none"),
            pl.col("ts_available") <= pl.col("ts_event") + _LATE_NS,
        ).select(
            pl.lit(name).alias("coin"),
            (pl.col("ts_event") // _DAY_NS - 1).alias("day"),  # a bar ends at 00:00 the next day
            pl.col("close").cast(pl.Float64),
            pl.col("volume").cast(pl.Float64),
            pl.col("open", "high", "low").cast(pl.Float64),
        )
        pieces = _split(name, found) if venue == "BINANCE" else [(name, found)]
        names += [n for n, _ in pieces]
        ended |= {n for n, _ in pieces[:-1]}
        parts += [p for _, p in pieces]
    rows = pl.concat(parts)
    first = int(rows["day"].min())  # type: ignore[arg-type]
    close = np.full((int(rows["day"].max()) - first + 1, len(names)), np.nan)  # type: ignore[arg-type]
    usd, ohl = close.copy(), np.full((*close.shape, 3), np.nan)
    column = {n: i for i, n in enumerate(names)}
    at = (rows["day"].to_numpy() - first, np.array([column[c] for c in rows["coin"]]))
    close[at] = rows["close"].to_numpy()
    usd[at] = close[at] * rows["volume"].to_numpy()
    ohl[at] = rows["open", "high", "low"].to_numpy()
    start = date(1970, 1, 1) + timedelta(days=first)
    return Prices(tuple(names), start, close, usd, True, frozenset(ended), ohl)


def span(folder: Path, venue: str) -> tuple[date, date]:
    """The first and the last day of Bitcoin, which every exchange has. It reads only the dates."""
    bars = pl.scan_parquet(_files(folder, venue)["BTC"], hive_partitioning=False)
    ends = bars.filter(pl.col("interval_ns") == _DAY_NS).select(
        pl.col("ts_event").min().alias("first"), pl.col("ts_event").max().alias("last")
    )
    first, last = ends.collect().row(0)  # a bar ends at 00:00 the next day
    start = date(1970, 1, 1) - timedelta(days=1)
    return start + timedelta(days=first // _DAY_NS), start + timedelta(days=last // _DAY_NS)


def first_days(prices: Prices, count: int) -> Prices:
    """As if the later days had not happened yet."""
    ohl, fill, traded = (
        None if x is None else x[:count] for x in (prices.ohl, prices.fill, prices.traded)
    )
    close, usd = prices.close[:count], prices.usd[:count]
    return replace(prices, close=close, usd=usd, ohl=ohl, fill=fill, traded=traded)


def learn_from(better: Prices, trade: Prices, before: int) -> Prices:
    """The models see the prices of `better`, and we trade at those of `trade`. Only coins that both
    have, and at most this many days before the first day on which we could trade."""
    names = tuple(n for n in trade.names if n in better.names)
    if not names:
        raise ValueError("the two exchanges have no coin in common")
    ours = [trade.names.index(n) for n in names]
    theirs = [better.names.index(n) for n in names]
    skip = max((trade.first - better.first).days - before, 0)
    first = better.first + timedelta(days=skip)
    ends = [p.first + timedelta(days=len(p.close)) for p in (better, trade)]
    count, late = (min(ends) - first).days, (trade.first - first).days
    if late < 0 or count <= late:
        raise ValueError("the prices to learn from must begin first, and both need the same days")
    fill = np.full((count, len(names)), np.nan)
    traded = fill.copy()
    fill[late:] = trade.close[: count - late, ours]
    traded[late:] = trade.usd[: count - late, ours]
    days = slice(skip, skip + count)
    return Prices(
        names, first, better.close[days][:, theirs], better.usd[days][:, theirs], better.real,
        trade.renamed & set(names), None if better.ohl is None else better.ohl[days][:, theirs],
        fill, traded,
    )  # fmt: skip


def random_prices(seed: int, days: int = 1500, coins: int = 12) -> Prices:
    """Fair coin flips: on average no rule can win. One coin starts late, and one dies."""
    rng = np.random.default_rng(seed)
    size = rng.uniform(0.02, 0.05, coins)
    noise = 0.6 * rng.normal(size=(days, 1)) + 0.8 * rng.normal(size=(days, coins))
    close = 100 * np.exp(np.cumsum(noise * size - size**2 / 2, axis=0))
    usd = np.exp(rng.normal(size=(days, coins)) * 0.3) * np.geomspace(5e7, 2e6, coins)
    before = np.vstack([close[:1], close[:-1]])
    reach = np.exp(np.abs(rng.normal(size=(2, days, coins))) * size / 2)
    high, low = np.maximum(before, close) * reach[0], np.minimum(before, close) / reach[1]
    ohl = np.stack([before, high, low], axis=2)
    close[: days // 3, coins - 2] = usd[: days // 3, coins - 2] = np.nan
    close[days * 3 // 4 :, coins - 1] = usd[days * 3 // 4 :, coins - 1] = np.nan
    ohl[np.isnan(close)] = np.nan
    names = ("BTC", "ETH", *(f"COIN{n}" for n in range(2, coins)))
    return Prices(names, date(2020, 1, 1), close, usd, False, ohl=ohl)


def random_exchanges(seed: int, days: int = 1500, coins: int = 12) -> Prices:
    """Random prices to learn from, and a small exchange that follows them. There, coins come later,
    little is traded, and the closes of the smallest are often old or absent."""
    better = random_prices(seed, days, coins)
    rng = np.random.default_rng([seed, 1])
    small = np.geomspace(0.0005, 0.03, coins)  # how far its closes are from the real ones
    close = better.close * np.exp(rng.normal(size=better.close.shape) * small)
    close[rng.random(close.shape) < small * 5] = np.nan
    for coin in range(1, coins):
        close[: rng.integers(0, days // 3), coin] = np.nan
    usd = np.where(np.isfinite(close), better.usd * np.geomspace(0.1, 0.002, coins), np.nan)
    return replace(better, fill=close, traded=usd)
