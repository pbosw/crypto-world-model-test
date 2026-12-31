"""Finds absent minutes, plans their repair and loads the history a strategy needs at start."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from msgspec.structs import replace

from bot.kernel.bar_builder import aggregate_bars
from bot.kernel.context import BarStore
from bot.storage.market_store import MarketStore
from bot.types.base import NS_PER_DAY, NS_PER_HOUR, NS_PER_MINUTE, NS_PER_SECOND
from bot.types.determinism import Clock
from bot.types.instruments import InstrumentSpec
from bot.types.market import BarEvent, BarStatus, DataOrigin, FeedState

HEALTHY_FOR_NS = 10 * NS_PER_SECOND
RETRY_NS = (NS_PER_MINUTE, 5 * NS_PER_MINUTE, 15 * NS_PER_MINUTE, NS_PER_HOUR)
MAX_GAP_NS = 6 * NS_PER_HOUR  # one repair; longer outages are repaired in pieces
OVERDUE_NS = NS_PER_HOUR
_PRICED = (BarStatus.TRADED, BarStatus.NO_TRADE)


@runtime_checkable
class HealthSource(Protocol):
    """Counters of a live source, for the health log only."""

    quote_counts: dict[str, int]
    trade_counts: dict[str, int]
    reconnects: int

    def queue_length(self) -> int: ...


@dataclass(frozen=True)
class Gap:
    instrument_id: str
    start_ns: int  # close time of the last good bar
    end_ns: int  # close time of the last missing bar


@dataclass(frozen=True)
class Repair:
    """What a repair or the start-up history brings back. gap is None for history."""

    gap: Gap | None
    bars: tuple[BarEvent, ...]
    problem: str = ""
    give_up: bool = False


@dataclass
class _Minute:
    since_ns: int
    tries: int = 0
    retry_ns: int = 0
    busy: bool = False
    given_up: bool = False
    reported: bool = False


class GapTracker:
    def __init__(self) -> None:
        self._missing: dict[str, dict[int, _Minute]] = {}
        self._repaired: dict[str, dict[int, None]] = {}
        self._last: dict[str, int] = {}
        self._states: dict[str, FeedState] = {}
        self._healthy_since: dict[str, int | None] = {}

    def on_bar(self, bar: BarEvent) -> None:
        if bar.interval_ns != NS_PER_MINUTE:
            return
        missing = self._missing.setdefault(bar.instrument_id, {})
        if bar.status is BarStatus.MISSING:
            missing.setdefault(bar.ts_event, _Minute(bar.ts_available))
        elif missing.pop(bar.ts_event, None) and bar.origin is DataOrigin.BACKFILL:
            self._repaired.setdefault(bar.instrument_id, {})[bar.ts_event] = None
        if bar.origin is DataOrigin.BACKFILL:
            return
        last = self._last.get(bar.instrument_id)
        if last is not None and bar.ts_event > last + NS_PER_MINUTE:
            self.expect(bar.instrument_id, last, bar.ts_event - NS_PER_MINUTE, bar.ts_available)
        self._last[bar.instrument_id] = max(last or 0, bar.ts_event)

    def expect(self, instrument_id: str, start_ns: int, end_ns: int, now_ns: int) -> None:
        """Minutes with start_ns < close <= end_ns that no bar was received for."""
        missing = self._missing.setdefault(instrument_id, {})
        for close in range(start_ns + NS_PER_MINUTE, end_ns + 1, NS_PER_MINUTE):
            missing.setdefault(close, _Minute(now_ns))
        self._last[instrument_id] = max(self._last.get(instrument_id, 0), end_ns)

    def on_feed_state(self, instrument_id: str, state: FeedState) -> None:
        self._states[instrument_id] = state
        self._healthy_since[instrument_id] = None

    def ready(self, now_ns: int) -> tuple[Gap, ...]:
        """Gaps to repair now. Each stays reserved until its bars arrive or failed() is called."""
        found = []
        for instrument_id, missing in sorted(self._missing.items()):
            if self._states.get(instrument_id) is not FeedState.HEALTHY:
                continue
            since = self._healthy_since.get(instrument_id)
            if since is None:
                self._healthy_since[instrument_id] = since = now_ns
            if now_ns - since < HEALTHY_FOR_NS:
                continue
            due = [
                close
                for close, m in sorted(missing.items())
                if not m.busy and not m.given_up and m.retry_ns <= now_ns
            ]
            for start, end in _runs(due):
                found.append(Gap(instrument_id, start, end))
            for close in due:
                missing[close].busy = True
        return tuple(found)

    def failed(self, gap: Gap, now_ns: int, *, give_up: bool = False) -> None:
        """Minutes of the gap that arrived meanwhile are no longer missing and stay untouched."""
        for minute in self._inside(gap):
            minute.busy = False
            minute.given_up = give_up
            minute.retry_ns = now_ns + RETRY_NS[min(minute.tries, len(RETRY_NS) - 1)]
            minute.tries += 1

    def is_open(self, gap: Gap) -> bool:
        return bool(self._inside(gap))

    def overdue(self, now_ns: int) -> tuple[Gap, ...]:
        """Gaps that have been open for an hour, each reported once."""
        found = []
        for instrument_id, missing in sorted(self._missing.items()):
            late = [
                c
                for c, m in sorted(missing.items())
                if not m.reported and now_ns - m.since_ns >= OVERDUE_NS
            ]
            found += [Gap(instrument_id, start, end) for start, end in _runs(late, None)]
            for close in late:
                missing[close].reported = True
        return tuple(found)

    def state(self, instrument_id: str) -> FeedState | None:
        return self._states.get(instrument_id)

    def counts(self, instrument_id: str, now_ns: int) -> tuple[int, int, int]:
        """Missing and repaired minutes of the last 24 hours, and the number of open gaps."""
        recent = now_ns - NS_PER_DAY
        missing = self._missing.get(instrument_id, {})
        repaired = self._repaired.get(instrument_id, {})
        for close in [c for c in repaired if c <= recent]:
            del repaired[close]
        return (
            sum(c > recent for c in missing),
            len(repaired),
            len(list(_runs(sorted(missing), None))),
        )

    def _inside(self, gap: Gap) -> list[_Minute]:
        missing = self._missing.get(gap.instrument_id, {})
        return [m for c, m in missing.items() if gap.start_ns < c <= gap.end_ns]


def _runs(closes: Sequence[int], limit_ns: int | None = MAX_GAP_NS) -> Iterable[tuple[int, int]]:
    """(start, end) for each unbroken run of minutes, cut into pieces of at most limit_ns."""
    start = end = 0
    for close in closes:
        if start and close == end + NS_PER_MINUTE and (not limit_ns or close - start <= limit_ns):
            end = close
            continue
        if start:
            yield start, end
        start, end = close - NS_PER_MINUTE, close
    if start:
        yield start, end


def plan_warmup(
    now_ns: int, bar_interval_ns: int, lookback_bars: int, stored: tuple[int, int] | None
) -> tuple[tuple[int, int], ...]:
    """Ranges of finished bars that a decision needs and `stored` does not cover. For long
    intervals the current hour is left out, because it is repaired from trades."""
    part = NS_PER_HOUR if bar_interval_ns >= NS_PER_HOUR else NS_PER_MINUTE
    end = now_ns // part * part
    start = now_ns // bar_interval_ns * bar_interval_ns - (lookback_bars + 1) * bar_interval_ns
    if stored is None or stored[1] <= start or stored[0] - part >= end:
        return ((start, end),)
    first = -(-(stored[0] - NS_PER_MINUTE) // part) * part
    last = stored[1] // part * part
    ranges = ((start, min(first, end)), (max(last, start), end))
    return tuple(r for r in ranges if r[0] < r[1])


@runtime_checkable
class NoteSource(Protocol):
    """A market data source that reports problems which are not events."""

    def take_notes(self) -> tuple[tuple[str, str], ...]:
        """Instrument and text of each new problem."""
        ...


class HistoryLoader:
    """Start-up history: first the kernel's own bars, then Parquet, then hourly candles. What is
    left is registered with the tracker and repaired from trades."""

    def __init__(
        self,
        store: MarketStore,
        hourly: Callable[[InstrumentSpec], Awaitable[Sequence[BarEvent]]],
        clock: Clock,
        bar_interval_ns: int,
        lookback_bars: int,
    ) -> None:
        self._store = store
        self._hourly = hourly
        self._clock = clock
        self._interval = bar_interval_ns
        self._lookback = lookback_bars

    def plan(
        self, instrument_id: str, bars: BarStore, tracker: GapTracker
    ) -> tuple[list[BarEvent], tuple[tuple[int, int], ...]]:
        """Stored bars to load now, and the ranges to request as hourly candles."""
        now = self._clock.now_ns()
        ((start, end),) = plan_warmup(now, self._interval, self._lookback, None)
        long = self._interval >= NS_PER_HOUR
        have = {b.ts_event for b in bars.export() if b.status in _PRICED}
        hours = {
            b.ts_event
            for b in bars.export()
            if b.interval_ns == NS_PER_HOUR and b.status in _PRICED
        }
        saved = [
            replace(b, ts_available=now, origin=DataOrigin.HISTORICAL_FILE)
            for b in self._store.read_bars(instrument_id, NS_PER_MINUTE, start, now)
            if b.status is not BarStatus.MISSING
        ]
        loaded: list[BarEvent] = []
        first_live = bars.first_live_ns
        by_trades = start
        if long:
            by_trades = end
            if first_live is not None:
                by_trades = min(end, first_live // NS_PER_HOUR * NS_PER_HOUR)
            by_hour: dict[int, list[BarEvent]] = {}
            for bar in saved:
                close = -(-bar.ts_event // NS_PER_HOUR) * NS_PER_HOUR
                if close <= by_trades and close not in hours:
                    by_hour.setdefault(close, []).append(bar)
            for close, parts in by_hour.items():
                if len(parts) == 60:
                    loaded.append(aggregate_bars(parts, NS_PER_HOUR))
                    hours.add(close)
        minutes = [b for b in saved if b.ts_event > by_trades and b.ts_event not in have]
        loaded += minutes
        have |= {b.ts_event for b in minutes}
        last_minute = now // NS_PER_MINUTE * NS_PER_MINUTE
        absent = [
            c
            for c in range(by_trades + NS_PER_MINUTE, last_minute + 1, NS_PER_MINUTE)
            if c not in have and not (long and -(-c // NS_PER_HOUR) * NS_PER_HOUR in hours)
        ]
        for low, high in _runs(absent, None):
            tracker.expect(instrument_id, low, high, now)
        wanted = [
            c for c in range(start + NS_PER_HOUR, by_trades + 1, NS_PER_HOUR) if c not in hours
        ]
        ranges = [(c - NS_PER_HOUR, c) for c in wanted] if long else []
        return loaded, tuple(ranges)

    async def request(
        self, spec: InstrumentSpec, ranges: Sequence[tuple[int, int]]
    ) -> tuple[BarEvent, ...]:
        closes = {end for _, end in ranges}
        return tuple(b for b in await self._hourly(spec) if b.ts_event in closes)
