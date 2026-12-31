"""Bar history and the read-only view that strategies receive."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from bot.kernel.bar_builder import aggregate_bars
from bot.types.base import NS_PER_HOUR, NS_PER_MINUTE, require
from bot.types.instruments import InstrumentSpec
from bot.types.kernel import Wish
from bot.types.market import BarEvent, BarStatus, DataOrigin, QuoteEvent
from bot.types.portfolio import AccountSnapshot

_RECENT_MINUTES_NS = 3 * NS_PER_HOUR  # kept beside hourly bars so a backfill can repair an hour

_PAST = (DataOrigin.BACKFILL, DataOrigin.HISTORICAL_FILE)


def _hour_of(ts: int) -> int:
    return -(-ts // NS_PER_HOUR) * NS_PER_HOUR


class BarStore:
    """One instrument. Minute bars, plus hourly bars when the strategy interval needs them."""

    def __init__(self, interval_ns: int, keep_intervals: int) -> None:
        self._hourly = interval_ns >= NS_PER_HOUR
        self._keep_ns = interval_ns * keep_intervals
        self._minutes: dict[int, BarEvent] = {}
        self._hours: dict[int, BarEvent] = {}
        self.last_available_ns: int | None = None
        self._last_close = 0
        # They only save time: what is stored after each bar does not depend on them.
        self._newest_minute = 0
        self._checked: int | None = None  # minutes up to here were judged, and some had to stay
        self._oldest_kept: int | None = None  # the oldest of those that stayed
        self._hours_changed = True
        self._joined: dict[tuple[int, int], BarEvent] = {}  # made from hours that did not change

    def add(self, bar: BarEvent) -> None:
        if bar.interval_ns == NS_PER_MINUTE:
            if not self._put(self._minutes, bar):
                return
            # An old bar that arrives now says nothing about the age of our newest data.
            if (
                bar.status is not BarStatus.MISSING
                and bar.origin not in _PAST
                and bar.ts_event > self._last_close
            ):
                self._last_close, self.last_available_ns = bar.ts_event, bar.ts_available
            if self._hourly:
                self._newest_minute = max(self._newest_minute, bar.ts_event)
                if self._checked is not None and bar.ts_event <= self._checked:
                    self._checked = None
                self._roll_hour(_hour_of(bar.ts_event))
        elif bar.interval_ns == NS_PER_HOUR and self._hourly:
            first = self.first_live_ns
            if bar.origin in _PAST and first is not None and bar.ts_event > first:
                return  # from the first live bar on, hours are built from minutes
            self._put_hour(bar)
        else:
            raise ValueError("only one-minute bars, or hourly bars for long intervals, are stored")
        self._trim_minutes()
        if self._hours_changed:
            self._trim(self._hours, self._keep_ns)
            self._hours_changed = False

    @property
    def first_live_ns(self) -> int | None:
        """Start of the oldest stored bar that we observed ourselves."""
        live = [
            b.ts_event - b.interval_ns
            for bars in (self._minutes, self._hours)
            for b in bars.values()
            if b.origin not in _PAST
        ]
        return min(live, default=None)

    def latest(self, interval_ns: int, count: int, now_ns: int) -> tuple[BarEvent, ...]:
        """The newest unbroken run of closed bars, oldest first."""
        use_hours = self._hourly and interval_ns % NS_PER_HOUR == 0
        source, part_ns = (
            (self._hours, NS_PER_HOUR) if use_hours else (self._minutes, NS_PER_MINUTE)
        )
        require(interval_ns > 0 and interval_ns % part_ns == 0, "interval is not supported")
        found: list[BarEvent] = []
        end = now_ns // interval_ns * interval_ns
        for close in range(end, end - count * interval_ns, -interval_ns):
            joined = self._joined.get((interval_ns, close))
            if joined is not None:
                found.append(joined)
                continue
            parts = [
                source.get(ts) for ts in range(close - interval_ns + part_ns, close + 1, part_ns)
            ]
            known = [p for p in parts if p is not None and p.ts_available <= now_ns]
            if len(known) == len(parts):
                found.append(aggregate_bars(known, interval_ns) if len(known) > 1 else known[0])
                if use_hours:
                    self._joined[interval_ns, close] = found[-1]
            elif found:
                break
        return tuple(reversed(found))

    def export(self) -> tuple[BarEvent, ...]:
        return tuple(b for _, b in sorted(self._minutes.items())) + tuple(
            b for _, b in sorted(self._hours.items())
        )

    def restore(
        self, bars: Sequence[BarEvent], last_close: int, last_available_ns: int | None
    ) -> None:
        self._minutes = {b.ts_event: b for b in bars if b.interval_ns == NS_PER_MINUTE}
        self._hours = {b.ts_event: b for b in bars if b.interval_ns == NS_PER_HOUR}
        self._last_close, self.last_available_ns = last_close, last_available_ns
        self._newest_minute = max(self._minutes, default=0)
        self._checked = self._oldest_kept = None
        self._hours_changed = True
        self._joined.clear()

    @property
    def last_close(self) -> int:
        return self._last_close

    @staticmethod
    def _put(store: dict[int, BarEvent], bar: BarEvent) -> bool:
        """Known bars never change; only a MISSING bar can be repaired."""
        old = store.get(bar.ts_event)
        if old is not None and (
            old.status is not BarStatus.MISSING or bar.status is BarStatus.MISSING
        ):
            return False
        store[bar.ts_event] = bar
        return True

    def _put_hour(self, bar: BarEvent) -> None:
        if self._put(self._hours, bar):
            self._hours_changed = True
            self._joined.clear()

    def _roll_hour(self, close: int) -> None:
        if close not in self._minutes:  # usual: the hour is not over yet
            return
        parts = []
        for ts in range(close - NS_PER_HOUR + NS_PER_MINUTE, close + 1, NS_PER_MINUTE):
            part = self._minutes.get(ts)
            if part is None:
                return
            parts.append(part)
        self._put_hour(aggregate_bars(parts, NS_PER_HOUR))

    def _trim_minutes(self) -> None:
        """With hourly bars, the minutes of an hour stay until that hour is complete."""
        if not self._hourly:
            self._trim(self._minutes, self._keep_ns)
            return
        newest = self._newest_minute
        recent, expired = newest - _RECENT_MINUTES_NS, newest - self._keep_ns
        # A minute that had to stay can go only when an hour changed or when it is too old.
        old: Sequence[int]
        if (
            self._checked is None
            or self._hours_changed
            or (self._oldest_kept is not None and self._oldest_kept <= expired)
        ):
            old, self._oldest_kept = [ts for ts in self._minutes if ts <= recent], None
        else:
            new = range(self._checked + NS_PER_MINUTE, recent + 1, NS_PER_MINUTE)
            few = len(new) < len(self._minutes)
            old = [ts for ts in (new if few else self._minutes) if ts in self._minutes]
            old = old if few else [ts for ts in old if self._checked < ts <= recent]
        for ts in old:
            hour = self._hours.get(_hour_of(ts))
            done = hour is not None and hour.status is not BarStatus.MISSING
            if done or ts <= expired:
                del self._minutes[ts]
            elif self._oldest_kept is None or ts < self._oldest_kept:
                self._oldest_kept = ts
        self._checked = recent

    @staticmethod
    def _trim(store: dict[int, BarEvent], keep_ns: int) -> None:
        if store:
            oldest = max(store) - keep_ns
            for ts in [ts for ts in store if ts <= oldest]:
                del store[ts]


class KernelContext:
    """Implements StrategyContext."""

    def __init__(
        self,
        now_ns: int,
        account: AccountSnapshot,
        instruments: Mapping[str, InstrumentSpec],
        bars: Mapping[str, BarStore],
        quotes: Mapping[str, QuoteEvent],
        wish: Wish | None = None,
    ) -> None:
        self._now_ns = now_ns
        self._account = account
        self._instruments = instruments
        self._bars = bars
        self._quotes = quotes
        self._wish = wish

    @property
    def now_ns(self) -> int:
        return self._now_ns

    @property
    def wish(self) -> Wish | None:
        return self._wish

    @property
    def account(self) -> AccountSnapshot:
        return self._account

    def instrument(self, instrument_id: str) -> InstrumentSpec:
        return self._instruments[instrument_id]

    def bars(self, instrument_id: str, interval_ns: int, count: int) -> Sequence[BarEvent]:
        return self._bars[instrument_id].latest(interval_ns, count, self._now_ns)

    def quote(self, instrument_id: str) -> QuoteEvent | None:
        return self._quotes.get(instrument_id)
