"""One-minute bars from trades. A minute we did not fully observe is MISSING, never guessed."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from bot.types.base import NS_PER_MINUTE, NS_PER_SECOND, require
from bot.types.market import BarEvent, BarStatus, DataOrigin, FeedState, TradeEvent

CLOSE_DELAY_NS = 2 * NS_PER_SECOND


@dataclass(slots=True)
class _Partial:
    first_ts: int
    last_ts: int
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    count: int


def _minute_close(ts: int) -> int:
    return -(-ts // NS_PER_MINUTE) * NS_PER_MINUTE


class MinuteBarBuilder:
    def __init__(self, instrument_id: str, origin: DataOrigin) -> None:
        self._instrument_id = instrument_id
        self._origin = origin
        self._next_close: int | None = None
        self._partials: dict[int, _Partial] = {}
        self._previous_close: Decimal | None = None
        self._unhealthy_since: int | None = 0  # unknown counts as unhealthy
        self._unhealthy: list[tuple[int, int]] = []

    def is_closed(self, ts: int) -> bool:
        """True when a trade at ts belongs to a bar that can no longer change."""
        return self._next_close is not None and _minute_close(ts) < self._next_close

    def on_trade(self, trade: TradeEvent) -> tuple[BarEvent, ...]:
        """Bars close only in on_time, so this never returns one."""
        ts, close = trade.ts_event, _minute_close(trade.ts_event)
        if self._next_close is None:
            self._next_close = close
        if close < self._next_close:
            return ()
        part = self._partials.get(close)
        if part is None:
            p = trade.price
            self._partials[close] = _Partial(ts, ts, p, p, p, p, trade.quantity, 1)
            return ()
        if ts < part.first_ts:
            part.first_ts, part.open = ts, trade.price
        if ts >= part.last_ts:
            part.last_ts, part.close = ts, trade.price
        part.high = max(part.high, trade.price)
        part.low = min(part.low, trade.price)
        part.volume += trade.quantity
        part.count += 1
        return ()

    def on_feed_state(self, state: FeedState, ts: int) -> None:
        self._start(ts)
        if state is not FeedState.HEALTHY:
            if self._unhealthy_since is None:
                self._unhealthy_since = ts
        elif self._unhealthy_since is not None:
            # A recovery dated at the start of the outage means that nothing was lost.
            if ts > self._unhealthy_since:
                self._unhealthy.append((self._unhealthy_since, ts))
            self._unhealthy_since = None

    def on_time(self, now_ns: int) -> tuple[BarEvent, ...]:
        self._start(now_ns)
        assert self._next_close is not None
        bars = []
        while now_ns >= self._next_close + CLOSE_DELAY_NS:
            bars.append(self._finish(self._next_close, now_ns))
            self._next_close += NS_PER_MINUTE
        return tuple(bars)

    def _start(self, ts: int) -> None:
        if self._next_close is None:
            self._next_close = (ts // NS_PER_MINUTE + 1) * NS_PER_MINUTE

    def _finish(self, close: int, now_ns: int) -> BarEvent:
        start = close - NS_PER_MINUTE
        part = self._partials.pop(close, None)
        observed = (self._unhealthy_since is None or self._unhealthy_since >= close) and not any(
            begin < close and end > start for begin, end in self._unhealthy
        )
        self._unhealthy = [span for span in self._unhealthy if span[1] > close]
        prices: tuple[Decimal | None, ...]
        if observed and part is not None:
            status = BarStatus.TRADED
            prices = (part.open, part.high, part.low, part.close)
        elif observed and self._previous_close is not None:
            status, prices = BarStatus.NO_TRADE, (self._previous_close,) * 4
        else:
            status, prices = BarStatus.MISSING, (None,) * 4
        # After a gap the old close is no longer known to be the current price.
        self._previous_close = prices[3]
        traded = part if status is BarStatus.TRADED else None
        return BarEvent(
            instrument_id=self._instrument_id,
            ts_event=close,
            ts_available=now_ns,
            origin=self._origin,
            interval_ns=NS_PER_MINUTE,
            status=status,
            open=prices[0],
            high=prices[1],
            low=prices[2],
            close=prices[3],
            volume=traded.volume if traded else Decimal(0),
            trade_count=traded.count if traded else 0,
        )


def aggregate_bars(bars: Sequence[BarEvent], interval_ns: int) -> BarEvent:
    """Combine consecutive bars that cover the interval exactly, oldest first."""
    require(len(bars) > 0, "no bars to aggregate")
    first, last, part_ns = bars[0], bars[-1], bars[0].interval_ns
    require(len(bars) * part_ns == interval_ns, "bars do not cover the interval")
    require(last.ts_event % interval_ns == 0, "bars do not align to the interval")
    for index, bar in enumerate(bars):
        require(
            bar.instrument_id == first.instrument_id
            and bar.interval_ns == part_ns
            and bar.ts_event == first.ts_event + index * part_ns,
            "bars must be consecutive and from one instrument",
        )
    traded = [b for b in bars if b.status is BarStatus.TRADED]
    prices: tuple[Decimal | None, ...]
    if any(b.status is BarStatus.MISSING for b in bars):
        status, prices, traded = BarStatus.MISSING, (None,) * 4, []
    elif not traded:
        status, prices = BarStatus.NO_TRADE, (last.close,) * 4
    else:
        status = BarStatus.TRADED
        prices = (
            traded[0].open,
            max(b.high for b in traded if b.high is not None),
            min(b.low for b in traded if b.low is not None),
            traded[-1].close,
        )
    return BarEvent(
        instrument_id=first.instrument_id,
        ts_event=last.ts_event,
        ts_available=max(b.ts_available for b in bars),
        origin=last.origin,
        interval_ns=interval_ns,
        status=status,
        open=prices[0],
        high=prices[1],
        low=prices[2],
        close=prices[3],
        volume=sum((b.volume for b in traded), Decimal(0)),
        trade_count=sum(b.trade_count for b in traded),
    )
