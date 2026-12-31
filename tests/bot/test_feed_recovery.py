import asyncio
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from msgspec.structs import replace

from bot.kernel.context import BarStore
from bot.kernel.data_gate import DataGate
from bot.live.feed_recovery import Gap, GapTracker, plan_warmup
from bot.types.base import NS_PER_DAY, NS_PER_HOUR, NS_PER_MINUTE, NS_PER_SECOND, decode
from bot.types.determinism import LogicalClock
from bot.types.instruments import InstrumentSpec
from bot.types.market import (
    AnyMarketEvent,
    BarEvent,
    BarStatus,
    DataOrigin,
    FeedState,
    FeedStatusEvent,
    TradeEvent,
)
from bot.venues.kraken_rest import KrakenRest, backfill

ROOT = Path(__file__).resolve().parents[2]
SPEC = decode(
    (ROOT / "tests/fixtures/instruments.jsonl").read_text().splitlines()[0], InstrumentSpec
)
BTC = SPEC.instrument_id
T0 = 1_798_761_600 * NS_PER_SECOND
MINUTE = NS_PER_MINUTE


class Pages(KrakenRest):
    """Trades in Kraken's REST format, three per page."""

    def __init__(self, trades: list[TradeEvent]) -> None:
        super().__init__()
        self.trades = trades

    async def get(self, path: str, **params: str) -> Any:
        since = int(params["since"])
        page = [t for t in self.trades if t.ts_event >= since][:3]  # repeats the last one
        rows = [
            [
                str(t.price),
                str(t.quantity),
                Decimal(t.ts_event) / NS_PER_SECOND,
                "b",
                "l",
                "",
                int(t.venue_trade_id),
            ]
            for t in page
        ]
        return rows, str(page[-1].ts_event if page else since)


def trade(number: int, ts: int) -> TradeEvent:
    return TradeEvent(
        instrument_id=BTC,
        ts_event=ts,
        ts_available=ts,
        origin=DataOrigin.LIVE,
        venue_trade_id=str(number),
        price=Decimal(100 + number * 7 % 5),
        quantity=Decimal("0.1"),
    )


TRADES = [
    trade(n, T0 + n * 13 * NS_PER_SECOND + 1)
    for n in range(60)
    if not 300 < n * 13 < 370  # one minute without trades inside the outage
]


def feed(state: FeedState, second: int) -> FeedStatusEvent:
    ts = T0 + second * NS_PER_SECOND
    return FeedStatusEvent(
        instrument_id=BTC,
        ts_event=ts,
        ts_available=ts,
        origin=DataOrigin.LIVE,
        state=state,
        detail="",
    )


def live_bars(outage: tuple[int, int] | None) -> list[BarEvent]:
    """Bars of 12 minutes. During the outage, in seconds, no trade arrives."""
    gate, found = DataGate([SPEC]), list[AnyMarketEvent]()
    gate.on_event(feed(FeedState.HEALTHY, 0))
    waiting = list(TRADES)
    for second in range(1, 723):
        now = T0 + second * NS_PER_SECOND
        if outage is not None and second == outage[0]:
            gate.on_event(feed(FeedState.DISCONNECTED, second))
        if outage is not None and second == outage[1]:
            gate.on_event(feed(FeedState.HEALTHY, second))
        while waiting and waiting[0].ts_event <= now:
            item = waiting.pop(0)
            if outage is None or not outage[0] <= second < outage[1]:
                gate.on_event(item)
        found += gate.on_time(now).accepted
    return [b for b in found if isinstance(b, BarEvent)]


def test_repair_equals_an_uninterrupted_feed() -> None:
    tracker, store, clock = GapTracker(), BarStore(MINUTE, 30), LogicalClock(T0 + 740 * 10**9)
    tracker.on_feed_state(BTC, FeedState.HEALTHY)
    broken = live_bars((130, 430))
    for bar in broken:
        tracker.on_bar(bar)
        store.add(bar)
    assert tracker.ready(clock.now_ns()) == ()  # healthy for ten seconds first
    clock.advance_to(clock.now_ns() + 10 * NS_PER_SECOND)
    (gap,) = tracker.ready(clock.now_ns())
    assert gap == Gap(BTC, T0 + 2 * MINUTE, T0 + 8 * MINUTE)
    age = store.last_available_ns
    for bar in asyncio.run(backfill(Pages(TRADES), clock, SPEC, gap.start_ns, gap.end_ns)):
        tracker.on_bar(bar)
        store.add(bar)
    assert not tracker.is_open(gap)
    assert tracker.counts(BTC, clock.now_ns()) == (0, 6, 0)
    assert store.last_available_ns == age  # old data does not look fresh

    def plain(bars: Any) -> list[BarEvent]:
        return [replace(b, ts_available=b.ts_event, origin=DataOrigin.LIVE) for b in bars]

    assert plain(store.export()) == plain(live_bars(None))
    assert BarStatus.NO_TRADE in {b.status for b in store.export()}


def test_no_bars_without_proven_coverage() -> None:
    end = T0 + 13 * MINUTE  # after the last trade
    early, late = LogicalClock(end + 4 * NS_PER_SECOND), LogicalClock(end + 5 * NS_PER_SECOND)
    assert asyncio.run(backfill(Pages(TRADES), early, SPEC, T0 + 11 * MINUTE, end)) == ()
    assert len(asyncio.run(backfill(Pages(TRADES), late, SPEC, T0 + 11 * MINUTE, end))) == 2


def test_failed_repair_waits_longer_each_time() -> None:
    tracker, now = GapTracker(), T0
    tracker.on_feed_state(BTC, FeedState.HEALTHY)
    tracker.expect(BTC, T0 - 5 * MINUTE, T0, T0)
    tracker.ready(now)
    now += 10 * NS_PER_SECOND
    for minutes in (1, 5, 15, 60, 60):
        (gap,) = tracker.ready(now)
        assert tracker.ready(now) == ()
        tracker.failed(gap, now)
        assert tracker.ready(now + minutes * MINUTE - 1) == ()
        now += minutes * MINUTE
    assert len(tracker.overdue(now)) == 1
    assert tracker.overdue(now) == ()


def test_hour_is_rebuilt_after_its_last_minute_is_repaired() -> None:
    store = BarStore(NS_PER_DAY, 31)

    def minute(n: int, *, missing: bool = False, origin: DataOrigin = DataOrigin.LIVE) -> BarEvent:
        price = None if missing else Decimal(100)
        return BarEvent(
            instrument_id=BTC,
            ts_event=T0 + n * MINUTE,
            ts_available=T0 + n * MINUTE,
            origin=origin,
            interval_ns=MINUTE,
            status=BarStatus.MISSING if missing else BarStatus.TRADED,
            open=price,
            high=price,
            low=price,
            close=price,
            volume=Decimal(0 if missing else 1),
            trade_count=0 if missing else 1,
        )

    for n in range(1, 6 * 60 + 1):
        store.add(minute(n, missing=n == 30))
    first = T0 + NS_PER_HOUR
    assert store.latest(NS_PER_HOUR, 6, T0 + 6 * NS_PER_HOUR)[0].status is BarStatus.MISSING
    assert sum(b.ts_event <= first for b in store.export() if b.interval_ns == MINUTE) == 60
    store.add(minute(30, origin=DataOrigin.BACKFILL))
    hours = store.latest(NS_PER_HOUR, 6, T0 + 6 * NS_PER_HOUR)
    assert (hours[0].status, hours[0].volume) == (BarStatus.TRADED, Decimal(60))
    assert not [b for b in store.export() if b.interval_ns == MINUTE and b.ts_event <= first]
    # Hourly candles are only for hours before the first live bar.
    old = replace(hours[0], origin=DataOrigin.BACKFILL, volume=Decimal(5))
    store.add(replace(old, ts_event=T0 + 9 * NS_PER_HOUR, ts_available=T0 + 9 * NS_PER_HOUR))
    store.add(replace(old, ts_event=T0))
    closes = [b.ts_event for b in store.export() if b.interval_ns == NS_PER_HOUR]
    assert closes == [T0 + n * NS_PER_HOUR for n in range(7)]


@pytest.mark.parametrize("hour", [0, 23])
def test_warmup_needs_at_most_719_hours(hour: int) -> None:
    now = T0 + hour * NS_PER_HOUR + 59 * MINUTE
    ((start, end),) = plan_warmup(now, NS_PER_DAY, 28, None)
    assert (end - start) // NS_PER_HOUR == 29 * 24 + hour <= 719
    stored = (start + MINUTE, end - 5 * NS_PER_HOUR)
    assert plan_warmup(now, NS_PER_DAY, 28, stored) == ((end - 5 * NS_PER_HOUR, end),)
