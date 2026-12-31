import asyncio
import json
import sqlite3
import threading
from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from msgspec.structs import replace

from bot.kernel.changes import KernelChanges
from bot.storage import files
from bot.storage.market_store import MarketStore
from bot.types.base import NS_PER_MINUTE, NS_PER_SECOND
from bot.types.kernel import AnyKernelInput, MarketInput
from bot.types.market import AnyMarketEvent, BarEvent, BarStatus, DataOrigin, FeedState
from bot.types.orders import OrderState

T0 = 1_798_761_600 * NS_PER_SECOND


async def play(
    shell: Any, adapter: Any, clock: Any, events: list[AnyMarketEvent], until: int
) -> None:
    for second in range(1, until):
        clock.advance_to(T0 + second * NS_PER_SECOND)
        while events and events[0].ts_available <= clock.now_ns():
            await shell.on_event(events.pop(0))
        for report in adapter._venue.due_reports(clock.now_ns()):
            await shell.on_report(report)
        await shell.on_timer()


def test_orders_are_stored_as_submitted_before_they_are_sent(
    tmp_path: Path, build: Any, events: list[AnyMarketEvent]
) -> None:
    shell, store, adapter, clock, logs = build(tmp_path)
    asyncio.run(play(shell, adapter, clock, events, 600))
    assert len(adapter.stored) >= 2
    assert set(adapter.stored) == {OrderState.SUBMITTED.value}
    assert "fill" in {json.loads(line)["event"] for line in logs}
    # The stored checkpoint and the journal describe the same state.
    shell._save_checkpoint()
    saved = store.load_checkpoint()
    assert saved is not None
    assert saved[1] == shell.kernel.export_state()
    assert shell._journal.last_seq() == saved[0]


def test_storage_error_stops_the_process(
    tmp_path: Path, build: Any, events: list[AnyMarketEvent]
) -> None:
    shell, store, _, _, logs = build(tmp_path)

    def fail(item: AnyKernelInput, changes: KernelChanges) -> None:
        raise sqlite3.OperationalError("disk full")

    store.commit = fail

    async def run() -> None:
        async with asyncio.timeout(5):
            await shell.run(asyncio.Event())

    with pytest.raises(sqlite3.OperationalError):
        asyncio.run(run())
    assert json.loads(logs[-1])["level"] == "CRITICAL"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="a stop during the hourly write loses bars, or leaves a Parquet file that is unreadable",
)
def test_known_defect_a_stop_during_the_hourly_write_keeps_every_bar(
    tmp_path: Path, build: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    shell, *_ = build(tmp_path)
    name = shell.kernel.instruments[0].instrument_id
    store = shell._market_store = MarketStore(tmp_path / "market")
    empty = BarEvent(
        instrument_id=name,
        ts_event=T0,
        ts_available=T0,
        origin=DataOrigin.LIVE,
        interval_ns=NS_PER_MINUTE,
        status=BarStatus.MISSING,
        open=None,
        high=None,
        low=None,
        close=None,
        volume=Decimal(0),
        trade_count=0,
    )
    ends = [T0 + n * NS_PER_MINUTE for n in range(1, 11)]
    bars = [replace(empty, ts_event=t, ts_available=t) for t in ends]
    writing, ended, sync = threading.Event(), threading.Event(), files.fsync

    def slow(path: Path) -> None:
        if not writing.is_set():  # only the hourly write, which is the first
            writing.set()
            ended.wait(2)
        sync(path)

    monkeypatch.setattr(files, "fsync", slow)

    async def run() -> None:
        stop = asyncio.Event()
        shell._jobs.put_nowait(bars[:5])
        core = asyncio.create_task(shell.run(stop))
        assert await asyncio.to_thread(writing.wait, 10) or pytest.fail("nothing was written")
        shell._unsaved = bars[5:]
        stop.set()
        await asyncio.gather(core, return_exceptions=True)
        ended.set()

    asyncio.run(run())
    folder = store._folder(name, T0 // (86_400 * NS_PER_SECOND))
    try:
        found = sorted(ts for _, ts in store._read_day(folder))
    except pl.exceptions.PolarsError:
        found = []  # the file is there, and nobody can read it
    assert found == ends


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="an input that the kernel refuses is in the journal already, so every restart fails",
)
def test_known_defect_a_refused_input_does_not_block_the_restart(
    tmp_path: Path, build: Any, events: list[AnyMarketEvent]
) -> None:
    shell, *_ = build(tmp_path)
    good = MarketInput(seq=shell._next_seq(), ts=events[0].ts_available, event=events[0])
    asyncio.run(shell._give(good))
    shell._journal.sync()
    build(tmp_path, T0 + NS_PER_SECOND)  # with good inputs alone it starts again

    unknown = replace(events[0], instrument_id="NEW-USD.SPOT.KRAKEN")
    with pytest.raises((KeyError, ValueError, RuntimeError)):
        asyncio.run(shell._give(replace(good, seq=shell._next_seq(), event=unknown)))
    shell._journal.sync()
    try:
        build(tmp_path, T0 + 2 * NS_PER_SECOND)
    except Exception as error:
        problem = repr(error)
    else:
        problem = ""
    assert not problem


def test_feeds_are_lost_only_while_a_market_is_open(tmp_path: Path, build: Any) -> None:
    shell = build(tmp_path)[0]
    assert shell.feeds_lost  # unknown is not healthy
    first = shell.kernel.instruments[0].instrument_id
    for spec in shell.kernel.instruments:
        shell._tracker.on_feed_state(spec.instrument_id, FeedState.HEALTHY)
    shell.kernel._alarms.clear()
    assert not shell.feeds_lost
    shell.kernel._alarms[f"quote:{first}"] = None
    assert shell.feeds_lost
    del shell.kernel._alarms[f"quote:{first}"]
    shell._tracker.on_feed_state(first, FeedState.STALE)
    assert shell.feeds_lost
    shell._tracker.on_feed_state(first, FeedState.MAINTENANCE)
    assert not shell.feeds_lost  # closed hours need no person
