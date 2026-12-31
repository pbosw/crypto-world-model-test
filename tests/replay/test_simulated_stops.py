"""Stops the core at chosen points and restarts it on the same files. No process is killed."""

import asyncio
import json
import os
import sqlite3
import time
from collections import Counter
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import contextmanager
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any

import pytest
from msgspec.structs import replace

from bot.kernel.changes import KernelChanges
from bot.kernel.data_gate import DataGate
from bot.kernel.kernel import TradingKernel
from bot.kernel.risk_engine import StandardRiskEngine
from bot.kernel.sim_venue import SimVenue
from bot.kernel.strategies import make_strategy
from bot.live.shell import QUEUE_LIMIT, CoreShell, SimExecutionAdapter
from bot.live.system_clock import SystemClock
from bot.replay import run_replay
from bot.storage.journal import Journal
from bot.storage.recovery import recover, restore_venue
from bot.storage.store import CoreStore, RunInfo
from bot.types.base import NS_PER_HOUR, NS_PER_MINUTE, NS_PER_SECOND, decode, encode
from bot.types.config import AppConfig, load_config
from bot.types.determinism import Clock, LogicalClock, SeededRngFactory
from bot.types.instruments import InstrumentSpec
from bot.types.kernel import AnyKernelEffect, AnyKernelInput, SubmitEffect, TimerInput
from bot.types.market import (
    AnyMarketEvent,
    BarEvent,
    BarStatus,
    DataOrigin,
    FeedState,
    FeedStatusEvent,
    QuoteEvent,
    TradeEvent,
)
from bot.types.orders import (
    ExecutionReport,
    OrderEventKind,
    OrderIntent,
    OrderState,
    TimeInForce,
)
from bot.types.risk import KillCommand, KillState, RiskReason

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures"
CONFIG = load_config([ROOT / "config/base.toml", ROOT / "config/smoke.toml", ROOT / "none"])
SPECS = [
    decode(line, InstrumentSpec)
    for line in (FIXTURES / "instruments.jsonl").read_text().splitlines()[:2]
]
BTC = SPECS[0].instrument_id
T0 = 1_798_761_600 * NS_PER_SECOND
END_NS = T0 + 30 * NS_PER_MINUTE  # the first half hour holds every kind of order
PAUSE_NS = T0 + 25 * NS_PER_MINUTE


class StopPoint(StrEnum):
    AFTER_JOURNAL_APPEND = "AFTER_JOURNAL_APPEND"
    AFTER_HANDLE = "AFTER_HANDLE"
    AFTER_JOURNAL_SYNC = "AFTER_JOURNAL_SYNC"
    INSIDE_COMMIT = "INSIDE_COMMIT"
    AFTER_COMMIT = "AFTER_COMMIT"
    AFTER_SUBMIT = "AFTER_SUBMIT"
    AFTER_CHECKPOINT = "AFTER_CHECKPOINT"


class SimulatedStop(BaseException): ...


class Plan:
    """Counts how often each point was passed and stops at the chosen one."""

    def __init__(self, stop_at: StopPoint | None = None, occurrence: int = 0) -> None:
        self.stop_at, self.occurrence = stop_at, occurrence
        self.seen: Counter[StopPoint] = Counter()

    def reached(self, point: StopPoint) -> None:
        self.seen[point] += 1
        if point is self.stop_at and self.seen[point] == self.occurrence:
            raise SimulatedStop(point)


class PlannedStore(CoreStore):
    plan = Plan()
    committing = full_disk = filling = False
    refused: tuple[str, ...] = ()  # the orders that the full disk could not store

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with super()._transaction() as db:
            yield db
            if self.committing:
                self.plan.reached(StopPoint.INSIDE_COMMIT)
            if self.filling:  # the orders fit in half-empty pages, so ask for more than is left
                db.execute("CREATE TABLE filler AS SELECT zeroblob(1000000)")

    def commit(self, item: AnyKernelInput, changes: KernelChanges) -> None:
        if self.full_disk and changes.orders:
            pages = self._db.execute("PRAGMA page_count").fetchone()[0]
            self._db.execute(f"PRAGMA max_page_count = {pages}")
            self.filling = True
            self.refused = tuple(o.intent.client_order_id for o in changes.orders)
        self.committing = True
        super().commit(item, changes)
        self.committing = False
        self.plan.reached(StopPoint.AFTER_COMMIT)

    def save_checkpoint(self, last_seq: int, state: bytes, saved_ns: int) -> None:
        super().save_checkpoint(last_seq, state, saved_ns)
        self.plan.reached(StopPoint.AFTER_CHECKPOINT)


class PlannedJournal(Journal):
    plan = Plan()
    synced: tuple[Path, int] | None = None

    def append(self, item: AnyKernelInput) -> None:
        super().append(item)
        self.plan.reached(StopPoint.AFTER_JOURNAL_APPEND)

    def sync(self) -> None:
        super().sync()
        if self._path is not None:
            self.synced = self._path, self._path.stat().st_size
        self.plan.reached(StopPoint.AFTER_JOURNAL_SYNC)

    def drop(self, *, cut: bool) -> None:
        """With cut, everything since the last fsync is lost."""
        path, file = self._path, self._file
        if file is not None:
            file.close()
        if cut and path is not None:
            kept = self.synced[1] if self.synced is not None and self.synced[0] == path else 0
            os.truncate(path, kept)


class PlannedKernel(TradingKernel):
    plan = Plan()
    ordering = False

    def handle(self, item: AnyKernelInput) -> tuple[AnyKernelEffect, ...]:
        effects = super().handle(item)
        self.ordering = any(isinstance(e, SubmitEffect) for e in effects)
        self.plan.reached(StopPoint.AFTER_HANDLE)
        return effects


class LoggingAdapter(SimExecutionAdapter):
    """Writes every order the venue sees to venue.jsonl, with its stored state."""

    def __init__(self, folder: Path, venue: SimVenue, clock: Clock, plan: Plan) -> None:
        super().__init__(venue, clock)
        self.folder, self.plan = folder, plan

    async def submit(self, intent: OrderIntent) -> None:
        with sqlite3.connect(self.folder / "core.sqlite") as reader:
            row = reader.execute(
                "SELECT state FROM orders WHERE client_order_id = ?", (intent.client_order_id,)
            ).fetchone()
        note = {"id": intent.client_order_id, "state": row[0] if row else None}
        with (self.folder / "venue.jsonl").open("a") as log:
            log.write(json.dumps(note) + "\n")
        await super().submit(intent)
        self.plan.reached(StopPoint.AFTER_SUBMIT)


class Source:
    latency_ns: int | None = None
    burst: tuple[AnyMarketEvent, ...] = ()

    async def connect(self, instruments: Sequence[InstrumentSpec]) -> None: ...

    async def events(self) -> AsyncIterator[AnyMarketEvent]:
        for event in self.burst:
            yield event
        await asyncio.Event().wait()

    async def backfill(
        self, instrument: InstrumentSpec, start_ns: int, end_ns: int
    ) -> Sequence[BarEvent]:
        return ()

    def min_latency_ns(self) -> int | None:
        return self.latency_ns

    async def close(self) -> None: ...


def make_kernel(config: AppConfig, specs: Sequence[InstrumentSpec], start: int) -> TradingKernel:
    strategy, risk = make_strategy(config.strategy), StandardRiskEngine(config.risk)
    return PlannedKernel(config, specs, strategy, risk, start)


class Core:
    """One start on state_dir, wired like the real process."""

    def __init__(self, state_dir: Path, plan: Plan, clock: Any = None) -> None:
        self.plan = plan
        self.store = PlannedStore(state_dir / "core.sqlite", ROOT / "sql")
        self.store._db.execute("PRAGMA synchronous = OFF")  # nothing here loses power
        self.journal = PlannedJournal(state_dir / "journal")
        run_before = self.store.last_run()
        last = self.journal.last_ts() or (run_before.started_ns if run_before else None)
        self.clock = clock or LogicalClock(T0 if last is None else last + 3 * NS_PER_SECOND)
        before = self.store.last_kill_switch()
        recovered = recover(self.store, self.journal, "test", make_kernel)
        start = self.clock.now_ns()
        kernel = recovered[0] if recovered else make_kernel(CONFIG, SPECS, start)
        assert isinstance(kernel, PlannedKernel)
        assert before is None or kernel.kill_switch == before
        self.kernel = kernel
        venue = SimVenue(CONFIG.simulator, SPECS, SeededRngFactory(1))
        restore_venue(venue, kernel, self.store)
        run = RunInfo(
            run_id=f"r{start}",
            mode=CONFIG.mode,
            account_id=CONFIG.account.account_id,
            code_commit="test",
            config_json=encode(CONFIG),
            root_seed=1,
            started_ns=start,
            first_seq=(self.journal.last_seq() or 0) + 1,
        )
        self.store.begin_run(run, SPECS)
        self.venue, self.source = venue, Source()
        self.adapter = LoggingAdapter(state_dir, venue, self.clock, plan)
        self.shell = CoreShell(
            kernel=kernel,
            source=self.source,
            adapter=self.adapter,
            gate=DataGate(SPECS),
            store=self.store,
            journal=self.journal,
            clock=self.clock,
            log=lambda line: None,
        )
        self.store.plan = self.journal.plan = kernel.plan = plan

    async def step(self, events: list[AnyMarketEvent], seconds: int = 1) -> None:
        self.clock.advance_to(self.clock.now_ns() + seconds * NS_PER_SECOND)
        now = self.clock.now_ns()
        while events and events[0].ts_available <= now:
            await self.shell.on_event(events.pop(0))
        for report in self.venue.due_reports(now):
            await self.shell.on_report(report)
        await self.shell.on_timer()

    async def finish(self, events: list[AnyMarketEvent]) -> None:
        await self.shell.settle_orders()
        while self.clock.now_ns() < END_NS:
            await self.step(events)
            if self.clock.now_ns() >= PAUSE_NS and self.kernel.kill_switch.state is not (
                KillState.PAUSED
            ):
                await self.command(KillCommand.PAUSE_SIGNALS)
        self.shell._save_checkpoint()

    async def command(self, command: KillCommand) -> None:
        waiting = asyncio.create_task(self.shell.command(command, "test", "test"))
        await asyncio.sleep(0)
        await self.shell._on_command(self.shell._queue.get_nowait())  # type: ignore[arg-type]
        await waiting

    def drop(self, *, cut: bool = False) -> None:
        self.journal.drop(cut=cut)
        self.store.close()


def load(fixture: str, after_ns: int = 0) -> list[AnyMarketEvent]:
    lines = (FIXTURES / f"{fixture}.jsonl").read_text().splitlines()
    events: list[AnyMarketEvent] = [decode(x, AnyMarketEvent) for x in lines]  # type: ignore[arg-type]
    return [e for e in events if e.ts_available > after_ns]


def play(
    state_dir: Path, fixture: str, plan: Plan, *, cut: bool = False, core: Core | None = None
) -> None:
    core = core or Core(state_dir, plan)
    try:
        asyncio.run(core.finish(load(fixture, core.clock.now_ns())))
    except BaseException:
        core.drop(cut=cut)
        raise
    core.journal.close()
    core.store.close()


def run_until(state_dir: Path, fixture: str, stop_at: StopPoint | None, occurrence: int) -> None:
    play(state_dir, fixture, Plan(stop_at, occurrence))


def check_invariants(state_dir: Path) -> None:
    log = state_dir / "venue.jsonl"
    seen = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    assert len({n["id"] for n in seen}) == len(seen)
    assert {n["state"] for n in seen} <= {"SUBMITTED"}
    store = CoreStore(state_dir / "core.sqlite", ROOT / "sql")
    journal = Journal(state_dir / "journal")
    try:
        assert store._db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        orders = {o.intent.client_order_id: o for o in store.orders()}
        assert {n["id"] for n in seen} <= set(orders)
        filled: Counter[str] = Counter()
        fills = store.fills()
        assert len({f.fill_id for f in fills}) == len(fills)
        for fill in fills:
            filled[fill.client_order_id] += fill.quantity  # type: ignore[assignment]
        for order_id, total in filled.items():
            assert total == orders[order_id].filled_quantity <= orders[order_id].intent.quantity
        sums: dict[tuple[str, str], Decimal] = {}
        cash: dict[str, Decimal] = {}
        rows = store._db.execute(
            "SELECT t.txn_id, l.account, l.asset, l.amount FROM ledger_txns t"
            " JOIN ledger_lines l USING (txn_id) ORDER BY t.rowid, l.line_no"
        )
        for txn, account, asset, amount in rows:
            sums[txn, asset] = sums.get((txn, asset), Decimal(0)) + Decimal(amount)
            if account == "CASH":
                cash[asset] = cash.get(asset, Decimal(0)) + Decimal(amount)
                assert cash[asset] >= 0
        assert set(sums.values()) <= {Decimal(0)}
        saved = store.load_checkpoint()
        assert saved is not None
        kernel = make_kernel(CONFIG, SPECS, T0)
        for item in journal.read(0):
            kernel.handle(item)
            kernel.take_changes()
            if item.seq == saved[0]:
                assert kernel.export_state() == saved[1]
                return
        raise AssertionError("the checkpoint is not in the journal")
    finally:
        store.close()
        journal.close()


@pytest.fixture(autouse=True)
def no_fsync(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "fsync", lambda handle: None)


@pytest.fixture(scope="module")
def totals(tmp_path_factory: pytest.TempPathFactory) -> Counter[StopPoint]:
    """How often an undisturbed run passes each point."""
    folder, plan = tmp_path_factory.mktemp("full"), Plan()
    play(folder, "normal", plan)
    check_invariants(folder)
    assert plan.seen[StopPoint.AFTER_SUBMIT] >= 4
    return plan.seen


@pytest.mark.parametrize("cut", [False, True])
@pytest.mark.parametrize("which", ["first", "last"])
@pytest.mark.parametrize("point", StopPoint)
def test_restart_after_every_stop_point(
    tmp_path: Path, totals: Counter[StopPoint], point: StopPoint, which: str, cut: bool
) -> None:
    occurrence = 1 if which == "first" else totals[point]
    with pytest.raises(SimulatedStop):
        play(tmp_path, "normal", Plan(point, occurrence), cut=cut)
    run_until(tmp_path, "normal", None, 0)
    check_invariants(tmp_path)


def test_full_disk_sends_nothing_and_recovers(tmp_path: Path) -> None:
    core = Core(tmp_path, Plan())
    core.store.full_disk = True
    with pytest.raises(sqlite3.OperationalError, match="full"):
        play(tmp_path, "normal", core.plan, core=core)
    assert core.store.refused
    assert not (tmp_path / "venue.jsonl").exists()
    run_until(tmp_path, "normal", None, 0)
    check_invariants(tmp_path)


def test_failed_journal_write_sends_nothing_and_recovers(tmp_path: Path) -> None:
    core = Core(tmp_path, Plan())

    class BadFile:
        def __init__(self, real: Any) -> None:
            self.real = real

        def __getattr__(self, name: str) -> Any:
            return getattr(self.real, name)

        def flush(self) -> None:
            if core.kernel.ordering:
                raise OSError("write failed")
            self.real.flush()

    opened = core.journal._open

    def open_bad(path: Path) -> None:
        opened(path)
        core.journal._file = BadFile(core.journal._file)  # type: ignore[assignment]

    core.journal._open = open_bad  # type: ignore[method-assign]
    with pytest.raises(OSError, match="write failed"):
        play(tmp_path, "normal", core.plan, core=core)
    assert not (tmp_path / "venue.jsonl").exists()
    run_until(tmp_path, "normal", None, 0)
    check_invariants(tmp_path)


# Feed and clock cases


@pytest.fixture
def core(tmp_path: Path) -> Iterator[Core]:
    found = Core(tmp_path, Plan())
    yield found
    found.drop()


def incidents(core: Core) -> set[str]:
    return {r[0] for r in core.store._db.execute("SELECT kind FROM incidents")}


async def until_order(core: Core, events: list[AnyMarketEvent]) -> None:
    while not core.kernel.open_orders():
        await core.step(events)


def test_silent_feed_adds_no_exposure(core: Core) -> None:
    async def run() -> int:
        events = [e for e in load("normal") if e.ts_available < T0 + 10 * NS_PER_MINUTE]
        while events:
            await core.step(events)
        for _ in range(11):
            await core.step([])
        before = len(core.kernel.orders())
        assert "STALE_FEED" in incidents(core)
        for _ in range(180):  # decisions come due, but there is no fresh quote
            await core.step([])
        return before

    assert asyncio.run(run()) == len(core.kernel.orders()) > 0


@pytest.mark.parametrize("drift_ns", [2 * NS_PER_HOUR, None])
def test_jump_forward_blocks_exposure_without_a_backlog(core: Core, drift_ns: int | None) -> None:
    async def run() -> int:
        events = load("normal")
        while core.clock.now_ns() < T0 + 10 * NS_PER_MINUTE:
            await core.step(events)
        before = len(core.kernel.orders())
        core.source.latency_ns = drift_ns
        seq = core.kernel.last_seq or 0
        await core.step([], 2 * 3600)
        timers = [i for i in core.journal.read(seq) if isinstance(i, TimerInput)]
        assert len(timers) == 1
        assert ("CLOCK_DRIFT" in incidents(core)) is (drift_ns is not None)
        # New prices with new times, so that only the clock can stop an order.
        shift = 2 * NS_PER_HOUR
        moved = [
            replace(e, ts_event=e.ts_event + shift, ts_available=e.ts_available + shift)
            for e in events
        ]
        for _ in range(600):
            await core.step(moved)
        return before

    before = asyncio.run(run())
    later = [o for o in core.kernel.orders()[before:] if not o.intent.reduce_only]
    if drift_ns is None:
        assert later and all(o.state is not OrderState.REJECTED for o in later)
    else:
        assert later and {o.reason for o in later} == {RiskReason.CLOCK_DRIFT.value}


def test_jump_back_keeps_time_and_journal_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wall = [T0]
    monkeypatch.setattr(time, "time_ns", lambda: wall[0])
    core = Core(tmp_path, Plan(), SystemClock())

    async def run() -> None:
        for second in (1, 2, 3, -27, -26, 4, 5):
            wall[0] = T0 + second * NS_PER_SECOND
            await core.shell.on_timer()

    asyncio.run(run())
    times = [item.ts for item in core.journal.read(0)]
    assert len(times) == 7
    assert times == sorted(times)
    core.drop()


def test_disconnected_order_is_unknown_and_then_resolved_once(core: Core) -> None:
    async def run() -> None:
        events = load("normal")
        await until_order(core, events)
        order = core.kernel.open_orders()[0]
        order_id, now = order.intent.client_order_id, core.clock.now_ns()
        report = ExecutionReport(
            report_id="lost",
            client_order_id=order_id,
            kind=OrderEventKind.LOSE_CONTACT,
            venue_order_id=None,
            fill=None,
            reason="disconnected",
            ts_event=now,
            ts_available=now,
        )
        core.venue.advance(now + NS_PER_SECOND)
        await core.shell.on_report(report)
        assert "ORDER_UNKNOWN" in incidents(core)
        for _ in range(130):
            await core.step(events)
        kinds = [
            r[0]
            for r in core.store._db.execute(
                "SELECT kind FROM order_events WHERE client_order_id = ? AND from_state = 'UNKNOWN'"
                " AND to_state <> 'UNKNOWN'",
                (order_id,),
            )
        ]
        assert len(kinds) == 1
        assert "LEDGER_MISMATCH" not in incidents(core)
        delivered = [f for f in core.venue.fills() if f.ts_available <= core.clock.now_ns()]
        assert {f.fill_id for f in core.store.fills()} == {f.fill_id for f in delivered}

    asyncio.run(run())


def test_fill_after_cancel_request_is_kept(core: Core) -> None:
    async def run() -> None:
        events = load("normal")
        while not any(o.intent.time_in_force is TimeInForce.IOC for o in core.kernel.open_orders()):
            await core.step(events)
        order_id = next(
            o.intent.client_order_id
            for o in core.kernel.open_orders()
            if o.intent.time_in_force is TimeInForce.IOC
        )
        await core.command(KillCommand.CANCEL_ALL)
        assert (order := core.kernel.order(order_id)) and order.state is OrderState.CANCEL_PENDING
        for _ in range(5):
            await core.step(events)
        assert order_id in {f.client_order_id for f in core.store.fills()}
        assert (order := core.kernel.order(order_id)) and order.state is OrderState.FILLED

    asyncio.run(run())


def test_burst_stays_bounded_and_commands_are_answered(core: Core) -> None:
    template = next(e for e in load("normal") if isinstance(e, QuoteEvent))
    core.clock.advance_to(template.ts_available + 1000 * NS_PER_SECOND)
    core.source.burst = tuple(
        replace(template, ts_event=t, ts_available=t)
        for t in range(template.ts_event, template.ts_event + 10_000 * 100_000_000, 100_000_000)
    )

    async def run() -> None:
        stop = asyncio.Event()
        running = asyncio.create_task(core.shell.run(stop))
        await asyncio.sleep(0.01)
        async with asyncio.timeout(2):
            assert await core.shell.command(KillCommand.PAUSE_SIGNALS, "test", "test") == "PAUSED"
        assert core.shell._queue.maxsize == QUEUE_LIMIT  # more than this can never wait
        stop.set()
        await running

    asyncio.run(run())


def trade(number: int, ts: int, price: str) -> TradeEvent:
    return TradeEvent(
        instrument_id=BTC,
        ts_event=ts,
        ts_available=ts,
        origin=DataOrigin.FIXTURE,
        venue_trade_id=str(number),
        price=Decimal(price),
        quantity=Decimal(1),
    )


def bars(trades: Sequence[TradeEvent], until: int) -> list[BarEvent]:
    """Trades in arrival order. The gate sees the time once per second."""
    gate, found, waiting = DataGate(SPECS), list[AnyMarketEvent](), list(trades)
    healthy = FeedStatusEvent(
        instrument_id=BTC,
        ts_event=T0,
        ts_available=T0,
        origin=DataOrigin.FIXTURE,
        state=FeedState.HEALTHY,
        detail="",
    )
    gate.on_event(healthy)
    for second in range(1, until):
        now = T0 + second * NS_PER_SECOND
        while waiting and waiting[0].ts_available <= now:
            found += gate.on_event(waiting.pop(0)).accepted
        found += gate.on_time(now).accepted
    return [b for b in found if isinstance(b, BarEvent)]


def test_missing_trades_and_disorder_do_not_change_closed_bars() -> None:
    trades = [trade(n, T0 + n * NS_PER_SECOND // 4, str(100 + n % 7)) for n in range(1, 4 * 90)]
    ordered = bars(trades, 240)
    assert [b.status for b in ordered[1:]] == [
        BarStatus.TRADED,
        BarStatus.NO_TRADE,
    ]
    mixed = [
        replace(t, ts_available=max(t.ts_event, block[-1].ts_event))
        for start in range(0, len(trades), 4)
        for block in [trades[start : start + 4]]
        for t in reversed(block)
    ]
    assert bars(mixed, 240) == ordered
    assert len({b.ts_event for b in ordered}) == len(ordered)


def test_repeated_messages_change_nothing() -> None:
    def state(events: list[AnyMarketEvent]) -> str:
        venue = SimVenue(CONFIG.simulator, SPECS, SeededRngFactory(1))
        kernel = make_kernel(CONFIG, SPECS, T0)
        return run_replay(events, kernel, venue, gate=DataGate(SPECS)).state_sha256

    events = load("raw_ticks")
    doubled = [e for e in events for _ in range(2 if isinstance(e, TradeEvent | QuoteEvent) else 1)]
    assert len(doubled) > len(events)
    assert state(doubled) == state(events)
