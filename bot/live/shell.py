"""Async shell. It does all I/O around the synchronous kernel, in one fixed order:
journal, kernel, fsync, SQLite commit, and only then the venue."""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Protocol

from msgspec.structs import replace

from bot.kernel.changes import KernelChanges
from bot.kernel.data_gate import DataGate, GateFinding, GateResult
from bot.kernel.kernel import TradingKernel
from bot.kernel.sim_venue import SimVenue
from bot.live.feed_recovery import Gap, GapTracker, HealthSource, HistoryLoader, NoteSource, Repair
from bot.live.watchdog import BEAT_SECONDS, HealthGate, Notifier
from bot.storage.journal import Journal
from bot.storage.market_store import MarketStore, day_text
from bot.storage.recovery import reconcile, settle_unknown
from bot.storage.store import CoreStore, decimal_text
from bot.types.base import NS_PER_HOUR, NS_PER_MINUTE, NS_PER_SECOND
from bot.types.determinism import Clock
from bot.types.interfaces import ExecutionAdapter, MarketDataSource
from bot.types.kernel import (
    AnyKernelInput,
    CancelEffect,
    CommandInput,
    IncidentEffect,
    IncidentKind,
    MarketInput,
    ReportInput,
    Severity,
    SubmitEffect,
    TimerInput,
    Wish,
    WishInput,
)
from bot.types.market import (
    AnyMarketEvent,
    BarEvent,
    FeedState,
    FeedStatusEvent,
    QuoteEvent,
)
from bot.types.mode import ExecutionMode
from bot.types.orders import ExecutionReport, Fill, OrderEventKind, OrderIntent, OrderState
from bot.types.risk import KillCommand, KillCommandRefused

QUEUE_LIMIT = 10_000
CHECKPOINT_NS = 60 * NS_PER_SECOND
STOP_WAIT_SECONDS = 10.0
NORMAL_LATENCY_NS = 250_000_000
LOOKUP_AGAIN_NS = 60 * NS_PER_SECOND
MAX_FUTURE_NS = 5 * NS_PER_SECOND
HISTORY_RETRY_SECONDS = (5.0, 10.0, 20.0, 40.0, 60.0)
HISTORY_LATE_NS = 600 * NS_PER_SECOND
FRESH_BAR_NS = 150 * NS_PER_SECOND
WISH_LOOK_SECONDS = 30.0
WISH_RETRY_SECONDS = 600.0
_COMMAND_NAMESPACE = uuid.UUID("f2b1c0de-6c1c-5d0e-9d52-0d2c3a7a4c11")


class SimExecutionAdapter:
    """Implements ExecutionAdapter on top of the simulated venue."""

    def __init__(self, venue: SimVenue, clock: Clock) -> None:
        names = venue.venue_names
        if len(names) != 1:
            raise ValueError("one adapter serves instruments of one venue")
        (self._name,) = names
        self._venue = venue
        self._clock = clock
        self._wake = asyncio.Event()

    @property
    def mode(self) -> ExecutionMode:
        return ExecutionMode.PAPER_SIM

    @property
    def venue(self) -> str:
        return self._name

    async def connect(self) -> None:
        return None

    def on_market(self, event: AnyMarketEvent) -> None:
        self._venue.on_market(event)
        self._wake.set()

    async def submit(self, intent: OrderIntent) -> None:
        self._venue.submit(intent, self._clock.now_ns())
        self._wake.set()

    async def cancel(self, client_order_id: str) -> None:
        self._venue.cancel(client_order_id, self._clock.now_ns())
        self._wake.set()

    async def reports(self) -> AsyncIterator[ExecutionReport]:
        while True:
            for report in self._venue.due_reports(self._clock.now_ns()):
                yield report
            self._wake.clear()
            due = self._venue.next_due_ns()
            wait = None if due is None else max(due - self._clock.now_ns(), 0) / NS_PER_SECOND
            try:
                async with asyncio.timeout(wait):
                    await self._wake.wait()
            except TimeoutError:
                continue

    async def open_order_ids(self) -> frozenset[str]:
        return self._venue.open_order_ids()

    async def lookup(self, client_order_id: str) -> tuple[ExecutionReport, ...]:
        self._venue.advance(self._clock.now_ns())
        return self._venue.known_reports(client_order_id)

    async def fills_since(self, ts_ns: int) -> tuple[Fill, ...]:
        return tuple(f for f in self._venue.fills() if f.ts_event >= ts_ns)

    async def position_quantities(self) -> dict[str, Decimal]:
        totals: dict[str, Decimal] = {}
        for fill in self._venue.fills():
            before = totals.get(fill.instrument_id, Decimal(0))
            totals[fill.instrument_id] = before + fill.side.sign * fill.quantity
        return {i: q for i, q in sorted(totals.items()) if q != 0}

    async def close(self) -> None:
        return None


class NotYet(RuntimeError):
    """The prices of the day are not published yet. This is normal, so nobody is told."""


class Wisher(Protocol):
    """Asks a model of the lab what it wants to hold. This can take many minutes."""

    async def ask(self, boundary_ns: int, held: Mapping[str, Decimal]) -> Wish: ...


@dataclass
class _Command:
    command: KillCommand
    operator: str
    reason: str
    done: asyncio.Future[str]


class _Tick:
    """Asks the kernel task for one timer input."""


def write_log(line: str) -> None:
    print(line, file=sys.stdout, flush=True)


class CoreShell:
    def __init__(
        self,
        *,
        kernel: TradingKernel,
        source: MarketDataSource,
        adapter: ExecutionAdapter,
        gate: DataGate,
        store: CoreStore,
        journal: Journal,
        clock: Clock,
        history: HistoryLoader | None = None,
        market_store: MarketStore | None = None,
        log: Callable[[str], None] = write_log,
        notifier: Notifier | None = None,
        monotonic: Callable[[], int] | None = None,
        wisher: Wisher | None = None,
    ) -> None:
        self.kernel = kernel
        self._source = source
        self._adapter = adapter
        self._gate = gate
        self._store = store
        self._journal = journal
        self._clock = clock
        self._log = log
        self._queue: asyncio.Queue[
            AnyMarketEvent | ExecutionReport | _Command | _Tick | Repair | GateFinding | Wish
        ] = asyncio.Queue(QUEUE_LIMIT)
        self._history = history
        self._market_store = market_store
        self._tracker = GapTracker()
        self._jobs: asyncio.Queue[Gap | list[BarEvent]] = asyncio.Queue()
        self._unsaved: list[BarEvent] = []
        self._minute = self._hour = 0
        self._tick_waiting = False
        self._findings: list[GateFinding] = []
        self._saved_ns = 0
        self._stopping = False
        self._settled_ns = 0
        self._settled_reports: set[str] = set()
        self._notifier = notifier
        self._monotonic = monotonic or clock.now_ns
        self._health = HealthGate()
        self._quoted: set[str] = set()
        self._barred: set[str] = set()
        self._history_done = history is None
        self._ready = False
        self._wisher = wisher

    async def run(self, stop: asyncio.Event) -> None:
        """Runs until stop is set. Any error ends the process; nothing is retried here."""
        self._write("start", "INFO", mode=self._adapter.mode.value)
        for spec in self.kernel.instruments:  # a crash can lose the last hour of Parquet bars
            bars = self.kernel.bar_store(spec.instrument_id).export()
            self._unsaved += [b for b in bars if b.interval_ns == NS_PER_MINUTE]
        try:
            await self._adapter.connect()
            await self.settle_orders()
            await self._source.connect(self.kernel.instruments)
            feeds = [
                asyncio.create_task(self._pump_market()),
                asyncio.create_task(self._pump_timer()),
                asyncio.create_task(self._work_on_jobs()),
                asyncio.create_task(self._pump_watchdog()),
            ]
            history = asyncio.create_task(self._load_history())
            reports = asyncio.create_task(self._pump_reports())
            worker = asyncio.create_task(self._work())
            stopped = asyncio.create_task(stop.wait())
            tasks: list[asyncio.Task[Any]] = [*feeds, reports, worker, stopped]
            history.add_done_callback(self._history_ended)
            aside = [history]  # these may end or fail without stopping the core
            if self._wisher is not None:
                aside.append(asyncio.create_task(self._pump_wishes(self._wisher)))
            try:
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                self._raise_failure(tasks, stopped)
                self._notify("STOPPING=1")
                for task in (*feeds, *aside):
                    task.cancel()
                await self._cancel_open_orders([reports, worker])
            finally:
                for task in (*tasks, *aside):
                    task.cancel()
                await asyncio.gather(*tasks, *aside, return_exceptions=True)
            if self._market_store is not None:
                self._market_store.write_bars(self._take_unsaved())
            self._save_checkpoint()
            self._store.end_run(self._store.run_id, self._clock.now_ns(), "stopped")
            self._write("stop", "INFO", reason="stopped")
        except BaseException as error:
            self._write("stop", "CRITICAL", reason=f"{type(error).__name__}: {error}")
            raise
        finally:
            self._journal.sync()
            self._fail_waiting_commands()
            await self._source.close()
            await self._adapter.close()

    async def command(self, command: KillCommand, operator: str, reason: str) -> str:
        """Returns the new kill state after the commit. Raises KillCommandRefused if refused."""
        done: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        await self._queue.put(_Command(command, operator, reason, done))
        return await done

    # Tasks that only fill the queue

    async def _pump_market(self) -> None:
        async for event in self._source.events():
            await self._queue.put(event)

    async def _pump_reports(self) -> None:
        async for report in self._adapter.reports():
            await self._queue.put(report)

    async def _pump_timer(self) -> None:
        while True:
            behind = self._clock.now_ns() % NS_PER_SECOND
            await asyncio.sleep((NS_PER_SECOND - behind) / NS_PER_SECOND)
            if not self._tick_waiting:
                self._tick_waiting = True
                await self._queue.put(_Tick())

    async def _pump_watchdog(self) -> None:
        while True:
            await asyncio.sleep(BEAT_SECONDS)
            self.beat()

    def beat(self) -> None:
        """No beat from a stuck core, so systemd restarts it. A lost feed does not stop it."""
        if self._ready and self._health.healthy(self._monotonic()):
            self._notify("WATCHDOG=1")

    def _notify(self, message: str) -> None:
        if self._notifier is None:
            return
        try:
            self._notifier.send(message)
        except OSError as error:
            self._write("notify", "WARNING", reason=f"systemd was not reached: {error}")

    def _report_ready(self) -> None:
        """After the history and fresh data for every instrument. A closed market sends no data for
        hours, and systemd would stop a core that waits for it."""
        closed = {
            s.instrument_id
            for s in self.kernel.instruments
            if self._tracker.state(s.instrument_id) is FeedState.MAINTENANCE
        }
        names = {s.instrument_id for s in self.kernel.instruments} - closed
        if not self._ready and self._history_done and names <= self._quoted & self._barred:
            self._ready = True
            self._notify("READY=1")

    # The model of the lab. It works in another process, so prices and orders never wait for it.

    def _mostly_live(self) -> bool:
        """Risk refuses an order without a current bar. One coin without buyers or sellers must not
        hold all others."""
        live, every = self._quoted & self._barred, len(self.kernel.instruments)
        return self._history_done and len(live) >= 0.9 * every

    async def _pump_wishes(self, wisher: Wisher) -> None:
        told = ""
        while True:
            boundary = self.kernel.wish_due(self._clock.now_ns())
            if boundary is None or not self._mostly_live():
                await asyncio.sleep(WISH_LOOK_SECONDS)
                continue
            try:
                wish = await wisher.ask(boundary, dict(self.kernel.held_weights()))
            except NotYet:
                await asyncio.sleep(WISH_RETRY_SECONDS)
            except Exception as error:  # whatever it is, the bot keeps what it holds
                if str(error) != told:
                    told = str(error)
                    detail = f"no answer, trying again: {error}"
                    finding = GateFinding(IncidentKind.DATA_GAP, Severity.WARNING, "model", detail)
                    await self._queue.put(finding)
                await asyncio.sleep(WISH_RETRY_SECONDS)
            else:
                told = ""
                await self._queue.put(wish)
                await asyncio.sleep(WISH_LOOK_SECONDS)

    @property
    def feeds_lost(self) -> bool:
        """An instrument has no current prices although its market is open."""
        for spec in self.kernel.instruments:
            state = self._tracker.state(spec.instrument_id)
            old = self.kernel.quote_is_old(spec.instrument_id)
            if state is not FeedState.MAINTENANCE and (state is not FeedState.HEALTHY or old):
                return True
        return False

    # History and repairs. The network is slow, so live data never waits for these tasks.

    async def _work_on_jobs(self) -> None:
        specs = {s.instrument_id: s for s in self.kernel.instruments}
        while True:
            job = await self._jobs.get()
            if isinstance(job, list):
                assert self._market_store is not None
                await asyncio.to_thread(self._market_store.write_bars, job)
                continue
            try:
                bars = await self._source.backfill(
                    specs[job.instrument_id], job.start_ns, job.end_ns
                )
                repair = Repair(job, tuple(bars))
            except (OSError, ValueError) as error:
                repair = Repair(job, (), str(error))
            except RuntimeError as error:
                repair = Repair(job, (), f"{error}. Import a history file", give_up=True)
            await self._queue.put(repair)

    async def _load_history(self) -> None:
        if self._history is None:
            return
        requests = []
        for spec in self.kernel.instruments:
            bars = self.kernel.bar_store(spec.instrument_id)
            loaded, ranges = self._history.plan(spec.instrument_id, bars, self._tracker)
            await self._queue.put(Repair(None, tuple(loaded)))
            if ranges:
                requests.append((spec, ranges))
        started, late, tries = self._clock.now_ns(), False, 0
        while requests:
            spec, ranges = requests[0]
            try:
                found = await self._history.request(spec, ranges)
            except (OSError, ValueError) as error:
                if not late and self._clock.now_ns() - started >= HISTORY_LATE_NS:
                    late = True
                    problem = f"no history for {spec.instrument_id} yet: {error}"
                    await self._queue.put(Repair(None, (), problem))
                await asyncio.sleep(HISTORY_RETRY_SECONDS[min(tries, 4)])
                tries += 1
                continue
            absent = len(ranges) - len(found)
            problem = f"{spec.instrument_id} lacks {absent} hours of history" if absent else ""
            await self._queue.put(Repair(None, found, problem))
            requests.pop(0)

    def _history_ended(self, task: asyncio.Task[None]) -> None:
        self._history_done = True
        if not task.cancelled() and task.exception() is not None:
            error = task.exception()
            self._note_gap(self.kernel.instruments[0].instrument_id, f"history failed: {error}")

    async def _on_repair(self, repair: Repair) -> None:
        now = self._now()
        for bar in repair.bars:
            self._tracker.on_bar(bar)
            if bar.interval_ns == NS_PER_MINUTE:
                self._unsaved.append(bar)
                self._note_fresh(bar, now)
            ts = max(self._now(), bar.ts_available)
            await self._give(MarketInput(seq=self._next_seq(), ts=ts, event=bar))
        gap = repair.gap
        if gap is not None and self._tracker.is_open(gap):
            self._tracker.failed(gap, now, give_up=repair.give_up)
        if repair.problem and (gap is None or repair.give_up):
            self._note_gap(gap.instrument_id if gap else "history", repair.problem)

    def _note_fresh(self, bar: BarEvent, now: int) -> None:
        if now - bar.ts_event <= FRESH_BAR_NS:
            self._barred.add(bar.instrument_id)

    def _note_gap(self, instrument_id: str, detail: str) -> None:
        self._findings.append(
            GateFinding(IncidentKind.DATA_GAP, Severity.WARNING, instrument_id, detail)
        )

    def _check_feeds(self, now: int) -> None:
        for gap in self._tracker.ready(now):
            self._jobs.put_nowait(gap)
        for gap in self._tracker.overdue(now):
            times = f"{day_text(gap.start_ns)} to {day_text(gap.end_ns)}"
            self._note_gap(gap.instrument_id, f"no bars for an hour from {times} UTC")
        if isinstance(self._source, NoteSource):
            for instrument_id, detail in self._source.take_notes():
                self._note_gap(instrument_id, detail)
        minute, hour = now // NS_PER_MINUTE, now // NS_PER_HOUR
        if minute != self._minute:
            self._minute = minute
            self._log_feeds(now)
            states = {
                s.instrument_id: self._tracker.state(s.instrument_id)
                for s in self.kernel.instruments
            }
            feeds = ", ".join(f"{n} {s.value if s else 'UNKNOWN'}" for n, s in states.items())
            self._notify(f"STATUS={self.kernel.kill_switch.state.value}; {feeds}")
        if hour != self._hour:
            self._hour = hour
            if self._market_store is not None and self._unsaved:
                self._jobs.put_nowait(self._take_unsaved())

    def _take_unsaved(self) -> list[BarEvent]:
        bars, self._unsaved = self._unsaved, []
        return sorted(bars, key=lambda b: (b.instrument_id, b.ts_event))

    # The one task that owns the kernel

    async def _work(self) -> None:
        while True:
            item = await self._queue.get()
            if isinstance(item, _Tick):
                self._tick_waiting = False
                if not self._stopping:
                    await self.on_timer()
            elif isinstance(item, _Command):
                await self._on_command(item)
            elif isinstance(item, ExecutionReport):
                await self.on_report(item)
            elif isinstance(item, Repair):
                await self._on_repair(item)
            elif isinstance(item, GateFinding):
                self._findings.append(item)
            elif isinstance(item, Wish):
                await self._give(WishInput(seq=self._next_seq(), ts=self._now(), wish=item))
            else:
                await self.on_event(item)

    async def on_event(self, event: AnyMarketEvent) -> None:
        now = self._now()
        if event.ts_available > now + MAX_FUTURE_NS:
            finding = GateFinding(
                IncidentKind.CLOCK_DRIFT,
                Severity.WARNING,
                event.instrument_id,
                "dropped an event dated more than 5 seconds ahead",
            )
            self._findings.append(finding)
            return
        await self._give_market(self._gate.on_event(event), now)

    async def on_timer(self) -> None:
        now = self._now()
        await self._give_market(self._gate.on_time(now), now)
        self._check_feeds(now)
        changes = await self._give(
            TimerInput(seq=self._next_seq(), ts=now, clock_drift_ns=self._clock_drift_ns())
        )
        if now - self._settled_ns >= LOOKUP_AGAIN_NS and any(
            o.state is OrderState.UNKNOWN for o in self.kernel.open_orders()
        ):
            self._settled_ns = now
            await self._settle(await settle_unknown(self.kernel, self._adapter, now))
        self._health.kernel_progress(self._monotonic())
        self._journal.sync()
        self._health.journal_synced(self._monotonic())
        self._report_ready()
        # Funding leaves no input number in the tables, so a backup could not see that it is newer.
        if changes.ledger_txns or now - self._saved_ns >= CHECKPOINT_NS:
            self._save_checkpoint()

    async def settle_orders(self) -> None:
        """Before the first live input. Raises RecoveryRefused if the venue disagrees."""
        now = self._settled_ns = self._now()
        last_fill = max((f.ts_event for f in self._store.fills()), default=0)
        await self._settle(await reconcile(self.kernel, self._adapter, now, last_fill))
        # The kernel repeats a cancel for each order that was found. These were not found yet.
        for order_id in self.kernel.lost_cancels:
            await self._adapter.cancel(order_id)

    async def _settle(self, reports: Sequence[ExecutionReport]) -> None:
        for report in reports:
            await self.on_report(report)
            self._settled_reports.add(report.report_id)

    async def on_report(self, report: ExecutionReport) -> None:
        if report.report_id in self._settled_reports:
            return  # a lookup already gave us this one
        order = self.kernel.order(report.client_order_id)
        if order is not None and report.kind is OrderEventKind.ACK:
            if order.state is OrderState.ACKNOWLEDGED:
                return  # a lookup already found it working
            if order.state is OrderState.UNKNOWN:
                report = replace(report, kind=OrderEventKind.RECONCILE_OPEN)
        ts = max(self._now(), report.ts_available)
        await self._give(ReportInput(seq=self._next_seq(), ts=ts, report=report))

    async def _on_command(self, item: _Command) -> None:
        seq = self._next_seq()
        changes = await self._give(
            CommandInput(
                seq=seq,
                ts=self._now(),
                command_id=str(uuid.uuid5(_COMMAND_NAMESPACE, f"{self._store.run_id}|{seq}")),
                command=item.command,
                operator=item.operator,
                reason=item.reason,
            )
        )
        if item.done.done():
            return
        if changes.kill_events:
            item.done.set_result(self.kernel.kill_switch.state.value)
        else:
            detail = changes.incidents[0].detail if changes.incidents else "refused"
            item.done.set_exception(KillCommandRefused(detail))

    async def _give_market(self, result: GateResult, now: int) -> None:
        self._findings += result.findings
        for event in result.accepted:
            if isinstance(event, BarEvent):
                self._tracker.on_bar(event)
                self._unsaved.append(event)
                self._note_fresh(event, now)
            elif isinstance(event, QuoteEvent):
                self._quoted.add(event.instrument_id)
            elif isinstance(event, FeedStatusEvent):
                self._tracker.on_feed_state(event.instrument_id, event.state)
            if isinstance(self._adapter, SimExecutionAdapter):
                self._adapter.on_market(event)
            ts = max(now, event.ts_available, self.kernel.now_ns)
            await self._give(MarketInput(seq=self._next_seq(), ts=ts, event=event))

    async def _give(self, item: AnyKernelInput) -> KernelChanges:
        """The venue is called only after the commit returned."""
        self._journal.append(item)
        effects = self.kernel.handle(item)
        changes = self._with_findings(self.kernel.take_changes(), item.seq)
        recorded = isinstance(item, ReportInput | CommandInput)
        if effects or recorded or not changes.is_empty():
            self._journal.sync()
            self._store.commit(item, changes)
            self._log_changes(changes, item.seq)
        portfolio = self.kernel.take_portfolio()
        if portfolio is not None:
            volatility = portfolio.estimated_volatility
            self._write(
                "portfolio",
                "INFO",
                item.seq,
                estimated_volatility=None if volatility is None else decimal_text(volatility),
                applied=", ".join(f"{s.value} {decimal_text(f)}" for s, f in portfolio.applied),
                targets=", ".join(
                    f"{t.instrument_id} {decimal_text(t.weight)}" for t in portfolio.targets
                ),
                held=", ".join(f"{i} {w:.6f}" for i, w in self.kernel.held_weights()),
            )
        for effect in effects:
            if isinstance(effect, SubmitEffect):
                await self._adapter.submit(effect.intent)
            elif isinstance(effect, CancelEffect):
                await self._adapter.cancel(effect.client_order_id)
        return changes

    # Helpers

    def _now(self) -> int:
        return max(self._clock.now_ns(), self.kernel.now_ns)

    def _next_seq(self) -> int:
        return (self.kernel.last_seq or 0) + 1

    def _with_findings(self, changes: KernelChanges, seq: int) -> KernelChanges:
        found = tuple(
            IncidentEffect(
                cause_seq=seq,
                kind=f.kind,
                severity=f.severity,
                detail=f"{f.instrument_id}: {f.detail}",
            )
            for f in self._findings
        )
        self._findings.clear()
        if not found:
            return changes
        return replace(changes, incidents=(*changes.incidents, *found))

    def _clock_drift_ns(self) -> int:
        latency = self._source.min_latency_ns()
        if latency is None:
            return 0
        return latency if latency < 0 else max(latency - NORMAL_LATENCY_NS, 0)

    def _save_checkpoint(self) -> None:
        if self.kernel.last_seq is None:
            return
        self._journal.sync()
        now = self._now()
        self._store.save_checkpoint(self.kernel.last_seq, self.kernel.export_state(), now)
        self._saved_ns = now

    async def _cancel_open_orders(self, tasks: list[asyncio.Task[None]]) -> None:
        """No more timers, so no new decisions. Reports still arrive while orders close."""
        self._stopping = True
        asked: set[str] = set()
        deadline = asyncio.get_running_loop().time() + STOP_WAIT_SECONDS
        while asyncio.get_running_loop().time() < deadline:
            open_orders = self.kernel.open_orders()
            if not open_orders and self._queue.empty():
                return
            for order in open_orders:
                client_order_id = order.intent.client_order_id
                if client_order_id not in asked:
                    asked.add(client_order_id)
                    await self._adapter.cancel(client_order_id)
            await asyncio.sleep(0.05)
            self._raise_failure(tasks, None)

    @staticmethod
    def _raise_failure(
        tasks: Sequence[asyncio.Task[Any]], stopped: asyncio.Task[Any] | None
    ) -> None:
        for task in tasks:
            if task is not stopped and task.done():
                task.result()
                raise RuntimeError("a core task ended unexpectedly")

    def _fail_waiting_commands(self) -> None:
        while not self._queue.empty():
            item = self._queue.get_nowait()
            if isinstance(item, _Command) and not item.done.done():
                item.done.set_exception(KillCommandRefused("the core is stopping"))

    def _log_changes(self, changes: KernelChanges, seq: int) -> None:
        for event in changes.order_events:
            self._write(
                "order",
                "INFO",
                seq,
                client_order_id=event.client_order_id,
                kind=event.kind.value,
                state=event.to_state.value,
            )
        for fill in changes.fills:
            self._write(
                "fill",
                "INFO",
                seq,
                client_order_id=fill.client_order_id,
                instrument_id=fill.instrument_id,
                side=fill.side.value,
                price=decimal_text(fill.price),
                quantity=decimal_text(fill.quantity),
            )
        for incident in changes.incidents:
            self._write(
                "incident",
                incident.severity.value,
                seq,
                kind=incident.kind.value,
                detail=incident.detail,
            )
        for change in changes.kill_events:
            self._write(
                "kill_state", "WARNING", seq, cause=change.cause, state=change.after.state.value
            )

    def _log_feeds(self, now: int) -> None:
        latency = self._source.min_latency_ns()
        source = self._source if isinstance(self._source, HealthSource) else None
        for spec in self.kernel.instruments:
            name = spec.instrument_id
            missing, repaired, gaps = self._tracker.counts(name, now)
            state = self._tracker.state(name)
            self._write(
                "feed",
                "INFO",
                instrument_id=name,
                state=state.value if state is not None else "UNKNOWN",
                quotes=source.quote_counts.get(name, 0) if source else 0,
                trades=source.trade_counts.get(name, 0) if source else 0,
                reconnects=source.reconnects if source else 0,
                missing_minutes_24h=missing,
                repaired_minutes_24h=repaired,
                open_gaps=gaps,
                min_latency_ms=None if latency is None else latency // 1_000_000,
                queue_length=source.queue_length() if source else self._queue.qsize(),
            )

    def _write(
        self, event: str, level: str, seq: int | None = None, **fields: str | int | None
    ) -> None:
        record = {
            "ts": self._now(),
            "level": level,
            "event": event,
            "run_id": self._store.run_id,
            "seq": seq if seq is not None else self.kernel.last_seq,
            **fields,
        }
        self._log(json.dumps(record))


def _finish(done: asyncio.Future[None]) -> None:
    if not done.done():  # the feed may have been cancelled
        done.set_result(None)
