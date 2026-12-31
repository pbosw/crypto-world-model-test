"""Rebuilds the kernel after any stop and settles open orders with the venue. It repairs nothing."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from decimal import Context, Decimal, localcontext
from pathlib import Path

from msgspec import DecodeError

from bot.kernel.kernel import KernelState, TradingKernel
from bot.kernel.order_manager import MONEY_PRECISION, venue_of
from bot.kernel.risk_engine import StandardRiskEngine
from bot.kernel.sim_venue import SimVenue
from bot.kernel.strategies import make_strategy
from bot.storage.files import replacing
from bot.storage.journal import Journal
from bot.storage.store import CoreStore, RunInfo
from bot.types.base import NS_PER_DAY, Frozen, decode, encode
from bot.types.config import AppConfig
from bot.types.instruments import InstrumentSpec
from bot.types.interfaces import ExecutionAdapter
from bot.types.kernel import (
    AnyKernelInput,
    CommandInput,
    IncidentKind,
    ReportInput,
    Severity,
)
from bot.types.orders import (
    TERMINAL_STATES,
    ExecutionReport,
    Fill,
    Order,
    OrderEventKind,
    OrderState,
)
from bot.types.portfolio import LedgerAccount
from bot.types.risk import KillSwitch

RETRY_SECONDS = (1.0, 2.0, 4.0, 8.0, 16.0)
LOOKUP_TIMEOUT_SECONDS = 10.0
_NEVER_SENT = (OrderState.CREATED, OrderState.RISK_APPROVED)
_FINISHED = (OrderEventKind.CANCEL_ACK, OrderEventKind.VENUE_REJECT, OrderEventKind.EXPIRE)
_ZERO = Decimal(0)

KernelFactory = Callable[[AppConfig, Sequence[InstrumentSpec], int], TradingKernel]


class RecoveryReport(Frozen, frozen=True, kw_only=True):
    checkpoint_seq: int | None
    last_journal_seq: int | None
    replayed_inputs: int
    recommitted_seq: int | None
    unknown_orders: tuple[str, ...]
    differences: tuple[str, ...]
    state_sha256: str


class RecoveryRefused(RuntimeError):
    """The core must stop with exit status 78."""

    def __init__(self, *differences: str, report: RecoveryReport | None = None) -> None:
        super().__init__("; ".join(differences))
        self.differences = differences
        self.report = report


@dataclass
class _Progress:
    checkpoint_seq: int | None = None
    last_journal_seq: int | None = None
    replayed: int = 0
    recommitted_seq: int | None = None
    differences: list[str] = field(default_factory=list)

    def report(self, kernel: TradingKernel) -> RecoveryReport:
        return RecoveryReport(
            checkpoint_seq=self.checkpoint_seq,
            last_journal_seq=self.last_journal_seq,
            replayed_inputs=self.replayed,
            recommitted_seq=self.recommitted_seq,
            unknown_orders=tuple(
                o.intent.client_order_id
                for o in kernel.open_orders()
                if o.state is OrderState.UNKNOWN
            ),
            differences=tuple(self.differences),
            state_sha256=kernel.state_sha256(),
        )


# Rebuild from disk


def rebuild(kernel: TradingKernel, store: CoreStore, journal: Journal) -> RecoveryReport:
    """The kernel must be new, with the settings of the last run. Nothing is sent to a venue."""
    progress = _Progress(last_journal_seq=journal.last_seq())
    try:
        _replay(kernel, store, journal, progress)
        progress.differences += compare_tables(kernel, store)
    except (RuntimeError, ValueError, DecodeError) as error:
        progress.differences.append(str(error))
    report = progress.report(kernel)
    if report.differences:
        raise RecoveryRefused(*report.differences, report=report)
    return report


def _replay(kernel: TradingKernel, store: CoreStore, journal: Journal, progress: _Progress) -> None:
    last = progress.last_journal_seq
    saved = store.load_checkpoint()
    if saved is not None:
        progress.checkpoint_seq = saved[0]
        if last is None or saved[0] > last:
            raise RuntimeError(
                f"checkpoint {saved[0]} is ahead of the journal, which ends at {last}"
            )
        kernel.import_state(saved[1])
        if kernel.last_seq != saved[0]:
            raise RuntimeError("the checkpoint holds another input number than its row says")
    absent = None
    for item in journal.read(progress.checkpoint_seq or 0):
        effects = kernel.handle(item)
        changes = kernel.take_changes()
        progress.replayed += 1
        recorded = isinstance(item, ReportInput | CommandInput)
        if not effects and not recorded and changes.is_empty():
            continue
        if absent is not None:
            raise RuntimeError(f"input {absent[0].seq} has no rows, but later inputs do")
        if not store.has_rows_for(changes, item):
            absent = item, changes
    if absent is not None:
        store.commit(*absent)
        progress.recommitted_seq = absent[0].seq


def compare_tables(kernel: TradingKernel, store: CoreStore) -> list[str]:
    state = decode(kernel.export_state(), KernelState)
    found = []
    ours = {o.intent.client_order_id: o for o in state.orders.orders}
    stored = {o.intent.client_order_id: o for o in store.orders()}
    for key in sorted({*ours, *stored}):
        if ours.get(key) != stored.get(key):
            found.append(f"order {key} differs from its row")

    with localcontext(Context(prec=MONEY_PRECISION)):
        keys, costs, filled, fees = set(), dict[str, Decimal](), dict[str, Decimal](), _ZERO
        for fill in store.fills():
            order_id = fill.client_order_id
            keys.add((venue_of(fill.instrument_id), fill.fill_id))
            costs[order_id] = costs.get(order_id, _ZERO) + fill.quantity * fill.price
            filled[order_id] = filled.get(order_id, _ZERO) + fill.quantity
            fees += fill.fee_amount
            order = ours.get(order_id)
            if order is None or (order.intent.instrument_id, order.intent.side) != (
                fill.instrument_id,
                fill.side,
            ):
                found.append(f"fill {fill.fill_id} does not match its order")
        for venue, fill_id in sorted(keys ^ set(state.orders.fills)):
            found.append(f"fill {fill_id} at {venue} is only in one place")
        if costs != dict(state.orders.costs):
            found.append("fill prices or quantities differ from the orders")
        for order_id, order in ours.items():
            if order.filled_quantity != filled.get(order_id, _ZERO):
                found.append(f"fills of order {order_id} do not add up")
        if fees != state.account.fees:
            found.append(f"fees are {state.account.fees:f}, fills add up to {fees:f}")

    totals = store.ledger_totals()
    opened = state.utc_day is not None  # the first timer input books the opening balance
    expected = {(LedgerAccount.CASH.value, "USD"): state.account.cash if opened else _ZERO}
    assets = {
        s.instrument_id: s.base_asset if s.perp is None else s.instrument_id
        for s in kernel.instruments
    }
    for held in state.account.holdings:
        expected[(LedgerAccount.HOLDINGS.value, assets[held.instrument_id])] = held.quantity
    names = [LedgerAccount.CASH, LedgerAccount.HOLDINGS]
    if state.perp is not None:
        names += [LedgerAccount.FUNDING, LedgerAccount.PERP_PNL]
        expected[(LedgerAccount.FUNDING.value, "USD")] = state.perp.funding_paid
        with localcontext(Context(prec=MONEY_PRECISION)):
            profit = sum((h.realized for h in state.account.holdings), _ZERO)
        expected[(LedgerAccount.PERP_PNL.value, "USD")] = -profit
    booked = {k: v for k, v in totals.items() if k[0] in names}
    for account in sorted({*expected, *booked}):
        want, have = expected.get(account, _ZERO), booked.get(account, _ZERO)
        if want != have:
            found.append(f"{account[0]} {account[1]} is {want:f}, the ledger says {have:f}")
    if (store.last_kill_switch() or KillSwitch()) != state.kill_switch:
        found.append("the kill switch differs from its last event")
    return found


def standard_kernel(
    config: AppConfig, specs: Sequence[InstrumentSpec], start_ns: int
) -> TradingKernel:
    strategy, risk = make_strategy(config.strategy), StandardRiskEngine(config.risk)
    return TradingKernel(config, specs, strategy, risk, start_ns)


def replay_runs(
    store: CoreStore,
    state: bytes | None,
    inputs: Iterable[AnyKernelInput],
    make_kernel: KernelFactory = standard_kernel,
) -> TradingKernel:
    """Replay over restarts. Each run in the store can have other settings and specifications."""
    runs = deque(store.runs())

    def begin(run: RunInfo, state: bytes | None) -> TradingKernel:
        config = decode(run.config_json, AppConfig)
        specs = store.instruments(config.strategy.instruments, run.started_ns)
        kernel = make_kernel(config, specs, run.started_ns)
        if state is not None:
            kernel.import_state(state)
        return kernel

    if not runs:
        raise RuntimeError("the database has no run")
    run = runs.popleft()
    if state is not None:
        last = decode(state, KernelState).seq or 0
        while runs and runs[0].first_seq <= last:
            run = runs.popleft()
    kernel = begin(run, state)
    for item in inputs:
        while runs and runs[0].first_seq <= item.seq:
            kernel = begin(
                runs.popleft(), kernel.export_state() if kernel.last_seq is not None else None
            )
        kernel.handle(item)
        kernel.take_changes()
    return kernel


def recover(
    store: CoreStore, journal: Journal, code_commit: str, make_kernel: KernelFactory
) -> tuple[TradingKernel, RecoveryReport] | None:
    """Replay with the settings of the last run, then save a checkpoint so that every later
    input belongs to the next run. Returns None when there was no run yet."""
    last = store.last_run()
    if last is None:
        if journal.last_seq() is not None:
            raise RecoveryRefused("the journal has inputs, but the database has no run")
        return None
    try:
        saved = store.load_checkpoint()
        config = decode(last.config_json, AppConfig)
        specs = store.instruments(config.strategy.instruments)
    except (RuntimeError, ValueError, DecodeError) as error:
        raise RecoveryRefused(str(error)) from error
    behind = (journal.last_seq() or 0) > (saved[0] if saved is not None else 0)
    if behind and last.code_commit != code_commit:
        raise RecoveryRefused(
            f"the last run used version {last.code_commit} and did not stop cleanly. Start that"
            " version once, stop it cleanly, and then upgrade"
        )
    kernel = make_kernel(config, specs, last.started_ns)
    store.continue_run(last.run_id)
    report = rebuild(kernel, store, journal)
    if kernel.last_seq is not None:
        journal.sync()
        store.save_checkpoint(kernel.last_seq, kernel.export_state(), kernel.now_ns)
    return kernel, report


def restore_venue(venue: SimVenue, kernel: TradingKernel, store: CoreStore) -> None:
    """Quotes first: an order may only fill on data from after the restart."""
    for quote in decode(kernel.export_state(), KernelState).quotes:
        venue.on_market(quote)
    venue.restore(kernel.orders(), store.reports())


def record_refusal(
    store: CoreStore | None, state_dir: Path, refused: RecoveryRefused, seq: int, now_ns: int
) -> None:
    report = refused.report or RecoveryReport(
        checkpoint_seq=None,
        last_journal_seq=seq or None,
        replayed_inputs=0,
        recommitted_seq=None,
        unknown_orders=(),
        differences=refused.differences,
        state_sha256="",
    )
    with replacing(state_dir / "recovery_report.json") as path:
        path.write_bytes(encode(report) + b"\n")
    if store is not None:
        with contextlib.suppress(sqlite3.Error):  # the report file already holds the reason
            store.add_incident(
                seq, IncidentKind.LEDGER_MISMATCH, Severity.CRITICAL, str(refused), now_ns
            )


# Settle open orders with the venue


async def reconcile(
    kernel: TradingKernel,
    adapter: ExecutionAdapter,
    now_ns: int,
    last_fill_ns: int,
    *,
    retry_seconds: Sequence[float] = RETRY_SECONDS,
) -> tuple[ExecutionReport, ...]:
    """Reports for the kernel, in the order to apply them. Orders that the venue cannot tell us
    about stay UNKNOWN. Raises RecoveryRefused when the venue and the core disagree."""
    state = decode(kernel.export_state(), KernelState)
    known = set(state.orders.fills)
    orders = {o.intent.client_order_id: o for o in state.orders.orders}
    positions = {h.instrument_id: h.quantity for h in state.account.holdings}
    first: list[ExecutionReport] = []
    asked = []
    for order in kernel.open_orders():
        if order.state in _NEVER_SENT:
            first.append(_note(order, OrderEventKind.EXPIRE, "never sent", now_ns))
            continue
        if order.state is not OrderState.UNKNOWN:
            first.append(_note(order, OrderEventKind.LOSE_CONTACT, "the core restarted", now_ns))
        asked.append(order)
    settled, unresolved = await _ask(asked, adapter, now_ns, known, retry_seconds)
    for report in settled:
        if report.fill is not None:
            _move(positions, report.fill)

    differences = []
    for fill in await adapter.fills_since(max(last_fill_ns - NS_PER_DAY, 0)):
        if (adapter.venue, fill.fill_id) in known:
            continue
        if fill.client_order_id in unresolved:
            _move(positions, fill)
        else:
            differences.append(f"fill {fill.fill_id} at the venue is not in the ledger")
    held = {i: q for i, q in positions.items() if q != 0 and venue_of(i) == adapter.venue}
    reported = await adapter.position_quantities()
    for instrument_id in sorted({*held, *reported}):
        want, have = held.get(instrument_id, _ZERO), reported.get(instrument_id, _ZERO)
        if want != have:
            differences.append(f"{instrument_id} is {want:f}, the venue says {have:f}")
    for order_id in sorted(await adapter.open_order_ids()):
        found = orders.get(order_id)
        if found is None or found.state in TERMINAL_STATES:
            differences.append(f"order {order_id} is open at the venue but not here")
    if differences:
        raise RecoveryRefused(*differences)
    return (*first, *settled)


async def settle_unknown(
    kernel: TradingKernel, adapter: ExecutionAdapter, now_ns: int
) -> tuple[ExecutionReport, ...]:
    """One more try for orders that stayed UNKNOWN. Other orders keep working meanwhile, so their
    reports can be on the way and a full comparison would find false differences."""
    known = set(decode(kernel.export_state(), KernelState).orders.fills)
    unknown = [o for o in kernel.open_orders() if o.state is OrderState.UNKNOWN]
    return tuple((await _ask(unknown, adapter, now_ns, known, ()))[0])


async def _ask(
    orders: Sequence[Order],
    adapter: ExecutionAdapter,
    now_ns: int,
    known: set[tuple[str, str]],
    retry_seconds: Sequence[float],
) -> tuple[list[ExecutionReport], set[str]]:
    settled: list[ExecutionReport] = []
    unresolved: set[str] = set()
    for order in orders:
        answer = await _lookup(adapter, order.intent.client_order_id, retry_seconds)
        if answer is None:
            unresolved.add(order.intent.client_order_id)
        else:
            settled += _settle(order, answer, known, now_ns)
    return settled, unresolved


def _move(positions: dict[str, Decimal], fill: Fill) -> None:
    before = positions.get(fill.instrument_id, _ZERO)
    positions[fill.instrument_id] = before + fill.side.sign * fill.quantity


def _note(order: Order, kind: OrderEventKind, reason: str, now_ns: int) -> ExecutionReport:
    order_id = order.intent.client_order_id
    return ExecutionReport(
        report_id=f"core-{now_ns}-{kind.value.lower()}-{order_id}",
        client_order_id=order_id,
        kind=kind,
        venue_order_id=order.venue_order_id,
        fill=None,
        reason=reason,
        ts_event=now_ns,
        ts_available=now_ns,
    )


async def _lookup(
    adapter: ExecutionAdapter, order_id: str, retry_seconds: Sequence[float]
) -> tuple[ExecutionReport, ...] | None:
    for wait in (0.0, *retry_seconds):
        await asyncio.sleep(wait)
        try:
            async with asyncio.timeout(LOOKUP_TIMEOUT_SECONDS):
                return await adapter.lookup(order_id)
        except (OSError, TimeoutError):
            continue
    return None


def _settle(
    order: Order,
    answer: Sequence[ExecutionReport],
    known: set[tuple[str, str]],
    now_ns: int,
) -> list[ExecutionReport]:
    """Missing fills, then one final report. The fills are added to `known`."""
    order_id, filled, result = order.intent.client_order_id, order.filled_quantity, []
    for report in answer:
        fill = report.fill
        if report.client_order_id != order_id:
            raise RecoveryRefused(f"the venue answered for another order than {order_id}")
        if fill is None or (venue_of(fill.instrument_id), fill.fill_id) in known:
            continue
        known.add((venue_of(fill.instrument_id), fill.fill_id))
        filled += fill.quantity
        result.append(report)
    if filled > order.intent.quantity:
        raise RecoveryRefused(f"order {order_id} is overfilled at the venue")
    if not answer:
        if filled > 0:
            raise RecoveryRefused(f"order {order_id} has fills, but the venue does not know it")
        return [_note(order, OrderEventKind.RECONCILE_NOT_FOUND, "not known at the venue", now_ns)]
    if filled < order.intent.quantity:
        final = next((r for r in reversed(answer) if r.kind in _FINISHED), None)
        result.append(final or _note(order, OrderEventKind.RECONCILE_OPEN, "working", now_ns))
    return result
