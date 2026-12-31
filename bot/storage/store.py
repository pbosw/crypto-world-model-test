"""core.sqlite. One writer, one transaction per kernel input, nothing repaired silently."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from decimal import Context, Decimal, localcontext
from pathlib import Path

from bot.kernel.changes import KernelChanges
from bot.kernel.order_manager import MONEY_PRECISION, venue_of
from bot.kernel.tax_lots import LotClosure, TaxLot, TaxLotBook
from bot.types.base import CONTRACT_VERSION, Frozen, decode, encode
from bot.types.instruments import AssetClass, InstrumentSpec
from bot.types.kernel import (
    AnyKernelInput,
    CommandInput,
    IncidentKind,
    ReportInput,
    Severity,
)
from bot.types.mode import ExecutionMode
from bot.types.orders import (
    ExecutionReport,
    Fill,
    Liquidity,
    Order,
    OrderIntent,
    OrderState,
    Side,
)
from bot.types.portfolio import AccountSnapshot, LedgerTxn
from bot.types.risk import KillSwitch

_SETTINGS = (
    "PRAGMA journal_mode = WAL",
    "PRAGMA synchronous = FULL",
    "PRAGMA foreign_keys = ON",
    "PRAGMA busy_timeout = 5000",
    "PRAGMA trusted_schema = OFF",
)
_MIGRATION = re.compile(r"^core_(\d{4})\.sql$")


class RunInfo(Frozen, frozen=True, kw_only=True):
    run_id: str
    mode: ExecutionMode
    account_id: str
    code_commit: str
    config_json: bytes
    root_seed: int
    started_ns: int
    first_seq: int


def decimal_text(value: Decimal) -> str:
    return format(value, "f")


def _optional(value: Decimal | None) -> str | None:
    return None if value is None else decimal_text(value)


def _json(value: object) -> str:
    return encode(value).decode()


class CoreStore:
    def __init__(self, path: Path, migrations: Path) -> None:
        if sqlite3.sqlite_version_info < (3, 37, 0):
            raise RuntimeError("SQLite 3.37 or newer is required")
        self._db = sqlite3.connect(path, isolation_level=None)
        self._run_id: str | None = None
        try:
            for setting in _SETTINGS:
                self._db.execute(setting)
            check = self._db.execute("PRAGMA quick_check").fetchall()
            if check != [("ok",)]:
                raise RuntimeError(f"database is damaged: {check[0][0]}")
            self._migrate(migrations)
            self._book = self._load_book()
        except BaseException:
            self._db.close()
            raise

    @classmethod
    def read_only(cls, path: Path) -> CoreStore:
        """For reports. Works while a core runs and can never change the file."""
        store = cls.__new__(cls)
        uri = f"{path.absolute().as_uri()}?mode=ro"
        store._db = sqlite3.connect(uri, uri=True, isolation_level=None)
        store._db.execute("PRAGMA busy_timeout = 5000")
        store._db.execute("BEGIN")  # every query sees the same moment
        store._run_id = None
        return store

    def _migrate(self, folder: Path) -> None:
        files = {int(m[1]): p for p in folder.iterdir() if (m := _MIGRATION.match(p.name))}
        has_table = self._db.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'schema_version'"
        ).fetchone()
        rows = self._db.execute("SELECT version FROM schema_version") if has_table else ()
        applied = {row[0] for row in rows}
        if not files or sorted(files) != list(range(1, len(files) + 1)):
            raise RuntimeError("migration files are missing or not numbered 1, 2, 3 ...")
        if not applied <= set(files):
            raise RuntimeError("the database is newer than this code")
        for version in sorted(set(files) - applied):
            script = files[version].read_text(encoding="utf-8")
            try:
                self._db.executescript(
                    f"BEGIN IMMEDIATE;\n{script}\n"
                    f"INSERT INTO schema_version VALUES ({version}, 0);\nCOMMIT;"
                )
            except sqlite3.Error:
                if self._db.in_transaction:
                    self._db.execute("ROLLBACK")
                raise

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield self._db
            self._db.execute("COMMIT")
        except BaseException:
            if self._db.in_transaction:
                self._db.execute("ROLLBACK")
            raise

    def begin_run(self, run: RunInfo, instruments: Sequence[InstrumentSpec]) -> None:
        with self._transaction() as db:
            db.execute(
                "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,NULL,NULL)",
                (
                    run.run_id,
                    run.mode.value,
                    run.account_id,
                    run.code_commit,
                    run.config_json.decode(),
                    hashlib.sha256(run.config_json).hexdigest(),
                    CONTRACT_VERSION,
                    run.root_seed,
                    run.started_ns,
                    run.first_seq,
                ),
            )
            for spec in instruments:
                db.execute(
                    "UPDATE instruments SET valid_to_ns = ? WHERE instrument_id = ?"
                    " AND valid_to_ns IS NULL AND valid_from_ns < ?",
                    (spec.valid_from, spec.instrument_id, spec.valid_from),
                )
                db.execute(
                    "INSERT INTO instruments VALUES (?,?,?,?,?,?,?)"
                    " ON CONFLICT (instrument_id, valid_from_ns) DO UPDATE SET"
                    " valid_to_ns = excluded.valid_to_ns, status = excluded.status,"
                    " spec_json = excluded.spec_json",
                    (
                        spec.instrument_id,
                        spec.valid_from,
                        spec.valid_to,
                        spec.asset_class.value,
                        spec.venue,
                        spec.status.value,
                        _json(spec),
                    ),
                )
        self._run_id = run.run_id

    def commit(self, item: AnyKernelInput, changes: KernelChanges) -> None:
        """All rows or none. If this raises, the caller must stop the process."""
        if self._run_id is None:
            raise RuntimeError("begin_run must come first")
        with self._transaction() as db:
            if isinstance(item, ReportInput | CommandInput):
                kind = type(item).__struct_config__.tag
                db.execute(
                    "INSERT INTO kernel_inputs VALUES (?,?,?,?,?)",
                    (item.seq, self._run_id, item.ts, kind, _json(item)),
                )
            for order in changes.orders:
                self._write_order(db, order, self._run_id)
            db.executemany(
                "INSERT INTO order_events VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        e.client_order_id,
                        e.event_no,
                        e.cause_seq,
                        e.kind.value,
                        e.from_state.value,
                        e.to_state.value,
                        e.ts,
                    )
                    for e in changes.order_events
                ],
            )
            db.executemany(
                "INSERT INTO risk_decisions VALUES (?,?,?,?,?,?)",
                [
                    (
                        d.client_order_id,
                        int(d.approved),
                        _json(d.reasons),
                        decimal_text(d.equity_usd),
                        decimal_text(d.gross_exposure_usd),
                        d.ts_decided,
                    )
                    for d in changes.risk_decisions
                ],
            )
            db.executemany(
                "INSERT INTO fills VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        venue_of(f.instrument_id),
                        f.fill_id,
                        f.client_order_id,
                        f.instrument_id,
                        f.side.value,
                        decimal_text(f.price),
                        decimal_text(f.quantity),
                        f.liquidity.value,
                        f.fee_asset,
                        decimal_text(f.fee_amount),
                        f.ts_event,
                        f.ts_available,
                    )
                    for f in changes.fills
                ],
            )
            self._write_lots(db, changes.fills)
            for txn in changes.ledger_txns:
                self._write_txn(db, txn)
            db.executemany(
                "INSERT INTO incidents (cause_seq, kind, severity, detail, ts_ns)"
                " VALUES (?,?,?,?,?)",
                [
                    (i.cause_seq, i.kind.value, i.severity.value, i.detail, item.ts)
                    for i in changes.incidents
                ],
            )
            db.executemany(
                "INSERT INTO kill_switch_events (cause_seq, cause, after_json, ts_ns)"
                " VALUES (?,?,?,?)",
                [(k.cause_seq, k.cause, _json(k.after), k.ts) for k in changes.kill_events],
            )
            snapshot, anchor = changes.snapshot, changes.day_anchor
            if snapshot is not None:
                db.execute(
                    "INSERT OR REPLACE INTO equity_snapshots VALUES (?,?,?,?)",
                    (
                        snapshot.ts,
                        decimal_text(snapshot.equity_usd),
                        decimal_text(snapshot.cash_usd),
                        _json(snapshot),
                    ),
                )
            if anchor is not None:
                db.execute(
                    "INSERT INTO day_anchors VALUES (?,?,?)",
                    (anchor.utc_date, decimal_text(anchor.start_equity_usd), anchor.recorded_ns),
                )

    @staticmethod
    def _write_order(db: sqlite3.Connection, order: Order, run_id: str) -> None:
        intent = order.intent
        db.execute(
            "INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT (client_order_id) DO UPDATE SET state = excluded.state,"
            " filled_quantity = excluded.filled_quantity,"
            " average_fill_price = excluded.average_fill_price,"
            " venue_order_id = excluded.venue_order_id, reason = excluded.reason,"
            " updated_ns = excluded.updated_ns",
            (
                intent.client_order_id,
                run_id,
                intent.strategy_id,
                intent.instrument_id,
                intent.side.value,
                intent.origin.value,
                order.state.value,
                decimal_text(intent.quantity),
                decimal_text(order.filled_quantity),
                _optional(order.average_fill_price),
                order.venue_order_id,
                _json(intent),
                order.reason,
                order.ts_created,
                order.ts_updated,
            ),
        )

    def _load_book(self) -> TaxLotBook:
        lots = [
            TaxLot(
                lot_id=r[0],
                instrument_id=r[1],
                open_venue=r[2],
                open_fill_id=r[3],
                opened_ns=r[4],
                quantity=Decimal(r[5]),
                remaining_quantity=Decimal(r[6]),
                cost_usd=Decimal(r[7]),
            )
            for r in self._db.execute("SELECT * FROM tax_lots")
        ]
        closures = [
            LotClosure(
                lot_id=r[0],
                close_venue=r[1],
                close_fill_id=r[2],
                quantity=Decimal(r[3]),
                proceeds_usd=Decimal(r[4]),
                cost_usd=Decimal(r[5]),
                closed_ns=r[6],
            )
            for r in self._db.execute("SELECT * FROM lot_closures")
        ]
        self._book = TaxLotBook([x for x in lots if x.remaining_quantity > 0], closures)
        if not lots and (fills := self.fills()):  # the database is older than the lots
            with self._transaction() as db:
                self._write_lots(db, fills)
        return self._book

    def _write_lots(self, db: sqlite3.Connection, fills: Sequence[Fill]) -> None:
        for fill in fills:
            if fill.instrument_id.split(".")[1] == AssetClass.PERP.value:
                continue  # tax treatment of perps is not built
            lots, closures = self._book.apply_fill(fill, venue_of(fill.instrument_id))
            db.executemany(
                "INSERT INTO tax_lots VALUES (?,?,?,?,?,?,?,?) ON CONFLICT (lot_id)"
                " DO UPDATE SET remaining_quantity = excluded.remaining_quantity",
                [
                    (
                        x.lot_id,
                        x.instrument_id,
                        x.open_venue,
                        x.open_fill_id,
                        x.opened_ns,
                        decimal_text(x.quantity),
                        decimal_text(x.remaining_quantity),
                        decimal_text(x.cost_usd),
                    )
                    for x in lots
                ],
            )
            db.executemany(
                "INSERT INTO lot_closures VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        c.lot_id,
                        c.close_venue,
                        c.close_fill_id,
                        decimal_text(c.quantity),
                        decimal_text(c.proceeds_usd),
                        decimal_text(c.cost_usd),
                        c.closed_ns,
                    )
                    for c in closures
                ],
            )

    @staticmethod
    def _write_txn(db: sqlite3.Connection, txn: LedgerTxn) -> None:
        db.execute(
            "INSERT INTO ledger_txns VALUES (?,?,?,?,?)",
            (txn.txn_id, txn.kind.value, txn.instrument_id, txn.reference_id, txn.ts_event),
        )
        db.executemany(
            "INSERT INTO ledger_lines VALUES (?,?,?,?,?)",
            [
                (txn.txn_id, number, line.account.value, line.asset, decimal_text(line.amount))
                for number, line in enumerate(txn.lines, 1)
            ],
        )

    def save_checkpoint(self, last_seq: int, state: bytes, saved_ns: int) -> None:
        """Call Journal.sync first, so a checkpoint is never ahead of the journal."""
        if self._run_id is None:
            raise RuntimeError("begin_run must come first")
        with self._transaction() as db:
            db.execute(
                "INSERT OR REPLACE INTO kernel_checkpoint VALUES (1,?,?,?,?,?)",
                (
                    self._run_id,
                    last_seq,
                    state.decode(),
                    hashlib.sha256(state).hexdigest(),
                    saved_ns,
                ),
            )

    def load_checkpoint(self) -> tuple[int, bytes] | None:
        row = self._db.execute(
            "SELECT last_seq, state_json, state_sha256 FROM kernel_checkpoint"
        ).fetchone()
        if row is None:
            return None
        state = row[1].encode()
        if hashlib.sha256(state).hexdigest() != row[2]:
            raise RuntimeError("the checkpoint does not match its hash")
        return row[0], state

    @property
    def run_id(self) -> str:
        if self._run_id is None:
            raise RuntimeError("begin_run must come first")
        return self._run_id

    # Reads for recovery

    def runs(self) -> tuple[RunInfo, ...]:
        """Oldest first."""
        return tuple(
            RunInfo(
                run_id=row[0],
                mode=ExecutionMode(row[1]),
                account_id=row[2],
                code_commit=row[3],
                config_json=row[4].encode(),
                root_seed=row[5],
                started_ns=row[6],
                first_seq=row[7],
            )
            for row in self._db.execute(
                "SELECT run_id, mode, account_id, code_commit, config_json, root_seed, started_ns,"
                " first_seq FROM runs ORDER BY rowid"
            )
        )

    def last_run(self) -> RunInfo | None:
        return next(reversed(self.runs()), None)

    def last_cause_seq(self) -> int:
        """The newest input that changed orders, fills, balances or the kill switch."""
        row = self._db.execute(
            "SELECT max(coalesce((SELECT max(seq) FROM kernel_inputs), 0),"
            " coalesce((SELECT max(cause_seq) FROM order_events), 0),"
            " coalesce((SELECT max(cause_seq) FROM kill_switch_events), 0))"
        ).fetchone()
        return int(row[0])

    def continue_run(self, run_id: str) -> None:
        """Lets recovery finish the bookkeeping of a run that stopped."""
        self._run_id = run_id

    def instruments(
        self, instrument_ids: Sequence[str], at_ns: int | None = None
    ) -> tuple[InstrumentSpec, ...]:
        """The specifications of the last run, or of the run that was active at at_ns."""
        rows = dict(
            self._db.execute(
                "SELECT instrument_id, spec_json FROM instruments WHERE valid_from_ns <= ?"
                " ORDER BY valid_from_ns",  # the newest one wins
                (2**62 if at_ns is None else at_ns,),
            )
        )
        missing = [i for i in instrument_ids if i not in rows]
        if missing:
            raise RuntimeError(f"no stored specification for {', '.join(missing)}")
        return tuple(decode(rows[i], InstrumentSpec) for i in instrument_ids)

    def multipliers(self) -> dict[str, Decimal]:
        """The size of one contract per instrument, 1 for spot. It cannot change."""
        rows = self._db.execute("SELECT spec_json FROM instruments ORDER BY valid_from_ns")
        return {s.instrument_id: s.multiplier for r in rows if (s := decode(r[0], InstrumentSpec))}

    def orders(self) -> tuple[Order, ...]:
        rows = self._db.execute(
            "SELECT intent_json, state, venue_order_id, filled_quantity, average_fill_price,"
            " created_ns, updated_ns, reason, client_order_id, instrument_id, side, quantity"
            " FROM orders ORDER BY rowid"
        )
        found = []
        for row in rows:
            intent = decode(row[0], OrderIntent)
            columns = (
                intent.client_order_id,
                intent.instrument_id,
                intent.side.value,
                decimal_text(intent.quantity),
            )
            if columns != row[8:]:
                raise RuntimeError(f"the columns of order {row[8]} do not match its intent")
            found.append(
                Order(
                    intent=intent,
                    state=OrderState(row[1]),
                    venue_order_id=row[2],
                    filled_quantity=Decimal(row[3]),
                    average_fill_price=None if row[4] is None else Decimal(row[4]),
                    ts_created=row[5],
                    ts_updated=row[6],
                    reason=row[7],
                )
            )
        return tuple(found)

    def fills(self) -> tuple[Fill, ...]:
        rows = self._db.execute(
            "SELECT fill_id, client_order_id, instrument_id, side, price, quantity, liquidity,"
            " fee_asset, fee_amount, event_ns, available_ns FROM fills ORDER BY rowid"
        )
        return tuple(
            Fill(
                fill_id=r[0],
                client_order_id=r[1],
                instrument_id=r[2],
                side=Side(r[3]),
                price=Decimal(r[4]),
                quantity=Decimal(r[5]),
                liquidity=Liquidity(r[6]),
                fee_asset=r[7],
                fee_amount=Decimal(r[8]),
                ts_event=r[9],
                ts_available=r[10],
            )
            for r in rows
        )

    def reports(self) -> tuple[ExecutionReport, ...]:
        """Every execution report the kernel received, oldest first."""
        rows = self._db.execute(
            "SELECT input_json FROM kernel_inputs WHERE kind = 'report' ORDER BY seq"
        )
        return tuple(decode(row[0], ReportInput).report for row in rows)

    def ledger_totals(self) -> dict[tuple[str, str], Decimal]:
        """Keyed by (account, asset)."""
        totals: dict[tuple[str, str], Decimal] = {}
        with localcontext(Context(prec=MONEY_PRECISION)):
            for account, asset, amount in self._db.execute(
                "SELECT account, asset, amount FROM ledger_lines"
            ):
                key = (account, asset)
                totals[key] = totals.get(key, Decimal(0)) + Decimal(amount)
        return totals

    # Reads for reports

    def day_anchors(self) -> tuple[tuple[str, Decimal], ...]:
        """Equity at 00:00 UTC, oldest first."""
        rows = self._db.execute(
            "SELECT utc_date, start_equity_usd FROM day_anchors ORDER BY utc_date"
        )
        return tuple((day, Decimal(equity)) for day, equity in rows)

    def equity_between(self, start_ns: int, end_ns: int) -> Iterator[tuple[int, Decimal]]:
        rows = self._db.execute(
            "SELECT ts_ns, equity_usd FROM equity_snapshots WHERE ts_ns BETWEEN ? AND ?"
            " ORDER BY ts_ns",
            (start_ns, end_ns),
        )
        return ((ts, Decimal(equity)) for ts, equity in rows)

    def last_snapshot(self) -> AccountSnapshot | None:
        row = self._db.execute(
            "SELECT snapshot_json FROM equity_snapshots ORDER BY ts_ns DESC LIMIT 1"
        ).fetchone()
        return None if row is None else decode(row[0], AccountSnapshot)

    def incidents(self) -> tuple[tuple[int, str, str], ...]:
        """Time, kind and detail, oldest first."""
        rows = self._db.execute("SELECT ts_ns, kind, detail FROM incidents ORDER BY incident_id")
        return tuple((r[0], r[1], r[2]) for r in rows)

    def lot_profit(self) -> Decimal:
        """Profit of all closed lots, first in, first out."""
        rows = self._db.execute("SELECT proceeds_usd, cost_usd FROM lot_closures")
        with localcontext(Context(prec=MONEY_PRECISION)):
            return sum((Decimal(p) - Decimal(c) for p, c in rows), Decimal(0))

    def last_kill_switch(self) -> KillSwitch | None:
        row = self._db.execute(
            "SELECT after_json FROM kill_switch_events ORDER BY event_no DESC LIMIT 1"
        ).fetchone()
        return None if row is None else decode(row[0], KillSwitch)

    def has_rows_for(self, changes: KernelChanges, item: AnyKernelInput) -> bool:
        """True if every row exists, False if none does. Anything between is damage."""
        wanted: list[tuple[str, tuple[object, ...]]] = []
        if isinstance(item, ReportInput | CommandInput):
            wanted.append(("kernel_inputs WHERE seq = ?", (item.seq,)))
        for e in changes.order_events:
            wanted.append(
                (
                    "order_events WHERE client_order_id = ? AND event_no = ? AND kind = ?",
                    (e.client_order_id, e.event_no, e.kind.value),
                )
            )
        for d in changes.risk_decisions:
            wanted.append(("risk_decisions WHERE client_order_id = ?", (d.client_order_id,)))
        for f in changes.fills:
            wanted.append(
                (
                    "fills WHERE venue = ? AND fill_id = ?",
                    (venue_of(f.instrument_id), f.fill_id),
                )
            )
        for t in changes.ledger_txns:
            wanted.append(("ledger_txns WHERE txn_id = ?", (t.txn_id,)))
        for i in changes.incidents:
            wanted.append(
                (
                    "incidents WHERE cause_seq = ? AND kind = ? AND detail = ?",
                    (i.cause_seq, i.kind.value, i.detail),
                )
            )
        for k in changes.kill_events:
            wanted.append(
                ("kill_switch_events WHERE cause_seq = ? AND cause = ?", (k.cause_seq, k.cause))
            )
        if changes.day_anchor is not None:
            wanted.append(("day_anchors WHERE utc_date = ?", (changes.day_anchor.utc_date,)))
        if not wanted and changes.snapshot is not None:
            # Two inputs can share one snapshot row, so it only counts when it is alone.
            wanted.append(("equity_snapshots WHERE ts_ns = ?", (changes.snapshot.ts,)))
        found = sum(
            self._db.execute(f"SELECT 1 FROM {where} LIMIT 1", values).fetchone() is not None
            for where, values in wanted
        )
        if 0 < found < len(wanted):
            raise RuntimeError(f"input {item.seq} has only {found} of its {len(wanted)} rows")
        return found == len(wanted)

    def add_incident(
        self, seq: int, kind: IncidentKind, severity: Severity, detail: str, ts_ns: int
    ) -> None:
        """For a refused start. While the core runs, incidents come from the kernel."""
        with self._transaction() as db:
            db.execute(
                "INSERT INTO incidents (cause_seq, kind, severity, detail, ts_ns)"
                " VALUES (?,?,?,?,?)",
                (seq, kind.value, severity.value, detail, ts_ns),
            )

    def end_run(self, run_id: str, ended_ns: int, reason: str) -> None:
        with self._transaction() as db:
            db.execute(
                "UPDATE runs SET ended_ns = ?, end_reason = ? WHERE run_id = ?",
                (ended_ns, reason, run_id),
            )

    def close(self) -> None:
        self._db.close()
