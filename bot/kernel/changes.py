"""What one kernel input changed. The store writes these records in one transaction."""

from __future__ import annotations

from decimal import Decimal

from bot.types.base import Frozen, Seq, TsNs, UuidStr
from bot.types.kernel import IncidentEffect
from bot.types.orders import Fill, Order, OrderEventKind, OrderState
from bot.types.portfolio import AccountSnapshot, LedgerTxn
from bot.types.risk import KillSwitch, RiskDecision


class OrderEventRecord(Frozen, frozen=True, kw_only=True):
    client_order_id: UuidStr
    event_no: int
    cause_seq: Seq
    kind: OrderEventKind
    from_state: OrderState
    to_state: OrderState
    ts: TsNs


class KillEventRecord(Frozen, frozen=True, kw_only=True):
    cause_seq: Seq
    cause: str  # a KillCommand or KillTrigger value
    after: KillSwitch
    ts: TsNs


class DayAnchor(Frozen, frozen=True, kw_only=True):
    utc_date: str  # YYYY-MM-DD
    start_equity_usd: Decimal
    recorded_ns: TsNs


class KernelChanges(Frozen, frozen=True, kw_only=True):
    orders: tuple[Order, ...] = ()
    order_events: tuple[OrderEventRecord, ...] = ()
    risk_decisions: tuple[RiskDecision, ...] = ()
    fills: tuple[Fill, ...] = ()
    ledger_txns: tuple[LedgerTxn, ...] = ()
    incidents: tuple[IncidentEffect, ...] = ()
    kill_events: tuple[KillEventRecord, ...] = ()
    snapshot: AccountSnapshot | None = None
    day_anchor: DayAnchor | None = None

    def is_empty(self) -> bool:
        return self == _EMPTY


_EMPTY = KernelChanges()
