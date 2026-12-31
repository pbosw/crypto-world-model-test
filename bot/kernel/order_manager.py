"""Order state and fill totals. Venue reports may repeat or arrive out of order."""

from __future__ import annotations

from decimal import Context, Decimal, localcontext

import msgspec

from bot.types.base import Frozen
from bot.types.orders import (
    TERMINAL_STATES,
    ExecutionReport,
    Fill,
    InvalidTransition,
    Order,
    OrderEventKind,
    OrderIntent,
    OrderState,
    next_state,
)

MONEY_PRECISION = 38
_CLOSED = (OrderState.CANCELLED, OrderState.EXPIRED)


def _says_nothing_new(order: Order, report: ExecutionReport) -> bool:
    """Late or repeated reports without a fill that fit what is known. All others must halt."""
    state, kind = order.state, report.kind
    if kind is OrderEventKind.CANCEL_REJECT:  # the order stays as it is
        return state is not OrderState.CANCEL_PENDING
    if kind in (OrderEventKind.CANCEL_ACK, OrderEventKind.EXPIRE):
        return state in _CLOSED
    if kind is OrderEventKind.VENUE_REJECT:
        return state is OrderState.REJECTED
    if kind is OrderEventKind.ACK:
        # Without a venue ID the order was never accepted, so an ACK contradicts the ledger.
        same = order.venue_order_id is not None and order.venue_order_id == report.venue_order_id
        return same and state in (OrderState.ACKNOWLEDGED, OrderState.FILLED, *_CLOSED)
    return False


def venue_of(instrument_id: str) -> str:
    return instrument_id.rsplit(".", 1)[1]


class OrderManagerState(Frozen, frozen=True, kw_only=True):
    orders: tuple[Order, ...]  # creation order
    costs: tuple[tuple[str, Decimal], ...]
    fills: tuple[tuple[str, str], ...]


class OrderManager:
    def __init__(self) -> None:
        self._orders: dict[str, Order] = {}
        self._cost: dict[str, Decimal] = {}
        self._fills: set[tuple[str, str]] = set()
        self._open: dict[str, None] = {}  # creation order; avoids scanning finished orders

    def create(self, intent: OrderIntent, ts: int) -> Order:
        if intent.client_order_id in self._orders:
            raise ValueError(f"order {intent.client_order_id} already exists")
        order = Order(
            intent=intent,
            state=OrderState.CREATED,
            venue_order_id=None,
            filled_quantity=Decimal(0),
            average_fill_price=None,
            ts_created=ts,
            ts_updated=ts,
        )
        self._store(order)
        return order

    def transition(
        self, client_order_id: str, event: OrderEventKind, ts: int, reason: str = ""
    ) -> Order:
        if event in (OrderEventKind.PARTIAL_FILL, OrderEventKind.FULL_FILL):
            raise ValueError("fills must arrive through apply_report")
        return self._advance(self._require(client_order_id), event, ts, reason, None)

    def apply_report(self, report: ExecutionReport) -> tuple[Order, Fill | None]:
        order = self._require(report.client_order_id)
        fill = report.fill
        if fill is None:
            if _says_nothing_new(order, report):
                return order, None
            return (
                self._advance(
                    order, report.kind, report.ts_available, report.reason, report.venue_order_id
                ),
                None,
            )
        intent = order.intent
        key = (venue_of(intent.instrument_id), fill.fill_id)
        if key in self._fills:
            return order, None
        if (fill.instrument_id, fill.side) != (intent.instrument_id, intent.side):
            raise InvalidTransition("fill does not match the order's instrument and side")
        with localcontext(Context(prec=MONEY_PRECISION)):
            filled = order.filled_quantity + fill.quantity
            cost = self._cost.get(intent.client_order_id, Decimal(0)) + fill.quantity * fill.price
            average = cost / filled
        if filled > intent.quantity:
            raise InvalidTransition("fill is larger than the remaining quantity")
        complete = filled == intent.quantity
        if report.kind is OrderEventKind.FULL_FILL and not complete:
            raise InvalidTransition("a full fill left a remainder")
        event = OrderEventKind.FULL_FILL if complete else OrderEventKind.PARTIAL_FILL
        updated = msgspec.structs.replace(
            order,
            state=next_state(order.state, event, filled_quantity=filled),
            venue_order_id=report.venue_order_id or order.venue_order_id,
            filled_quantity=filled,
            average_fill_price=average,
            ts_updated=max(order.ts_updated, report.ts_available),
            reason=report.reason or order.reason,
        )
        self._store(updated)
        self._cost[intent.client_order_id] = cost
        self._fills.add(key)
        return updated, fill

    def all_orders(self) -> tuple[Order, ...]:
        return tuple(self._orders.values())

    def export(self) -> OrderManagerState:
        return OrderManagerState(
            orders=self.all_orders(),
            costs=tuple(sorted(self._cost.items())),
            fills=tuple(sorted(self._fills)),
        )

    def restore(self, state: OrderManagerState) -> None:
        self._orders = {o.intent.client_order_id: o for o in state.orders}
        self._cost = dict(state.costs)
        self._fills = set(state.fills)
        self._open = {
            o.intent.client_order_id: None for o in state.orders if o.state not in TERMINAL_STATES
        }

    def get(self, client_order_id: str) -> Order | None:
        return self._orders.get(client_order_id)

    def open_orders(self) -> tuple[Order, ...]:
        return tuple(self._orders[client_order_id] for client_order_id in self._open)

    @property
    def has_open_orders(self) -> bool:
        return bool(self._open)

    def instruments_with_unknown_orders(self) -> frozenset[str]:
        return frozenset(
            o.intent.instrument_id for o in self.open_orders() if o.state is OrderState.UNKNOWN
        )

    def _require(self, client_order_id: str) -> Order:
        order = self._orders.get(client_order_id)
        if order is None:
            raise InvalidTransition(f"order {client_order_id} is not known")
        return order

    def _advance(
        self, order: Order, event: OrderEventKind, ts: int, reason: str, venue_order_id: str | None
    ) -> Order:
        updated = msgspec.structs.replace(
            order,
            state=next_state(order.state, event, filled_quantity=order.filled_quantity),
            venue_order_id=venue_order_id or order.venue_order_id,
            ts_updated=max(order.ts_updated, ts),
            reason=reason or order.reason,
        )
        self._store(updated)
        return updated

    def _store(self, order: Order) -> None:
        client_order_id = order.intent.client_order_id
        self._orders[client_order_id] = order
        if order.state in TERMINAL_STATES:
            self._open.pop(client_order_id, None)
        else:
            self._open[client_order_id] = None
