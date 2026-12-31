"""Order lifecycle. TRANSITIONS is the only definition of legal state changes."""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from bot.types.base import (
    Frozen,
    InstrumentId,
    Slug,
    TsNs,
    UuidStr,
    require,
    require_non_negative,
    require_positive,
)
from bot.types.mode import ExecutionMode


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1


class OrderType(StrEnum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


class TimeInForce(StrEnum):
    GTC = "GTC"
    IOC = "IOC"
    GTD = "GTD"


class OrderOrigin(StrEnum):
    STRATEGY = "STRATEGY"
    FLATTEN = "FLATTEN"


class Liquidity(StrEnum):
    MAKER = "MAKER"
    TAKER = "TAKER"


class OrderIntent(Frozen, frozen=True, kw_only=True):
    """A request that has not passed the risk gate."""

    client_order_id: UuidStr
    mode: ExecutionMode
    strategy_id: Slug
    instrument_id: InstrumentId
    side: Side
    order_type: OrderType
    quantity: Decimal
    limit_price: Decimal | None
    time_in_force: TimeInForce
    ts_expire: TsNs | None
    reduce_only: bool
    origin: OrderOrigin
    ts_decision: TsNs
    decision_price: Decimal  # mid price at decision, used for slippage attribution

    def __post_init__(self) -> None:
        require_positive("quantity", self.quantity)
        require_positive("decision_price", self.decision_price)
        require(
            (self.limit_price is not None) == (self.order_type is OrderType.LIMIT),
            "limit_price is required for limit orders and forbidden for market orders",
        )
        if self.limit_price is not None:
            require_positive("limit_price", self.limit_price)
        require(
            (self.ts_expire is not None) == (self.time_in_force is TimeInForce.GTD),
            "ts_expire is required for GTD and forbidden otherwise",
        )
        require(
            self.order_type is OrderType.LIMIT or self.time_in_force is TimeInForce.IOC,
            "market orders must be IOC",
        )
        require(
            self.origin is not OrderOrigin.FLATTEN or self.reduce_only,
            "flatten orders must be reduce-only",
        )


class OrderState(StrEnum):
    CREATED = "CREATED"
    RISK_APPROVED = "RISK_APPROVED"
    SUBMITTED = "SUBMITTED"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CANCEL_PENDING = "CANCEL_PENDING"
    UNKNOWN = "UNKNOWN"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


TERMINAL_STATES = frozenset(
    {OrderState.FILLED, OrderState.CANCELLED, OrderState.REJECTED, OrderState.EXPIRED}
)


class OrderEventKind(StrEnum):
    RISK_APPROVE = "RISK_APPROVE"
    RISK_REJECT = "RISK_REJECT"
    SUBMIT = "SUBMIT"
    ACK = "ACK"
    PARTIAL_FILL = "PARTIAL_FILL"
    FULL_FILL = "FULL_FILL"
    CANCEL_REQUEST = "CANCEL_REQUEST"
    CANCEL_ACK = "CANCEL_ACK"
    CANCEL_REJECT = "CANCEL_REJECT"
    VENUE_REJECT = "VENUE_REJECT"
    EXPIRE = "EXPIRE"
    LOSE_CONTACT = "LOSE_CONTACT"
    RECONCILE_OPEN = "RECONCILE_OPEN"
    RECONCILE_NOT_FOUND = "RECONCILE_NOT_FOUND"


_S = OrderState
_E = OrderEventKind

TRANSITIONS: dict[tuple[OrderState, OrderEventKind], OrderState] = {
    (_S.CREATED, _E.RISK_APPROVE): _S.RISK_APPROVED,
    (_S.CREATED, _E.RISK_REJECT): _S.REJECTED,
    (_S.CREATED, _E.EXPIRE): _S.EXPIRED,
    (_S.RISK_APPROVED, _E.SUBMIT): _S.SUBMITTED,
    (_S.RISK_APPROVED, _E.EXPIRE): _S.EXPIRED,
    (_S.SUBMITTED, _E.ACK): _S.ACKNOWLEDGED,
    (_S.SUBMITTED, _E.PARTIAL_FILL): _S.PARTIALLY_FILLED,
    (_S.SUBMITTED, _E.FULL_FILL): _S.FILLED,
    (_S.SUBMITTED, _E.VENUE_REJECT): _S.REJECTED,
    (_S.SUBMITTED, _E.CANCEL_REQUEST): _S.CANCEL_PENDING,
    (_S.SUBMITTED, _E.CANCEL_ACK): _S.CANCELLED,
    (_S.SUBMITTED, _E.EXPIRE): _S.EXPIRED,
    (_S.SUBMITTED, _E.LOSE_CONTACT): _S.UNKNOWN,
    (_S.ACKNOWLEDGED, _E.PARTIAL_FILL): _S.PARTIALLY_FILLED,
    (_S.ACKNOWLEDGED, _E.FULL_FILL): _S.FILLED,
    (_S.ACKNOWLEDGED, _E.CANCEL_REQUEST): _S.CANCEL_PENDING,
    (_S.ACKNOWLEDGED, _E.CANCEL_ACK): _S.CANCELLED,
    (_S.ACKNOWLEDGED, _E.EXPIRE): _S.EXPIRED,
    (_S.ACKNOWLEDGED, _E.LOSE_CONTACT): _S.UNKNOWN,
    (_S.PARTIALLY_FILLED, _E.ACK): _S.PARTIALLY_FILLED,
    (_S.PARTIALLY_FILLED, _E.PARTIAL_FILL): _S.PARTIALLY_FILLED,
    (_S.PARTIALLY_FILLED, _E.FULL_FILL): _S.FILLED,
    (_S.PARTIALLY_FILLED, _E.CANCEL_REQUEST): _S.CANCEL_PENDING,
    (_S.PARTIALLY_FILLED, _E.CANCEL_ACK): _S.CANCELLED,
    (_S.PARTIALLY_FILLED, _E.EXPIRE): _S.EXPIRED,
    (_S.PARTIALLY_FILLED, _E.LOSE_CONTACT): _S.UNKNOWN,
    (_S.CANCEL_PENDING, _E.ACK): _S.CANCEL_PENDING,
    (_S.CANCEL_PENDING, _E.PARTIAL_FILL): _S.CANCEL_PENDING,
    (_S.CANCEL_PENDING, _E.FULL_FILL): _S.FILLED,
    (_S.CANCEL_PENDING, _E.CANCEL_ACK): _S.CANCELLED,
    (_S.CANCEL_PENDING, _E.VENUE_REJECT): _S.REJECTED,
    (_S.CANCEL_PENDING, _E.EXPIRE): _S.EXPIRED,
    (_S.CANCEL_PENDING, _E.LOSE_CONTACT): _S.UNKNOWN,
    # CANCEL_REJECT and RECONCILE_OPEN depend on the filled quantity; see next_state().
    (_S.UNKNOWN, _E.PARTIAL_FILL): _S.UNKNOWN,
    (_S.UNKNOWN, _E.FULL_FILL): _S.FILLED,
    (_S.UNKNOWN, _E.CANCEL_ACK): _S.CANCELLED,
    (_S.UNKNOWN, _E.VENUE_REJECT): _S.REJECTED,
    (_S.UNKNOWN, _E.EXPIRE): _S.EXPIRED,
    (_S.UNKNOWN, _E.LOSE_CONTACT): _S.UNKNOWN,
    (_S.UNKNOWN, _E.RECONCILE_NOT_FOUND): _S.REJECTED,
}


class InvalidTransition(RuntimeError):
    """The kernel must raise a LEDGER_MISMATCH incident and halt when this is raised."""


def next_state(state: OrderState, event: OrderEventKind, *, filled_quantity: Decimal) -> OrderState:
    """filled_quantity is the total after applying the event."""
    working = _S.PARTIALLY_FILLED if filled_quantity > 0 else _S.ACKNOWLEDGED
    if state is _S.CANCEL_PENDING and event is _E.CANCEL_REJECT:
        return working
    if state is _S.UNKNOWN and event is _E.RECONCILE_OPEN:
        return working
    if state is _S.UNKNOWN and event is _E.RECONCILE_NOT_FOUND and filled_quantity > 0:
        raise InvalidTransition("a partly filled order cannot be missing at the venue")
    try:
        return TRANSITIONS[(state, event)]
    except KeyError:
        raise InvalidTransition(f"{state} does not accept {event}") from None


class Order(Frozen, frozen=True, kw_only=True):
    """Durable order record. This is the state restored after a crash."""

    intent: OrderIntent
    state: OrderState
    venue_order_id: str | None
    filled_quantity: Decimal
    average_fill_price: Decimal | None
    ts_created: TsNs
    ts_updated: TsNs
    reason: str = ""

    def __post_init__(self) -> None:
        require_non_negative("filled_quantity", self.filled_quantity)
        require(self.filled_quantity <= self.intent.quantity, "order is overfilled")
        require(
            (self.average_fill_price is not None) == (self.filled_quantity > 0),
            "average_fill_price is required exactly when something has filled",
        )
        if self.state is OrderState.FILLED:
            require(self.filled_quantity == self.intent.quantity, "filled order is not complete")
        require(self.ts_updated >= self.ts_created, "ts_updated is before ts_created")

    @property
    def remaining(self) -> Decimal:
        return self.intent.quantity - self.filled_quantity


class Fill(Frozen, frozen=True, kw_only=True):
    fill_id: str  # unique per venue; repeated deliveries carry the same value
    client_order_id: UuidStr
    instrument_id: InstrumentId
    side: Side
    price: Decimal
    quantity: Decimal
    liquidity: Liquidity
    fee_asset: str
    fee_amount: Decimal  # positive is a cost, negative is a rebate
    ts_event: TsNs
    ts_available: TsNs

    def __post_init__(self) -> None:
        require(len(self.fill_id) > 0, "fill_id is required")
        require_positive("price", self.price)
        require_positive("quantity", self.quantity)
        require(self.fee_amount.is_finite(), "fee_amount must be finite")
        require(self.ts_available >= self.ts_event, "fill cannot be available before it happens")


class ExecutionReport(Frozen, frozen=True, kw_only=True):
    """The only message type an ExecutionAdapter sends back to the core."""

    report_id: str
    client_order_id: UuidStr
    kind: OrderEventKind
    venue_order_id: str | None
    fill: Fill | None
    reason: str
    ts_event: TsNs
    ts_available: TsNs

    def __post_init__(self) -> None:
        is_fill = self.kind in (OrderEventKind.PARTIAL_FILL, OrderEventKind.FULL_FILL)
        require((self.fill is not None) == is_fill, "fill is required exactly for fill reports")
        if self.fill is not None:
            require(self.fill.client_order_id == self.client_order_id, "fill is for another order")
        require(self.ts_available >= self.ts_event, "report cannot arrive before it happens")
