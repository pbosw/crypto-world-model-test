from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import pytest
from msgspec.structs import replace

from bot.kernel.order_manager import OrderManager
from bot.types.base import decode
from bot.types.mode import ExecutionMode
from bot.types.orders import (
    ExecutionReport,
    InvalidTransition,
    OrderEventKind,
    OrderIntent,
    OrderOrigin,
    OrderState,
    OrderType,
    Side,
    TimeInForce,
)

FIXTURE = Path(__file__).resolve().parents[2] / "tests/fixtures/execution_reports.jsonl"
TS = 1798761600000000000


def load() -> dict[int, list[ExecutionReport]]:
    cases: dict[int, list[ExecutionReport]] = defaultdict(list)
    for line in FIXTURE.read_text().splitlines():
        report = decode(line, ExecutionReport)
        cases[int(report.client_order_id[-1])].append(report)
    return cases


def submitted(client_order_id: str) -> OrderManager:
    manager = OrderManager()
    manager.create(
        OrderIntent(
            client_order_id=client_order_id,
            mode=ExecutionMode.PAPER_SIM,
            strategy_id="test",
            instrument_id="BTC-USD.SPOT.KRAKEN",
            side=Side.BUY,
            order_type=OrderType.LIMIT,
            quantity=Decimal("0.01"),
            limit_price=Decimal(100000),
            time_in_force=TimeInForce.GTC,
            ts_expire=None,
            reduce_only=False,
            origin=OrderOrigin.STRATEGY,
            ts_decision=TS,
            decision_price=Decimal(100000),
        ),
        TS,
    )
    manager.transition(client_order_id, OrderEventKind.RISK_APPROVE, TS)
    manager.transition(client_order_id, OrderEventKind.SUBMIT, TS)
    return manager


@pytest.mark.parametrize(
    ("case", "state", "filled", "fills"),
    [
        (1, OrderState.FILLED, "0.01", 2),
        (2, OrderState.REJECTED, "0", 0),
        (3, OrderState.FILLED, "0.01", 2),
        (4, OrderState.PARTIALLY_FILLED, "0.004", 1),
        (5, OrderState.CANCELLED, "0.004", 1),
    ],
)
def test_reports_lose_and_double_nothing(
    case: int, state: OrderState, filled: str, fills: int
) -> None:
    reports = load()[case]
    order_id = reports[0].client_order_id
    manager = submitted(order_id)
    new = 0
    for report in reports:
        if case == 5 and report.kind is OrderEventKind.PARTIAL_FILL:
            manager.transition(order_id, OrderEventKind.CANCEL_REQUEST, report.ts_event)
        new += manager.apply_report(report)[1] is not None
    order = manager.get(order_id)
    assert order is not None
    assert (order.state, order.filled_quantity, new) == (state, Decimal(filled), fills)


def test_fill_after_cancel_raises_and_changes_nothing() -> None:
    *before, late = load()[6]
    manager = submitted(late.client_order_id)
    for report in before:
        manager.apply_report(report)
    order = manager.get(late.client_order_id)
    with pytest.raises(InvalidTransition):
        manager.apply_report(late)
    assert manager.get(late.client_order_id) == order


def test_redelivered_fill_is_ignored_after_the_order_is_done() -> None:
    reports = load()[1]
    manager = submitted(reports[0].client_order_id)
    for report in reports:
        manager.apply_report(report)
    order, fill = manager.apply_report(reports[1])
    assert fill is None
    assert order.state is OrderState.FILLED


def test_late_reports_without_news_are_ignored_but_contradictions_raise() -> None:
    reports = load()[1]
    ack = next(r for r in reports if r.kind is OrderEventKind.ACK)
    manager = submitted(ack.client_order_id)
    for report in reports:
        manager.apply_report(report)
    order = manager.get(ack.client_order_id)
    for kind in (OrderEventKind.ACK, OrderEventKind.CANCEL_REJECT):
        assert manager.apply_report(replace(ack, kind=kind)) == (order, None)
    for wrong in (
        replace(ack, venue_order_id="other"),
        replace(ack, kind=OrderEventKind.CANCEL_ACK),
        replace(ack, kind=OrderEventKind.VENUE_REJECT),
    ):
        with pytest.raises(InvalidTransition):
            manager.apply_report(wrong)
    # An order that we believe never reached the venue must not turn out to be open there.
    manager = submitted(ack.client_order_id)
    manager.transition(ack.client_order_id, OrderEventKind.LOSE_CONTACT, TS)
    manager.transition(ack.client_order_id, OrderEventKind.RECONCILE_NOT_FOUND, TS)
    with pytest.raises(InvalidTransition):
        manager.apply_report(ack)
