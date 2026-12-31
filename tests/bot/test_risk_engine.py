from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest
from msgspec.structs import replace

from bot.kernel.risk_engine import StandardRiskEngine
from bot.types.base import decode
from bot.types.config import load_config
from bot.types.instruments import InstrumentSpec, InstrumentStatus
from bot.types.interfaces import RiskInputs
from bot.types.market import DataOrigin, QuoteEvent
from bot.types.mode import ExecutionMode
from bot.types.orders import OrderIntent, OrderOrigin, OrderType, Side, TimeInForce
from bot.types.portfolio import AccountSnapshot
from bot.types.risk import KillState, KillSwitch, RiskReason

ROOT = Path(__file__).resolve().parents[2]
LIMITS = load_config([ROOT / "config/base.toml", ROOT / "missing.toml"]).risk
SPECS = [
    decode(line, InstrumentSpec)
    for line in (ROOT / "tests/fixtures/instruments.jsonl").read_text().splitlines()
]
SPEC, PERP = SPECS[0], SPECS[2]
NOW = 10**18
R = RiskReason
ENGINE = StandardRiskEngine(LIMITS)


def quote(age: int = 0) -> QuoteEvent:
    return QuoteEvent(
        instrument_id=SPEC.instrument_id,
        ts_event=NOW - age,
        ts_available=NOW - age,
        origin=DataOrigin.FIXTURE,
        bid_price=D("99999.5"),
        bid_quantity=D(5),
        ask_price=D("100000.5"),
        ask_quantity=D(5),
    )


ACCOUNT = AccountSnapshot(
    ts=NOW,
    cash_usd=D(10000),
    equity_usd=D(10000),
    gross_exposure_usd=D(0),
    day_start_equity_usd=D(10000),
    peak_equity_usd=D(10000),
    fees_paid_usd=D(0),
    funding_paid_usd=D(0),
    positions=(),
)
BUY = OrderIntent(
    client_order_id="00000000-0000-4000-8000-000000000001",
    mode=ExecutionMode.PAPER_SIM,
    strategy_id="test",
    instrument_id=SPEC.instrument_id,
    side=Side.BUY,
    order_type=OrderType.LIMIT,
    quantity=D("0.01"),
    limit_price=D(100000),
    time_in_force=TimeInForce.GTC,
    ts_expire=None,
    reduce_only=False,
    origin=OrderOrigin.STRATEGY,
    ts_decision=NOW,
    decision_price=D(100000),
)
SELL = replace(BUY, side=Side.SELL)
REDUCE = replace(SELL, reduce_only=True)
FLATTEN = replace(REDUCE, origin=OrderOrigin.FLATTEN)
INPUTS = RiskInputs(
    now_ns=NOW,
    account=ACCOUNT,
    instrument=SPEC,
    market_open=True,
    quote=quote(),
    last_bar_available_ns=NOW,
    position_quantity=D(0),
    pending_buy_quantity=D(0),
    pending_sell_quantity=D(0),
    pending_gross_notional_usd=D(0),
    spendable_cash_usd=D(10000),
    open_order_count=0,
    orders_last_minute=0,
    instrument_has_unknown_order=False,
    any_unknown_order=False,
    order_id_already_used=False,
    clock_drift_ns=0,
    kill_switch=KillSwitch(),
)
HELD = {"position_quantity": D("0.02")}


def reasons(intent: OrderIntent, **changes: Any) -> tuple[RiskReason, ...]:
    return ENGINE.evaluate(intent, replace(INPUTS, **changes)).reasons


def equity(value: str, **changes: Any) -> AccountSnapshot:
    return replace(ACCOUNT, equity_usd=D(value), **changes)


def status(value: InstrumentStatus) -> InstrumentSpec:
    return replace(SPEC, status=value)


PAUSED = KillSwitch(state=KillState.PAUSED, paused_by_operator=True)
Case = tuple[RiskReason, OrderIntent, dict[str, Any], OrderIntent, dict[str, Any]]
CASES: list[Case] = [
    (R.KILL_SWITCH, BUY, {}, BUY, {"kill_switch": PAUSED}),
    (
        R.INSTRUMENT_NOT_TRADABLE,
        REDUCE,
        {**HELD, "instrument": status(InstrumentStatus.REDUCE_ONLY)},
        BUY,
        {"instrument": status(InstrumentStatus.REDUCE_ONLY)},
    ),
    (R.MARKET_CLOSED, BUY, {}, BUY, {"market_open": False}),
    (
        R.BAD_INCREMENT,
        replace(BUY, limit_price=D("100000.1")),
        {},
        replace(BUY, limit_price=D("100000.15")),
        {},
    ),
    (
        R.BELOW_MINIMUM,
        replace(BUY, quantity=D("0.0001")),
        {},
        replace(BUY, quantity=D("0.00009999")),
        {},
    ),
    (
        R.ORDER_NOTIONAL,
        replace(BUY, quantity=D("0.025")),
        {},
        replace(BUY, quantity=D("0.02500001")),
        {},
    ),
    (
        R.INSTRUMENT_WEIGHT,
        BUY,
        {"position_quantity": D("0.03"), "pending_buy_quantity": D("0.01")},
        BUY,
        {"position_quantity": D("0.03"), "pending_buy_quantity": D("0.01000001")},
    ),
    (
        R.GROSS_LEVERAGE,
        BUY,
        {
            "account": equity("10000", gross_exposure_usd=D(8000)),
            "pending_gross_notional_usd": D(984),
        },
        BUY,
        {
            "account": equity("10000", gross_exposure_usd=D(8000)),
            "pending_gross_notional_usd": D(985),
        },
    ),
    (
        R.INSUFFICIENT_CASH,
        BUY,
        {"spendable_cash_usd": D(1008)},
        BUY,
        {"spendable_cash_usd": D("1007.99")},
    ),
    (
        R.SHORT_NOT_ALLOWED,
        SELL,
        {**HELD, "pending_sell_quantity": D("0.01")},
        SELL,
        {**HELD, "pending_sell_quantity": D("0.01000001")},
    ),
    (
        R.NOT_REDUCING,
        REDUCE,
        {**HELD, "pending_sell_quantity": D("0.01")},
        replace(BUY, reduce_only=True),
        HELD,
    ),
    (R.ORDER_RATE, BUY, {"orders_last_minute": 9}, BUY, {"orders_last_minute": 10}),
    (R.OPEN_ORDERS, BUY, {"open_order_count": 19}, BUY, {"open_order_count": 20}),
    (
        R.PRICE_DEVIATION,
        replace(BUY, limit_price=D(98000)),
        {},
        replace(BUY, limit_price=D("97999.9")),
        {},
    ),
    (R.STALE_QUOTE, BUY, {"quote": quote(10**10)}, BUY, {"quote": quote(10**10 + 1)}),
    (
        R.STALE_BAR,
        BUY,
        {"last_bar_available_ns": NOW - 150 * 10**9},
        BUY,
        {"last_bar_available_ns": NOW - 150 * 10**9 - 1},
    ),
    (R.CLOCK_DRIFT, BUY, {"clock_drift_ns": -500_000_000}, BUY, {"clock_drift_ns": -500_000_001}),
    (
        R.UNRESOLVED_ORDER,
        REDUCE,
        {**HELD, "any_unknown_order": True},
        BUY,
        {"any_unknown_order": True},
    ),
    (R.DAILY_LOSS, BUY, {"account": equity("9800.01")}, BUY, {"account": equity("9800")}),
    (
        R.TOTAL_DRAWDOWN,
        BUY,
        {"account": equity("8500.01", day_start_equity_usd=D(8500))},
        BUY,
        {"account": equity("8500", day_start_equity_usd=D(8500))},
    ),
    (R.DUPLICATE_ORDER_ID, BUY, {}, BUY, {"order_id_already_used": True}),
]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c[0].value)
def test_boundary(case: Case) -> None:
    reason, good, good_inputs, bad, bad_inputs = case
    assert reasons(good, **good_inputs) == (R.OK,)
    assert reasons(bad, **bad_inputs) == (reason,)


def test_every_reason_has_a_boundary() -> None:
    assert {case[0] for case in CASES} == set(RiskReason) - {R.OK}


@pytest.mark.parametrize(
    ("state", "new", "reduce", "flatten"),
    [
        (KillState.RUNNING, True, True, True),
        (KillState.PAUSED, False, True, True),
        (KillState.FLATTENING, False, False, True),
        (KillState.HALTED, False, False, False),
    ],
)
def test_kill_states(state: KillState, new: bool, reduce: bool, flatten: bool) -> None:
    switch = KillSwitch(state=state, paused_by_operator=state is not KillState.RUNNING)
    for intent, allowed in ((BUY, new), (REDUCE, reduce), (FLATTEN, flatten)):
        inputs = {"kill_switch": switch, "position_quantity": D("0.01")}
        assert reasons(intent, **inputs) == ((R.OK,) if allowed else (R.KILL_SWITCH,))


def test_missing_quote_and_lost_equity_fail_closed() -> None:
    assert reasons(BUY, quote=None) == (R.STALE_QUOTE,)
    assert R.GROSS_LEVERAGE in reasons(BUY, account=equity("0"))


def test_two_sales_together_cannot_be_more_than_the_position() -> None:
    held = {**HELD, "instrument": PERP}
    intent = replace(REDUCE, instrument_id=PERP.instrument_id)
    first, second = (reasons(intent, **held, pending_sell_quantity=D(n)) for n in ("0.01", "0.011"))
    assert (R.NOT_REDUCING in first, R.NOT_REDUCING in second) == (False, True)


def test_an_instrument_cannot_be_traded_from_its_last_moment() -> None:
    before, after = (reasons(BUY, instrument=replace(SPEC, valid_to=NOW + n)) for n in (1, 0))
    assert (before, after) == ((R.OK,), (R.INSTRUMENT_NOT_TRADABLE,))
