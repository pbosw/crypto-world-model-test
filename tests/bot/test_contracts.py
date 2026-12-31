"""Tier 1 tests for the frozen contracts."""

from __future__ import annotations

import itertools
from decimal import Decimal as D
from pathlib import Path

import msgspec
import pytest

from bot.types.base import NS_PER_MINUTE, decode, encode, validated
from bot.types.config import load_config
from bot.types.determinism import LogicalClock, SeededRngFactory, make_client_order_id
from bot.types.instruments import (
    AssetClass,
    CalendarId,
    FeeSchedule,
    InstrumentSpec,
    InstrumentStatus,
)
from bot.types.market import AnyMarketEvent, BarEvent, BarStatus, DataOrigin, QuoteEvent
from bot.types.messages import ErrorReply, FrameError, StatusRequest, pack, unpack
from bot.types.mode import BootRefused, ExecutionMode, check_boot
from bot.types.orders import (
    TERMINAL_STATES,
    TRANSITIONS,
    InvalidTransition,
    OrderEventKind,
    OrderIntent,
    OrderOrigin,
    OrderState,
    OrderType,
    Side,
    TimeInForce,
    next_state,
)
from bot.types.portfolio import LedgerAccount, LedgerLine, LedgerTxn, LedgerTxnKind
from bot.types.risk import (
    KillCommand,
    KillCommandRefused,
    KillState,
    KillSwitch,
    KillTrigger,
    apply_command,
    apply_trigger,
)

ROOT = Path(__file__).resolve().parents[2]
BTC = "BTC-USD.SPOT.KRAKEN"
UID = "00000000-0000-4000-8000-000000000001"
SHA = "a" * 64


def make_bar(**changes: object) -> BarEvent:
    fields: dict[str, object] = {
        "instrument_id": BTC,
        "ts_event": 60 * NS_PER_MINUTE,
        "ts_available": 60 * NS_PER_MINUTE + 5,
        "origin": DataOrigin.FIXTURE,
        "interval_ns": NS_PER_MINUTE,
        "status": BarStatus.TRADED,
        "open": D("100"),
        "high": D("110"),
        "low": D("90"),
        "close": D("105"),
        "volume": D("2.5"),
        "trade_count": 3,
    }
    return BarEvent(**(fields | changes))  # type: ignore[arg-type]


def make_intent(**changes: object) -> OrderIntent:
    fields: dict[str, object] = {
        "client_order_id": UID,
        "mode": ExecutionMode.PAPER_SIM,
        "strategy_id": "baseline-momentum",
        "instrument_id": BTC,
        "side": Side.BUY,
        "order_type": OrderType.MARKET,
        "quantity": D("0.01"),
        "limit_price": None,
        "time_in_force": TimeInForce.IOC,
        "ts_expire": None,
        "reduce_only": False,
        "origin": OrderOrigin.STRATEGY,
        "ts_decision": 1,
        "decision_price": D("100000"),
    }
    return OrderIntent(**(fields | changes))  # type: ignore[arg-type]


# Serialization


def test_round_trip_keeps_exact_decimals_and_is_canonical() -> None:
    bar = make_bar(close=D("105.10"))
    data = encode(bar)
    assert b'"105.10"' in data
    assert decode(data, AnyMarketEvent) == bar  # type: ignore[arg-type]
    assert encode(decode(data, AnyMarketEvent)) == data  # type: ignore[arg-type]


def test_unknown_fields_and_bad_ids_are_rejected() -> None:
    raw = msgspec.json.decode(encode(make_bar()))
    with pytest.raises(msgspec.ValidationError):
        decode(msgspec.json.encode(raw | {"extra": 1}), AnyMarketEvent)  # type: ignore[arg-type]
    with pytest.raises(msgspec.ValidationError):
        validated(make_bar(instrument_id="btc/usd"))


def test_wire_frames_handle_partial_and_joined_reads() -> None:
    first, second = (
        StatusRequest(request_id=UID),
        ErrorReply(request_id=UID, code="bad", detail="x"),
    )
    stream = pack(first) + pack(second)
    assert unpack(stream[:3]) == (None, stream[:3])
    message, rest = unpack(stream)
    assert message == first
    assert unpack(rest) == (second, b"")
    with pytest.raises(FrameError):
        unpack(b"\xff\xff\xff\xff")
    with pytest.raises(FrameError):
        unpack(pack(StatusRequest(request_id=UID, contract_version=99)))


# Boot lock


def test_boot_lock() -> None:
    check_boot(ExecutionMode.PAPER_SIM, {"HOME": "/x"})
    for mode, environ in [
        (ExecutionMode.LIVE, {}),
        (ExecutionMode.PAPER_SIM, {"LIVE_KRAKEN_KEY": "x"}),
        (ExecutionMode.BACKTEST, {"live_kraken_key": ""}),
        (ExecutionMode.PAPER_SIM, {"PAPER_ALPACA_KEY": "x"}),
        (ExecutionMode.BACKTEST, {"PAPER_ALPACA_KEY": "x"}),
    ]:
        with pytest.raises(BootRefused):
            check_boot(mode, environ)


# Determinism


def test_clock_and_named_random_streams() -> None:
    clock = LogicalClock(5)
    clock.advance_to(5)
    with pytest.raises(ValueError):
        clock.advance_to(4)
    one, two = SeededRngFactory(7), SeededRngFactory(7)
    two.stream("new-consumer").random()
    assert one.stream("latency").random() == two.stream("latency").random()


def test_client_order_id_is_stable_and_leg_specific() -> None:
    args = {
        "account_id": "paper-main",
        "mode": "PAPER_SIM",
        "strategy_id": "baseline-momentum",
        "instrument_id": BTC,
        "ts_decision": 42,
    }
    first = make_client_order_id(**args, leg=0)  # type: ignore[arg-type]
    assert first == make_client_order_id(**args, leg=0)  # type: ignore[arg-type]
    assert first != make_client_order_id(**args, leg=1)  # type: ignore[arg-type]
    assert first == "12f73244-b137-53de-9f67-8ca0f2a5a54e"


# Market data


@pytest.mark.parametrize(
    "changes",
    [
        {"high": D("104")},
        {"low": D("101")},
        {"ts_available": 1},
        {"ts_event": 61, "ts_available": 70},
        {"status": BarStatus.MISSING},
        {"status": BarStatus.NO_TRADE},
        {"close": D("NaN")},
    ],
)
def test_bad_bars_are_rejected(changes: dict[str, object]) -> None:
    with pytest.raises((ValueError, ArithmeticError)):
        make_bar(**changes)


def test_crossed_quote_is_rejected() -> None:
    with pytest.raises(ValueError):
        QuoteEvent(
            instrument_id=BTC,
            ts_event=1,
            ts_available=1,
            origin=DataOrigin.FIXTURE,
            bid_price=D(101),
            bid_quantity=D(1),
            ask_price=D(100),
            ask_quantity=D(1),
        )


def test_quantity_rounds_toward_zero() -> None:
    spec = InstrumentSpec(
        instrument_id=BTC,
        asset_class=AssetClass.SPOT,
        venue="KRAKEN",
        venue_symbol="BTC/USD",
        base_asset="BTC",
        quote_asset="USD",
        price_increment=D("0.1"),
        quantity_increment=D("0.00000001"),
        min_quantity=D("0.00005"),
        min_notional=D("0.5"),
        fees=FeeSchedule(
            maker_bps=D(40),
            taker_bps=D(80),
            source_url="https://www.kraken.com/pro/fees",
            retrieved_on="2026-12-24",
        ),
        calendar=CalendarId.CRYPTO_24_7,
        status=InstrumentStatus.ACTIVE,
        valid_from=0,
    )
    assert spec.round_quantity(D("0.123456789")) == D("0.12345678")
    assert spec.round_quantity(D("-0.123456789")) == D("-0.12345678")


# Orders


def test_intent_rules() -> None:
    make_intent()
    for changes in (
        {"limit_price": D(1)},
        {"order_type": OrderType.LIMIT},
        {"time_in_force": TimeInForce.GTC},
        {"origin": OrderOrigin.FLATTEN},
        {"quantity": D(0)},
    ):
        with pytest.raises(ValueError):
            make_intent(**changes)


def test_terminal_states_accept_nothing() -> None:
    for state, event in itertools.product(TERMINAL_STATES, OrderEventKind):
        with pytest.raises(InvalidTransition):
            next_state(state, event, filled_quantity=D(0))


def test_every_order_can_end_and_can_be_lost() -> None:
    for state in set(OrderState) - TERMINAL_STATES:
        reached = {state}
        for _ in OrderState:
            reached |= {to for (source, _), to in TRANSITIONS.items() if source in reached}
        assert OrderState.FILLED in reached and OrderState.CANCELLED in reached
    in_flight = set(OrderState) - TERMINAL_STATES - {OrderState.CREATED, OrderState.RISK_APPROVED}
    for state in in_flight:
        lost = next_state(state, OrderEventKind.LOSE_CONTACT, filled_quantity=D(0))
        assert lost is OrderState.UNKNOWN


def test_race_transitions() -> None:
    e, s = OrderEventKind, OrderState
    assert next_state(s.SUBMITTED, e.PARTIAL_FILL, filled_quantity=D(1)) is s.PARTIALLY_FILLED
    assert next_state(s.PARTIALLY_FILLED, e.ACK, filled_quantity=D(1)) is s.PARTIALLY_FILLED
    assert next_state(s.CANCEL_PENDING, e.PARTIAL_FILL, filled_quantity=D(1)) is s.CANCEL_PENDING
    assert next_state(s.CANCEL_PENDING, e.CANCEL_REJECT, filled_quantity=D(0)) is s.ACKNOWLEDGED
    assert next_state(s.CANCEL_PENDING, e.CANCEL_REJECT, filled_quantity=D(1)) is s.PARTIALLY_FILLED
    assert next_state(s.UNKNOWN, e.RECONCILE_OPEN, filled_quantity=D(1)) is s.PARTIALLY_FILLED
    with pytest.raises(InvalidTransition):
        next_state(s.UNKNOWN, e.RECONCILE_NOT_FOUND, filled_quantity=D(1))


# Kill switch


def test_operator_cannot_bypass_the_daily_loss_pause() -> None:
    switch = apply_trigger(KillSwitch(), KillTrigger.DAILY_LOSS)
    switch = apply_command(switch, KillCommand.PAUSE_SIGNALS)
    with pytest.raises(KillCommandRefused):
        apply_command(switch, KillCommand.RESUME)
    switch = apply_trigger(switch, KillTrigger.UTC_DAY_ROLLOVER)
    assert switch.state is KillState.PAUSED
    assert apply_command(switch, KillCommand.RESUME).state is KillState.RUNNING


def test_total_drawdown_flattens_then_needs_two_manual_steps() -> None:
    switch = apply_trigger(KillSwitch(), KillTrigger.TOTAL_DRAWDOWN)
    assert switch.allows(reduce_only=True, is_flatten=True)
    assert not switch.allows(reduce_only=True, is_flatten=False)
    switch = apply_trigger(switch, KillTrigger.FLATTEN_COMPLETE)
    assert switch.state is KillState.HALTED
    assert not switch.allows(reduce_only=True, is_flatten=True)
    with pytest.raises(KillCommandRefused):
        apply_command(switch, KillCommand.RESUME)
    switch = apply_command(switch, KillCommand.RESET_HALT)
    assert switch.state is KillState.PAUSED
    assert apply_command(switch, KillCommand.RESUME).state is KillState.RUNNING


def test_no_sequence_reaches_running_while_daily_loss_holds() -> None:
    start = apply_trigger(KillSwitch(), KillTrigger.DAILY_LOSS)
    actions = [*KillCommand, *(t for t in KillTrigger if t is not KillTrigger.UTC_DAY_ROLLOVER)]
    seen, frontier = {start}, [start]
    while frontier:
        switch = frontier.pop()
        for action in actions:
            try:
                after = (
                    apply_command(switch, action)
                    if isinstance(action, KillCommand)
                    else apply_trigger(switch, action)
                )
            except KillCommandRefused:
                continue
            assert after.state is not KillState.RUNNING
            assert after.paused_by_daily_loss
            if after not in seen:
                seen.add(after)
                frontier.append(after)


# Accounting


def test_ledger_transactions_must_balance() -> None:
    def txn(*amounts: tuple[LedgerAccount, str, str]) -> LedgerTxn:
        return LedgerTxn(
            txn_id=UID,
            kind=LedgerTxnKind.TRADE,
            instrument_id=BTC,
            reference_id="fill-1",
            ts_event=1,
            lines=tuple(LedgerLine(account=a, asset=s, amount=D(v)) for a, s, v in amounts),
        )

    acct = LedgerAccount
    txn(
        (acct.HOLDINGS, "BTC", "0.01"),
        (acct.TRADE_CLEARING, "BTC", "-0.01"),
        (acct.CASH, "USD", "-1000"),
        (acct.TRADE_CLEARING, "USD", "1000"),
    )
    with pytest.raises(ValueError):
        txn((acct.HOLDINGS, "BTC", "0.01"), (acct.CASH, "USD", "-1000"))


# Research


# Configuration


@pytest.mark.parametrize("name", ["backtest", "paper_sim"])
def test_shipped_configuration_loads(name: str) -> None:
    config = load_config(
        [ROOT / "config/base.toml", ROOT / f"config/{name}.toml", ROOT / "config" / "absent.toml"]
    )
    assert config.mode.value == name.upper()
    assert config.fees["KRAKEN.SPOT"].taker_bps == D(80)
    assert config.risk.max_total_drawdown == D("0.15")


def test_configuration_cannot_loosen_locked_limits(tmp_path: Path) -> None:
    local = tmp_path / "local.toml"
    for text in (
        '[risk]\nmax_perp_gross_leverage = "3"\n',
        '[risk]\nmax_daily_loss = "0.05"\n',
        "[risk]\nallow_equity_short = true\n",
        "[risk]\nunknown_limit = 1\n",
    ):
        local.write_text(text, encoding="utf-8")
        with pytest.raises(msgspec.ValidationError):
            load_config([ROOT / "config/base.toml", ROOT / "config/paper_sim.toml", local])


def test_only_a_model_with_fake_money_may_fall_further_than_15_percent(tmp_path: Path) -> None:
    base, model, local = ROOT / "config/base.toml", ROOT / "config/model.toml", tmp_path / "l.toml"
    config = load_config([base, model, local])
    assert config.risk.max_total_drawdown == D("0.50") and config.mode.value == "PAPER_SIM"
    assert config.risk.max_daily_loss == D("0.02")
    for text, layers in (
        ('[risk]\nmax_total_drawdown = "0.16"\n', [base]),
        ('[risk]\nmax_total_drawdown = "0.51"\n', [base, model]),
        ('mode = "BACKTEST"\n', [base, model]),
    ):
        local.write_text(text, encoding="utf-8")
        with pytest.raises(msgspec.ValidationError, match="drawdown is locked"):
            load_config([*layers, local])


@pytest.mark.parametrize("name", ["perps.toml", "perps_trading.toml"])
def test_perps_with_fake_money_may_fall_40_percent(name: str, tmp_path: Path) -> None:
    layers, local = [ROOT / "config/base.toml", ROOT / "config" / name], tmp_path / "l.toml"
    config = load_config([*layers, local])
    assert config.risk.max_total_drawdown == D("0.40") and config.mode.value == "PAPER_SIM"
    assert config.risk.max_daily_loss == D("0.02")
    for text in (
        '[risk]\nmax_total_drawdown = "0.41"\n',
        'mode = "BACKTEST"\n',
        '[strategy]\nstrategy_id = "baseline-momentum"\n',
    ):
        local.write_text(text, encoding="utf-8")
        with pytest.raises(msgspec.ValidationError, match="drawdown is locked"):
            load_config([*layers, local])
