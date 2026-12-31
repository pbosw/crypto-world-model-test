"""Shorts, turnarounds and margin. No order may cross zero or pass the limits."""

import tomllib
from decimal import ROUND_FLOOR
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest
from msgspec.structs import force_setattr, replace

from bot.kernel.portfolio_construction import construct
from bot.kernel.risk_engine import StandardRiskEngine
from bot.kernel.sizing import perp_room
from bot.types.base import NS_PER_DAY, NS_PER_SECOND
from bot.types.config import load_config
from bot.types.interfaces import RiskInputs
from bot.types.kernel import ReportInput
from bot.types.orders import (
    ExecutionReport,
    OrderEventKind,
    OrderIntent,
    OrderOrigin,
    OrderState,
    Side,
)
from bot.types.portfolio import TargetWeight
from bot.types.risk import KillCommand, KillState, RiskReason

ROOT = Path(__file__).resolve().parents[2]
BTC, ETH = "BTC-USD.PERP.COINBASE", "ETH-USD.PERP.COINBASE"
T0 = 1_798_761_600 * NS_PER_SECOND


def test_open_reduce_turn_around_and_flatten_a_short(perps: Any) -> None:
    run = perps()
    for weight, held in (("-0.55", -5), ("-0.25", -2), ("0.35", 3), ("-0.45", -4)):
        run.weights[BTC] = D(weight)
        run.step(400)
        assert run.held() == held
        assert not run.crossed_zero
    # A turnaround is one order that only closes, then one that opens.
    assert [(i.side, i.quantity, i.reduce_only) for i in run.intents if i.ts_expire] == [
        (Side.SELL, 5, False),
        (Side.BUY, 3, True),
        (Side.BUY, 2, True),
        (Side.BUY, 3, False),
        (Side.SELL, 3, True),
        (Side.SELL, 4, False),
    ]
    run.command(KillCommand.FLATTEN_ALL)
    run.step(20)
    assert (run.held(), run.intents[-1].side) == (0, Side.BUY)
    assert run.intents[-1].origin is OrderOrigin.FLATTEN
    assert run.kernel.kill_switch.state is KillState.PAUSED


def test_partial_close_and_restart_do_not_open_the_other_side(perps: Any) -> None:
    run = perps()
    run.weights[BTC] = D("0.55")
    run.step(400)
    assert run.held() == 5
    run.size = D(1)  # the venue now fills one contract at a time
    run.weights[BTC] = D("-0.55")
    seen = set()
    for _ in range(100):
        run.step(6)
        if len(run.intents) % 2:
            run.restart()
        opened = [i for i in run.intents if i.side is Side.SELL and not i.reduce_only]
        assert not opened or run.held() <= 0
        assert not run.crossed_zero
        seen.add(run.held())
    run.size = D(1000)
    run.step(400)
    assert run.held() == -5
    assert not run.crossed_zero
    assert len(seen) > 2


def test_pause_lets_a_short_close_but_not_open(perps: Any) -> None:
    run = perps()
    run.weights[BTC] = D("-0.35")
    run.step(400)
    run.command(KillCommand.PAUSE_SIGNALS)
    run.weights[BTC] = D("-0.75")
    run.step(200)
    assert run.held() == -3
    run.weights[BTC] = D("0.55")
    run.step(400)
    assert run.held() == 0
    assert run.kernel.kill_switch.state is KillState.PAUSED


class Recorder(StandardRiskEngine):
    """Keeps what the kernel asked."""

    def evaluate(self, intent: OrderIntent, inputs: RiskInputs) -> Any:
        self.last = intent, inputs
        return super().evaluate(intent, inputs)


@pytest.mark.parametrize("side", list(Side))
def test_each_rule_refuses_on_both_sides(perps: Any, side: Side) -> None:
    run = perps()
    engine = Recorder(run.config.risk)
    run.kernel._risk = engine
    run.weights[BTC] = side.sign * D("0.45")
    run.step(200)
    intent, inputs = engine.last

    def reasons(order: OrderIntent = intent, **changes: Any) -> set[RiskReason]:
        return set(engine.evaluate(order, replace(inputs, **changes)).reasons)

    assert reasons() == {RiskReason.OK}
    assert not intent.reduce_only
    assert intent.limit_price is not None
    unit = D("0.01") * max(intent.limit_price, D(100_000))  # never below the market
    need = 4 * unit * (D("0.20") + D("0.008"))
    assert reasons(spendable_cash_usd=need) == {RiskReason.OK}
    assert reasons(spendable_cash_usd=need - D("0.01")) == {RiskReason.INSUFFICIENT_CASH}
    # What is open elsewhere counts with its absolute value, up to 1x in total after all fees.
    free = (inputs.account.equity_usd / D("1.008") - 4 * unit).quantize(D(1), ROUND_FLOOR)
    assert reasons(pending_gross_notional_usd=free) == {RiskReason.OK}
    assert reasons(pending_gross_notional_usd=free + 1) == {RiskReason.GROSS_LEVERAGE}
    half = replace(inputs, pending_gross_notional_usd=D(4_500))
    assert perp_room(half, run.config.risk, intent.limit_price) == 5
    assert reasons(last_bar_available_ns=None) == {RiskReason.STALE_BAR}
    closing = replace(intent, reduce_only=True)
    held = -side.sign * D(4)
    assert reasons(closing, position_quantity=held, last_bar_available_ns=None) == {RiskReason.OK}
    assert reasons(closing, position_quantity=held + side.sign) == {RiskReason.NOT_REDUCING}
    assert reasons(closing, position_quantity=-held) == {RiskReason.NOT_REDUCING}
    # Only a reduce-only order may trade against a position or against an open order.
    assert reasons(position_quantity=held) == {RiskReason.NOT_REDUCING}
    other = "pending_sell_quantity" if side is Side.BUY else "pending_buy_quantity"
    waiting: Any = {other: D(1)}
    assert reasons(**waiting) == {RiskReason.NOT_REDUCING}


def test_a_long_does_not_cancel_a_short_and_margin_limits_both(two_perps: Any) -> None:
    run = two_perps
    run.weights = {BTC: D("0.75"), ETH: D("-0.75")}
    run.step(400)
    value = run.kernel.snapshot()
    assert run.held(BTC) > 0 > run.held(ETH)
    assert D("0.8") < value.gross_exposure_usd / value.equity_usd <= 1


def loosened(run: Any) -> Any:
    """The run with the halt of config/perps.toml."""
    perps = load_config([ROOT / "config/base.toml", ROOT / "config/perps.toml", ROOT / "-"])
    risk = replace(run.config.risk, max_total_drawdown=perps.risk.max_total_drawdown)
    run.config = replace(run.config)
    # Around the lock of AppConfig, which knows perp-momentum and not the strategy of this test.
    force_setattr(run.config, "risk", risk)
    run.kernel = run.fresh()
    return run


@pytest.mark.parametrize("weight", ["0.95", "-0.95"])
def test_perps_stop_at_40_percent_and_before_the_margin_runs_out(perps: Any, weight: str) -> None:
    run = loosened(perps())
    run.weights[BTC] = D(weight)
    run.step(400)
    held, sign = run.held(), 1 if D(weight) > 0 else -1
    assert abs(held) == 9
    run.prices[BTC] = D(100_000) * (1 - sign * D("0.40"))  # the account is 36% below its peak
    run.step(3)
    assert D("0.35") < run.kernel.snapshot().total_drawdown < D("0.40")
    assert run.held() == held
    assert run.kernel.kill_switch.state is KillState.PAUSED  # by the loss of the day
    run.prices[BTC] = D(100_000) * (1 - sign * D("0.46"))
    run.step(20)
    assert (run.held(), run.kernel.kill_switch.state) == (0, KillState.HALTED)
    assert not [i for i in run.incidents if "margin" in i]


def test_a_looser_halt_needs_a_lower_margin(perps: Any) -> None:
    """Half of a position as margin is enough for a halt at 15%, and not for one at 40%."""
    spec = perps().specs[0]
    half = replace(spec.perp, initial_margin_rate=D("0.5"), maintenance_margin_rate=D("0.5"))
    run = perps(replace(spec, perp=half))
    with pytest.raises(ValueError, match="liquidation would come too close"):
        loosened(run)


def closes(*moves: int) -> list[D]:
    found = [D(100)]
    for n in range(28):
        found.append(found[-1] * (1 + D(moves[n % len(moves)]) / 100))
    return found


def test_volatility_of_opposite_positions_is_never_below_the_larger_one() -> None:
    config = load_config([ROOT / "config/base.toml", ROOT / "config/perps.toml", ROOT / "-"])
    history = {BTC: closes(3, -3, 2), ETH: closes(3, -3, 2)}  # they move together

    def result(btc: str, eth: str) -> Any:
        targets = [
            TargetWeight(strategy_id="s", instrument_id=i, weight=D(w), ts_decision=1)
            for i, w in ((BTC, btc), (ETH, eth))
        ]
        return construct(targets, history, config.strategy)

    alone, hedged, same = result("0.5", "0"), result("0.5", "-0.5"), result("-0.5", "-0.5")
    assert hedged.estimated_volatility == alone.estimated_volatility
    assert abs(same.estimated_volatility - 2 * alone.estimated_volatility) < D("0.00001")
    assert hedged.targets[0].weight == -hedged.targets[1].weight > 0
    assert same.targets[0].weight == same.targets[1].weight < 0


def test_the_two_perp_configurations_differ_only_in_folders() -> None:
    here, there = (
        tomllib.loads((ROOT / "config" / name).read_text())
        for name in ("perps.toml", "perps_trading.toml")
    )
    spot = tomllib.loads((ROOT / "config/base.toml").read_text())["paths"]
    assert not set(there.pop("paths").values()) & set(spot.values())
    here.pop("paths")
    assert here == there
    assert here["risk"]["max_perp_gross_leverage"] == "1"


def test_a_stuck_order_does_not_stop_the_other_sale(two_perps: Any) -> None:
    run = two_perps
    run.weights = {BTC: D("0.4"), ETH: D("0.4")}
    run.step(400)
    assert run.held(BTC) > 0 and run.held(ETH) > 0
    run.weights[ETH] = D("0.2")
    while not run.kernel.open_orders():
        run.step()
    (stuck,) = run.kernel.open_orders()
    run.venue.cancel = lambda *_: None  # the venue does not answer
    run.venue.due_reports(run.now + NS_PER_SECOND)
    run.command(KillCommand.FLATTEN_ALL)
    run.step(10)
    assert run.held(BTC) == 0
    assert run.kernel.open_orders()[0].intent == stuck.intent
    assert run.kernel.kill_switch.state is KillState.FLATTENING  # not complete yet


def test_no_purchase_while_the_price_of_a_holding_is_old(two_perps: Any) -> None:
    run = two_perps
    run.weights = {BTC: D("0.4"), ETH: D(0)}
    run.step(400)
    assert run.held(BTC) > 0
    run.quiet = {BTC}
    run.step(20)
    run.weights[ETH] = D("0.4")
    count = len(run.intents)
    run.step(120)
    assert len(run.intents) == count
    run.quiet = set()
    run.step(120)
    assert run.held(ETH) > 0


def test_the_daily_loss_starts_from_a_known_price(perps: Any) -> None:
    run = perps()
    run.now = T0 + NS_PER_DAY - 600 * NS_PER_SECOND
    run.weights[BTC] = D("0.6")
    run.step(400)
    assert run.held() > 0
    run.quiet = {BTC}
    run.step(230)  # over midnight
    run.restart()
    assert run.kernel.snapshot().day_start_equity_usd == 10_000
    run.prices[BTC], run.quiet = D(106_000), set()
    run.step()
    start = run.kernel.snapshot()
    assert start.day_start_equity_usd == start.equity_usd > 10_200
    run.prices[BTC] = D(100_000)
    run.step()
    assert run.kernel.kill_switch.paused_by_daily_loss


@pytest.mark.parametrize("lost_first", [False, True])
def test_a_lost_cancel_is_repeated_when_the_order_is_found(perps: Any, lost_first: bool) -> None:
    run = perps()
    run.weights[BTC] = D("0.4")
    while not run.kernel.open_orders():
        run.step()
    run.step(2)
    order_id = run.kernel.open_orders()[0].intent.client_order_id
    sent: list[str] = []
    run.venue.cancel = lambda found, _: sent.append(found)

    def report(kind: OrderEventKind) -> None:
        found = ExecutionReport(
            report_id=kind.value,
            client_order_id=order_id,
            kind=kind,
            venue_order_id="v",
            fill=None,
            reason="",
            ts_event=run.now,
            ts_available=run.now,
        )
        run.give(ReportInput, report=found)
        run.restart()

    if lost_first:
        report(OrderEventKind.LOSE_CONTACT)
    run.command(KillCommand.CANCEL_ALL)
    if not lost_first:
        report(OrderEventKind.LOSE_CONTACT)
    for _ in range(2):  # every restart loses contact again
        assert run.kernel.lost_cancels == (order_id,)
        sent.clear()
        report(OrderEventKind.RECONCILE_OPEN)
        assert sent == [order_id]
        assert run.kernel.open_orders()[0].state is OrderState.CANCEL_PENDING
        report(OrderEventKind.LOSE_CONTACT)


def test_the_threshold_never_stops_an_entry_or_a_turnaround(perps: Any) -> None:
    run = perps()
    run.config = replace(
        run.config, strategy=replace(run.config.strategy, rebalance_threshold=D("0.5"))
    )
    run.kernel = run.fresh()
    for weight, held in (("0.25", 2), ("0.45", 2), ("-0.15", -1), ("0", 0)):
        run.weights[BTC] = D(weight)
        run.step(400)
        assert run.held() == held


def test_a_daily_loss_cancels_what_would_add_but_not_what_closes(two_perps: Any) -> None:
    run = two_perps
    run.weights[BTC] = D("0.9")
    run.step(400)
    assert run.held() > 0
    run.weights[ETH] = D("0.3")
    while not any(not o.intent.reduce_only for o in run.kernel.open_orders()):
        run.step()
    run.prices[BTC] = D(94_000)
    run.step(3)
    assert run.kernel.kill_switch.paused_by_daily_loss
    assert not [o for o in run.kernel.open_orders() if not o.intent.reduce_only]
    run.step(300)
    assert run.held(ETH) == 0


def test_a_step_that_grew_leaves_a_rest_that_a_person_hears_about(perps: Any) -> None:
    run = perps()
    run.weights[BTC] = D("0.55")
    run.step(400)
    assert run.held() == 5
    run.specs = [replace(s, quantity_increment=D(2), min_quantity=D(2)) for s in run.specs]
    run.restart()
    run.venue._specs = {s.instrument_id: s for s in run.specs}
    run.command(KillCommand.FLATTEN_ALL)
    run.step(30)
    assert run.held() == 1
    assert len([i for i in run.incidents if "less than one step" in i]) == 1
    assert len([i for i in run.intents if i.origin is OrderOrigin.FLATTEN]) == 1
