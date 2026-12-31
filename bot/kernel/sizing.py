"""Turns target weights into order quantities. Every rounding step lowers risk."""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_DOWN, Decimal

from bot.types.instruments import InstrumentSpec
from bot.types.interfaces import RiskInputs
from bot.types.risk import RiskLimits

MAX_SLICES = 10


def slice_quantity(
    quantity: Decimal, price: Decimal, spec: InstrumentSpec, max_notional: Decimal
) -> tuple[Decimal, ...]:
    """Near-equal slices, each within max_notional. What does not fit in MAX_SLICES is dropped."""
    step = spec.quantity_increment
    steps = int((quantity / step).to_integral_value(rounding=ROUND_DOWN))
    largest = int((max_notional / spec.notional(step, price)).to_integral_value(ROUND_DOWN))
    if steps <= 0 or largest <= 0:
        return ()
    steps = min(steps, largest * MAX_SLICES)
    count = int((Decimal(steps) / largest).to_integral_value(rounding=ROUND_CEILING))
    base, extra = divmod(steps, count)
    return tuple((base + (1 if i < extra else 0)) * step for i in range(count))


def worst_value(price: Decimal, inputs: RiskInputs) -> Decimal:
    """What new exposure is valued at: its own price, but never below the market."""
    assert inputs.quote is not None
    return max(price, (inputs.quote.bid_price + inputs.quote.ask_price) / 2)


def _leverage_room(inputs: RiskInputs, leverage: Decimal) -> Decimal:
    """The fees of open orders and of the new one lower the equity that carries the position."""
    account, pending = inputs.account, inputs.pending_gross_notional_usd
    fee = inputs.instrument.fees.taker_bps / 10_000
    free = leverage * (account.equity_usd - pending * fee) - account.gross_exposure_usd - pending
    return free / (1 + leverage * fee)


def buy_room(inputs: RiskInputs, limits: RiskLimits, price: Decimal) -> Decimal:
    """Largest spot quantity that size, cash, weight and leverage limits still allow at price,
    the most that the order can pay."""
    spec, value = inputs.instrument, worst_value(price, inputs)
    held = spec.notional(inputs.position_quantity + inputs.pending_buy_quantity, value)
    room = min(
        limits.max_order_notional_usd,
        inputs.spendable_cash_usd / (1 + spec.fees.taker_bps / 10_000),
        limits.max_instrument_weight * inputs.account.equity_usd - held,
        _leverage_room(inputs, limits.max_spot_gross_leverage),
    )
    return spec.round_quantity(max(room, Decimal(0)) / spec.notional(Decimal(1), value))


def perp_room(inputs: RiskInputs, limits: RiskLimits, price: Decimal) -> Decimal:
    """Most contracts, long or short, that size, margin and leverage limits still allow."""
    spec, value = inputs.instrument, worst_value(price, inputs)
    assert spec.perp is not None
    room = min(
        limits.max_order_notional_usd,
        inputs.spendable_cash_usd / (spec.perp.initial_margin_rate + spec.fees.taker_bps / 10_000),
        _leverage_room(inputs, limits.max_perp_gross_leverage),
    )
    return spec.round_quantity(max(room, Decimal(0)) / spec.notional(Decimal(1), value))


def is_dust(quantity: Decimal, price: Decimal, spec: InstrumentSpec) -> bool:
    return quantity < spec.min_quantity or spec.notional(quantity, price) < spec.min_notional
