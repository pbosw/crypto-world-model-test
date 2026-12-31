"""What each trading decision lost to slippage and fees."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Context, Decimal, localcontext

from bot.kernel.order_manager import MONEY_PRECISION
from bot.types.base import Frozen
from bot.types.orders import Fill, Liquidity, Order, OrderOrigin, Side, TimeInForce

_ZERO = Decimal(0)


class TradeCost(Frozen, frozen=True, kw_only=True):
    instrument_id: str
    side: Side
    ts_decision: int
    quantity: Decimal
    decision_notional_usd: Decimal
    slippage_usd: Decimal
    fees_usd: Decimal
    total_usd: Decimal
    total_bps: Decimal | None  # None when nothing filled
    maker_share: Decimal
    unfilled_quantity: Decimal


def trade_costs(
    orders: Sequence[Order], fills: Sequence[Fill], multipliers: Mapping[str, Decimal]
) -> tuple[TradeCost, ...]:
    """One row per decision: its limit orders, all slices and the market orders that followed.
    multipliers holds the size of one contract for each instrument, 1 for spot."""
    groups: dict[tuple[str, Side, int, OrderOrigin], list[Order]] = {}
    for order in orders:
        i = order.intent
        groups.setdefault((i.instrument_id, i.side, i.ts_decision, i.origin), []).append(order)
    by_order: dict[str, list[Fill]] = {}
    for fill in fills:
        by_order.setdefault(fill.client_order_id, []).append(fill)
    with localcontext(Context(prec=MONEY_PRECISION)):
        return tuple(
            _cost(
                group,
                [f for o in group for f in by_order.get(o.intent.client_order_id, ())],
                multipliers[group[0].intent.instrument_id],
            )
            for group in groups.values()
        )


def _cost(orders: list[Order], fills: list[Fill], size: Decimal) -> TradeCost:
    intent = orders[0].intent
    price = intent.decision_price
    if any(o.intent.decision_price != price for o in orders):
        raise ValueError(f"orders of decision {intent.ts_decision} have different prices")
    # An immediate order in a group with resting orders replaces what they left unfilled.
    resting = [o for o in orders if o.intent.time_in_force is not TimeInForce.IOC]
    wanted = sum((o.intent.quantity for o in resting or orders), _ZERO)
    filled = sum((f.quantity for f in fills), _ZERO)
    maker = sum((f.quantity for f in fills if f.liquidity is Liquidity.MAKER), _ZERO)
    slippage = sum((intent.side.sign * (f.price - price) * f.quantity for f in fills), _ZERO) * size
    fees = sum((f.fee_amount for f in fills), _ZERO)
    total, notional = slippage + fees, filled * price * size
    return TradeCost(
        instrument_id=intent.instrument_id,
        side=intent.side,
        ts_decision=intent.ts_decision,
        quantity=filled,
        decision_notional_usd=notional,
        slippage_usd=slippage,
        fees_usd=fees,
        total_usd=total,
        total_bps=total / notional * 10_000 if notional else None,
        maker_share=maker / filled if filled else _ZERO,
        unfilled_quantity=max(wanted - filled, _ZERO),
    )
