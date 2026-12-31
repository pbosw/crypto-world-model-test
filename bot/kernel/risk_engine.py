"""The only gate between an intent and a venue. One pure function, no switches."""

from __future__ import annotations

from decimal import Context, Decimal, localcontext

from bot.kernel.order_manager import MONEY_PRECISION
from bot.kernel.sizing import worst_value
from bot.types.instruments import AssetClass, InstrumentStatus
from bot.types.interfaces import RiskInputs
from bot.types.orders import OrderIntent, OrderOrigin, Side
from bot.types.risk import RiskDecision, RiskLimits, RiskReason

_R = RiskReason
_BPS = Decimal(10_000)


class StandardRiskEngine:
    def __init__(self, limits: RiskLimits) -> None:
        self._limits = limits

    def evaluate(self, intent: OrderIntent, inputs: RiskInputs) -> RiskDecision:
        with localcontext(Context(prec=MONEY_PRECISION)):
            failed = self._common(intent, inputs) | self._priced(intent, inputs)
            if not intent.reduce_only:
                failed |= self._new_exposure(inputs)
        return RiskDecision(
            client_order_id=intent.client_order_id,
            approved=not failed,
            reasons=tuple(r for r in RiskReason if r in failed) or (_R.OK,),
            equity_usd=inputs.account.equity_usd,
            gross_exposure_usd=inputs.account.gross_exposure_usd,
            ts_decided=inputs.now_ns,
        )

    def _common(self, intent: OrderIntent, inputs: RiskInputs) -> set[RiskReason]:
        """Checks that every order must pass, including reduce-only and flatten orders."""
        spec, now, quantity = inputs.instrument, inputs.now_ns, intent.quantity
        position = inputs.position_quantity
        selling = intent.side is Side.SELL
        tradable = (
            spec.status is InstrumentStatus.ACTIVE
            or (spec.status is InstrumentStatus.REDUCE_ONLY and intent.reduce_only)
        ) and spec.valid_from <= now
        if spec.valid_to is not None and now >= spec.valid_to:
            tradable = False
        pending = inputs.pending_sell_quantity if position > 0 else inputs.pending_buy_quantity
        reduces = (position > 0) if selling else (position < 0)
        unknown = (
            inputs.instrument_has_unknown_order if intent.reduce_only else inputs.any_unknown_order
        )
        price = intent.limit_price
        # A new perp order on the other side of a position, or of an open order, could cross zero.
        against = inputs.pending_buy_quantity if selling else inputs.pending_sell_quantity
        crosses = spec.asset_class is AssetClass.PERP and (reduces or against > 0)
        checks = {
            _R.KILL_SWITCH: not inputs.kill_switch.allows(
                reduce_only=intent.reduce_only, is_flatten=intent.origin is OrderOrigin.FLATTEN
            ),
            _R.INSTRUMENT_NOT_TRADABLE: not tradable or spec.instrument_id != intent.instrument_id,
            _R.MARKET_CLOSED: not inputs.market_open,
            _R.BAD_INCREMENT: quantity % spec.quantity_increment != 0
            or (price is not None and price % spec.price_increment != 0),
            _R.BELOW_MINIMUM: quantity < spec.min_quantity,
            _R.SHORT_NOT_ALLOWED: spec.asset_class is not AssetClass.PERP
            and selling
            and quantity > position - inputs.pending_sell_quantity,
            _R.NOT_REDUCING: not (reduces and quantity + pending <= abs(position))
            if intent.reduce_only
            else crosses,
            _R.STALE_QUOTE: inputs.quote is None
            or now - inputs.quote.ts_available > self._limits.max_quote_age_ns,
            _R.UNRESOLVED_ORDER: unknown or inputs.instrument_has_unknown_order,
            _R.DUPLICATE_ORDER_ID: inputs.order_id_already_used,
        }
        return {reason for reason, bad in checks.items() if bad}

    def _priced(self, intent: OrderIntent, inputs: RiskInputs) -> set[RiskReason]:
        quote, spec, limits = inputs.quote, inputs.instrument, self._limits
        if quote is None:
            return set()
        buying = intent.side is Side.BUY
        price = intent.limit_price
        if price is None:
            price = quote.ask_price if buying else quote.bid_price
        notional = spec.notional(intent.quantity, price)
        failed = {_R.BELOW_MINIMUM} if notional < spec.min_notional else set()
        if intent.reduce_only:
            return failed
        value = worst_value(price, inputs)
        notional = spec.notional(intent.quantity, value)
        equity = inputs.account.equity_usd
        perp = spec.asset_class is AssetClass.PERP
        added = inputs.pending_gross_notional_usd + notional
        gross = inputs.account.gross_exposure_usd + added
        fees = added * spec.fees.taker_bps / _BPS  # they lower the equity after the fill
        leverage = limits.max_perp_gross_leverage if perp else limits.max_spot_gross_leverage
        mid = (quote.bid_price + quote.ask_price) / 2
        held = inputs.position_quantity + inputs.pending_buy_quantity + intent.quantity
        # A perp needs its initial margin, a spot purchase the full price.
        share = spec.perp.initial_margin_rate if spec.perp is not None else 1
        cost = notional * (share + spec.fees.taker_bps / _BPS)
        checks = {
            _R.ORDER_NOTIONAL: notional > limits.max_order_notional_usd,
            _R.INSTRUMENT_WEIGHT: not perp
            and buying
            and spec.notional(held, value) > limits.max_instrument_weight * equity,
            _R.GROSS_LEVERAGE: equity <= 0 or gross > leverage * (equity - fees),
            _R.INSUFFICIENT_CASH: (perp or buying) and cost > inputs.spendable_cash_usd,
            _R.PRICE_DEVIATION: intent.limit_price is not None
            and abs(intent.limit_price - mid) > limits.max_price_deviation * mid,
        }
        return failed | {reason for reason, bad in checks.items() if bad}

    def _new_exposure(self, inputs: RiskInputs) -> set[RiskReason]:
        """Checks that never block an order which only reduces a position."""
        limits, account, bar_ns = self._limits, inputs.account, inputs.last_bar_available_ns
        checks = {
            _R.ORDER_RATE: inputs.orders_last_minute >= limits.max_orders_per_minute,
            _R.OPEN_ORDERS: inputs.open_order_count >= limits.max_open_orders,
            _R.STALE_BAR: bar_ns is None or inputs.now_ns - bar_ns > limits.max_bar_age_ns,
            _R.CLOCK_DRIFT: abs(inputs.clock_drift_ns) > limits.max_clock_drift_ns,
            _R.DAILY_LOSS: account.daily_loss >= limits.max_daily_loss,
            _R.TOTAL_DRAWDOWN: account.total_drawdown >= limits.max_total_drawdown,
        }
        return {reason for reason, bad in checks.items() if bad}
