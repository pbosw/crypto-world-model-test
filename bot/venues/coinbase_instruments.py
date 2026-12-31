"""Contract terms of Coinbase's US perps. Only the two contracts we checked are accepted."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from msgspec.structs import replace

from bot.types.base import NS_PER_HOUR
from bot.types.instruments import (
    AssetClass,
    CalendarId,
    FeeSchedule,
    InstrumentSpec,
    InstrumentStatus,
    PerpTerms,
)
from bot.venues.coinbase_rest import CoinbaseRest
from bot.venues.messages import MalformedMessage, decimal, parse_time, text

# instrument_id: product, contract code, contract size, base asset
CONTRACTS = {
    "BTC-USD.PERP.COINBASE": ("BIP-20DEC30-CDE", "BIP", Decimal("0.01"), "BTC"),
    "ETH-USD.PERP.COINBASE": ("ETP-20DEC30-CDE", "ETP", Decimal("0.1"), "ETH"),
}
MIN_FEE_USD = Decimal("0.15")  # for each contract


def part(row: dict[str, Any], name: str) -> dict[str, Any]:
    value = row.get(name)
    if not isinstance(value, dict):
        raise MalformedMessage(f"{name} is not an object")
    return value


@dataclass(frozen=True)
class Product:
    """What one product reply says."""

    price: Decimal
    price_increment: Decimal
    margin_rate: Decimal  # overnight, the higher of long and short
    status: InstrumentStatus
    session_open: bool
    session_close_ns: int
    funding_rate: Decimal
    funding_ns: int


def parse_product(message: dict[str, Any], instrument_id: str) -> Product:
    """Raises ValueError if the contract is not the one we know."""
    product, code, size, base = CONTRACTS[instrument_id]
    terms = part(message, "future_product_details")
    found = (
        text(message, "product_id"),
        text(terms, "contract_code"),
        decimal(terms, "contract_size"),
        text(terms, "contract_root_unit"),
        text(message, "quote_currency_id"),
        text(terms, "funding_interval"),
        decimal(message, "base_increment"),
    )
    known = (product, code, size, base, "USD", "3600s", Decimal(1))
    if found != known:
        raise ValueError(f"{instrument_id}: the contract terms changed from {known} to {found}")
    margins = part(terms, "overnight_margin_rate")
    session = part(message, "fcm_trading_session_details")
    is_open = session.get("is_session_open")
    if not isinstance(is_open, bool):
        raise MalformedMessage("is_session_open is not true or false")
    blocked = ("is_disabled", "trading_disabled", "view_only", "cancel_only", "auction_mode")
    halted = any(message.get(name) is not False for name in blocked)
    return Product(
        price=decimal(message, "price"),
        price_increment=decimal(message, "price_increment"),
        margin_rate=max(
            decimal(margins, "long_margin_rate"), decimal(margins, "short_margin_rate")
        ),
        status=InstrumentStatus.HALTED if halted else InstrumentStatus.ACTIVE,
        session_open=is_open,
        session_close_ns=parse_time(text(session, "close_time")),
        funding_rate=decimal(terms, "funding_rate"),
        funding_ns=parse_time(text(terms, "funding_time")),
    )


def make_spec(
    instrument_id: str, product: Product, fees: FeeSchedule, now_ns: int
) -> InstrumentSpec:
    symbol, _, size, base = CONTRACTS[instrument_id]
    # The minimum fee counts when it is more than the rate, at the price of the start.
    least = MIN_FEE_USD / (product.price * size) * 10_000
    return InstrumentSpec(
        instrument_id=instrument_id,
        asset_class=AssetClass.PERP,
        venue="COINBASE",
        venue_symbol=symbol,
        base_asset=base,
        quote_asset="USD",
        price_increment=product.price_increment,
        quantity_increment=Decimal(1),
        min_quantity=Decimal(1),
        min_notional=Decimal(0),
        fees=replace(
            fees, maker_bps=max(fees.maker_bps, least), taker_bps=max(fees.taker_bps, least)
        ),
        calendar=CalendarId.CRYPTO_24_7,  # closed hours arrive as MAINTENANCE
        status=product.status,
        valid_from=now_ns,
        perp=PerpTerms(
            contract_multiplier=size,
            funding_interval_ns=NS_PER_HOUR,
            initial_margin_rate=product.margin_rate,
            maintenance_margin_rate=product.margin_rate,  # Coinbase does not publish it here
        ),
    )


async def fetch_coinbase_instruments(
    instrument_ids: Sequence[str], fees: FeeSchedule, now_ns: int
) -> tuple[InstrumentSpec, ...]:
    unknown = [i for i in instrument_ids if i not in CONTRACTS]
    if unknown:
        raise ValueError(f"unknown Coinbase contract {', '.join(unknown)}")
    rest = CoinbaseRest()
    try:
        return tuple(
            [
                make_spec(i, parse_product(await rest.product(CONTRACTS[i][0]), i), fees, now_ns)
                for i in instrument_ids
            ]
        )
    finally:
        await rest.close()
