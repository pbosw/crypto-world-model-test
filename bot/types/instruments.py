"""Canonical instrument master."""

from __future__ import annotations

from decimal import ROUND_DOWN, ROUND_HALF_EVEN, Decimal
from enum import StrEnum

from bot.types.base import (
    Frozen,
    InstrumentId,
    TsNs,
    require,
    require_non_negative,
    require_positive,
)


class AssetClass(StrEnum):
    SPOT = "SPOT"
    PERP = "PERP"


class CalendarId(StrEnum):
    CRYPTO_24_7 = "CRYPTO_24_7"


class InstrumentStatus(StrEnum):
    ACTIVE = "ACTIVE"
    REDUCE_ONLY = "REDUCE_ONLY"
    HALTED = "HALTED"
    DELISTED = "DELISTED"


class FeeSchedule(Frozen, frozen=True, kw_only=True):
    maker_bps: Decimal
    taker_bps: Decimal
    source_url: str
    retrieved_on: str  # YYYY-MM-DD

    def __post_init__(self) -> None:
        require(self.maker_bps.is_finite(), "maker_bps must be finite")  # rebates are negative
        require_non_negative("taker_bps", self.taker_bps)
        require(self.source_url.startswith("https://"), "source_url must be an https address")
        require(len(self.retrieved_on) == 10, "retrieved_on must be YYYY-MM-DD")


class PerpTerms(Frozen, frozen=True, kw_only=True):
    contract_multiplier: Decimal  # base-asset units per contract
    funding_interval_ns: TsNs
    initial_margin_rate: Decimal
    maintenance_margin_rate: Decimal

    def __post_init__(self) -> None:
        require_positive("contract_multiplier", self.contract_multiplier)
        require(self.funding_interval_ns > 0, "funding_interval_ns must be above zero")
        require_positive("maintenance_margin_rate", self.maintenance_margin_rate)
        require(
            self.maintenance_margin_rate <= self.initial_margin_rate <= 1,
            "margin rates must satisfy maintenance <= initial <= 1",
        )


class InstrumentSpec(Frozen, frozen=True, kw_only=True):
    """One version of one instrument. A changed rule creates a new row with a later valid_from."""

    instrument_id: InstrumentId
    asset_class: AssetClass
    venue: str
    venue_symbol: str
    base_asset: str
    quote_asset: str
    price_increment: Decimal
    quantity_increment: Decimal
    min_quantity: Decimal
    min_notional: Decimal
    fees: FeeSchedule
    calendar: CalendarId
    status: InstrumentStatus
    valid_from: TsNs
    valid_to: TsNs | None = None
    perp: PerpTerms | None = None

    def __post_init__(self) -> None:
        require_positive("price_increment", self.price_increment)
        require_positive("quantity_increment", self.quantity_increment)
        require_positive("min_quantity", self.min_quantity)
        require_non_negative("min_notional", self.min_notional)
        symbol, asset_class, venue = self.instrument_id.split(".")
        require(symbol == f"{self.base_asset}-{self.quote_asset}", "symbol does not match assets")
        require(asset_class == self.asset_class.value, "asset class does not match instrument_id")
        require(venue == self.venue, "venue does not match instrument_id")
        require(
            (self.perp is not None) == (self.asset_class is AssetClass.PERP),
            "perp terms are required for perps and forbidden for everything else",
        )
        require(
            self.valid_to is None or self.valid_to > self.valid_from,
            "valid_to must be later than valid_from",
        )

    @property
    def multiplier(self) -> Decimal:
        return self.perp.contract_multiplier if self.perp is not None else Decimal(1)

    def round_quantity(self, quantity: Decimal) -> Decimal:
        """Round toward zero, so rounding never increases risk."""
        steps = (quantity / self.quantity_increment).to_integral_value(rounding=ROUND_DOWN)
        return steps * self.quantity_increment

    def round_price(self, price: Decimal) -> Decimal:
        steps = (price / self.price_increment).to_integral_value(rounding=ROUND_HALF_EVEN)
        return steps * self.price_increment

    def notional(self, quantity: Decimal, price: Decimal) -> Decimal:
        return abs(quantity) * price * self.multiplier
