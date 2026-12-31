"""First-in, first-out lots of simulated trades. This is a record, not tax advice."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

from msgspec.structs import replace

from bot.kernel.order_manager import MONEY_PRECISION
from bot.types.base import Frozen
from bot.types.orders import Fill, Side

_LOT_NAMESPACE = uuid.UUID("8d6f0f0a-7f0c-5f0e-9a4e-0c1b9d1f6a55")
_STEP = Decimal("0.00000001")
_ZERO = Decimal(0)


class TaxLot(Frozen, frozen=True, kw_only=True):
    lot_id: str
    instrument_id: str
    open_venue: str
    open_fill_id: str
    opened_ns: int
    quantity: Decimal
    remaining_quantity: Decimal
    cost_usd: Decimal  # the full original cost, with the fee


class LotClosure(Frozen, frozen=True, kw_only=True):
    lot_id: str
    close_venue: str
    close_fill_id: str
    quantity: Decimal
    proceeds_usd: Decimal
    cost_usd: Decimal
    closed_ns: int


def _part(amount: Decimal, quantity: Decimal, whole: Decimal) -> Decimal:
    return (amount * quantity / whole).quantize(_STEP, ROUND_HALF_EVEN)


class TaxLotBook:
    def __init__(self, open_lots: Sequence[TaxLot], closures: Sequence[LotClosure]) -> None:
        self._open = {lot.lot_id: lot for lot in open_lots}
        self._seen = {(x.open_venue, x.open_fill_id) for x in open_lots}
        self._seen |= {(c.close_venue, c.close_fill_id) for c in closures}
        self._closed_cost: dict[str, Decimal] = {}
        for closure in closures:
            if closure.lot_id in self._open:
                before = self._closed_cost.get(closure.lot_id, _ZERO)
                self._closed_cost[closure.lot_id] = before + closure.cost_usd

    def open_lots(self, instrument_id: str) -> tuple[TaxLot, ...]:
        """Oldest first."""
        lots = [x for x in self._open.values() if x.instrument_id == instrument_id]
        return tuple(sorted(lots, key=lambda x: (x.opened_ns, x.lot_id)))

    def apply_fill(
        self, fill: Fill, venue: str
    ) -> tuple[tuple[TaxLot, ...], tuple[LotClosure, ...]]:
        """The lots that are new or changed, and the closures. A repeated fill changes nothing."""
        if (venue, fill.fill_id) in self._seen:
            return (), ()
        lots: tuple[TaxLot, ...]
        closures: tuple[LotClosure, ...] = ()
        with localcontext(Context(prec=MONEY_PRECISION)):
            value = fill.price * fill.quantity
            if fill.side is Side.BUY:
                lots = (self._open_lot(fill, venue, value + fill.fee_amount),)
            else:
                lots, closures = self._close(fill, venue, value - fill.fee_amount)
        self._seen.add((venue, fill.fill_id))
        return lots, closures

    def _open_lot(self, fill: Fill, venue: str, cost: Decimal) -> TaxLot:
        lot = TaxLot(
            lot_id=str(uuid.uuid5(_LOT_NAMESPACE, f"{venue}|{fill.fill_id}")),
            instrument_id=fill.instrument_id,
            open_venue=venue,
            open_fill_id=fill.fill_id,
            opened_ns=fill.ts_event,
            quantity=fill.quantity,
            remaining_quantity=fill.quantity,
            cost_usd=cost,
        )
        self._open[lot.lot_id] = lot
        return lot

    def _close(
        self, fill: Fill, venue: str, proceeds: Decimal
    ) -> tuple[tuple[TaxLot, ...], tuple[LotClosure, ...]]:
        available = self.open_lots(fill.instrument_id)
        if fill.quantity > sum((x.remaining_quantity for x in available), _ZERO):
            raise ValueError(f"sale {fill.fill_id} is larger than all open lots")
        lots, closures = [], []
        left, unpaid = fill.quantity, proceeds
        for lot in available:
            quantity = min(left, lot.remaining_quantity)
            left -= quantity
            rest = lot.remaining_quantity - quantity
            paid = _part(proceeds, quantity, fill.quantity) if left else unpaid
            unpaid -= paid
            before = self._closed_cost.get(lot.lot_id, _ZERO)
            cost = _part(lot.cost_usd, quantity, lot.quantity) if rest else lot.cost_usd - before
            changed = replace(lot, remaining_quantity=rest)
            if rest:
                self._open[lot.lot_id], self._closed_cost[lot.lot_id] = changed, before + cost
            else:
                del self._open[lot.lot_id]
                self._closed_cost.pop(lot.lot_id, None)
            lots.append(changed)
            closures.append(
                LotClosure(
                    lot_id=lot.lot_id,
                    close_venue=venue,
                    close_fill_id=fill.fill_id,
                    quantity=quantity,
                    proceeds_usd=paid,
                    cost_usd=cost,
                    closed_ns=fill.ts_event,
                )
            )
            if not left:
                break
        return tuple(lots), tuple(closures)
