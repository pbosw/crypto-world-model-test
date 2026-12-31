"""The daily baseline with a sign: long after a rise over the lookback, short after a fall."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from bot.kernel.strategies.baseline_momentum import BaselineMomentum
from bot.types.market import BarEvent


class PerpMomentum(BaselineMomentum):
    def _weight(self, bars: Sequence[BarEvent], interval_ns: int) -> Decimal:
        first, last = bars[0].close, bars[-1].close
        assert first is not None
        assert last is not None
        if last == first:
            return Decimal(0)
        size = self._size([float(b.close) for b in bars if b.close is not None], interval_ns)
        return size if last > first else -size
