"""Clock and randomness interfaces. Nothing else may read the time or create randomness."""

from __future__ import annotations

import hashlib
import random
import uuid
from typing import Protocol

from bot.types.base import require

_ORDER_NAMESPACE = uuid.UUID("6f1b6c1e-6d0c-5c1b-9f0e-2f6f0a4b7d11")


class Clock(Protocol):
    def now_ns(self) -> int:
        """UTC nanoseconds. Never decreases within one process."""
        ...


class LogicalClock:
    """Clock used by the kernel, backtests and replay. Only the input loop advances it."""

    def __init__(self, start_ns: int = 0) -> None:
        require(start_ns >= 0, "start_ns must be zero or more")
        self._now_ns = start_ns

    def now_ns(self) -> int:
        return self._now_ns

    def advance_to(self, ts_ns: int) -> None:
        require(ts_ns >= self._now_ns, "logical time cannot move backwards")
        self._now_ns = ts_ns


class RngFactory(Protocol):
    def stream(self, name: str) -> random.Random:
        """Return the named random stream. The same name always returns the same object."""
        ...


def derive_seed(root_seed: int, name: str) -> int:
    require(root_seed >= 0, "root_seed must be zero or more")
    digest = hashlib.sha256(f"{root_seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


class SeededRngFactory:
    """Independent named streams, so adding a new consumer does not disturb existing ones."""

    def __init__(self, root_seed: int) -> None:
        self._root_seed = root_seed
        self._streams: dict[str, random.Random] = {}

    def stream(self, name: str) -> random.Random:
        if name not in self._streams:
            self._streams[name] = random.Random(derive_seed(self._root_seed, name))
        return self._streams[name]


def make_client_order_id(
    *, account_id: str, mode: str, strategy_id: str, instrument_id: str, ts_decision: int, leg: int
) -> str:
    """Same decision, same ID, even after a restart. UUID form is accepted by Kraken."""
    require(leg >= 0, "leg must be zero or more")
    key = "|".join((account_id, mode, strategy_id, instrument_id, str(ts_decision), str(leg)))
    return str(uuid.uuid5(_ORDER_NAMESPACE, key))
