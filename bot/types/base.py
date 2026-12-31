"""Shared base types. Every contract struct is immutable and rejects unknown fields."""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated

import msgspec
from msgspec import Meta

CONTRACT_VERSION = 1

TsNs = Annotated[int, Meta(ge=0)]  # UTC nanoseconds since the Unix epoch
Seq = Annotated[int, Meta(ge=0)]
UnitFloat = Annotated[float, Meta(ge=0.0, le=1.0)]
Slug = Annotated[str, Meta(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9_.-]*$")]
Sha256Hex = Annotated[str, Meta(pattern=r"^[0-9a-f]{64}$")]
UuidStr = Annotated[
    str, Meta(pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
]
InstrumentId = Annotated[
    str, Meta(pattern=r"^[A-Z0-9_]{1,16}-[A-Z]{3,5}\.(SPOT|PERP)\.[A-Z]{3,16}$")
]

NS_PER_SECOND = 1_000_000_000
NS_PER_MINUTE = 60 * NS_PER_SECOND
NS_PER_HOUR = 60 * NS_PER_MINUTE
NS_PER_DAY = 24 * NS_PER_HOUR


class Frozen(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """Base for all contract structs. Subclasses repeat frozen=True and kw_only=True."""


_encoder = msgspec.json.Encoder(order="sorted", decimal_format="string")


def encode(obj: object) -> bytes:
    """Canonical JSON: sorted keys and decimals as strings, so equal objects give equal bytes."""
    return _encoder.encode(obj)


def decode[T](data: bytes | str, type_: type[T]) -> T:
    """Strict decode. Raises msgspec.ValidationError on any mismatch."""
    return msgspec.json.decode(data, type=type_, strict=True)


def validated[T](obj: T) -> T:
    """Re-check field constraints. msgspec enforces Meta constraints on decode, not on __init__."""
    return decode(encode(obj), type(obj))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def require_positive(name: str, value: Decimal) -> None:
    require(value.is_finite() and value > 0, f"{name} must be a finite number above zero")


def require_non_negative(name: str, value: Decimal) -> None:
    require(value.is_finite() and value >= 0, f"{name} must be a finite number of zero or more")
