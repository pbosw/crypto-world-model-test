"""Exact decoding of what an exchange sends. Every number stays a decimal."""

from __future__ import annotations

import calendar
import re
from decimal import Decimal, InvalidOperation
from typing import Any

import msgspec

from bot.types.base import NS_PER_SECOND

MAX_MESSAGE_BYTES = 16 * 1024 * 1024
_decoder = msgspec.json.Decoder(float_hook=Decimal)
_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")
_TIME = re.compile(r"^(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)(?:\.(\d{1,9}))?(?:Z|\+00:00)$")


class MalformedMessage(ValueError):
    """A known message type did not have the expected content."""


class HistoryError(ValueError):
    """The file is not what we expect. Nothing may be imported from it."""


def decode_message(raw: str | bytes) -> dict[str, Any]:
    try:
        message = _decoder.decode(raw)
    except msgspec.DecodeError as error:
        raise MalformedMessage(f"not JSON: {error}") from None
    if not isinstance(message, dict):
        raise MalformedMessage("message is not an object")
    return message


def number(row: dict[str, Any], name: str) -> Decimal:
    value = row.get(name)
    if isinstance(value, bool) or not isinstance(value, int | Decimal):
        raise MalformedMessage(f"{name} is not a number")
    return Decimal(value)


def decimal(row: dict[str, Any], name: str) -> Decimal:
    """A number that is sent as text."""
    value = text(row, name)
    if not _NUMBER.match(value):
        raise MalformedMessage(f"{name} is not a number: {value!r}")
    try:
        return Decimal(value)
    except InvalidOperation:
        raise MalformedMessage(f"{name} is not a number: {value!r}") from None


def text(row: dict[str, Any], name: str) -> str:
    value = row.get(name)
    if not isinstance(value, str):
        raise MalformedMessage(f"{name} is not text")
    return value


def rows(value: Any, name: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(r, dict) for r in value):
        raise MalformedMessage(f"{name} is not a list of objects")
    return value


def parse_time(value: str) -> int:
    match = _TIME.match(value)
    if match is None:
        raise MalformedMessage(f"unexpected time {value!r}")
    parts = tuple(int(g) for g in match.groups()[:6])
    seconds = calendar.timegm((*parts, 0, 0, 0))
    return seconds * NS_PER_SECOND + int((match[7] or "").ljust(9, "0"))
