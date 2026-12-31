"""Messages between processes: a 4-byte big-endian length followed by canonical JSON."""

from __future__ import annotations

import struct

from bot.types.base import (
    CONTRACT_VERSION,
    Frozen,
    Seq,
    Slug,
    UuidStr,
    decode,
    encode,
)
from bot.types.mode import ExecutionMode
from bot.types.portfolio import AccountSnapshot
from bot.types.risk import KillCommand, KillState

MAX_FRAME_BYTES = 1_048_576
_LENGTH = struct.Struct(">I")


class WireMessage(Frozen, tag_field="type", frozen=True, kw_only=True):
    request_id: UuidStr
    contract_version: int = CONTRACT_VERSION


class ErrorReply(WireMessage, tag="error_reply", frozen=True, kw_only=True):
    code: Slug
    detail: str


# Operator CLI to the core, over the local control socket.
class ControlRequest(WireMessage, tag="control_request", frozen=True, kw_only=True):
    command: KillCommand
    operator: Slug
    reason: str


class StatusRequest(WireMessage, tag="status_request", frozen=True, kw_only=True):
    pass


class StatusReply(WireMessage, tag="status_reply", frozen=True, kw_only=True):
    accepted: bool
    detail: str
    kill_state: KillState
    mode: ExecutionMode
    account: AccountSnapshot
    open_order_count: int
    unknown_order_count: int
    last_input_seq: Seq
    feeds_lost: bool = False  # no current prices although the market is open
    paused_by_daily_loss: bool = False
    decision_is_late: bool = False


AnyWireMessage = ErrorReply | ControlRequest | StatusRequest | StatusReply


class FrameError(ValueError):
    """The receiver must close the connection when this is raised."""


def pack(message: AnyWireMessage) -> bytes:
    body = encode(message)
    if len(body) > MAX_FRAME_BYTES:
        raise FrameError("message is too large")
    return _LENGTH.pack(len(body)) + body


def unpack(buffer: bytes) -> tuple[AnyWireMessage | None, bytes]:
    """Return one message and the unread bytes, or None if the frame is incomplete."""
    if len(buffer) < _LENGTH.size:
        return None, buffer
    (length,) = _LENGTH.unpack_from(buffer)
    if length == 0 or length > MAX_FRAME_BYTES:
        raise FrameError("invalid frame length")
    end = _LENGTH.size + length
    if len(buffer) < end:
        return None, buffer
    message: AnyWireMessage = decode(buffer[_LENGTH.size : end], AnyWireMessage)  # type: ignore[arg-type]
    if message.contract_version != CONTRACT_VERSION:
        raise FrameError("contract version mismatch")
    return message, buffer[end:]
