"""Local control socket. Commands join the same queue as every other kernel input."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import stat
from pathlib import Path
from typing import Self

from bot.live.shell import CoreShell
from bot.types.messages import (
    AnyWireMessage,
    ControlRequest,
    ErrorReply,
    FrameError,
    StatusReply,
    StatusRequest,
    pack,
    unpack,
)
from bot.types.mode import ExecutionMode
from bot.types.orders import OrderState
from bot.types.risk import KillCommandRefused

IDLE_SECONDS = 5.0
MAX_REQUESTS = 100
OPERATOR_GROUP = "sqoper"


class ControlServer:
    def __init__(self, path: Path, shell: CoreShell, mode: ExecutionMode) -> None:
        self._path = path
        self._shell = shell
        self._mode = mode
        self._server: asyncio.Server | None = None

    async def __aenter__(self) -> Self:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._path.exists():
            await self._remove_stale()
        old = os.umask(0o117)  # the socket is created with mode 0660
        try:
            self._server = await asyncio.start_unix_server(self._serve, self._path)
        finally:
            os.umask(old)
        with contextlib.suppress(LookupError, PermissionError):  # the group may not exist
            shutil.chown(self._path, group=OPERATOR_GROUP)
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._server is not None:
            self._server.close()
            self._path.unlink(missing_ok=True)

    async def _remove_stale(self) -> None:
        if not stat.S_ISSOCK(self._path.stat().st_mode):
            raise RuntimeError(f"{self._path} exists and is not a socket")
        try:
            _, writer = await asyncio.open_unix_connection(self._path)
        except OSError:
            self._path.unlink()
            return
        writer.close()
        raise RuntimeError(f"another core is listening on {self._path}")

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        buffer = b""
        try:
            for _ in range(MAX_REQUESTS):
                message, buffer = unpack(buffer)
                while message is None:
                    async with asyncio.timeout(IDLE_SECONDS):
                        data = await reader.read(65_536)
                    if not data:
                        return
                    message, buffer = unpack(buffer + data)
                writer.write(pack(await self._answer(message)))
                await writer.drain()
        except (TimeoutError, ValueError, OSError, FrameError):
            return  # a bad or silent client loses its connection, nothing more
        finally:
            writer.close()

    async def _answer(self, message: AnyWireMessage) -> AnyWireMessage:
        if isinstance(message, StatusRequest):
            return self._status(message.request_id, True, "")
        if not isinstance(message, ControlRequest):
            return ErrorReply(
                request_id=message.request_id, code="unsupported", detail="not a control message"
            )
        if not message.reason.strip():
            return self._status(message.request_id, False, "a reason is required")
        try:
            state = await self._shell.command(message.command, message.operator, message.reason)
        except KillCommandRefused as refused:
            return self._status(message.request_id, False, str(refused))
        return self._status(message.request_id, True, state)

    def _status(self, request_id: str, accepted: bool, detail: str) -> StatusReply:
        kernel = self._shell.kernel
        open_orders = kernel.open_orders()
        return StatusReply(
            request_id=request_id,
            accepted=accepted,
            detail=detail,
            kill_state=kernel.kill_switch.state,
            mode=self._mode,
            account=kernel.snapshot(),
            open_order_count=len(open_orders),
            unknown_order_count=sum(o.state is OrderState.UNKNOWN for o in open_orders),
            last_input_seq=kernel.last_seq or 0,
            feeds_lost=self._shell.feeds_lost,
            paused_by_daily_loss=kernel.kill_switch.paused_by_daily_loss,
            decision_is_late=kernel.decision_is_late,
        )
