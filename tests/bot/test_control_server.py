import asyncio
import socket
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bot.live.control_server import ControlServer
from bot.live.shell import CoreShell
from bot.types.messages import ControlRequest, StatusReply, StatusRequest, pack, unpack
from bot.types.mode import ExecutionMode
from bot.types.risk import (
    KillCommand,
    KillCommandRefused,
    KillState,
    KillSwitch,
    apply_command,
)

UID = "00000000-0000-4000-8000-000000000001"
SWITCHES = [
    KillSwitch(),
    KillSwitch(state=KillState.PAUSED, paused_by_operator=True),
    KillSwitch(state=KillState.PAUSED, paused_by_daily_loss=True),
    KillSwitch(state=KillState.FLATTENING, paused_by_operator=True),
    KillSwitch(state=KillState.HALTED, paused_by_operator=True),
]


async def ask(path: Path, message: Any) -> Any:
    reader, writer = await asyncio.open_unix_connection(path)
    writer.write(pack(message))
    data = await reader.read(1_000_000)
    writer.close()
    return unpack(data)[0]


async def with_server(shell: CoreShell, path: Path, body: Any) -> None:
    worker = asyncio.create_task(shell._work())
    async with ControlServer(path, shell, ExecutionMode.PAPER_SIM):
        assert stat.S_IMODE(path.stat().st_mode) == 0o660
        await body()
    worker.cancel()


def test_every_command_in_every_state(tmp_path: Path, build: Any) -> None:
    shell, *_ = build(tmp_path)
    path = tmp_path / "c.sock"

    async def body() -> None:
        for switch in SWITCHES:
            for command in KillCommand:
                shell.kernel._switch = switch
                try:
                    expected, accepted = apply_command(switch, command), True
                except KillCommandRefused:
                    expected, accepted = switch, False
                request = ControlRequest(
                    request_id=UID, command=command, operator="test", reason="test"
                )
                reply = await ask(path, request)
                assert isinstance(reply, StatusReply)
                assert (reply.accepted, shell.kernel.kill_switch) == (accepted, expected)

    asyncio.run(with_server(shell, path, body))


@pytest.mark.parametrize("bad", [b"\xff" * 64, b"\x00\x00\x00\x02{}", b"\x00\x00\x00\x00"])
def test_bad_frames_only_lose_their_connection(tmp_path: Path, build: Any, bad: bytes) -> None:
    shell, *_ = build(tmp_path)
    path = tmp_path / "c.sock"

    async def body() -> None:
        reader, writer = await asyncio.open_unix_connection(path)
        writer.write(bad)
        assert await reader.read() == b""
        writer.close()
        empty = ControlRequest(
            request_id=UID, command=KillCommand.PAUSE_SIGNALS, operator="test", reason=" "
        )
        assert not (await ask(path, empty)).accepted
        assert (await ask(path, StatusRequest(request_id=UID))).kill_state is KillState.RUNNING

    asyncio.run(with_server(shell, path, body))


def test_live_socket_is_kept_and_stale_socket_is_replaced(tmp_path: Path) -> None:
    shell: Any = SimpleNamespace()
    path = tmp_path / "c.sock"

    async def run() -> None:
        async with ControlServer(path, shell, ExecutionMode.PAPER_SIM):
            with pytest.raises(RuntimeError, match="another core"):
                await ControlServer(path, shell, ExecutionMode.PAPER_SIM).__aenter__()
        with socket.socket(socket.AF_UNIX) as dead:
            dead.bind(str(path))
        assert path.exists()
        async with ControlServer(path, shell, ExecutionMode.PAPER_SIM):
            pass

    asyncio.run(run())
