import asyncio
import socket
from pathlib import Path
from typing import Any

from bot.live.watchdog import SystemdNotifier
from bot.types.base import NS_PER_SECOND
from bot.types.market import AnyMarketEvent

T0 = 1_798_761_600 * NS_PER_SECOND


class Sent(list[str]):
    def send(self, message: str) -> None:
        self.append(message)


def test_a_stuck_kernel_gets_no_heartbeat(
    tmp_path: Path, build: Any, events: list[AnyMarketEvent]
) -> None:
    shell, _, _, clock, _ = build(tmp_path)
    sent, now = Sent(), [0]
    shell._notifier, shell._monotonic = sent, lambda: now[0]

    async def run() -> None:
        await shell.on_timer()
        shell.beat()
        assert "READY=1" not in sent  # no market data yet
        assert "WATCHDOG=1" not in sent
        for second in range(1, 200):
            clock.advance_to(T0 + second * NS_PER_SECOND)
            while events and events[0].ts_available <= clock.now_ns():
                await shell.on_event(events.pop(0))
            await shell.on_timer()

    asyncio.run(run())
    assert sent.count("READY=1") == 1
    shell.beat()
    assert sent.count("WATCHDOG=1") == 1
    now[0] += 16 * NS_PER_SECOND  # time goes on, but no timer is handled
    shell.beat()
    assert sent.count("WATCHDOG=1") == 1
    asyncio.run(shell.on_timer())  # a feed without news is no reason to stop
    shell.beat()
    assert sent.count("WATCHDOG=1") == 2


def test_messages_reach_an_abstract_socket() -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as server:
        server.bind("\0sq-watchdog-test")
        SystemdNotifier({"NOTIFY_SOCKET": "@sq-watchdog-test"}).send("READY=1")
        assert server.recv(100) == b"READY=1"
    SystemdNotifier({}).send("READY=1")
