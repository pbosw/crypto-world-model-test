"""Tells systemd that the core is ready, and later that it still makes progress."""

from __future__ import annotations

import socket
from collections.abc import Mapping
from typing import Protocol

from bot.types.base import NS_PER_SECOND

BEAT_SECONDS = 15.0


class Notifier(Protocol):
    def send(self, message: str) -> None: ...


class SystemdNotifier:
    """Does nothing when NOTIFY_SOCKET is absent."""

    def __init__(self, environ: Mapping[str, str]) -> None:
        name = environ.get("NOTIFY_SOCKET", "")
        self._address = "\0" + name[1:] if name.startswith("@") else name

    def send(self, message: str) -> None:
        if not self._address:
            return
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as client:
            client.setblocking(False)  # a full systemd queue must not delay trading
            client.sendto(message.encode(), self._address)


class HealthGate:
    """Healthy means: a timer was handled and the journal was synced within the limit."""

    def __init__(self, limit_ns: int = 15 * NS_PER_SECOND) -> None:
        self._limit_ns = limit_ns
        self._kernel_ns: int | None = None
        self._journal_ns: int | None = None

    def kernel_progress(self, now_ns: int) -> None:
        self._kernel_ns = now_ns

    def journal_synced(self, now_ns: int) -> None:
        self._journal_ns = now_ns

    def healthy(self, now_ns: int) -> bool:
        if self._kernel_ns is None or self._journal_ns is None:
            return False
        return now_ns - min(self._kernel_ns, self._journal_ns) <= self._limit_ns
