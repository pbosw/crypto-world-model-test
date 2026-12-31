"""Tells a person when the core stops or halts. It runs beside the core, once a minute, so it also
works when the core is dead. A computer without power or internet cannot send anything."""

from __future__ import annotations

import urllib.request
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

import msgspec

from bot.storage.files import replacing
from bot.types.base import NS_PER_HOUR, NS_PER_MINUTE, Frozen, decode, encode
from bot.types.messages import StatusReply
from bot.types.risk import KillState

ADDRESS = "SQ_ALERT_URL"
OLD_ADDRESS = "PAPER_ALERT_URL"  # still read; a core refuses to start in a shell that has it
SILENT_NS = 3 * NS_PER_MINUTE  # a normal restart is shorter
OLD_INPUT_NS = 5 * NS_PER_MINUTE
LASTING_NS = 10 * NS_PER_MINUTE  # shorter, a lost feed or order repairs itself
REPEAT_NS = 6 * NS_PER_HOUR
Send = Callable[[str], None]


class AlertState(Frozen, frozen=True, kw_only=True):
    silent_since_ns: int | None = None
    trouble_since_ns: int | None = None  # a lost feed, or an order without a known state
    told: str = ""  # the problem that a person knows about; empty when all is well
    told_ns: int = 0


def in_trouble(reply: StatusReply) -> bool:
    return reply.feeds_lost or reply.unknown_order_count > 0


def find_problem(
    reply: StatusReply | None,
    silent_since_ns: int | None,
    now_ns: int,
    trouble_since_ns: int | None = None,
) -> str:
    """Empty when nothing is wrong. The texts hold no amounts, because they leave the computer."""
    if reply is None:
        waited = now_ns - (now_ns if silent_since_ns is None else silent_since_ns)
        return "the core does not answer" if waited >= SILENT_NS else ""
    if reply.kill_state in (KillState.HALTED, KillState.FLATTENING):
        return f"trading is {reply.kill_state.value}"
    if now_ns - reply.account.ts >= OLD_INPUT_NS:
        return "the core answers, but it handles no input"
    if trouble_since_ns is not None and now_ns - trouble_since_ns >= LASTING_NS:
        if reply.unknown_order_count:
            return "the state of an order is unknown"
        return "there are no current prices"
    if reply.decision_is_late:
        return "the daily decision waits for absent prices"
    if reply.paused_by_daily_loss:
        return "trading is paused until 00:00 UTC by the daily loss"
    return ""


def check(path: Path, name: str, reply: StatusReply | None, now_ns: int, send: Send) -> str:
    """One round. Returns the problem. If sending fails, the next round tries again."""
    state = _read(path)
    since = None if reply is not None else state.silent_since_ns or now_ns
    if since is not None and since > now_ns:
        since = now_ns  # the clock was set back
    trouble = None
    if reply is not None and in_trouble(reply):
        trouble = min(state.trouble_since_ns or now_ns, now_ns)
    problem = find_problem(reply, since, now_ns, trouble)
    state = AlertState(
        silent_since_ns=since, trouble_since_ns=trouble, told=state.told, told_ns=state.told_ns
    )
    _write(path, state)
    message = ""
    if problem and (problem != state.told or not 0 <= now_ns - state.told_ns < REPEAT_NS):
        message = f"crypto-world-model-test PAPER, {name}: {problem}"
    elif state.told and not problem and reply is not None:
        trading = reply.kill_state.value
        message = f"crypto-world-model-test PAPER, {name}: works again, trading is {trading}"
    if message:
        send(message)
        told = AlertState(
            silent_since_ns=since, trouble_since_ns=trouble, told=problem, told_ns=now_ns
        )
        _write(path, told)
    return problem


def sender(address: str) -> Send:
    """Posts the text to an address the operator chose, such as an ntfy topic."""
    if urlsplit(address).scheme != "https" or not urlsplit(address).hostname:
        raise ValueError(f"{ADDRESS} must be an https address")  # never print the address itself

    def send(message: str) -> None:
        request = urllib.request.Request(address, data=message.encode(), method="POST")
        request.add_header("Content-Type", "text/plain; charset=utf-8")
        with urllib.request.urlopen(request, timeout=20):
            pass

    return send


def _read(path: Path) -> AlertState:
    try:
        return decode(path.read_bytes(), AlertState)
    except (OSError, ValueError, msgspec.MsgspecError):
        return AlertState()  # at worst, a person is told twice


def _write(path: Path, state: AlertState) -> None:
    with replacing(path) as new:
        new.write_bytes(encode(state))
