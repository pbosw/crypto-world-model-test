"""`sq watch`: live status in a terminal, with confirmed safety commands."""

from __future__ import annotations

import contextlib
import curses
import getpass
from dataclasses import dataclass
from pathlib import Path

from bot.cli import money, new_request_id, operator_name, request
from bot.live.system_clock import SystemClock
from bot.types.base import NS_PER_SECOND
from bot.types.messages import ControlRequest, StatusReply, StatusRequest
from bot.types.risk import KillCommand

OLD_SECONDS = 5.0
STATUS_TIMEOUT_SECONDS = 1.0
SMALL_WIDTH, SMALL_HEIGHT = 60, 15
KEYS = {
    "p": KillCommand.PAUSE_SIGNALS,
    "c": KillCommand.CANCEL_ALL,
    "f": KillCommand.FLATTEN_ALL,
    "r": KillCommand.RESUME,
}
HELP = "p pause  c cancel all  f flatten all  r resume  q leave (the core keeps running)"


@dataclass(frozen=True)
class Screen:
    lines: tuple[str, ...]
    warning: str | None


def render(reply: StatusReply | None, age_seconds: float, width: int, height: int) -> Screen:
    """age_seconds is the age of the last kernel input, or the waiting time without a reply."""
    old = age_seconds >= OLD_SECONDS
    warning = "Core is not answering" if old else None
    if reply is None:
        return _fit(["PAPER    fake money only", "Waiting for the core"], warning, width, height)
    account, mark = reply.account, " (old)" if old else ""
    lines = [
        f"PAPER    {reply.mode.value}{mark}",
        f"State    {reply.kill_state.value}{mark}",
        f"Equity   {money(account.equity_usd)} USD{mark}",
    ]
    if width < SMALL_WIDTH or height < SMALL_HEIGHT:
        return _fit(lines, warning, width, height)
    lines += [
        f"Cash     {money(account.cash_usd)} USD{mark}",
        f"Loss     today {account.daily_loss:.2%}, from peak {account.total_drawdown:.2%}{mark}",
        f"Orders   {reply.open_order_count} open, {reply.unknown_order_count} unknown{mark}",
        f"Data     {age_seconds:.0f} s old, input {reply.last_input_seq}",
        "",
    ]
    held = [
        f"Position {p.instrument_id} {p.quantity:f} at {money(p.average_entry_price)} USD{mark}"
        for p in account.positions
        if p.quantity and p.average_entry_price is not None
    ]
    room = height - len(lines) - 4  # a blank line, the keys, the warning and the prompt
    if len(held) > room:
        held = [*held[: room - 1], f"and {len(held) - room + 1} more positions"]
    return _fit([*lines, *(held or ["No positions"]), "", HELP], warning, width, height)


def _fit(lines: list[str], warning: str | None, width: int, height: int) -> Screen:
    room = max(height - 2, 1)
    return Screen(tuple(line[: max(width - 1, 0)] for line in lines[:room]), warning)


def key_to_command(key: str) -> KillCommand | None:
    return KEYS.get(key)


def run_tui(socket_path: Path) -> int:
    with contextlib.suppress(KeyboardInterrupt):
        curses.wrapper(_loop, socket_path)  # restores the terminal after any error
    return 0


def _loop(window: curses.window, socket_path: Path) -> None:
    window.timeout(1000)  # one status request a second
    clock, reply, note = SystemClock(), None, ""
    started = clock.now_ns()
    while True:
        try:
            answer = request(
                socket_path, StatusRequest(request_id=new_request_id()), STATUS_TIMEOUT_SECONDS
            )
            reply = answer if isinstance(answer, StatusReply) else reply
        except (OSError, ValueError):
            pass  # the age of the last reply shows it
        height, width = window.getmaxyx()
        since = reply.account.ts if reply is not None else started
        age = max(clock.now_ns() - since, 0) / NS_PER_SECOND
        screen = render(reply, age, width, height)
        window.erase()
        for row, line in enumerate(screen.lines):
            _put(window, row, line)
        _put(window, height - 2, screen.warning or note, curses.A_BOLD)
        window.refresh()
        number = window.getch()
        key = chr(number) if 0 <= number < 256 else ""
        if key == "q":
            return
        command = key_to_command(key)
        if command is not None:
            note = _confirm_and_send(window, socket_path, command)


def _put(window: curses.window, row: int, text: str, style: int = 0) -> None:
    height, width = window.getmaxyx()
    if 0 <= row < height and width > 1:
        window.addnstr(row, 0, text, width - 1, style)


def _ask(window: curses.window, question: str) -> str:
    height, width = window.getmaxyx()
    row = height - 1
    window.move(row, 0)
    window.clrtoeol()
    _put(window, row, question)
    window.timeout(-1)
    curses.echo()
    try:
        column = min(len(question), max(width - 2, 0))
        return window.getstr(row, column, 200).decode("utf-8", "replace").strip()
    finally:
        curses.noecho()
        window.timeout(1000)


def _confirm_and_send(window: curses.window, socket_path: Path, command: KillCommand) -> str:
    reason = _ask(window, f"{command.value}, reason (empty stops): ")
    if not reason:
        return "Nothing was sent"
    if command is KillCommand.FLATTEN_ALL and _ask(window, "Type flatten: ") != "flatten":
        return "Nothing was sent"
    message = ControlRequest(
        request_id=new_request_id(),
        command=command,
        operator=operator_name(getpass.getuser()),
        reason=reason,
    )
    try:
        reply = request(socket_path, message)
    except (OSError, ValueError) as error:
        return f"NO ANSWER, check the state: {error}"
    if isinstance(reply, StatusReply) and reply.accepted:
        return f"Accepted, state is {reply.kill_state.value}"
    return f"Refused: {reply.detail if isinstance(reply, StatusReply) else 'unexpected reply'}"
