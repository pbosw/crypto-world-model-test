"""The buttons. Each runs one known command: the phone chooses from lists and types none."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from lab.keep import write
from lab.live import born
from lab.plug import MODELS, available

ROOT = MODELS.parent
CONFIG = ROOT / "config/model.toml"  # a model of the lab at Binance.US, with fake money
PERPS = ROOT / "config/perps.toml"  # Bitcoin and Ether at Coinbase, long and short, fake money too
RULE = "perp-momentum"  # what the bot for perps trades with
BOTS = ("bot", "perps")  # of each only one runs
AT_ONCE = 3  # jobs of the lab, so that the computer stays usable
KEPT = 30


class Refused(ValueError):
    """The phone asked for something that is not allowed. The text is shown there."""


def _one_of(asked: Mapping[str, Any], name: str, allowed: tuple[str, ...]) -> str:
    value = asked.get(name)
    if value not in allowed:
        raise Refused(f"{name} must be one of: {', '.join(allowed)}")
    return str(value)


def _day(asked: Mapping[str, Any], name: str) -> date | None:
    value = asked.get(name)
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        raise Refused(f"{name} must be a date") from None


def _real(a: Mapping[str, Any]) -> list[str]:
    """The lab checks the days again, with the prices themselves."""
    model, first, last = _one_of(a, "model", available()), _day(a, "from"), _day(a, "to")
    if first and last and (last - first).days < 27:
        raise Refused("choose at least 28 days")
    days = [f"--from={first}"] if first else []
    return ["-m", "lab", "run", model, *days, *([f"--to={last}"] if last else []), "--real"]


@dataclass(frozen=True)
class Action:
    title: str
    command: Callable[[Mapping[str, Any]], list[str]]
    group: str = "lab"
    about: str = ""


_PAPER = ["--mode", "PAPER_SIM", "--config"]
ACTIONS = {
    "check": Action("Check for cheating",
                    lambda a: ["-m", "lab", "check", _one_of(a, "model", available())]),
    "practice": Action("Practice backtest",
                       lambda a: ["-m", "lab", "run", _one_of(a, "model", available())]),
    "real": Action("Real backtest", _real),
    "prices": Action("Update prices",
                     lambda _: ["-m", "bot.cli", "import-binance-us", "--mode", "BACKTEST"]),
    "bot": Action("Paper bot",
                  lambda a: ["-m", "bot.cli", "run", *_PAPER, str(CONFIG),
                             "--model", _one_of(a, "model", available())], group="bot"),
    "perps": Action("Perps bot", lambda _: ["-m", "bot.cli", "run", *_PAPER, str(PERPS)],
                    group="perps", about=RULE),
}  # fmt: skip
# What a running bot can be told. These go through its own control socket.
ORDERS = ("pause", "resume", "cancel-all", "flatten-all")


class Jobs:
    def __init__(self, folder: Path, actions: Mapping[str, Action] = ACTIONS) -> None:
        self._folder, self._actions = folder, actions
        self._children: dict[int, subprocess.Popen[bytes]] = {}
        folder.mkdir(parents=True, exist_ok=True)

    def every(self) -> list[dict[str, Any]]:
        """The newest first."""
        found = []
        for path in sorted(self._folder.glob("*.json"), reverse=True)[:KEPT]:
            job = json.loads(path.read_text(encoding="utf-8"))
            child = self._children.get(job["pid"])
            if child is not None and child.poll() is not None and job["code"] is None:
                job["code"], job["ended"] = child.returncode, time.time()
                self._save(job)
            job["running"] = job["code"] is None and born(job["pid"]) == job["born"]
            found.append(job)
        return found

    def _save(self, job: Mapping[str, Any]) -> None:
        saved = {k: v for k, v in job.items() if k != "running"}
        write(self._folder / f"{job['id']}.json", json.dumps(saved).encode())

    def start(self, name: str, asked: Mapping[str, Any]) -> dict[str, Any]:
        action = self._actions.get(name)
        if action is None:
            raise Refused("there is no such button")
        command = action.command(asked)
        busy = [j for j in self.every() if j["running"] and j["group"] == action.group]
        if any(j["command"] == command for j in busy):
            raise Refused("this is running already")
        if len(busy) >= (1 if action.group in BOTS else AT_ONCE):
            raise Refused(f"{len(busy)} are running already: stop one first, or wait")
        job: dict[str, Any] = {"id": f"{time.time_ns()}-{uuid.uuid4().hex[:6]}", "name": name}
        about = action.about or str(asked.get("model", ""))
        job |= {"title": action.title, "about": about, "group": action.group, "command": command}
        if asked.get("from") or asked.get("to"):
            job["days"] = [asked.get("from"), asked.get("to")]
        low = {"OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
        with (self._folder / f"{job['id']}.log").open("wb") as log:
            child = subprocess.Popen(
                [sys.executable, *command], cwd=ROOT, env=os.environ | low,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )  # fmt: skip
        self._children[child.pid] = child
        job |= {"pid": child.pid, "born": born(child.pid), "started": time.time()}
        job |= {"ended": None, "code": None}
        self._save(job)
        return job

    def bot(self, which: str = "bot") -> str | None:
        """The model that this bot trades with now."""
        jobs = (j for j in self.every() if j["running"] and j["group"] == which)
        return next((str(j["about"]) for j in jobs), None)

    def _find(self, job_id: str) -> dict[str, Any]:
        job = next((j for j in self.every() if j["id"] == job_id), None)
        if job is None:
            raise Refused("there is no such job")
        return job

    def stop(self, job_id: str) -> None:
        """Only what a button started. The same signal as Ctrl+C, so the bot closes properly."""
        job = self._find(job_id)
        if not job["running"]:
            raise Refused("this has ended already")
        os.killpg(job["pid"], signal.SIGINT)

    def log(self, job_id: str, most: int = 6000) -> str:
        path = self._folder / f"{self._find(job_id)['id']}.log"
        return path.read_bytes()[-most:].decode("utf-8", "replace")


def _of(which: str, model: str) -> list[str]:
    """Each model has its own account, so its own bot."""
    return [*_PAPER, str(PERPS)] if which == "perps" else [*_PAPER, str(CONFIG), "--model", model]


def bot_status(which: str, model: str) -> dict[str, Any] | None:
    """None if it does not run."""
    done = _sq("status", *_of(which, model), "--json")
    try:
        found = json.loads(done.stdout)
    except ValueError:
        return None
    return found if isinstance(found, dict) and "kill_state" in found else None


def order(name: str, which: str, model: str | None) -> str:
    if name not in ORDERS:
        raise Refused("there is no such button")
    if model is None:
        raise Refused("the bot does not run")
    sure = ["--yes"] if name == "flatten-all" else []  # the phone has asked already
    done = _sq(name, *_of(which, model), "--reason", "from the phone", *sure)
    if done.returncode:
        raise Refused((done.stderr or done.stdout).strip()[-300:] or "the bot refused")
    return done.stdout.strip()[-300:]


def _sq(*words: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "bot.cli", *words]
    try:
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=15)
    except subprocess.TimeoutExpired:
        raise Refused("the bot does not answer") from None
