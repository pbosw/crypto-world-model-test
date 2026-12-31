"""Answers the phone. It listens on this computer only, and Tailscale brings the phone to it.

Tailscale says who asks, in a header that nobody else can set, because it removes that header from
what comes in. Only the owner is answered. A button also needs a header that a page of another site
cannot send."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import sqlite3
import threading
import time
import tomllib
from datetime import timedelta
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from polars.exceptions import PolarsError

from lab.data import span
from lab.plug import available

from . import perps
from .account import PERIODS, Weeks, curve, orders, prices
from .backtests import Backtests
from .jobs import BOTS, ROOT, Jobs, Refused, bot_status, order

HERE = Path(__file__).parent
LOCAL = {"127.0.0.1", "localhost"}
_JSON, _MOST = "application/json", 4096
_FILES = {
    "/": ("page.html", "text/html; charset=utf-8"),
    "/app.webmanifest": ("app.webmanifest", "application/manifest+json"),
    "/icon.png": ("icon.png", "image/png"),
    "/font.woff2": ("font/host-grotesk.woff2", "font/woff2"),
}


def _policy(page: str) -> str:
    """The browser runs only the script of this page, and connects only to this server."""
    (script,) = re.findall(r"<script>(.*?)</script>", page, re.DOTALL)
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    return (
        f"default-src 'none'; script-src 'sha256-{digest}'; connect-src 'self'; img-src 'self';"
        " font-src 'self';"
        " manifest-src 'self'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none';"
        " frame-ancestors 'none'"
    )


class _Kept:
    """Asks again only after some seconds, however many phones look."""

    def __init__(self, ask: Any, seconds: float) -> None:
        self._ask, self._seconds, self._lock = ask, seconds, threading.Lock()
        self._at, self._found = 0.0, None

    def get(self, now: bool = False) -> Any:
        with self._lock:
            if now or time.monotonic() - self._at > self._seconds or not self._at:
                self._found, self._at = self._ask(), time.monotonic()
            return self._found


def _bot(jobs: Jobs, which: str) -> dict[str, Any] | None:
    model = jobs.bot(which)
    try:
        found = bot_status(which, model) if model else None
        return found and found | {"model": model}
    except Refused as error:
        return {"error": str(error)}


def _curve(server: _Server, var: Path, which: str, days: int) -> dict[str, Any] | None:
    now = server.bots[which].get()
    if not now or "account" not in now:
        return None
    folder = var / "perps" if which == "perps" else var / "bot" / now["model"]
    path, worth = folder / "core.sqlite", float(now["account"]["equity_usd"])
    try:
        found = curve(path, days, time.time(), worth)
        held = [p["instrument_id"].split("-")[0] for p in now["account"]["positions"]]
        cost = server.perps.get() if which == "perps" else prices()
        more = {"orders": orders(path), "prices": cost, "weeks": server.weeks.get(held)}
        return {"model": now["model"], "days": days} | found | more
    except sqlite3.Error as error:
        raise Refused(f"the account of the bot could not be read: {error}") from error


def _days() -> dict[str, str] | None:
    """The days that a backtest can choose from."""
    lab = tomllib.loads((ROOT / "lab.toml").read_text(encoding="utf-8"))
    folder, venue = ROOT / lab["data"], lab["venue"]
    try:
        spans = [span(folder, v) for v in (venue, lab["learn_from"]) if v]
    except (OSError, ValueError, KeyError, PolarsError):
        return None  # no prices yet
    # Without another exchange, the first days are for learning.
    before = timedelta(days=0 if lab["learn_from"] else lab["train_days"])
    first, last = spans[0][0] + before, min(s[1] for s in spans)
    return {"first": first.isoformat(), "last": last.isoformat()}


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, var: Path, host: str, owner: str) -> None:
        self.jobs = Jobs(var / "phone")
        self.tests = Backtests(var / "reports", var / "live")
        self.hosts = {host.lower(), host.lower().partition(".")[0]} - {""}
        self.owner = owner.lower()
        # Read once: the browser would refuse a page that changed after its policy was made.
        self.files = {k: (kind, (HERE / name).read_bytes()) for k, (name, kind) in _FILES.items()}
        # A logo keeps its name in the address, and only these names exist.
        logos = {f"/coins/{p.name}": p.read_bytes() for p in (HERE / "coins").glob("*.svg")}
        self.files |= {address: ("image/svg+xml", logo) for address, logo in logos.items()}
        self.coins = sorted(address[7:-4] for address in logos)
        self.policy = _policy(self.files["/"][1].decode())
        self.bots = {b: _Kept(partial(self._bot, b), 10) for b in BOTS}
        self.days = _Kept(_days, 60)
        self.weeks, self.perps = Weeks(), _Kept(perps.prices, 10)
        self.curves = {
            (b, str(d)): _Kept(partial(_curve, self, var, b, d), 10) for b in BOTS for d in PERIODS
        }
        book = var / "perp-forecast" / "book.jsonl"
        self.forecasts = _Kept(lambda: perps.forecasts(book, self.perps.get()), 10)
        self.lock = threading.Lock()  # two taps at once must not start two jobs
        super().__init__(("127.0.0.1", port), _Handler)

    def _bot(self, which: str) -> dict[str, Any] | None:
        return _bot(self.jobs, which)


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    timeout = 15

    def _allowed(self) -> bool:
        host = (self.headers.get("Host") or "").lower().rpartition(":")
        name = host[0] if host[1] and host[2].isdigit() else "".join(host)
        if "X-Forwarded-For" not in self.headers and "Tailscale-User-Login" not in self.headers:
            return name in LOCAL
        user = (self.headers.get("Tailscale-User-Login") or "").lower()
        return bool(self.server.owner) and name in self.server.hosts and user == self.server.owner

    def do_GET(self) -> None:
        if not self._allowed():
            return self._answer(403, {"error": "this app is not for you"})
        url = urlsplit(self.path)
        asked = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path in self.server.files:
            stays = url.path.startswith(("/coins/", "/font"))  # these do not change
            return self._send(200, *self.server.files[url.path], kept=stays)
        try:
            if url.path == "/api/state":
                return self._answer(200, self._state())
            if url.path == "/api/test":
                found = self.server.tests.one(asked.get("test", ""), asked.get("model", ""))
                if found is None:
                    raise Refused("there is no such test")
                return self._answer(200, found)
            if url.path == "/api/bot":
                kept = self.server.curves.get((asked.get("which", "bot"), asked.get("days", "0")))
                if kept is None:
                    raise Refused("there is no such period")
                return self._answer(200, {"curve": kept.get()})
            if url.path == "/api/perps":
                return self._answer(200, {"forecasts": self.server.forecasts.get()})
            if url.path == "/api/log":
                return self._answer(200, {"text": self.server.jobs.log(asked.get("id", ""))})
        except Refused as error:
            return self._answer(400, {"error": str(error)})
        self._answer(404, {"error": "not found"})

    def _state(self) -> dict[str, Any]:
        found = self.server.jobs.every()
        jobs = [{k: v for k, v in j.items() if k != "command"} for j in found]
        return {
            "now": time.time(),
            "tests": [t for t in self.server.tests.every() if t["real"]],
            "jobs": jobs,
            **{b: kept.get() for b, kept in self.server.bots.items()},
            "models": list(available()),
            "days": self.server.days.get(),
            "coins": self.server.coins,
        }

    def do_POST(self) -> None:
        # Read it first: a connection that closes with something unread can lose the answer.
        try:
            size = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(size) if 0 < size <= _MOST else b""
        except ValueError:
            body = b""
        if not self._allowed() or self.headers.get("X-Phone") != "1":
            return self._answer(403, {"error": "this app is not for you"})
        try:
            asked = json.loads(body)
        except ValueError:
            asked = None
        if not isinstance(asked, dict):
            return self._answer(400, {"error": "that was not understood"})
        try:
            with self.server.lock:
                text = self._press(asked)
        except Refused as error:
            return self._answer(400, {"error": str(error)})
        self._answer(200, {"text": text})

    def _press(self, asked: dict[str, Any]) -> str:
        jobs, name = self.server.jobs, str(asked.get("name", ""))
        if self.path == "/api/start":
            return f"{jobs.start(name, asked)['title']} has started"
        if self.path == "/api/stop":
            jobs.stop(str(asked.get("id", "")))
            return "Stopping"
        if self.path == "/api/order":
            which = str(asked.get("which", "bot"))
            if which not in BOTS:
                raise Refused("there is no such bot")
            text = order(name, which, jobs.bot(which))
            self.server.bots[which].get(now=True)
            return text or "Done"
        raise Refused("not found")

    def _answer(self, status: int, body: dict[str, Any]) -> None:
        self._send(status, _JSON, json.dumps(body).encode())

    def _send(self, status: int, kind: str, body: bytes, kept: bool = False) -> None:
        self.close_connection = True
        self.send_response(status)
        for name, value in {
            "Content-Type": kind,
            "Content-Length": str(len(body)),
            "Cache-Control": "private, max-age=604800" if kept else "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": self.server.policy,
        }.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        """The parent class would write a line for every look at the page."""


def create_server(port: int, var: Path, host: str = "", owner: str = "") -> _Server:
    return _Server(port, var, host, owner)
