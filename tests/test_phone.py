"""The phone app: its numbers, what its buttons may do, and who may use it."""

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime, timedelta
from http.client import HTTPConnection
from itertools import pairwise
from pathlib import Path
from typing import Any

import httpx
import pytest

from bot.storage.store import CoreStore
from lab import bench, cli
from lab.account import Rules
from lab.crew import Crew
from lab.data import random_exchanges
from lab.engine import replay
from lab.live import Live
from lab.perp_book import ACCOUNTS, Forecast, Perp, write
from lab.plug import load
from phone import perps
from phone.account import Weeks, curve, orders, prices
from phone.backtests import Backtests
from phone.jobs import ACTIONS, ROOT, Action, Jobs, Refused, order
from phone.server import create_server

HOST, OWNER = "pc.example.ts.net", "me@example.com"


def test_a_button_takes_only_what_is_on_its_list() -> None:
    for bad in ({}, {"model": "x"}, {"model": "--help"}, {"model": ["gru"]}):
        with pytest.raises(Refused):
            ACTIONS["real"].command(bad)
        with pytest.raises(Refused):
            ACTIONS["bot"].command(bad)
    assert ACTIONS["real"].command({"model": "gru_calm"})[-2:] == ["gru_calm", "--real"]
    days = {"model": "gru_calm", "from": "2022-01-01", "to": "2022-12-31"}
    assert ACTIONS["real"].command(days)[-4:] == [
        "gru_calm",
        "--from=2022-01-01",
        "--to=2022-12-31",
        "--real",
    ]
    for bad in ({"from": "--help"}, {"to": 5}, {"to": "2022-01-27"}, {"from": "2023-01-01"}):
        with pytest.raises(Refused):
            ACTIONS["real"].command(days | bad)
    assert ACTIONS["bot"].command({"model": "gru"})[-2:] == ["--model", "gru"]
    assert ACTIONS["perps"].command({"model": "--help"})[-1].endswith("config/perps.toml")
    for name, which, model in (
        ("run", "bot", "gru"),
        ("pause", "bot", None),
        ("run", "perps", "x"),
    ):
        with pytest.raises(Refused):
            order(name, which, model)


def test_jobs_start_once_stop_and_are_remembered(tmp_path: Path) -> None:
    sleep = {"nap": Action("Nap", lambda a: ["-c", f"import time; time.sleep({a['s']})"])}
    jobs = Jobs(tmp_path, sleep)
    first = jobs.start("nap", {"s": 60})
    try:
        with pytest.raises(Refused, match="already"):
            jobs.start("nap", {"s": 60})
        assert Jobs(tmp_path, sleep).every()[0]["running"]  # also after the app restarts
        jobs.start("nap", {"s": 61})
        jobs.start("nap", {"s": 62})
        with pytest.raises(Refused, match="3 are running"):
            jobs.start("nap", {"s": 63})
    finally:
        time.sleep(0.5)
        for job in jobs.every():
            jobs.stop(job["id"])
    until = time.time() + 10
    while any(j["running"] for j in jobs.every()) and time.time() < until:
        time.sleep(0.05)
    assert [j["running"] for j in jobs.every()] == [False] * 3
    with pytest.raises(Refused, match="ended"):
        jobs.stop(first["id"])
    # A number that another process has now is not our job.
    path = tmp_path / f"{first['id']}.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"pid": 1, "code": None}))
    assert not next(j for j in jobs.every() if j["id"] == first["id"])["running"]


def test_the_bot_for_perps_runs_beside_the_bot_for_spot(tmp_path: Path) -> None:
    def sleeps(a: Mapping[str, Any]) -> list[str]:
        return ["-c", f"import time; time.sleep({a.get('s', 60)})"]

    jobs = Jobs(
        tmp_path,
        {
            "bot": Action("Spot", sleeps, group="bot"),
            "perps": Action("Perps", sleeps, group="perps", about="perp-momentum"),
        },
    )
    try:
        jobs.start("perps", {})
        assert (jobs.bot(), jobs.bot("perps")) == (None, "perp-momentum")
        jobs.start("bot", {"model": "gru"})
        assert (jobs.bot(), jobs.bot("perps")) == ("gru", "perp-momentum")
        for name in ("bot", "perps"):  # but only one of each
            with pytest.raises(Refused, match="1 are running"):
                jobs.start(name, {"s": 61})
    finally:
        time.sleep(0.5)
        for job in jobs.every():
            jobs.stop(job["id"])


def test_the_app_starts_without_pytorch() -> None:
    """It always runs, so it must stay small."""
    code = "import sys, phone.server; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=False).returncode == 0


@pytest.fixture
def port(tmp_path: Path) -> Iterator[int]:
    server = create_server(0, tmp_path, HOST, OWNER)
    server.jobs = Jobs(tmp_path, {"hello": Action("Hello", lambda _: ["-c", "print('hi')"])})
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def ask(port: int, headers: dict[str, str], path: str = "/", body: str | None = None) -> int:
    connection = HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request("POST" if body else "GET", path, body, headers)
    return connection.getresponse().status


def test_only_the_owner_is_answered(port: int) -> None:
    mine = {"Host": HOST, "Tailscale-User-Login": OWNER, "X-Forwarded-For": "100.1.1.1"}
    assert ask(port, mine) == 200
    assert ask(port, mine | {"Tailscale-User-Login": "other@example.com"}) == 403
    assert ask(port, {k: v for k, v in mine.items() if k != "Tailscale-User-Login"}) == 403
    assert ask(port, mine | {"Host": "evil.example"}) == 403
    assert ask(port, {}) == 200  # this computer itself
    assert ask(port, {"Host": "evil.example"}) == 403


def test_a_page_of_another_site_cannot_press_a_button(port: int, tmp_path: Path) -> None:
    body = json.dumps({"name": "hello"})
    for _ in range(200):  # the refusal always arrives
        assert ask(port, {}, "/api/start", body) == 403
    assert not list(tmp_path.glob("*.json"))
    assert ask(port, {"X-Phone": "1"}, "/api/start", body) == 200
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert ask(port, {"X-Phone": "1"}, "/api/start", json.dumps({"name": sys.executable})) == 400


def test_every_model_of_every_backtest_is_shown(tmp_path: Path, monkeypatch) -> None:
    """With a report that the lab itself writes, so that the two cannot drift apart."""
    lab = Path(__file__).parents[1] / "lab.toml"
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    (tmp_path / "lab.toml").write_text(lab.read_text())
    cli.main(["run", "trend:days=20", "--at-once", "1"])
    reports = tmp_path / "var" / "reports"
    (reports / "broken.html").write_text("nothing")
    tests = Backtests(reports, tmp_path / "var" / "live")
    assert not list((tmp_path / "var" / "live").iterdir())  # the test has ended
    every = tests.every()
    assert {t["model"]: t["base"] for t in every} == {
        "hold": "hold", "trend": "trend", "trend:days=20": "trend",
    }  # fmt: skip
    asked = next(t for t in every if ":" in t["model"])
    assert not asked["real"] and asked["venue"] == "BINANCEUS, learned from BINANCE"
    found = tests.one(asked["test"], asked["model"])
    assert found and found["became"] == pytest.approx(1000 * found["equity"][-1], rel=1e-4)
    assert len(found["days"]) == len(found["equity"]) == len(found["holding"]["falls"])
    assert len(found["figures"]) == 3 and found["ahead"] == [] and found["sure"] is None
    assert len(found["held"]) == 1 and len(found["coins"]) == 1  # what it held at the end
    assert tests.one("../../lab", "trend") is None and tests.one(asked["test"], "gru") is None


def test_a_running_backtest_shows_its_results_so_far(tmp_path: Path) -> None:
    prices, rules = random_exchanges(1, days=700), Rules(train_days=400, retrain_days=60)
    hold, ridge = load("hold")[0], load("ridge")[0]
    tests, seen = Backtests(tmp_path / "reports", tmp_path / "live"), []
    (tmp_path / "live").mkdir()
    (tmp_path / "live" / "1.json").write_text("{}")  # not of this test, and its process lives
    (tmp_path / "live" / "999999999.json").write_text("{}")  # of a test that was cut off
    with Live(tmp_path / "live", {"real": True, "venue": "here"}, 365) as live, Crew(2) as crew:
        held = replay(prices, hold, rules, watch=live.test("hold", prices, rules))
        live.holding(held)
        assert {p.stem for p in (tmp_path / "live").iterdir()} == {"1", str(os.getpid())}
        watch = live.test("ridge", prices, rules)
        assert tests.every()[0]["model"] == "ridge" and "last" not in tests.every()[0]

        def look(so_far) -> None:
            watch(so_far)
            line = tests.every()[0]
            found = tests.one(line["test"], "ridge")
            seen.append((found, line["done"], line["total"], so_far.normal.equity))

        teach = live.count(crew.teacher("ridge"), 2)
        found = replay(prices, ridge, rules, teach, watch=look)
        watch(found)
        live.check()
        last = tests.one(tests.every()[0]["test"], "ridge")
        assert tests.every()[0]["step"] == "check" and tests.every()[0]["done"] == 5
    assert tests.every() == []
    live._save(done=9)  # a training that ends late
    assert tests.every() == [] and [len(s[3]) for s in seen] == [60, 120, 180, 240]
    # The whole result, and every coin by its name, is there while the check still runs.
    assert last["days"][-1] == prices.day(-1).isoformat() and last["sets"][-1]["days"] == 300
    assert {c for c, *_ in last["coins"]} <= set(prices.names) and last["traded"][-1] > 0
    assert last["traded"][-1] == found.normal.trades and len(last["gains"]) == len(last["sets"])
    assert sum(n for *_, n in last["coins"]) == found.normal.trades
    assert len(last["held"]) == 300 and any(last["held"])
    for row, some in enumerate(last["held"]):
        for name, share, price, _ in some:
            n = prices.names.index(name)
            assert share == pytest.approx(found.normal.diary.shares[row, n], rel=1e-4)
            assert price is None or price == pytest.approx(prices.ours[400 + row, n], rel=1e-4)
    for shown, done, total, equity in seen:
        count = len(equity)
        assert 1 <= done <= total == 5
        assert shown["days"][-1] == prices.day(400 + count - 1).isoformat() == shown["last"]
        assert shown["equity"] == pytest.approx(found.normal.equity[:count].tolist(), rel=1e-5)
        old = held.normal.equity[:count].tolist()
        assert shown["holding"]["equity"] == pytest.approx(old, rel=1e-5)
    # Looking changes nothing.
    alone = replay(prices, ridge, rules)
    assert alone.normal.equity.tobytes() == found.normal.equity.tobytes()


def test_a_mistake_in_the_live_results_does_not_stop_the_test(tmp_path, monkeypatch, capsys):
    prices, rules = random_exchanges(1, days=500), Rules(train_days=400, retrain_days=50)
    monkeypatch.setattr("lab.live.report.numbers", lambda *_: 1 / 0)
    with Live(tmp_path, {"real": True}, 365) as live:
        live.holding(replay(prices, load("hold")[0], rules))
        replay(prices, load("trend")[0], rules, watch=live.test("trend", prices, rules))
    assert "could not be made: ZeroDivisionError" in capsys.readouterr().out


def _saved(path: Path, values: list[tuple[float, str]]) -> None:
    path.parent.mkdir(parents=True)
    CoreStore(path, Path(__file__).parents[1] / "sql").close()  # the tables of the bot itself
    with sqlite3.connect(path) as store:
        rows = [(int(t * 1e9), worth, worth, "{}") for t, worth in values]
        store.executemany("INSERT INTO equity_snapshots VALUES (?,?,?,?)", rows)
    store.close()


def _candles(monkeypatch, asked: list[dict]) -> None:
    def get(url: str, params: dict, timeout: float) -> httpx.Response:
        asked.append(params)
        step = {"1m": 60, "5m": 300, "30m": 1800, "2h": 7200, "1d": 86_400}[params["interval"]]
        first = params["startTime"] // 1000
        assert first % step == 0
        rows = [[1000 * t, "0", "0", "0", str(t)] for t in range(first, NOW, step)][:1000]
        return httpx.Response(200, json=rows, request=httpx.Request("GET", url))

    monkeypatch.setattr("phone.account.httpx.get", get)


NOW = 1_800_000_030


def test_the_curve_of_the_bot_ends_now_and_keeps_its_gaps(tmp_path: Path, monkeypatch) -> None:
    asked: list[dict] = []
    _candles(monkeypatch, asked)
    path = tmp_path / "x" / "core.sqlite"
    begun = NOW - 3600
    times = [t for t in range(begun, NOW, 60) if not begun + 600 <= t < begun + 1200]
    _saved(path, [(t, str(1000 + n)) for n, t in enumerate(times)])
    found = curve(path, 0, NOW, 1234.5)
    points, bitcoin = found["points"], found["bitcoin"]
    assert found["begun"] == begun and asked[0]["interval"] == "1m" and len(asked) == 1
    assert points[0][1] == 1000 and points[-1] == [NOW, 1234.5]
    assert [t for t, _ in points] == sorted({t for t, _ in points})
    assert max(b[0] - a[0] for a, b in pairwise(points)) == 660  # it was off
    assert bitcoin[0][0] == points[0][0] and bitcoin[-1][0] == NOW


def test_the_curve_works_without_bitcoin_and_without_history(tmp_path: Path, monkeypatch) -> None:
    def fails(*_, **__):
        raise httpx.ConnectError("no")

    monkeypatch.setattr("phone.account.httpx.get", fails)
    _saved(tmp_path / "a" / "core.sqlite", [(NOW - 90, "990")])
    found = curve(tmp_path / "a" / "core.sqlite", 0, NOW, 1000.0)
    assert found["bitcoin"] is None and [p[1] for p in found["points"]] == [990, 1000]
    _saved(tmp_path / "b" / "core.sqlite", [])
    assert curve(tmp_path / "b" / "core.sqlite", 7, NOW, 1000.0)["points"] == [[NOW, 1000.0]]


def test_the_page_gets_the_newest_orders_with_what_was_paid(tmp_path: Path) -> None:
    path = tmp_path / "x" / "core.sqlite"
    _saved(path, [])
    assert orders(path) == []
    limit = json.dumps({"limit_price": "48000.5"})
    names = "run", "model", "BTC-USD.SPOT.X"
    rows = [
        (f"{n:036}", *names, side, "STRATEGY", state, "2", filled, paid, None, asked, "", at, at)
        for n, (side, state, filled, paid, asked) in enumerate(
            [("SELL", "FILLED", "2", "47999", limit), ("BUY", "ACKNOWLEDGED", "0", None, limit)]
            + [("BUY", "REJECTED", "0", None, "{}")] * 60
        )
        for at in [(NOW + n) * 10**9]
    ]
    with sqlite3.connect(path) as store:  # it does not look up the run here
        store.executemany(f"INSERT INTO orders VALUES ({','.join('?' * 15)})", rows[:3])
    store.close()
    refused, waits, sold = orders(path)
    assert (refused["price"], waits["price"], sold["price"]) == (None, 48000.5, 47999)
    assert (sold["coin"], sold["side"], sold["filled"], sold["at"]) == ("BTC", "SELL", 2, NOW)
    with sqlite3.connect(path) as store:
        store.executemany(f"INSERT INTO orders VALUES ({','.join('?' * 15)})", rows[3:])
    store.close()
    assert len(orders(path)) == 50 and orders(path)[0]["at"] == NOW + 61


def test_prices_are_in_dollars_and_the_page_works_without_them(monkeypatch) -> None:
    asked: list[dict] = []

    def answers(body: object, status: int = 200) -> None:
        def get(url: str, params: dict | None = None, timeout: float = 0) -> httpx.Response:
            asked.append(params or {})
            return httpx.Response(status, json=body, request=httpx.Request("GET", url))

        monkeypatch.setattr("phone.account.httpx.get", get)

    pairs = {"BTCUSDT": ("48000.5", "-1.5"), "ETHBTC": ("0.03", "1"), "OLDUSDT": ("0.0", "0")}
    answers([{"symbol": k, "lastPrice": v, "priceChangePercent": c} for k, (v, c) in pairs.items()])
    assert prices() == {"BTC": [48000.5, -0.015]}
    for body, status in (({"msg": "busy"}, 429), ({"msg": "?"}, 200), ([{"symbol": "XUSDT"}], 200)):
        answers(body, status)
        assert prices() is None

    weeks = Weeks()
    answers([[0, "1", "3", "1", "2.5", "9"], [1, "2.5", "3", "2", "2.75", "9"]])
    assert weeks.get(["BTC"]) == {"BTC": [2.5, 2.75]} and asked[-1]["symbol"] == "BTCUSDT"
    answers({"msg": "busy"}, 429)
    count = len(asked)
    assert weeks.get(["BTC"]) == {"BTC": [2.5, 2.75]} and len(asked) == count  # it remembers
    assert weeks.get(["ETH"]) == {}  # and leaves out what it did not get


def test_the_page_shows_the_last_forecast_for_perps_and_what_came_of_all(tmp_path: Path) -> None:
    book = tmp_path / "book.jsonl"
    assert perps.forecasts(book, None) is None
    noon = datetime(2026, 12, 29, 12, tzinfo=UTC)
    for n, price in enumerate((100.0, 90.0)):
        made, held = noon + timedelta(days=n), {"BTC": -0.5, "ETH": 0.1, "SOL": 0.6}
        each = {name: Perp(price, 0.0, 0.0) for name in ("BTC", "SOL")} | {"ETH": Perp(5, 0, 0)}
        wanted = {a: held for a in ACCOUNTS} | {"rule": {}}
        write(book, Forecast(made.date() - timedelta(days=1), made, wanted, each))
    found = perps.forecasts(book, {"BTC": [99.0, 0.0], "ETH": [5.0, 0.0]})
    assert found and found["made"] == (noon + timedelta(days=1)).timestamp()
    # The largest first, and the move since that forecast. No price is no move.
    assert found["wanted"]["mix"] == [
        ["SOL", 0.6, None],
        ["BTC", -0.5, pytest.approx(0.1)],
        ["ETH", 0.1, 0.0],
    ]
    assert found["wanted"]["rule"] == []
    assert [v for _, v in found["worth"]["mix"]] == pytest.approx([1000, 990])
    assert [t for t, _ in found["worth"]["rule"]] == [noon.timestamp(), found["made"]]
    assert perps.forecasts(book, None)["wanted"]["mix"][1] == ["BTC", -0.5, None]
    book.write_text(book.read_text() + "{")
    with pytest.raises(Refused, match="could not be read"):
        perps.forecasts(book, None)
