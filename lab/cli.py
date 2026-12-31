"""lab: test trading models. Random prices, unless you say --real."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from . import bench, perp_book, perps, tried
from .crew import Crew, room
from .plug import Model, about, available, load
from .today import today

_IN_APP = {"TITLES": r'\b{}: "', "ABOUT": r'\b{}: "', "MENU": '"{}"'}  # how the page writes a model


def run(args: argparse.Namespace) -> int:
    if args.real is not None:
        bench.on_real_prices(args.models, args.real, args.first, args.last, args.at_once)
    elif args.first is not None or args.last is not None:
        raise ValueError("--from and --to are for real prices: add --real")
    else:
        bench.on_random_prices(args.models, args.seed, args.at_once)
    return 0


def check(args: argparse.Namespace) -> int:
    bad = 0
    with Crew(args.at_once) as crew:
        for text in args.models or available():
            try:
                problems, name = bench.problems_of(text, crew), bench.label(text)
            except ValueError as error:
                problems, name = [str(error)], text
            else:
                if missing := not_in_app(text.partition(":")[0]):
                    problems.append(f"add it to {' and '.join(missing)} in phone/page.html")
            bad += bool(problems)
            print(f"{name}: {'; '.join(problems) or 'good'}")
    return 1 if bad else 0


def log(_: argparse.Namespace) -> int:
    config = bench.config()
    attempts = bench.attempts_of(config)
    ends = {e["number"]: e for e in attempts.lines() if "score" in e}
    for e in (e for e in attempts.lines() if "why" in e):
        end = ends.get(e["number"])
        what = "stopped"
        if end is not None:
            s = end["score"]
            what = f"$1,000 became ${s['became']:,.0f}, worst fall {s['fall']:.0%}"
            what += f", return for risk {s['sharpe'] * math.sqrt(s['year']):.2f}"
            if "sure" in end:  # older lines do not have it
                what += f", not luck {end['sure']:.1%}"
            if end.get("future"):
                what += ", SAW THE FUTURE"
        what += f", {e['days']}" if "days" in e else ""
        print(f"{e['number']:>4}  {e['time'][:10]}  {e['model']}  {what}  {e['why']}")
    print(f"{attempts.total()} attempts, of which {config['earlier_attempts']} before this lab")
    return 0


def not_in_app(name: str) -> list[str]:
    """What phone/page.html does not say about a model yet. The app works without it, but then it
    shows only the name of the file."""
    path = bench.ROOT / "phone" / "page.html"
    if not path.exists():
        return []
    page = path.read_text(encoding="utf-8")
    each = {n: page.split(f"const {n} = ", 1)[1].split(";\n", 1)[0] for n in _IN_APP}
    return [n for n, p in each.items() if len(re.findall(_IN_APP[n].format(name), p)) != 1]


def describe(args: argparse.Namespace) -> int:
    if args.model:
        kind, settings = load(args.model)
        print(about(args.model), "\n")
        print("\n".join(f"  {k} = {v}" for k, v in settings.items()))
        if kind.train is Model.train:
            print("\nIt does not learn from past prices.")
        return 0
    for name in available():
        first = " ".join(about(name).split()).partition(". ")[0].rstrip(".")
        print(f"{name:<18} {first}")
        if missing := not_in_app(name):
            print(f"  TO DO: add {name} to {' and '.join(missing)} in phone/page.html")
    return 0


def decide(args: argparse.Namespace) -> int:
    """For the paper bot: reads what it holds, and answers what the model wants to hold."""
    config, asked = bench.config() | {"data": str(args.data)}, json.loads(sys.stdin.read())
    market = bench.market(config)
    day = date.fromisoformat(asked["day"])
    wanted = today(args.model, market.read(), market.rules, asked["held"], day, args.keep)
    print(json.dumps({"day": asked["day"], "wanted": wanted}))
    return 0


def perp_forecast(args: argparse.Namespace) -> int:
    """Writes down what the GRU would hold in perps, or shows what came of it. No orders."""
    book = args.book
    if args.what == "log":
        market = bench.market(bench.config() | {"data": str(args.data)})
        new = perps.forecast(
            market.read(), market.rules, perps.coinbase(), args.keep, perps.now_utc()
        )
        perp_book.write(book, new)
        for account in perp_book.ACCOUNTS:
            held = sorted(new.wanted[account].items(), key=lambda x: -abs(x[1]))
            print(f"{account:5}", ", ".join(f"{n} {s:+.1%}" for n, s in held) or "nothing")
    print(perp_book.shown(perp_book.read(book)))
    return 0


def parser() -> argparse.ArgumentParser:
    kept = bench.ROOT / "var" / "perp-forecast"
    parser = argparse.ArgumentParser(prog="lab", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run", help="compare models: lab run trend:days=100 ridge")
    one.add_argument("models", nargs="+", metavar="MODEL[:SETTING=VALUE,...]")
    one.add_argument(
        "--real", metavar="WHY", nargs="?", const="", help="use real prices; put this last"
    )
    one.add_argument("--from", dest="first", type=date.fromisoformat, help="first day, 2022-01-31")
    one.add_argument("--to", dest="last", type=date.fromisoformat, help="last day, 2023-12-31")
    one.add_argument("--seed", type=int, default=1, help="another random market")
    one.set_defaults(go=run)
    two = commands.add_parser("check", help="look for mistakes in models, on random prices")
    two.add_argument("models", nargs="*", metavar="MODEL", help="all of them if you name none")
    two.set_defaults(go=check)
    for each in (one, two):
        each.add_argument("--at-once", type=int, default=room(), help="trainings at the same time")
    bot = commands.add_parser("decide", help="for the paper bot: what a model wants to hold now")
    bot.add_argument("model")
    bot.add_argument("--data", type=Path, required=True, help="the folder with daily prices")
    bot.add_argument("--keep", type=Path, required=True, help="the folder for trained models")
    bot.set_defaults(go=decide)
    perp = commands.add_parser("perps", help="forecasts of the GRU for perps, without orders")
    perp.add_argument("what", choices=["log", "score"], help="write one down, or show the outcome")
    perp.add_argument("--data", type=Path, default=kept / "daily")
    perp.add_argument("--keep", type=Path, default=kept / "models")
    perp.add_argument("--book", type=Path, default=kept / "book.jsonl")
    perp.set_defaults(go=perp_forecast)
    commands.add_parser("log", help="every attempt on real prices").set_defaults(go=log)
    models = commands.add_parser("list", help="the models; with a name, how that one works")
    models.add_argument("model", nargs="?")
    models.set_defaults(go=describe)
    ideas = commands.add_parser("tried", help="ideas and studies that were measured before")
    ideas.add_argument("words", nargs="*", help="only those with all of these words")
    ideas.set_defaults(go=lambda a: print(tried.shown(bench.ROOT / "tried.toml", a.words)) or 0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return int(args.go(args))
    except (ValueError, RuntimeError) as error:
        print(f"lab: {error}", file=sys.stderr)
        return 1
