"""uv run python -m worldmodel: the steps of the 44-coin world model, in order."""

from __future__ import annotations

import argparse
import json

import httpx

from . import candles, encoder, market, score, views


def download() -> None:
    """Skips what is there."""
    paid: dict[str, list[tuple[int, float]]] = {}
    with httpx.Client(timeout=120) as web:
        for coin, month in market.coin_months():
            if not candles.download_month(web, coin, month):
                print(f"no candles of {coin} in {month}", flush=True)
        for coin, month in market.coin_months():
            paid.setdefault(coin, []).extend(candles.download_funding(web, coin, month))
    (market.DATA / "funding.json").write_text(json.dumps({c: sorted(p) for c, p in paid.items()}))


def parser() -> argparse.ArgumentParser:
    found = argparse.ArgumentParser("worldmodel", description=__doc__)
    commands = found.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="100 GB of candles and the funding, from Binance")
    teach = commands.add_parser("encoder", help="teach an encoder: 2.5 hours")
    teach.add_argument("name")
    teach.add_argument("--seed", type=int, default=0, help="another random start")
    see = commands.add_parser("views", help="every 15 minutes through an encoder")
    see.add_argument("name")
    test = commands.add_parser("score", help="teach the rest and score it on 2022")
    test.add_argument("--half", choices=score.HALVES, help="only this half of the year")
    test.add_argument("--encoder", default=score.ENCODER)
    test.add_argument("--starts", type=int, default=score.STARTS)
    return found


def main() -> None:
    args = parser().parse_args()
    if args.command == "download":
        download()
    elif args.command == "encoder":
        encoder.learn(args.name, "2021-01", "2022-06", "2022-07", seed=args.seed)
    elif args.command == "views":
        views.encode(args.name)
    else:
        for half in [args.half] if args.half else score.HALVES:
            score.score(score.HALVES[half], args.encoder, args.starts)


if __name__ == "__main__":
    main()
