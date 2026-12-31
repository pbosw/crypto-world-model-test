"""uv run python -m worldmodel: the steps of the 44-coin world model, in order."""

from __future__ import annotations

import argparse

from . import encoder, score, views


def parser() -> argparse.ArgumentParser:
    found = argparse.ArgumentParser("worldmodel", description=__doc__)
    commands = found.add_subparsers(dest="command", required=True)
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
    if args.command == "encoder":
        encoder.learn(args.name, "2021-01", "2022-06", "2022-07", seed=args.seed)
    elif args.command == "views":
        views.encode(args.name)
    else:
        for half in [args.half] if args.half else score.HALVES:
            score.score(score.HALVES[half], args.encoder, args.starts)


if __name__ == "__main__":
    main()
