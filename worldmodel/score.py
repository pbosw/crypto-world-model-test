"""Trains the best version and scores it on 2022.

The forecaster, ridge and head only use data from before the period that is scored. The first
half of 2022 is not a clean test: encoder B1 and the whitening used data up to June 2022, without
returns.

All settings were chosen on 2022, so both scores are too optimistic. An earlier version was
tested on January to September 2023 and failed. October to December 2023 is reserved for a final
test."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from . import forecaster, head, market, views
from .market import WINDOWS, Market, day_number

ENCODER = "B1"  # learned from the traded coins of January 2021 to June 2022
STARTS = 8  # random starts of the head, whose average position counts
HEAD_SINCE = "2021-01-01"  # the ridge and the head: 2019 and 2020 made them worse
AHEAD = 16  # windows that the ridge looks ahead: 4 hours


@dataclass(frozen=True)
class Half:
    learn_until: str
    score_until: str


HALVES = {"first": Half("2022-01-01", "2022-07-01"), "second": Half("2022-07-01", "2023-01-01")}


@dataclass(frozen=True)
class Learned:
    positions: Tensor  # coin x time: the average of the starts
    each: list[Tensor]
    market: Market


def _json(name: str) -> dict[str, list[tuple[float, float]]]:
    found: dict[str, list[tuple[float, float]]] = json.loads((market.DATA / name).read_text())
    return found


def learn(encoder: str, end: int, starts: Sequence[int]) -> Learned:
    """The world learns from all days and coins before `end`, the ridge and the head from the 44
    traded coins since 2021."""
    coins, first = market.table(), day_number(HEAD_SINCE)
    seen = views.tables(encoder, coins)
    until = market.KEPT
    payments = _json("funding.json")
    spreads: dict[str, float] = json.loads((market.HERE / "spreads.json").read_text())
    told = forecaster.forecasts(encoder, seen, coins, end, forecaster.LEARN_STEPS)
    cuts: list[head.Known] = []
    for cut, forecast in enumerate(told):
        price, swing = seen.price[cut, :until], seen.swing[cut, :until]
        here = Market(coins, price, swing, payments, spreads, cut)
        here.on &= here.traded
        last = head.LastView(seen.seen[cut, :until], seen.there[:until])
        x = head.Inputs(head.Beside(forecast, last), here, first, end)
        if cuts:  # one scale for all
            x.middle, x.scale = cuts[0].x.middle, cuts[0].x.scale
        cuts.append(head.Known(x, here, first, end))
    here = cuts[0].market
    gain = coins.by_place(here.ahead(AHEAD))
    line = head.ridge(cuts[0].x, gain, first, end - math.ceil(AHEAD / WINDOWS))
    total, each = torch.zeros_like(here.gain), []
    for seed in starts:
        held = head.positions(head.learn(cuts, line, first, end, seed), cuts[0])
        size = held[:, (first + 1) * WINDOWS : end * WINDOWS].abs().sum(0).mean()
        total += held / size / len(starts)
        each.append(held)
        print(f"start {seed} has learned", flush=True)
    return Learned(total, each, here)


def score(half: Half, encoder: str = ENCODER, starts: int = STARTS) -> Learned:
    first, end = day_number(half.learn_until), day_number(half.score_until)
    found = learn(encoder, first, range(starts))
    brought = market.earned(found.positions, found.market, first, end)
    print(f"{half.learn_until} until {half.score_until}, Sharpe ratio after spread and funding:")
    print(f"  before all costs {market.sharpe(brought['gross']):.2f}")
    for fee in market.FEES:
        print(f"  with a fee of 0.{fee:02d}% a side {market.sharpe(brought[f'fee{fee}']):.2f}")
    one = [
        market.sharpe(market.earned(held, found.market, first, end)["fee2"]) for held in found.each
    ]
    print("  each start with 0.02%: " + " ".join(f"{x:.2f}" for x in one), flush=True)
    return found
