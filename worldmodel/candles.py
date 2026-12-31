"""Candles of one second: reading a month of them, and cutting out views. README.md has the format.

A view is what the encoder sees: 896 seconds as 448 steps of 8 numbers, each group of them made
comparable by itself, so a view says nothing about how expensive or how busy a coin is."""

from __future__ import annotations

import calendar
import math
from collections.abc import Sequence
from datetime import date

import numpy as np
import polars as pl
import torch
from numpy.typing import NDArray
from torch import Tensor

from . import market

SECONDS = 896  # that a view shows; the first 4 of the 15 minutes are left out
STEPS = 448
CLOSE, AVERAGE, HIGH, LOW, BOUGHT, SOLD, VOLUME, TRADES = range(8)
COLUMNS = 8
_GROUPS = (  # and whether the log of it is taken
    ([CLOSE, AVERAGE, HIGH, LOW], False),
    ([BOUGHT, SOLD], True),
    ([VOLUME], True),
    ([TRADES], True),
)
_FLOOR = 1e-5  # the paper's: made for shares of about $50, see _PRICE
_PRICE = 50.0
_MISSING = 600  # seconds without a candle that a whole day may have
_MOST = 6  # seconds in one step of a view whose time is bent

type Array = NDArray[np.float32]


def days_in(month: str) -> int:
    return calendar.monthrange(int(month[:4]), int(month[5:]))[1]


def month(coin: str, name: str) -> tuple[Array, NDArray[np.bool_], NDArray[np.float64]]:
    """(days, 8, 86400), the days that are whole, and the log of the scale of each day.

    A second without a trade has the last close and no volume. Prices are scaled so that a day
    begins near $50, and volumes the other way round, so dollars stay dollars."""
    rows = pl.read_parquet(market.DATA / "candles" / coin / f"{name}.parquet")
    days = days_in(name)
    total = days * 86400
    second = rows["k"].to_numpy()
    inside = (second >= 0) & (second < total)
    have = np.zeros(total, dtype=np.bool_)
    have[second[inside]] = True
    newest = np.maximum.accumulate(np.where(have, np.arange(total), -1))
    row = np.zeros(total, dtype=np.int64)
    row[second[inside]] = np.flatnonzero(inside)
    source = row[newest.clip(0)]

    def column(name: str) -> NDArray[np.float32]:
        return np.array(rows[name].to_numpy()[source])

    volume, dollars, bought, close = (column(c) for c in "vqbc")
    none = ~have | (volume <= 0)
    volume[none] = 0
    bought[none] = 0
    high, low = np.where(none, close, column("h")), np.where(none, close, column("l"))
    average = np.where(none, close, dollars / np.where(none, 1, volume))
    average = np.clip(average, low, high)
    sold, trades = np.maximum(volume - bought, 0), np.where(none, 0, column("n"))
    columns = [close, average, high, low, np.minimum(bought, volume), sold, volume, trades]
    found = np.stack(columns).astype(np.float32).reshape(COLUMNS, days, 86400).transpose(1, 0, 2)
    scale = _PRICE / found[:, CLOSE, :1]
    found[:, :4] *= scale[:, None]
    found[:, 4:7] /= scale[:, None]
    whole = (have.reshape(days, -1).sum(1) >= 86400 - _MISSING) & (
        newest.reshape(days, -1)[:, 0] >= 0
    )
    at = np.searchsorted(second, np.arange(days) * 86400, side="right") - 1
    first = rows["c"].to_numpy().astype(np.float64)[at.clip(0)]
    return found, whole, np.log(first / _PRICE)


def views(windows: Tensor, bounds: Tensor) -> Tensor:
    """windows (many, 8, seconds) and the first second of each step (many, steps + 1), which may be
    bent -> (many, 8, steps). The first close is taken off before anything is added up, so that
    single precision is enough."""
    many, _, seconds = windows.shape
    steps = bounds.shape[1] - 1
    at = bounds[:, :-1, None] + torch.arange(_MOST, device=windows.device)
    outside = at >= bounds[:, 1:, None]
    at = at.clamp(max=seconds - 1).reshape(many, -1)
    first = windows[:, CLOSE, :1]

    def of(column: int) -> Tensor:
        return windows[:, column].gather(1, at).view(many, steps, _MOST)

    found = torch.empty(many, COLUMNS, steps, device=windows.device)
    found[:, CLOSE] = windows[:, CLOSE].gather(1, bounds[:, 1:] - 1) - first
    found[:, HIGH] = of(HIGH).masked_fill(outside, -math.inf).amax(-1) - first
    found[:, LOW] = of(LOW).masked_fill(outside, math.inf).amin(-1) - first
    volume = of(VOLUME).masked_fill(outside, 0)
    total = volume.sum(-1)
    found[:, VOLUME] = total
    for column in (BOUGHT, SOLD, TRADES):
        found[:, column] = of(column).masked_fill(outside, 0).sum(-1)
    average = ((of(AVERAGE) - first[..., None]) * volume).sum(-1) / total.clamp(min=1e-30)
    found[:, AVERAGE] = torch.where(total > 0, average, found[:, CLOSE])
    for columns, log in _GROUPS:
        x = found[:, columns].log1p() if log else found[:, columns]
        size = (x.var((1, 2), correction=0, keepdim=True) + _FLOOR).sqrt()
        found[:, columns] = (x - x.mean((1, 2), keepdim=True)) / size
    return found.nan_to_num(0).half()


def months_with_candles(coins_and_months: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    folder = market.DATA / "candles"
    return [(c, m) for c, m in coins_and_months if (folder / c / f"{m}.parquet").exists()]


def date_of(name: str, day: int) -> date:
    return date(int(name[:4]), int(name[5:]), day + 1)
