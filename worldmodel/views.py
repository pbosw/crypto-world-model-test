"""Every 15 minutes of every coin through the frozen encoder, once for each way to cut the days.

`encode` makes a file for each coin and month, and `tables` puts them together in one table by day
and place, made comparable: the 64 main directions of the 144 numbers, each of the same size and
with nothing in common (whitening). That uses views until June 2022 and no gains."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from . import candles, encoder, market
from .candles import AVERAGE, CLOSE, SECONDS, VOLUME, Array
from .market import DAYS, DEVICE, ENTRY, PLACES, WINDOW, WINDOWS, day_number, late_start
from .saved import fingerprint

CUTS = 2  # ways to cut the days: more did not help enough for the time they take
SIZE = 64  # numbers of a view that are kept
WHITEN_UNTIL = "2022-07-01"
_FILL = 60  # seconds over which a trade is spread


@torch.no_grad()
def encode_month(
    net: encoder.Encoder, rows: Array, whole: NDArray[np.bool_], scale: NDArray[np.float64],
    month: str, cut: int,
) -> tuple[Tensor, Tensor, Tensor]:  # fmt: skip
    """All by day and window, but not all from the same side of the decision that begins a window:

    the view (144 numbers) is of the 15 minutes AFTER it, so a decision may only use the view of the
    window before (head.LastView). The price is what a trade gets at that decision, before the
    view: the log of the average of the minute from second 10 on. The swing is of the 15 minutes
    before it."""
    days = len(rows)
    seen = torch.zeros(days, WINDOWS, encoder.SIZE)
    price = torch.full((days, WINDOWS), torch.nan, dtype=torch.float64)
    swing = torch.full((days, WINDOWS), torch.nan)
    all_days = torch.from_numpy(rows).to(DEVICE)
    seconds = torch.arange(SECONDS, device=DEVICE)
    for day in np.flatnonzero(whole):
        x = all_days[day]
        late = late_start(cut + 1, candles.date_of(month, int(day)))
        begin = late + WINDOW * torch.arange(WINDOWS, device=DEVICE)
        windows = x[:, (begin + WINDOW - SECONDS)[:, None] + seconds].transpose(0, 1)
        seen[day] = net(candles.views(windows, encoder.straight(WINDOWS)).float()).cpu()
        minute = begin[:, None] + ENTRY + torch.arange(_FILL, device=DEVICE)
        minute = minute.clamp(max=86399)
        volume = x[VOLUME][minute].double()
        average = (x[AVERAGE][minute].double() * volume).sum(1) / volume.sum(1)
        last = x[CLOSE][(begin + ENTRY).clamp(max=86399)].double()
        price[day] = (torch.where(volume.sum(1) > 0, average, last).log() + scale[day]).cpu()
        minutes = begin[:, None] + torch.arange(-WINDOW - 1, 0, 60, device=DEVICE)
        moves = x[CLOSE][minutes.clamp(min=0)].double().log().diff(dim=-1).square().mean(-1)
        known = (minutes >= 0).all(1)
        swing[day] = torch.where(known, (moves * 15).sqrt(), torch.nan).float().cpu()
    return seen.half(), price, swing


def _folder(name: str) -> Path:
    how = (encode_month, late_start, WINDOW, WINDOWS, ENTRY, CUTS, _FILL)
    made = fingerprint(encoder.made_by(name), candles, *how)
    return market.DATA / "views" / f"{name}_{made}"


def encode(name: str) -> None:
    """The views of every coin and month that has candles. Skips what is there."""
    net, folder = encoder.load(name), _folder(name)
    folder.mkdir(parents=True, exist_ok=True)
    left = [
        (coin, month)
        for coin, month in candles.months_with_candles(market.coin_months())
        if not (folder / f"{coin}_{month}.pt").exists()
    ]
    with ThreadPoolExecutor(3) as pool:
        for at in range(0, len(left), 6):  # a month takes 0.8 GB of memory
            some = left[at : at + 6]
            read = pool.map(lambda x: candles.month(*x), some)
            for (coin, month), (rows, whole, scale) in zip(some, read, strict=True):
                cuts = [encode_month(net, rows, whole, scale, month, n) for n in range(CUTS)]
                seen, price, swing = (torch.stack(x) for x in zip(*cuts, strict=True))
                kept = {"h": seen, "px": price[..., None], "vol": swing}
                part = folder / "part"
                torch.save(kept | {"ok": torch.from_numpy(whole)}, part)
                part.replace(folder / f"{coin}_{month}.pt")
            print(f"{min(at + 6, len(left))} of {len(left)}", flush=True)


def on_disk(path: Path, shape: tuple[int, ...] | None = None) -> Tensor:
    """A table that is too large for the memory. With a shape, a new one to fill."""
    if shape is None:
        return torch.from_numpy(np.load(path, mmap_mode="c"))
    new = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)
    return torch.from_numpy(new)


@dataclass(frozen=True)
class Views:
    """there: day x place. The others: cut x day x place x window, and seen x 64.
    made: a fingerprint of what they came from."""

    seen: Tensor
    there: Tensor
    price: Tensor
    swing: Tensor
    made: str


def tables(name: str, coins: market.Table) -> Views:
    source, folder = _folder(name), market.DATA / "tables"
    months = sorted(path.name for path in source.glob("*.pt"))
    if not months:
        raise SystemExit(
            f"There are no views of {name} from the code as it is now. This makes them, in about "
            f"3 hours: uv run python -m worldmodel views {name}"
        )
    how = (_make_tables, SIZE, WHITEN_UNTIL, DAYS, PLACES, market.FIRST_DAY, coins.names.tolist())
    made = fingerprint(source.name, months, *how)
    seen_path, price_path = folder / f"{name}_{made}_views.npy", folder / f"{name}_{made}_prices.pt"
    if not price_path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        print(f"puts the views of {name} in one table", flush=True)
        _make_tables(source, coins, seen_path, price_path)
    kept = torch.load(price_path)
    return Views(on_disk(seen_path), kept["there"], kept["px"][..., 0], kept["vol"], made)


def _make_tables(source: Path, coins: market.Table, seen_path: Path, price_path: Path) -> None:
    months = []
    for path in sorted(source.glob("*.pt")):
        coin, month = path.stem.split("_")
        first = day_number(f"{month}-01")
        months.append((first, int(np.flatnonzero(coins.names[first] == coin)[0]), path))
    count, size = 0, encoder.SIZE
    total = torch.zeros(size, dtype=torch.float64, device=DEVICE)
    square = torch.zeros(size, size, dtype=torch.float64, device=DEVICE)
    for first, _, path in months:
        if first < day_number(WHITEN_UNTIL):
            kept = torch.load(path)
            x = kept["h"][0][kept["ok"]].flatten(0, 1).to(DEVICE).double()
            count += len(x)
            total += x.sum(0)
            square += x.T @ x
    middle = total / count
    sizes, turn = torch.linalg.eigh(square / count - middle[:, None] @ middle[None])
    whiten = turn.flip(1)[:, :SIZE] / sizes.flip(0)[:SIZE].sqrt()

    shape = (CUTS, DAYS, PLACES, WINDOWS)
    part = seen_path.with_suffix(".part")
    seen = on_disk(part, (*shape, SIZE))
    there = torch.zeros(DAYS, PLACES, dtype=torch.bool)
    price = torch.full((*shape, 1), torch.nan, dtype=torch.float64)
    swing = torch.full(shape, torch.nan)
    for first, place, path in months:
        kept = torch.load(path)
        whole = kept["ok"]
        days = slice(first, first + len(whole))
        x = ((kept["h"][:CUTS].to(DEVICE).double() - middle) @ whiten).half().cpu()
        seen[:, days, place] = x * whole[None, :, None, None]
        there[days, place] = whole
        price[:, days, place] = kept["px"][:CUTS, ..., :1]
        swing[:, days, place] = kept["vol"][:CUTS]
    del seen
    os.replace(part, seen_path)
    torch.save({"there": there, "px": price, "vol": swing}, price_path)
