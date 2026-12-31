"""The world model: a transformer that predicts the next view of a coin from today's views and the
two days before. It is trained without returns, costs or positions."""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import market
from .market import DEVICE, WINDOWS, Table
from .saved import fingerprint
from .views import CUTS, SIZE, Views, on_disk

LEARN_STEPS = 2000
_DAY = 96  # places of a day; the last one stays empty here
_BACK = 2  # days before today
_WIDTH, _LAYERS, _HEADS, _OUT = 384, 6, 6, 2048
_BATCH, _RATE, _DECAY = 256, 5e-4, 0.05


class World(nn.Module):
    """The sequence: two earlier days with a mark after each, then today."""

    def __init__(self, size: int = SIZE) -> None:
        super().__init__()
        self.inp = nn.Linear(size, _WIDTH)
        self.miss = nn.Parameter(torch.zeros(_WIDTH))  # in the place of a view that is not there
        self.sep = nn.Parameter(torch.randn(_WIDTH) * 0.02)
        self.pos = nn.Parameter(torch.randn((_DAY + 1) * _BACK + _DAY, _WIDTH) * 0.02)
        layer = nn.TransformerEncoderLayer(
            _WIDTH, _HEADS, 4 * _WIDTH, 0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.tr = nn.TransformerEncoder(layer, _LAYERS, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(_WIDTH)
        self.out = nn.Sequential(
            nn.Linear(_WIDTH, _OUT), nn.BatchNorm1d(_OUT), nn.GELU(), nn.Linear(_OUT, size)
        )

    def forward(self, today: Tensor, before: Tensor, gone: Tensor) -> Tensor:
        """today (many, windows, 64) so far; before (many, 2, 96, 64), the oldest day first; gone
        (many, 2, 96): there is no view -> the forecast of the view after each one of today."""
        many, windows, _ = today.shape
        old = torch.where(gone[..., None], self.miss, self.inp(before))
        mark = self.sep.to(old.dtype).expand(many, _BACK, 1, -1)
        x = torch.cat([torch.cat([old, mark], 2).flatten(1, 2), self.inp(today)], 1)
        places = x.shape[1]
        x = x + self.pos[:places]
        later = torch.triu(torch.full((places, places), -math.inf, device=x.device), 1)
        x = self.norm(self.tr(x, mask=later, is_causal=True)[:, -windows:])
        found: Tensor = self.out(x.flatten(0, 1)).view(many, windows, -1)
        return found


class Sequences:
    """The days of every coin with the two days before them, also if its place changed."""

    def __init__(self, seen: Tensor, there: Tensor, coins: Table) -> None:
        """seen (cut, day, place, window, 64) may stay on the disk; only what is asked for goes to
        the card."""
        self.seen, self.there = seen, there.to(DEVICE)
        before = np.full((len(there), coins.places), -1)
        for day in range(1, len(there)):
            place = {coin: n for n, coin in enumerate(coins.coin[day - 1])}
            before[day] = [place.get(coin, -1) for coin in coins.coin[day]]
        self.place_before = torch.from_numpy(before).to(DEVICE)

    def _at(self, cut: Tensor, day: Tensor, place: Tensor) -> Tensor:
        where = self.seen.device
        found = self.seen[cut.to(where), day.to(where), place.to(where)]
        return found.to(DEVICE).float()

    def get(self, cut: Tensor, day: Tensor, place: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """today, before and gone, as World reads them."""
        before, gone = [], []
        known = torch.ones_like(day, dtype=torch.bool)
        at, old = day, place
        for _ in range(_BACK):
            old = self.place_before[at, old]
            known = known & (old >= 0) & (at > 0)
            old, at = old.clamp(min=0), (at - 1).clamp(min=0)
            here = known & self.there[at, old]
            before.append(F.pad(self._at(cut, at, old), (0, 0, 0, _DAY - WINDOWS)))
            none = ~here[:, None].expand(-1, WINDOWS)
            gone.append(F.pad(none, (0, _DAY - WINDOWS), value=True))
        today = self._at(cut, day, place)
        return today, torch.stack(before[::-1], 1), torch.stack(gone[::-1], 1)


def learn(
    days: Sequences, end: int, steps: int = LEARN_STEPS, seed: int = 0, check: range | None = None
) -> World:
    """Learns from every day before `end`, on the mistake in the next view."""
    torch.manual_seed(seed)
    luck = torch.Generator(DEVICE).manual_seed(seed)
    world = World(days.seen.shape[-1]).to(DEVICE)
    fast: Any = torch.compile(world) if DEVICE.type == "cuda" else world
    adam = torch.optim.AdamW(
        world.parameters(), lr=_RATE, weight_decay=_DECAY, fused=DEVICE.type == "cuda"
    )
    warm = min(2000, max(steps // 5, 1))
    rate = torch.optim.lr_scheduler.LambdaLR(
        adam, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))
    )
    known = days.there[:end].nonzero()
    for step in range(1, steps + 1):
        pick = known[torch.randint(len(known), (_BATCH,), device=DEVICE, generator=luck)]
        cut = torch.randint(len(days.seen), (_BATCH,), device=DEVICE, generator=luck)
        today, before, gone = days.get(cut, pick[:, 0], pick[:, 1])
        with torch.autocast(DEVICE.type, torch.bfloat16):
            found = fast(today[:, :-1], before, gone)
        loss = (found.float() - today[:, 1:]).square().mean()
        adam.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(world.parameters(), 1.0)
        adam.step()
        rate.step()
        if check and step % max(1, steps // 5) == 0:
            ours, same = foreseen(world, days, check)
            print(f"step {step}: forecasts {ours:.1%} of the next view", flush=True)
            print(f"  saying the same again: {same:.1%}", flush=True)
    return world


@torch.no_grad()
def tell(world: World, days: Sequences, cut: int, which: Sequence[int], found: Tensor) -> None:
    """Fills found (day, place, window, 64) with the forecast of each view from those before it.
    The first view of a day has none (nan), and so has a day that is not there."""
    world.eval()
    found[:] = torch.nan
    number = torch.as_tensor(which, device=DEVICE)
    rows = days.there[number].nonzero()
    for at in range(0, len(rows), 512):
        day, place = rows[at : at + 512].T
        today, before, gone = days.get(torch.full_like(day, cut), number[day], place)
        with torch.autocast(DEVICE.type, torch.bfloat16):
            told = world(today[:, :-1], before, gone)
        found[day.cpu(), place.cpu(), 1:] = told.half().cpu()
    world.train()


def foreseen(world: World, days: Sequences, span: range) -> tuple[float, float]:
    """The part of the next view that is forecast, from the fourth on, and the same for saying that
    it will be like the last one."""
    which = list(span)[::6]
    places = days.there.shape[1]
    told = torch.empty(len(which), places, WINDOWS, days.seen.shape[-1], dtype=torch.half)
    tell(world, days, 0, which, told)
    true = days.seen[0, which][:, :, 2:].to(DEVICE).float()
    there = days.there[which]
    now, last = true[:, :, 1:][there], true[:, :, :-1][there]
    all_of_it = (now - now.mean((0, 1))).square().sum()
    ours = (told[:, :, 3:].to(DEVICE).float()[there] - now).square().sum()
    return float(1 - ours / all_of_it), float(1 - (last - now).square().sum() / all_of_it)


def forecasts(name: str, views: Views, coins: Table, end: int, steps: int) -> list[Tensor]:
    """For each cut of the days, the forecasts of a world that learned on the days before `end`.
    Kept on the disk, 2 GB each, until this file or what comes before it changes."""
    folder = market.DATA / "tables"
    made = fingerprint(views.made, sys.modules[__name__], market.KEPT)
    paths = [folder / f"{name}_{made}_forecasts_{end}_{steps}_set{cut}.npy" for cut in range(CUTS)]
    if not all(p.exists() for p in paths):
        print("the world learns, and forecasts every view", flush=True)
        until = market.KEPT
        days = Sequences(views.seen[:, :until], views.there[:until], coins)
        world = learn(days, end, steps, check=range(end, end + 60))
        for cut, path in enumerate(paths):
            part = path.with_suffix(".part")
            found = on_disk(part, (until, coins.places, WINDOWS, SIZE))
            tell(world, days, cut, range(until), found)
            del found
            os.replace(part, path)
    return [on_disk(path) for path in paths]
