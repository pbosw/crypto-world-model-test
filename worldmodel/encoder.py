"""The encoder: it learns what a view of 15 minutes is about, without being told any gain.

LeJEPA, with the published settings of arXiv 2612.41421: two copies of a view, whose time was bent
in different ways, must give the same numbers, while all numbers together stay round and spread out
(SIGReg), so that it cannot say the same of everything."""

from __future__ import annotations

import json
import math
import queue
import shutil
import threading
import time
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import candles, market
from .candles import COLUMNS, SECONDS, STEPS
from .market import DEVICE
from .saved import fingerprint

SIZE = 144  # numbers that it makes of a view
LEARN_STEPS = 250_000
_LAYERS, _HEADS, _PATCH, _DROP = 8, 3, 16, 0.1
_PROJECTED = (2048, 2048, 128)
_BATCH, _RATE, _DECAY, _ROUND = 512, 5e-4, 0.05, 0.05
_KNOTS, _BEND = 8, 0.75
_COIN_DAYS = 1100  # on the card at the same time


# ---- Bending time ----


def bend(moves: Tensor, seconds: int = SECONDS, steps: int = STEPS) -> Tensor:
    """moves (many, 7): how far each inner knot moves, in parts of the distance between knots ->
    (many, steps + 1): the first second of each step. Every step has at least one second."""
    many, knots = moves.shape[0], moves.shape[1] + 1
    where, wide = moves.device, seconds / knots
    height = torch.linspace(0, seconds, knots + 1, dtype=torch.float64, device=where)
    height = height.repeat(many, 1)
    height[:, 1:-1] += moves.double() * wide
    height = height.cummax(1).values
    even = torch.linspace(0, seconds, steps + 1, dtype=torch.float64, device=where)
    knot = (even / wide).floor().long().clamp(max=knots - 1)
    bent = height[:, knot] + (height[:, knot + 1] - height[:, knot]) * ((even - knot * wide) / wide)
    step = torch.arange(steps + 1, device=where)
    found = torch.minimum(torch.maximum(bent.round().long(), step), seconds - steps + step)
    return (found - step).cummax(1).values + step


def straight(many: int) -> Tensor:
    return (torch.arange(STEPS + 1, device=DEVICE) * (SECONDS // STEPS)).expand(many, -1)


def _bent(many: int, luck: torch.Generator) -> Tensor:
    moves = torch.rand(many, _KNOTS - 1, device=DEVICE, generator=luck, dtype=torch.float64)
    return bend((moves * 2 - 1) * _BEND)


# ---- The network ----


class _Skip(nn.Module):
    """Leaves a whole branch out for some rows."""

    def __init__(self, part: float) -> None:
        super().__init__()
        self.part = part

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.part == 0:
            return x
        stay = torch.rand(len(x), *[1] * (x.dim() - 1), device=x.device) < 1 - self.part
        return x * stay.to(x.dtype) / (1 - self.part)


class _Block(nn.Module):
    def __init__(self, size: int, heads: int, skip: float) -> None:
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(size, eps=1e-12)
        self.qkv = nn.Linear(size, 3 * size)
        self.o = nn.Linear(size, size)
        self.n2 = nn.LayerNorm(size, eps=1e-12)
        self.m1 = nn.Linear(size, 4 * size)
        self.m2 = nn.Linear(4 * size, size)
        self.skip = _Skip(skip)

    def forward(self, x: Tensor) -> Tensor:
        many, places, size = x.shape
        parts = self.qkv(self.n1(x)).view(many, places, 3, self.heads, size // self.heads)
        q, k, v = parts.permute(2, 0, 3, 1, 4)
        seen = F.scaled_dot_product_attention(q, k, v).transpose(1, 2)
        x = x + self.skip(self.o(seen.reshape(many, places, size)))
        found: Tensor = x + self.skip(self.m2(F.gelu(self.m1(self.n2(x)))))
        return found


class Encoder(nn.Module):
    """(many, 8, 448) -> (many, 144). 28 patches of 32 seconds, and one more token without a place
    that is the same for every view (the paper's information token, which is empty here)."""

    pos: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Conv1d(COLUMNS, SIZE, _PATCH, _PATCH)
        skips = [_DROP * n / (_LAYERS - 1) for n in range(_LAYERS)]
        self.blocks = nn.ModuleList(_Block(SIZE, _HEADS, skip) for skip in skips)
        self.norm = nn.LayerNorm(SIZE, eps=1e-12)
        self.head = nn.Linear(SIZE, SIZE)
        place = torch.arange(STEPS // _PATCH)[:, None]
        angle = place / torch.pow(10000.0, torch.arange(0, SIZE, 2) / SIZE)
        waves = torch.stack([angle.sin(), angle.cos()], -1).flatten(1)[None]
        self.register_buffer("pos", waves)
        for part in self.modules():
            if isinstance(part, nn.Linear):
                nn.init.trunc_normal_(part.weight, std=0.02)
                nn.init.zeros_(part.bias)
        self.info = nn.Parameter(torch.zeros(1, 1, SIZE))

    def forward(self, x: Tensor) -> Tensor:
        x = self.patch(x).transpose(1, 2) + self.pos
        x = torch.cat([x, self.info.expand(len(x), -1, -1).to(x.dtype)], 1)
        for block in self.blocks:
            x = block(x)
        found: Tensor = self.head(self.norm(x[:, :-1].mean(1)))
        return found


def _projector() -> nn.Sequential:
    sizes = [SIZE, *_PROJECTED]
    layers: list[nn.Module] = []
    for a, b in pairwise(sizes[:-1]):
        layers += [nn.Linear(a, b), nn.BatchNorm1d(b), nn.GELU()]
    return nn.Sequential(*layers, nn.Linear(sizes[-2], sizes[-1]))


def roundness(z: Tensor, along: Tensor, most: float = 3.0, knots: int = 17) -> Tensor:
    """SIGReg: how far the shadows of z (copies, many, size) along the columns of `along` are from a
    standard normal (Epps and Pulley)."""
    t = torch.linspace(0, most, knots, device=z.device)
    step = most / (knots - 1)
    weight = torch.full_like(t, 2 * step)
    weight[0] = weight[-1] = step
    normal = (-t * t / 2).exp()
    x = (z @ (along / along.norm(dim=0)))[..., None] * t
    apart = (x.cos().mean(1) - normal) ** 2 + x.sin().mean(1) ** 2
    found: Tensor = ((apart @ (weight * normal)) * z.shape[1]).mean()
    return found


# ---- Learning ----


class _Days:
    """Coin-days on the card. The years do not fit there, so one coin-month at a time is changed."""

    def __init__(self, months: Sequence[tuple[str, str]], every: int, seed: int) -> None:
        self.x = torch.empty(_COIN_DAYS, COLUMNS, 86400, device=DEVICE)
        self.every, self._count, self._at, self._steps = every, 0, 0, 0
        self._ready: queue.Queue[Tensor] = queue.Queue(3)

        def read() -> None:
            luck = np.random.default_rng(seed)
            while True:
                for n in luck.permutation(len(months)):
                    rows, whole, _ = candles.month(months[n][1], months[n][0])
                    self._ready.put(torch.from_numpy(rows[whole]))

        threading.Thread(target=read, daemon=True).start()
        while self._count < _COIN_DAYS:
            self._put()

    def _put(self) -> None:
        for day in self._ready.get():
            self.x[self._at] = day.to(DEVICE)
            self._at = (self._at + 1) % _COIN_DAYS
            self._count = min(self._count + 1, _COIN_DAYS)

    def step(self) -> None:
        self._steps += 1
        if self._steps % self.every == 0:
            self._put()


def _draw(days: Tensor, many: int, luck: torch.Generator) -> Tensor:
    day = torch.randint(len(days), (many,), device=DEVICE, generator=luck)
    at = torch.randint(86400 - SECONDS + 1, (many,), device=DEVICE, generator=luck)
    seconds = at[:, None] + torch.arange(SECONDS, device=DEVICE)
    return days[day[:, None], :, seconds].transpose(1, 2)


type View = Callable[[Tensor, Tensor], Tensor]


def _pairs(days: Tensor, luck: torch.Generator, view: View = candles.views) -> Tensor:
    windows = _draw(days, _BATCH, luck)
    return torch.stack([view(windows, _bent(_BATCH, luck)) for _ in range(2)])


def learn(
    name: str, first: str, last: str, check: str, steps: int = LEARN_STEPS, seed: int = 0
) -> None:
    """Teaches the encoder `name` on the traded coins of the months from `first` to `last`, and
    shows its mistakes on the month `check`. Goes on where it stopped. About 2.5 hours on an
    RTX 3080."""
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    traded = {
        (f"{q[:4]}-{int(q[5:]) + n:02d}", coin)
        for q, coins in market.coin_lists()["traded"].items()
        for coin in coins
        for n in range(3)
    }
    there = {(m, c) for c, m in candles.months_with_candles([(c, m) for m, c in traded])}
    months = sorted(x for x in there if first <= x[0] <= last)
    days = _Days(months, every=max(1, steps // (4 * len(months))), seed=seed)
    others = [x for x in sorted(there) if x[0] == check]
    read = [candles.month(c, m) for m, c in others[:: max(1, len(others) // 8)][:8]]
    unseen = torch.cat([torch.from_numpy(rows[whole][::6]) for rows, whole, _ in read]).to(DEVICE)
    net, projector = Encoder().to(DEVICE), _projector().to(DEVICE)
    weights = [*net.parameters(), *projector.parameters()]
    adam = torch.optim.AdamW(weights, lr=_RATE, weight_decay=_DECAY, fused=True)
    rate = torch.optim.lr_scheduler.LambdaLR(
        adam, lambda s: min(1, (s + 1) / 2000) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps)))
    )
    luck, step = torch.Generator(DEVICE).manual_seed(seed), 0
    path = market.DATA / "encoders" / f"{name}.pt"
    if path.exists():
        kept = torch.load(path, map_location=DEVICE, weights_only=True)
        net.load_state_dict(kept["net"])
        projector.load_state_dict(kept["proj"])
        step = kept["step"]
        if "opt" in kept:
            adam.load_state_dict(kept["opt"])
            rate.load_state_dict(kept["sch"])
            luck.set_state(kept["g"].cpu())
        print(f"goes on at step {step}", flush=True)
    same_luck = torch.Generator(DEVICE).manual_seed(1)
    checks = [_pairs(unseen, same_luck) for _ in range(8)]
    del unseen

    def mistakes(x: Tensor) -> tuple[Tensor, Tensor]:
        with torch.autocast("cuda", torch.bfloat16):
            z = projector(net(x))
        z = z.float().view(2, -1, _PROJECTED[-1])
        along = torch.randn(_PROJECTED[-1], 1024, device=DEVICE)
        return (z - z.mean(0)).square().mean(), roundness(z, along)

    fast: Any = mistakes
    view: View = candles.views
    if shutil.which("gcc"):
        fast, view = torch.compile(mistakes), torch.compile(candles.views)
    begun, at_first = time.time(), step
    while step < steps:
        days.step()
        apart, uneven = fast(_pairs(days.x, luck, view).flatten(0, 1).float())
        adam.zero_grad(set_to_none=True)
        ((1 - _ROUND) * apart + _ROUND * uneven).backward()
        nn.utils.clip_grad_norm_(weights, 1.0)
        adam.step()
        rate.step()
        step += 1
        if step % 5000 and step != steps:
            continue
        net.eval()
        projector.eval()
        with torch.no_grad():
            found = [mistakes(x.flatten(0, 1).float()) for x in checks]
        net.train()
        projector.train()
        apart_there, uneven_there = (float(np.mean([float(f[n]) for f in found])) for n in (0, 1))
        per_second = (step - at_first) / (time.time() - begun)
        said = {"step": step, "apart": round(apart_there, 4), "uneven": round(uneven_there, 3)}
        print(json.dumps(said | {"steps a second": round(per_second, 1)}), flush=True)
        kept = {"net": net.state_dict(), "proj": projector.state_dict(), "step": step}
        kept["days"] = (first, last)
        if step < steps:
            kept |= {"opt": adam.state_dict(), "sch": rate.state_dict(), "g": luck.get_state()}
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(kept, path.with_suffix(".part"))
        path.with_suffix(".part").replace(path)


def _path(name: str) -> Path:
    """The one that was taught here, or else the one that comes with the code."""
    own = market.DATA / "encoders" / f"{name}.pt"
    given = market.HERE / "encoders" / f"{name}.pt"
    return given if given.exists() and not own.exists() else own


def load(name: str) -> Encoder:
    net = Encoder().to(DEVICE)
    net.load_state_dict(torch.load(_path(name), map_location=DEVICE, weights_only=True)["net"])
    return net.eval()


def made_by(name: str) -> str:
    """What the views of this encoder hang on: its weights and how it reads, not how it learned."""
    return fingerprint(_path(name), Encoder, _Block, bend, straight, _HEADS, _PATCH)
