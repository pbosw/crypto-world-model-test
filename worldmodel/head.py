"""What to hold: a ridge makes a guess of the gain, and a small network makes a position of it.

The network is taught on the Sharpe ratio of the windows of 15 minutes, after spread, fee and
funding. It starts as the ridge alone. A position lasts: in each window it moves a part of the way
to what the head wants, a part that is learned too, and only the change is paid (Garleanu and
Pedersen, 2013). The paper instead goes in and out in every window."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .market import DEVICE, WINDOWS, Market, last_known

_HIDDEN = 256
_SIDE = 4  # numbers beside the views, see Known.side
_LEVEL = 5e-3  # a swing of the market in 15 minutes that counts as 1
_USUAL_COST = 7e-4  # half a spread of 0.02% and a fee of 0.05%, in such a market
_HALF_SPREAD = 2e-4
_CHUNKS, _CHUNK_DAYS = 8, 5
_RATE, _RATE_OF_WAY = 1e-3, 1e-2
_RAMP = 0.1  # the costs grow from zero to full in this part of the lessons
_COSTS = 3.0  # and vary from a third to three times the usual ones


class Numbers(Protocol):
    """A table (day, place, window, n) that is read a few days at a time."""

    @property
    def shape(self) -> Sequence[int]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, days: slice) -> Tensor: ...


class LastView:
    """The view that ended at the decision; nan for the first of a day."""

    def __init__(self, seen: Tensor, there: Tensor) -> None:
        self.seen, self.there = seen, there
        self.shape: Sequence[int] = seen.shape

    def __len__(self) -> int:
        return len(self.seen)

    def __getitem__(self, days: slice) -> Tensor:
        x = self.seen[days]
        found = torch.full(x.shape, torch.nan, dtype=torch.half)
        found[:, :, 1:] = x[:, :, :-1]
        found[~self.there[days]] = torch.nan
        return found


class Beside:
    """Tables side by side, joined only where they are read: together they do not fit in memory."""

    def __init__(self, *tables: Numbers | Tensor) -> None:
        self.tables = tables
        self.shape: Sequence[int] = (*tables[0].shape[:-1], sum(t.shape[-1] for t in tables))

    def __len__(self) -> int:
        return len(self.tables[0])

    def __getitem__(self, days: slice) -> Tensor:
        return torch.cat([t[days] for t in self.tables], -1)


class Inputs:
    """The numbers of a table made comparable, minus the mean of the coins that are on. The scales
    come from the days `first` to `end`."""

    def __init__(self, x: Numbers | Tensor, market: Market, first: int, end: int) -> None:
        self.x, self.size = x, x.shape[-1]
        some = x[slice(first, end, 7)].to(DEVICE).float()
        some = some[torch.isfinite(some).all(-1)].double()
        self.middle, self.scale = some.mean(0).float(), some.std(0).float() + 1e-6
        pieces = [
            torch.isfinite(x[slice(a, a + 50)].to(DEVICE)).all(-1) for a in range(0, len(x), 50)
        ]
        self.known = torch.cat(pieces) & market.coins.by_place(market.on)

    def get(self, first: int, end: int) -> Tensor:
        known = self.known[first:end]
        x = (self.x[slice(first, end)].to(DEVICE).float() - self.middle) / self.scale
        x = x.clamp(-10, 10).masked_fill(~known[..., None], 0)
        count = known.sum(1, keepdim=True).clamp(min=1)[..., None]
        return (x - x.sum(1, keepdim=True) / count) * known[..., None]


def ridge(
    x: Inputs, gain: Tensor, first: int, end: int, strength: float = 1e-4, least: int = 20
) -> Tensor:
    """The line from the inputs to the order of the gains (day, place, window) among the coins of a
    moment, as normal scores. As in the paper."""
    square = torch.zeros(x.size, x.size, dtype=torch.float64, device=DEVICE)
    both = torch.zeros(x.size, dtype=torch.float64, device=DEVICE)
    count = 0
    for a in range(first, end, 25):
        b = min(a + 25, end)
        use = x.known[a:b] & torch.isfinite(gain[a:b])
        many = use.sum(1, keepdim=True)
        use = use & (many >= least)
        order = gain[a:b].masked_fill(~use, math.inf).argsort(1).argsort(1)
        score = math.sqrt(2) * torch.erfinv(2 * (order + 0.5) / many.clamp(min=1) - 1)
        rows = x.get(a, b)[use].double()
        square += rows.T @ rows
        both += rows.T @ score[use].double()
        count += len(rows)
    square += strength * count * torch.eye(x.size, dtype=torch.float64, device=DEVICE)
    found: Tensor = torch.linalg.solve(square, both).float()
    return found


class Known:
    """What the head sees and what it earns, all (day, place, window).

    side: the spread of the coin, its swing, and the time of day, twice. swing: against the middle
    coin of the moment. level: the swing of the whole market over the last day (day, window)."""

    def __init__(self, x: Inputs, market: Market, first: int, end: int) -> None:
        self.x, self.market = x, market
        coins = market.coins
        swing = coins.by_place(market.swing)
        self.on = coins.by_place(market.on)
        self.known = x.known & torch.isfinite(swing)
        there = swing.masked_fill(~self.known, torch.nan)
        middle = there.nanmedian(1, keepdim=True).values
        self.swing = (there / middle).clamp(0.2, 5).nan_to_num(1.0)
        usual = there[first:end][torch.isfinite(there[first:end])].log()
        place = coins.coin_on_card(len(swing))
        self.half_spread = market.half_spread[place]
        spread = market.half_spread.log()[place]
        hour = torch.arange(WINDOWS, device=DEVICE) / WINDOWS
        side = [
            ((spread - spread.mean()) / (spread.std() + 1e-6))[..., None].expand(swing.shape),
            ((there.log() - usual.mean()) / usual.std()).nan_to_num(0),
            hour.expand(swing.shape),
            (hour * hour).expand(swing.shape),
        ]
        self.side = torch.stack(side, -1).float()
        btc = coins.btc
        paid = coins.by_place(market.paid - market.paid[btc : btc + 1])
        self.gain = coins.by_place(market.gain) - paid
        self.level = self._level(middle[:, 0])

    @staticmethod
    def _level(middle: Tensor) -> Tensor:
        line = last_known(middle.flatten().double()[None], 4000)[0]
        known = torch.isfinite(line)
        both = torch.stack([line.nan_to_num(0), known.double()]).cumsum(-1)
        total = F.pad(both, (WINDOWS, 0))
        day = total[:, WINDOWS:] - total[:, :-WINDOWS]
        mean = day[0] / day[1].clamp(min=1)
        level = torch.where(mean > 0, mean, mean[mean > 0].median()) / _LEVEL
        return level.view(-1, WINDOWS)

    def wish(self, head: Head, first: int, end: int, cost: float, fee: float) -> Tensor:
        """The positions that the head wants, nan where it knows nothing. In a calm market the same
        cost weighs more, so the head is told the cost in units of the market's swing."""
        level = self.level[first:end, None]
        told = (max(cost, 1e-3) * (fee + _HALF_SPREAD) / level / _USUAL_COST).log().clamp(-4, 4)
        swing = self.swing[first:end]
        wanted = head(self.x.get(first, end), self.side[first:end], swing, told.float())
        return torch.where(self.known[first:end], wanted / level.float(), torch.nan)


class Head(nn.Module):
    """position = scale x exp(z) x (guess x (1 + u) + size of a guess x v) / swing, with u, v and z
    from a small network that begins at zero."""

    def __init__(self, line: Tensor, size: float, way: float) -> None:
        """line: the ridge. size: of its usual guess. way: the first part of the way."""
        super().__init__()
        many = len(line)
        self.lin = nn.Linear(many, 1, bias=False)
        self.net = nn.Sequential(
            nn.Linear(many + _SIDE + 1, _HIDDEN), nn.GELU(),
            nn.Linear(_HIDDEN, _HIDDEN), nn.GELU(), nn.Linear(_HIDDEN, 3),
        )  # fmt: skip
        self.size = size
        self.rate = nn.Parameter(torch.tensor(math.log(way / (1 - way))))
        with torch.no_grad():
            self.lin.weight.copy_(line[None])
            for value in self.net[-1].parameters():
                value.zero_()

    def way(self) -> Tensor:
        return torch.sigmoid(self.rate)

    def forward(self, x: Tensor, side: Tensor, swing: Tensor, cost: Tensor) -> Tensor:
        seen = torch.cat([x, side, cost.expand(swing.shape)[..., None]], -1)
        u, v, z = self.net(seen).unbind(-1)
        guess = self.lin(x)[..., 0] * (1 + u) + self.size * v
        found: Tensor = 1 / self.size * z.clamp(-12, 4).exp() * guess / swing
        return found


def follow(wanted: Tensor, way: Tensor, most: int = 3000) -> Tensor:
    """Along the last axis, from 0: held = held before + way x (wanted - held before)."""
    time = wanted.shape[-1]
    many = min(time, most)
    weight = way * (1 - way) ** torch.arange(many, device=wanted.device, dtype=torch.float32)
    long = time + many
    both = torch.fft.rfft(wanted.float(), long) * torch.fft.rfft(weight, long)
    found: Tensor = torch.fft.irfft(both, long)[..., :time]
    return found


def _go_on(wanted: Tensor) -> Tensor:
    """The last wish where there is none."""
    known = torch.isfinite(wanted)
    here = torch.arange(wanted.shape[-1], device=wanted.device)
    at = torch.where(known, here, 0).cummax(-1).values
    return wanted.nan_to_num(0).gather(-1, at)


def gains(held: Tensor, gain: Tensor, half_spread: Tensor, hedge: Tensor, fee: float) -> Tensor:
    """(coin, time) -> what each window brings after spread and fee, also of the hedge. The change
    in the first window is not counted."""
    change = held.diff(dim=-1).abs()
    hedged = held.sum(0).diff().abs()
    costs = (change * (half_spread[:, None] + fee)).sum(0) + hedged * (hedge + fee)
    found: Tensor = (held[:, 1:] * gain[:, 1:]).sum(0) - costs
    return found


def learn(
    cuts: Sequence[Known], line: Tensor, first: int, end: int, seed: int,
    fee: float = 5e-4, steps: int = 2000, way: float = 0.02,
) -> Head:  # fmt: skip
    """Learns from pieces of 5 days between `first` and `end`, never over a change of the coins. The
    day before a piece only brings it into position."""
    torch.manual_seed(seed)
    luck = torch.Generator(DEVICE).manual_seed(seed)
    here = cuts[0]
    guesses = [
        (here.x.get(a, a + 25) @ line)[here.known[a : a + 25]] for a in range(first, end - 25, 50)
    ]
    head = Head(line, float(torch.cat(guesses).std()), way).to(DEVICE)
    others = [p for name, p in head.named_parameters() if name != "rate"]
    adam = torch.optim.AdamW(
        [{"params": others, "lr": _RATE}, {"params": [head.rate], "lr": _RATE_OF_WAY}],
        weight_decay=0.0,
    )
    rate = torch.optim.lr_scheduler.CosineAnnealingLR(adam, steps)
    coin = here.market.coins.coin
    changes = torch.from_numpy((coin[1:] != coin[:-1]).any(1)).to(DEVICE)
    starts = [a for a in range(first, end - _CHUNK_DAYS) if not changes[a : a + _CHUNK_DAYS].any()]
    may = torch.tensor(starts, device=DEVICE)
    btc = here.market.coins.btc
    for step in range(steps):
        full, windows = min(1, step / (_RAMP * steps)), []
        for a in may[torch.randint(len(may), (_CHUNKS,), device=DEVICE, generator=luck)].tolist():
            if len(cuts) > 1:
                here = cuts[int(torch.randint(len(cuts), (1,), device=DEVICE, generator=luck))]
            chance = float(torch.rand((), device=DEVICE, generator=luck))
            cost = full * math.exp((2 * chance - 1) * math.log(_COSTS))
            b = a + _CHUNK_DAYS + 1
            wanted = here.wish(head, a, b, cost, fee).transpose(0, 1).flatten(1)
            on = here.on[a:b].transpose(0, 1).flatten(1)
            held = follow(_go_on(wanted), head.way()) * on
            gain = here.gain[a:b].transpose(0, 1).flatten(1)[:, WINDOWS - 1 :].float()
            spread, hedge = cost * here.half_spread[a], cost * here.market.half_spread[btc]
            windows.append(gains(held[:, WINDOWS - 1 :], gain, spread, hedge, cost * fee))
        x = torch.cat(windows)
        adam.zero_grad(set_to_none=True)
        (-x.mean() / (x.std() + 1e-12)).backward()  # type: ignore[no-untyped-call]
        adam.step()
        rate.step()
    return head


@torch.no_grad()
def positions(head: Head, here: Known, fee: float = 5e-4) -> Tensor:
    """What it holds (coin, time), on all days."""
    days = len(here.known)
    pieces = [here.wish(head, a, min(a + 20, days), 1.0, fee) for a in range(0, days, 20)]
    wanted = here.market.coins.by_coin(torch.cat(pieces))
    return follow(last_known(wanted, WINDOWS).nan_to_num(0), head.way()).double()
