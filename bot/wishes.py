"""Asks a model of the lab once a day what it wants to hold. The lab runs as another program, so the
core never loads a model, and a mistake in one cannot stop it."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

from bot.daily import NOT_YET, US
from bot.live.shell import NotYet
from bot.types.base import NS_PER_SECOND
from bot.types.kernel import Wish
from bot.venues.binance_us_market import instrument_id_of

_PRICES_SECONDS, _MODEL_SECONDS = 1800, 3600
_STEP = Decimal("0.000001")


async def _run(command: list[str], folder: Path, text: str, seconds: float) -> tuple[int, str, str]:
    child = await asyncio.create_subprocess_exec(
        sys.executable, *command, cwd=folder, env=os.environ | {"PYTHONUNBUFFERED": "1"},
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )  # fmt: skip
    try:
        async with asyncio.timeout(seconds):
            out, wrong = await child.communicate(text.encode())
    finally:
        if child.returncode is None:  # too slow, or the core stops
            child.kill()
            await child.wait()
    return child.returncode or 0, out.decode("utf-8", "replace"), wrong.decode("utf-8", "replace")


def parse(answer: str, boundary_ns: int) -> Wish:
    """The last line that the lab wrote."""
    wanted = json.loads(answer.strip().splitlines()[-1])["wanted"]
    return Wish(
        boundary=boundary_ns,
        weights=tuple(
            (
                instrument_id_of(coin),
                None if share is None else Decimal(str(share)).quantize(_STEP, ROUND_DOWN),
            )
            for coin, share in sorted(wanted.items())
        ),
    )


class LabWisher:
    def __init__(self, root: Path, model: str, market: Path, keep: Path) -> None:
        self._root, self._model, self._market, self._keep = root, model, market, keep

    async def ask(self, boundary_ns: int, held: Mapping[str, Decimal]) -> Wish:
        update = ["-m", "bot.cli", "update-days", "--to", str(self._market)]
        code, out, wrong = await _run(update, self._root, "", _PRICES_SECONDS)
        if code == NOT_YET:
            raise NotYet
        if code:
            raise RuntimeError(f"no new prices: {(wrong or out).strip()[-200:]}")
        day = datetime.fromtimestamp(boundary_ns // NS_PER_SECOND - 1, UTC).date()
        shares = {i.removesuffix(US): float(w) for i, w in held.items() if i.endswith(US)}
        command = ["-m", "lab", "decide", self._model]
        command += ["--data", str(self._market / "daily"), "--keep", str(self._keep)]
        asked = json.dumps({"day": day.isoformat(), "held": shares})
        code, out, wrong = await _run(command, self._root, asked, _MODEL_SECONDS)
        if code:
            raise RuntimeError(f"{self._model} failed: {wrong.strip()[-200:]}")
        return parse(out, boundary_ns)
