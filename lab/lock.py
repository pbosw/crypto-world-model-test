"""The newest years are for the last test of a finished model. An agent tries many ideas, and each
look at those years makes them worth less, so only the owner may open them (2026-12-29)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import date
from pathlib import Path

AGENTS = ("AI_AGENT",)  # what the shell of an agent sets
KEY = Path("var/OPEN-2024")  # opens the days, with the words of the owner in it


def refuse(
    root: Path, locked_after: date | None, last: date, env: Mapping[str, str] = os.environ
) -> None:
    """Raises if an agent asks for a test that ends on a locked day. Not for the owner."""
    if locked_after is None or last <= locked_after or not any(env.get(a) for a in AGENTS):
        return
    key = root / KEY
    if key.is_file() and key.read_text(encoding="utf-8").strip():
        return
    raise ValueError(
        f"the days after {locked_after} are locked for agents: add --to {locked_after}. "
        f"Only the owner may open them, by saying so; their words then go in {KEY}"
    )
