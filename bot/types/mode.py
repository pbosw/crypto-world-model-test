"""Execution mode and the paper/live air gap."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum


class ExecutionMode(StrEnum):
    BACKTEST = "BACKTEST"
    PAPER_SIM = "PAPER_SIM"
    LIVE = "LIVE"


# Track A keeps this False. Only the Track B live-enablement package may change it.
LIVE_WIRED = False


class BootRefused(RuntimeError):
    """The process must exit with status 78 (configuration error) when this is raised."""


def check_boot(mode: ExecutionMode, environ: Mapping[str, str]) -> None:
    """Call this before any other start-up work. It opens no files or sockets."""
    live_names = sorted(name for name in environ if name.upper().startswith("LIVE_"))
    if live_names and not LIVE_WIRED:
        raise BootRefused(f"live credentials are present: {', '.join(live_names)}")
    if mode is ExecutionMode.LIVE and not LIVE_WIRED:
        raise BootRefused("LIVE mode is not wired in this build")
    paper_names = sorted(name for name in environ if name.upper().startswith("PAPER_"))
    if paper_names:
        raise BootRefused(f"{mode} must run without credentials: {', '.join(paper_names)}")
