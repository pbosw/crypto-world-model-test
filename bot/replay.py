"""Replay market events through the kernel and the simulated venue.

uv run python -m bot.replay --check-golden   fail if any fixture result changed
uv run python -m bot.replay --write-golden   write tests/replay/golden.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path

from msgspec.structs import replace

from bot.kernel.data_gate import DataGate
from bot.kernel.kernel import TradingKernel
from bot.kernel.risk_engine import StandardRiskEngine
from bot.kernel.sim_venue import SimVenue
from bot.kernel.strategies import make_strategy
from bot.types.base import NS_PER_SECOND, Frozen, Sha256Hex, decode, encode
from bot.types.config import load_config
from bot.types.determinism import SeededRngFactory
from bot.types.instruments import InstrumentSpec
from bot.types.kernel import (
    AnyKernelInput,
    CancelEffect,
    MarketInput,
    ReportInput,
    SubmitEffect,
    TimerInput,
)
from bot.types.market import AnyMarketEvent, TradeEvent

TAIL_NS = 60 * NS_PER_SECOND
SPOT_FIXTURES = ("crash_over_midnight", "feed_loss", "gaps", "normal", "raw_ticks", "thin_book")


class ReplayResult(Frozen, frozen=True, kw_only=True):
    state_sha256: Sha256Hex
    inputs_sha256: Sha256Hex
    effects_sha256: Sha256Hex
    input_count: int
    order_count: int
    fill_count: int
    final_equity_usd: Decimal


def run_replay(
    events: Iterable[AnyMarketEvent],
    kernel: TradingKernel,
    venue: SimVenue,
    *,
    gate: DataGate | None = None,
) -> ReplayResult:
    """events are ordered by ts_available. Pass a gate only for files that hold raw trades."""
    inputs, effects = hashlib.sha256(), hashlib.sha256()
    count = fills = 0
    seq = kernel.last_seq or 0

    def give(item: AnyKernelInput) -> None:
        nonlocal count, fills
        count += 1
        inputs.update(encode(item) + b"\n")
        for effect in kernel.handle(item):
            effects.update(encode(effect) + b"\n")
            if isinstance(effect, SubmitEffect):
                venue.submit(effect.intent, item.ts)
            elif isinstance(effect, CancelEffect):
                venue.cancel(effect.client_order_id, item.ts)
        fills += len(kernel.take_changes().fills)

    def market(event: AnyMarketEvent, now: int) -> None:
        venue.on_market(event)
        give(MarketInput(seq=seq + count + 1, ts=now, event=event))

    source = iter(events)
    pending = next(source, None)
    if pending is None:
        raise ValueError("nothing to replay")
    timer = -(-pending.ts_available // NS_PER_SECOND) * NS_PER_SECOND
    last = pending.ts_available
    while pending is not None or timer <= last + TAIL_NS:
        due = venue.next_due_ns()
        if pending is not None and pending.ts_available <= min(timer, due or timer):
            last = pending.ts_available
            if gate is None:
                market(pending, last)
            else:
                for event in gate.on_event(pending).accepted:
                    market(event, last)
            pending = next(source, None)
        elif due is not None and due <= timer:
            for report in venue.due_reports(due):
                give(ReportInput(seq=seq + count + 1, ts=due, report=report))
        else:
            for event in gate.on_time(timer).accepted if gate is not None else ():
                market(event, timer)
            give(TimerInput(seq=seq + count + 1, ts=timer, clock_drift_ns=0))
            timer += NS_PER_SECOND
    return ReplayResult(
        state_sha256=kernel.state_sha256(),
        inputs_sha256=inputs.hexdigest(),
        effects_sha256=effects.hexdigest(),
        input_count=count,
        order_count=len(kernel.orders()),
        fill_count=fills,
        final_equity_usd=kernel.snapshot().equity_usd,
    )


def replay_fixture(root: Path, name: str) -> ReplayResult:
    """The smoke strategy, limited to the instruments that the fixture contains."""
    fixtures = root / "tests" / "fixtures"
    lines = (fixtures / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    events: list[AnyMarketEvent] = [decode(x, AnyMarketEvent) for x in lines]  # type: ignore[arg-type]
    present = {e.instrument_id for e in events}
    specs = [
        spec
        for line in (fixtures / "instruments.jsonl").read_text(encoding="utf-8").splitlines()
        if (spec := decode(line, InstrumentSpec)).instrument_id in present
    ]
    config = load_config([root / "config" / n for n in ("base.toml", "smoke.toml", "-")])
    wanted = tuple(i for i in config.strategy.instruments if i in present)
    config = replace(config, strategy=replace(config.strategy, instruments=wanted))
    kernel = TradingKernel(
        config,
        specs,
        make_strategy(config.strategy),
        StandardRiskEngine(config.risk),
        events[0].ts_available // NS_PER_SECOND * NS_PER_SECOND,
    )
    venue = SimVenue(config.simulator, specs, SeededRngFactory(config.simulator.root_seed))
    raw = any(isinstance(e, TradeEvent) for e in events)
    return run_replay(events, kernel, venue, gate=DataGate(specs) if raw else None)


def main(args: list[str]) -> int:
    root = Path.cwd()
    golden = root / "tests" / "replay" / "golden.json"
    if args not in (["--check-golden"], ["--write-golden"]):
        print(__doc__, file=sys.stderr)
        return 2
    results = {name: json.loads(encode(replay_fixture(root, name))) for name in SPOT_FIXTURES}
    if args == ["--write-golden"]:
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        return 0
    stored = json.loads(golden.read_text(encoding="utf-8"))
    changed = sorted(n for n in {*results, *stored} if results.get(n) != stored.get(n))
    print(f"golden results differ: {', '.join(changed)}" if changed else "golden results match")
    return 1 if changed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
