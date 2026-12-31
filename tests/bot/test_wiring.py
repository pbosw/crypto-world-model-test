import asyncio
import subprocess
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest
from msgspec.structs import replace

from bot import wiring
from bot.cli import of_model
from bot.storage.store import CoreStore
from bot.types.base import NS_PER_DAY, NS_PER_HOUR, NS_PER_MINUTE
from bot.types.config import AppConfig, load_config
from bot.types.kernel import Wish
from bot.types.market import (
    BarEvent,
    BarStatus,
    DataOrigin,
    FeedState,
    FeedStatusEvent,
    QuoteEvent,
)
from bot.venues.binance_us_market import parse_rules
from bot.wishes import parse


def test_the_version_comes_from_git_or_from_a_file_and_is_never_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=wiring.ROOT, capture_output=True, text=True, check=True
    )
    assert wiring.code_commit() == head.stdout.strip()
    monkeypatch.setattr(wiring, "ROOT", tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    with pytest.raises(wiring.StartRefused, match="unknown"):
        wiring.code_commit()
    (tmp_path / "COMMIT").write_text("abc123\n")
    assert wiring.code_commit() == "abc123"
    monkeypatch.setenv("PATH", str(tmp_path))  # a computer without Git
    assert wiring.code_commit() == "abc123"


def chosen(folder: Path, model: str = "gru") -> AppConfig:
    layers = [wiring.ROOT / "config" / name for name in ("base.toml", "model.toml", "none")]
    config = load_config(layers)
    paths = replace(config.paths, state_dir=str(folder), market_data_dir=str(folder / "market"))
    return of_model(replace(config, paths=paths), model)


def test_each_model_has_its_own_account(tmp_path: Path) -> None:
    config = chosen(tmp_path)
    assert config.account.account_id == "paper-gru" and config.strategy.model == "gru"
    assert config.paths.state_dir == str(tmp_path / "gru")
    for wrong in ("", "../x", "gru;"):
        with pytest.raises(ValueError, match="--model"):
            chosen(tmp_path, wrong)
    with pytest.raises(ValueError, match="needs a configuration"):
        of_model(load_config([wiring.ROOT / "config/base.toml", tmp_path / "none"]), "gru")


def test_the_answer_of_the_lab_becomes_shares() -> None:
    wish = parse('noise\n{"day": "x", "wanted": {"ETH": 0.33333333, "BTC": null}}\n', 5)
    assert wish == Wish(
        boundary=5,
        weights=(("BTC-USD.SPOT.BINANCEUS", None), ("ETH-USD.SPOT.BINANCEUS", D("0.333333"))),
    )


class Prices:
    """In place of Binance.US: a price of about 100 for each coin."""

    def __init__(self, clock: Any, rng: object) -> None:
        self.clock, self.specs = clock, ()

    async def connect(self, instruments: Any) -> None:
        self.specs = instruments

    def bar(self, name: str, close: int, every: int, origin: DataOrigin) -> BarEvent:
        price = D(100) + close // NS_PER_DAY % 2
        return BarEvent(
            instrument_id=name, ts_event=close, ts_available=max(self.clock.now_ns(), close),
            interval_ns=every, origin=origin, status=BarStatus.TRADED, open=price, high=price,
            low=price, close=price, volume=D(1), trade_count=1,
        )  # fmt: skip

    async def events(self) -> Any:
        now = self.clock.now_ns()
        for spec in self.specs:
            common = {"instrument_id": spec.instrument_id, "origin": DataOrigin.LIVE}
            yield FeedStatusEvent(
                **common, ts_event=now, ts_available=now, state=FeedState.HEALTHY, detail="online"
            )
            minute = now // NS_PER_MINUTE * NS_PER_MINUTE
            yield self.bar(spec.instrument_id, minute, NS_PER_MINUTE, DataOrigin.LIVE)
        while True:
            now = self.clock.now_ns()
            for spec in self.specs:
                yield QuoteEvent(
                    instrument_id=spec.instrument_id, origin=DataOrigin.LIVE, ts_event=now,
                    ts_available=now, bid_price=D("99.99"), bid_quantity=D(9),
                    ask_price=D("100.01"), ask_quantity=D(9),
                )  # fmt: skip
            await asyncio.sleep(0.2)

    async def hourly_bars(self, spec: Any) -> list[BarEvent]:
        end = self.clock.now_ns() // NS_PER_HOUR * NS_PER_HOUR
        closes = range(end - 900 * NS_PER_HOUR, end + 1, NS_PER_HOUR)
        return [self.bar(spec.instrument_id, c, NS_PER_HOUR, DataOrigin.BACKFILL) for c in closes]

    async def backfill(self, spec: Any, start: int, end: int) -> list[BarEvent]:
        closes = range(start + NS_PER_MINUTE, end + 1, NS_PER_MINUTE)
        return [self.bar(spec.instrument_id, c, NS_PER_MINUTE, DataOrigin.BACKFILL) for c in closes]

    def min_latency_ns(self) -> None:
        return None

    async def close(self) -> None: ...


def test_the_whole_bot_trades_the_answer_once_and_takes_new_coins_after_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coins, asked = ["BTC", "ETH"], []

    async def rules(fees: Any, now_ns: int) -> Any:
        kinds = [
            {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
            {"filterType": "LOT_SIZE", "stepSize": "0.00001", "minQty": "0.00001"},
            {"filterType": "MIN_NOTIONAL", "minNotional": "1"},
        ]
        rows = [
            {"symbol": f"{c}USDT", "baseAsset": c, "quoteAsset": "USDT", "status": "TRADING",
             "filters": kinds} for c in coins
        ]  # fmt: skip
        return parse_rules({"symbols": rows}, fees, now_ns)

    async def ask(self: object, boundary_ns: int, held: object) -> Wish:
        asked.append(boundary_ns)
        return Wish(boundary=boundary_ns, weights=(("BTC-USD.SPOT.BINANCEUS", D("0.2")),))

    class Known:
        def __init__(self, market: Path) -> None: ...

        def instruments(self) -> tuple[str, ...]:
            return tuple(f"{c}-USD.SPOT.BINANCE" for c in ("BTC", "ETH", "SOL"))

    monkeypatch.setattr(wiring, "fetch_rules", rules)
    monkeypatch.setattr(wiring, "BinanceUsMarketData", Prices)
    monkeypatch.setattr(wiring, "DailyStore", Known)
    monkeypatch.setattr(wiring.LabWisher, "ask", ask)
    monkeypatch.setattr("bot.live.shell.WISH_LOOK_SECONDS", 0.1)
    config = chosen(tmp_path)

    def orders() -> list[Any]:
        store = CoreStore(tmp_path / "gru" / "core.sqlite", wiring.ROOT / "sql")
        try:
            return [o.intent for o in store.orders()]
        finally:
            store.close()

    async def run(seconds: float) -> None:
        stop = asyncio.Event()
        asyncio.get_running_loop().call_later(seconds, stop.set)
        await wiring.run_app(config, {}, stop)

    asyncio.run(run(5))
    first = orders()
    assert len(asked) == 1 and {o.instrument_id for o in first} == {"BTC-USD.SPOT.BINANCEUS"}
    coins.append("SOL")  # listed while the bot was off
    asyncio.run(run(3))
    assert len(asked) == 1 and orders() == first
