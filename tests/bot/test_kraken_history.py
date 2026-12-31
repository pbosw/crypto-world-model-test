import zipfile
from decimal import Decimal
from pathlib import Path

import pytest

from bot.daily import build_coin
from bot.history import EXIT_NOT_CHECKED, check_history, import_history
from bot.storage.daily_store import DailyStore
from bot.storage.market_store import MarketStore
from bot.types.base import NS_PER_DAY, NS_PER_MINUTE, NS_PER_SECOND
from bot.types.market import BarStatus
from bot.venues.kraken_rest import KrakenRest

BTC = "BTC-USD.SPOT.KRAKEN"
MIDNIGHT = 1_767_225_600  # 2026-01-01 00:00 UTC
NOW = (MIDNIGHT + 40 * 86_400) * NS_PER_SECOND
ROWS = [
    f"{MIDNIGHT - 120},100.10,101,99.5,100.3,0.12345678,3",
    f"{MIDNIGHT - 60},100.3,100.3,100.3,100.3,1,1",
    f"{MIDNIGHT + 180},100.4,100.5,100.4,100.5,2,2",
]


def pack(folder: Path, lines: list[str], name: str = "a.zip") -> Path:
    path = folder / name
    with zipfile.ZipFile(path, "w") as opened:
        opened.writestr("data/XBTUSD_1.csv", "\n".join(lines) + "\n")
        opened.writestr("data/XBTUSD_60.csv", "")
    return path


def test_import_fills_gaps_and_keeps_exact_decimals(tmp_path: Path) -> None:
    archive, root = pack(tmp_path, ROWS), tmp_path / "market"
    assert import_history(root, archive, "XBTUSD_1.csv", BTC, NOW) == 2  # no such name
    assert import_history(root, archive, "data/XBTUSD_1.csv", BTC, NOW) == 0
    midnight = MIDNIGHT * NS_PER_SECOND
    bars = list(MarketStore(root).read_bars(BTC, NS_PER_MINUTE, 0, midnight + NS_PER_DAY))
    assert [b.ts_event for b in bars] == [midnight + n * NS_PER_MINUTE for n in range(-1, 5)]
    assert [b.status for b in bars] == [
        BarStatus.TRADED,
        BarStatus.TRADED,
        *[BarStatus.NO_TRADE] * 3,
        BarStatus.TRADED,
    ]
    assert (bars[0].open, bars[0].volume) == (Decimal("100.10"), Decimal("0.12345678"))
    assert bars[2].close == Decimal("100.3")
    assert bars[0].ts_available == bars[0].ts_event + 2 * NS_PER_SECOND
    days = sorted(p.parent.name for p in root.rglob("*.parquet"))
    assert days == ["date=2025-12-31", "date=2026-01-01"]
    # The bar that closes at 00:00 is in the previous day, and repeating changes nothing.
    assert import_history(root, archive, "data/XBTUSD_1.csv", BTC, NOW) == 0
    assert len(list(root.rglob("*.parquet"))) == 2


def test_the_last_day_is_whole_also_without_a_trade_in_its_last_minute(tmp_path: Path) -> None:
    lines = [f"{MIDNIGHT},1,1,1,1,1,1", f"{MIDNIGHT + 86_400 + 600},2,2,2,2,1,1"]
    lines.append(f"{MIDNIGHT + 2 * 86_400},3,3,3,3,1,1")
    build_coin(tmp_path, pack(tmp_path, lines), "data/XBTUSD_1.csv", BTC)
    days = list(DailyStore(tmp_path).read(BTC, 0, NOW))
    assert [(b.ts_event // NS_PER_SECOND, b.close) for b in days] == [
        (MIDNIGHT + 86_400, Decimal(1)),
        (MIDNIGHT + 2 * 86_400, Decimal(2)),
        (MIDNIGHT + 3 * 86_400, Decimal(3)),
    ]


def test_only_float_noise_is_removed_from_a_volume(tmp_path: Path) -> None:
    root, lines = tmp_path / "market", [ROWS[0].replace("0.12345678", "0.0033333700000000004")]
    lines.append(ROWS[1].replace(",1,1", ",8256.79595645989,900"))
    lines.append(f"{MIDNIGHT},1,1,1,1,3031934.7368665114,40")  # a cheap coin in a busy minute
    lines.append(f"{MIDNIGHT + 60},1,1,1,1,35000000000.5,9")
    assert import_history(root, pack(tmp_path, lines), "data/XBTUSD_1.csv", BTC, NOW) == 0
    bars = MarketStore(root).read_bars(BTC, NS_PER_MINUTE, 0, (MIDNIGHT + 120) * NS_PER_SECOND)
    wanted = ("0.00333337", "8256.79595646", "3031934.73686651", "35000000000.5")
    assert [b.volume for b in bars] == [Decimal(v) for v in wanted]


def test_different_bar_adds_a_part_that_wins(tmp_path: Path) -> None:
    root = tmp_path / "market"
    import_history(root, pack(tmp_path, ROWS), "data/XBTUSD_1.csv", BTC, NOW)
    changed = [ROWS[0], ROWS[1].replace(",1,1", ",5,1")]
    import_history(root, pack(tmp_path, changed, "b.zip"), "data/XBTUSD_1.csv", BTC, NOW)
    assert len(list(root.rglob("part-0001.parquet"))) == 1
    end = MIDNIGHT * NS_PER_SECOND
    assert [b.volume for b in MarketStore(root).read_bars(BTC, NS_PER_MINUTE, 0, end)] == [
        Decimal("0.12345678"),
        Decimal(5),
    ]


@pytest.mark.parametrize(
    "bad",
    [
        ROWS[1],  # time does not increase
        f"{MIDNIGHT + 230},1,1,1,1,1,1",
        f"{MIDNIGHT + 240}000,1,1,1,1,1,1",
        f"{MIDNIGHT + 240},1,1,1,1,-1,1",
        f"{MIDNIGHT + 240},0,1,0,1,1,1",
        f"{MIDNIGHT + 240},1,1,1,1,1,0",
        f"{MIDNIGHT + 240},2,1.5,1,1,1,1",
        f"{MIDNIGHT + 240},1,1,1,1,0.123456785,1",  # not noise, so not ours to round
        f"{MIDNIGHT + 240},1,1,1,1,8256.79595645989,2",  # too much noise for two trades
        f"{MIDNIGHT + 240},1,1.0000000000000000001,1,1,1,1",
    ],
)
def test_bad_row_imports_nothing(
    tmp_path: Path, bad: str, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "market"
    archive = pack(tmp_path, [*ROWS, bad])
    assert import_history(root, archive, "data/XBTUSD_1.csv", BTC, NOW) == 1
    assert "line 4" in capsys.readouterr().err
    assert not root.exists()


def test_a_shift_of_one_minute_is_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    minutes = [(MIDNIGHT + 60 * n, 100 + n * 7 % 11) for n in range(120)]

    async def candles(self: KrakenRest, path: str, **params: str) -> list[list[object]]:
        """Kraken names a candle by its start. The last one is still open."""
        size = int(params["interval"])
        found: list[list[object]] = []
        for first in range(0, len(minutes) if size < 1440 else 0, size):
            prices = [p for _, p in minutes[first : first + size]]
            values = (prices[0], max(prices), min(prices), prices[-1], 1)
            found.append([minutes[first][0], *map(str, values), str(size), size])
        return [*found, [0, "1", "1", "1", "1", "1", "1", 1]]

    monkeypatch.setattr(KrakenRest, "get", candles)
    for shift, code in ((0, 0), (60, 1), (-60, 1), (86_400, EXIT_NOT_CHECKED)):
        root = tmp_path / str(shift)
        root.mkdir()
        rows = [f"{start + shift},{p},{p},{p},{p},1,1" for start, p in minutes]
        archive = pack(root, rows)
        assert import_history(root, archive, "data/XBTUSD_1.csv", BTC, NOW) == 0
        assert check_history(root, BTC) == code
