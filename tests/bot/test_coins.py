"""The list of coins holds those that failed."""

import tomllib
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path

from bot.coins import find_coins


def test_a_coin_that_failed_is_in_the_list(tmp_path: Path) -> None:
    def days(first: date, last: date, volume: float) -> str:
        lines = []
        for n in range(first.toordinal(), last.toordinal() + 1):
            day = date.fromordinal(n)
            seconds = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())
            lines.append(f"{seconds},1,1,1,0.25,{volume * 4000},5")
        return "\n".join(lines) + "\n"

    start, end = date(2024, 1, 1), date(2024, 5, 31)
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as opened:
        for n in range(10):
            opened.writestr(f"d/BIG{n}USD_1440.csv", days(start, end, 1000 + n))
        opened.writestr("d/XBTUSD_1440.csv", days(start, end, 5000))
        opened.writestr("d/LOSTUSD_1440.csv", days(start, date(2024, 2, 20), 3000.0000000000005))
        opened.writestr("d/SHORTUSD_1440.csv", days(start, date(2024, 1, 20), 9000))
        opened.writestr("d/LATEUSD_1440.csv", days(start, end, 1))
        opened.writestr("d/MIDUSD_1440.csv", days(start, end, 300))
        opened.writestr("d/USDTUSD_1440.csv", days(start, end, 9000))
    assert find_coins(tmp_path / "a.zip", tmp_path) == 0
    coins = tomllib.loads((tmp_path / "coins.toml").read_text())["coins"]
    found = {c["instrument_id"].split("-")[0]: c for c in coins}
    # BTC, and LOST until it ends, are larger than the BIG ones, so BIG0 never comes within the ten.
    assert set(found) == {"BTC", "LOST", "MID", *(f"BIG{n}" for n in range(10))}
    assert {n for n, c in found.items() if c.get("learn_only")} == {"BIG0", "MID"}
    assert found["LOST"]["last_day"] == "2024-02-20"
    assert "last_day" not in found["BTC"] and found["BTC"]["csv"] == "d/XBTUSD_1.csv"
    assert found["BTC"]["price_increment"] == "0.01"
