"""sq find-coins: every coin that ever belonged to the most traded ones on Kraken, also those that
failed later. It reads daily volumes only, and tests no strategy."""

from __future__ import annotations

import csv
import io
import re
import statistics
import zipfile
from collections import deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

from bot.venues.messages import HistoryError

CONFIG = Path(__file__).resolve().parents[1] / "config"
START = date(2017, 1, 1)  # ranks count from here
DAYS = 28  # a coin ranks by the median of so many days
KEPT_RANK = 9  # the most traded coins: up to this rank, one more is listed
KEPT_USD = Decimal(500_000)  # a day, the median: with less a coin is not among them
LEARN_USD = 250_000  # a day, the median of 28 days: smaller coins are left out
_MARGIN = Decimal("0.9")  # the volume of one-minute bars can differ a little from a daily file
_DAILY = re.compile(r"^(?:.*/)?([A-Z0-9]{2,16})USD_1440\.csv$")
_NAMES = {"XBT": "BTC", "XDG": "DOGE"}
# Their price follows something else: a currency, gold or another coin. UST was meant to.
NOT_COINS = frozenset((
    "USDT", "USDC", "DAI", "TUSD", "PYUSD", "USDD", "UST", "USTC", "USDP", "GUSD", "RLUSD",
    "USDG", "USDE", "USDS", "USD1", "USDQ", "USDR", "AUSD", "FDUSD", "EURT", "EURQ", "EURR",
    "EURC", "EUR", "GBP", "AUD", "CAD", "CHF", "JPY", "PAXG", "XAUT", "WBTC", "TBTC", "WETH",
    "WSTETH", "STETH", "CBETH", "MSOL", "LSETH", "LSSOL",
))  # fmt: skip


@dataclass
class Traded:
    csv: str
    first: date
    last: date
    decimals: int = 0
    dollars: dict[date, Decimal] = field(default_factory=dict)


def _rows(archive: Path, name: str) -> Iterator[tuple[date, Decimal, Decimal]]:
    """Day, close and volume. Volumes only rank coins here, so noise in the last digits is fine."""
    with zipfile.ZipFile(archive) as opened, opened.open(name) as raw:
        for cells in csv.reader(io.TextIOWrapper(raw, encoding="ascii")):
            try:
                seconds, close, volume = int(cells[0]), Decimal(cells[4]), Decimal(cells[5])
            except (IndexError, ValueError, InvalidOperation):
                raise HistoryError(f"{name}: unexpected line {cells}") from None
            if seconds % 86_400 or not close.is_finite() or close <= 0 or not volume >= 0:
                raise HistoryError(f"{name}: unexpected line {cells}")
            yield datetime.fromtimestamp(seconds, UTC).date(), close, volume


def read_days(archive: Path) -> dict[str, Traded]:
    """USD volume by coin and day."""
    with zipfile.ZipFile(archive) as opened:
        names = {n: m[1] for n in opened.namelist() if (m := _DAILY.match(n))}
    found: dict[str, Traded] = {}
    for name, code in sorted(names.items()):
        base = _NAMES.get(code, code)
        if base in NOT_COINS:
            continue
        coin: Traded | None = None
        for day, close, volume in _rows(archive, name):
            coin = coin or Traded(name.replace("_1440.csv", "_1.csv"), day, day)
            coin.last = day
            exponent = close.normalize().as_tuple().exponent
            assert isinstance(exponent, int)
            coin.decimals = max(coin.decimals, -exponent)
            coin.dollars[day] = volume * close
        if coin is not None:
            if base in found:
                raise HistoryError(f"two files for {base}: {found[base].csv} and {coin.csv}")
            found[base] = coin
    return found


def ever_large(
    coins: Mapping[str, Traded], start: date, before: date
) -> tuple[dict[str, int], set[str]]:
    """The best rank of each coin that ranked high enough on any day. The strategy ranks by the
    same median, so no coin that it could choose is absent, whatever happened to it later. Also
    all coins that were ever traded enough to learn from. Without the ones that stayed small, a
    model would only see coins that are known to have grown."""
    windows = {name: deque[Decimal](maxlen=DAYS) for name in coins}
    best: dict[str, int] = {}
    learn: set[str] = set()
    for n in range((before - start).days):
        day = start + timedelta(days=n)
        medians = {}
        for name, coin in coins.items():
            if not coin.first <= day <= coin.last:
                continue
            windows[name].append(coin.dollars.get(day, Decimal(0)))
            if len(windows[name]) == DAYS:
                medians[name] = statistics.median(windows[name])
        learn |= {i for i, m in medians.items() if m >= LEARN_USD * _MARGIN}
        for rank, name in enumerate(sorted(medians, key=lambda i: (-medians[i], i)), 1):
            # One more than the strategy keeps: its first and last days can differ a little.
            if rank > KEPT_RANK + 1 or medians[name] < KEPT_USD * _MARGIN:
                break
            best[name] = min(rank, best.get(name, rank))
    return best, learn | set(best)


def find_coins(archive: Path, config: Path = CONFIG) -> int:
    try:
        coins = read_days(archive)
    except (HistoryError, zipfile.BadZipFile) as error:
        print(f"Nothing was written: {error}")
        return 1
    if not coins:
        print("The archive has no files that end in USD_1440.csv")
        return 1
    before = max(c.last for c in coins.values()) + timedelta(days=1)
    best, learn = ever_large(coins, START, before)
    lines = [
        "# Written by sq find-coins: every coin that was once traded enough on Kraken.",
        "# learn_only: never among the largest, so models learn from it but nothing trades it.",
        "# Do not add or remove coins by hand: that would use knowledge of what happened later.",
    ]
    for name in sorted(learn):
        coin = coins[name]
        step = Decimal(1).scaleb(-coin.decimals)
        lines += [
            "",
            "[[coins]]",
            f'instrument_id = "{name}-USD.SPOT.KRAKEN"',
            f'csv = "{coin.csv}"',
            f'price_increment = "{step:f}"',
        ]
        if (before - coin.last).days > DAYS:  # a quiet month at the end is no longer a market
            lines.append(f'last_day = "{coin.last}"')
        if name not in best:
            lines.append("learn_only = true")
    (config / "coins.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(best)} of {len(coins)} coins were ever among the {KEPT_RANK + 1} most traded:")
    for name, rank in sorted(best.items(), key=lambda b: (b[1], b[0])):
        end = f", ends {coins[name].last}" if (before - coins[name].last).days > DAYS else ""
        print(f"  {name}: best rank {rank}, from {coins[name].first}{end}")
    others = sorted(learn - set(best))
    print(f"{len(others)} others are only for learning: {', '.join(others) or 'none'}")
    print("Check that none of them is a stablecoin, a currency or a copy of another coin.")
    print("Then import each one that is not stored yet:")
    for name in sorted(learn):
        if name not in ("BTC", "ETH"):
            print(
                f"  uv run sq import-history --mode BACKTEST --archive {archive}"
                f" --csv {coins[name].csv} --instrument {name}-USD.SPOT.KRAKEN"
            )
    return 0
