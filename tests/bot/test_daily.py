"""Binance coins are priced in dollars, and tokens that are not coins stay out."""

import asyncio
from decimal import Decimal
from typing import Any

import httpx
import pytest

from bot.daily import coin_of, off_days, one_coin, traded_days
from bot.venues.binance_history import Candle, parse_candles
from bot.venues.binance_us_history import fetch_days
from bot.venues.messages import HistoryError


def candle(day: int, opened: str, close: str, volume: str = "10", trades: int = 3) -> Candle:
    a, b = Decimal(opened), Decimal(close)
    return Candle(
        day=day, open=a, high=max(a, b), low=min(a, b), close=b, volume=Decimal(volume),
        trades=trades,
    )  # fmt: skip


def test_a_day_is_the_pair_in_dollars_and_a_day_without_trades_is_absent() -> None:
    days = [candle(4, "8", "9"), candle(3, "7", "8", "20"), candle(5, "1", "1", "0", 0)]
    first, last = traded_days("A-USD.SPOT.BINANCE", days)
    prices = [first.open, first.high, first.low, first.close, first.volume, last.close]
    assert prices == [Decimal(n) for n in (7, 8, 7, 8, 20, 9)]
    assert last.ts_event == 5 * 86_400 * 10**9 < last.ts_available  # day 4 ends when day 5 starts


def test_only_coins_are_learned_from() -> None:
    every = frozenset({"BTCUSDT", "JUPUSDT", "ETHUSDT"})
    names = ("BTCUPUSDT", "BULLUSDT", "ETHBEARUSDT", "BUSDUSDT", "ETHBTC", "ETHBNB", "USDT")
    assert [coin_of(s, every) for s in names] == [None] * 7
    assert coin_of("JUPUSDT", every) == "JUP"
    assert (coin_of("PAXGUSDT", every), coin_of("XAUTUSDT", every)) == ("PAXG", None)


def test_both_time_units_are_read_and_a_wrong_line_is_refused() -> None:
    line = "{},1,2,0.5,1.5,10,0,15,7,0,0,0\n"
    old, new = 1_735_603_200_000, 1_735_689_600_000_000  # 2024-12-31 and 2025-01-01
    again = line.format(old) * 2
    assert len(list(parse_candles(again, "X"))) == 1  # Binance has some days twice
    other = again[::-1].replace("7", "8", 1)[::-1]  # the second line has 8 trades
    absent = line.format(old - 5).replace(",7,", ",0,") + line.format(old).replace("10", "-10")
    found = list(parse_candles(absent + line.format(old) + line.format(new), "X"))
    assert [c.day for c in found] == [20088, 20089]
    for wrong in (line.format(old + 1), other, line.format(old).replace("0.5", "3")):
        with pytest.raises(HistoryError):
            list(parse_candles(wrong, "X"))


def test_binance_us_has_one_price_a_day_and_the_trading_of_all_pairs() -> None:
    btc = {
        "USDT": [candle(n, "100", "100") for n in (3, 4)],
        "USD": [candle(n, "100", "100") for n in (2, 3)],
    }
    btc["USD"].append(candle(4, "85", "85"))  # a dollar was worth less that day
    off = off_days(btc)
    assert off == {"USDT": set(), "USD": {4}}
    pairs = {
        "USD": [candle(n, "8", "8", "20", 5) for n in (2, 3, 4)],
        "USDT": [candle(3, "7", "7")],
    }
    found = [(c.day, int(c.close), int(c.volume), c.trades) for c in one_coin(pairs, off)]
    assert found == [(2, 8, 20, 5), (3, 7, 30, 8)]


def test_only_the_days_that_are_over_are_read_and_more_than_one_answer_is_followed() -> None:
    day = 86_400_000
    rows: list[list[Any]] = [
        [n * day, "1", "2", "0.5", "1.5", "10", (n + 1) * day - 1, "15", 7, "0", "0", "0"]
        for n in range(20_000, 21_003)
    ]

    def answer(request: httpx.Request) -> httpx.Response:
        start = int(request.url.params["startTime"])
        return httpx.Response(200, json=[r for r in rows if r[0] >= start][:1000])

    async def read() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            return await fetch_days(client, "BTCUSDT", 21_002 * day + 5)

    found = [c.day for c in parse_candles(asyncio.run(read()), "BTCUSDT")]
    assert found == list(range(20_000, 21_002))
