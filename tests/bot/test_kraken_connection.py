"""The feed survives a silent and a dropped connection, against a local server."""

import asyncio
import json
import time
from decimal import Decimal
from typing import Any

import pytest
from websockets.asyncio.server import ServerConnection, serve

from bot.types.determinism import SeededRngFactory
from bot.types.instruments import FeeSchedule
from bot.types.market import FeedState, FeedStatusEvent, TradeEvent
from bot.venues import feed
from bot.venues.kraken_instruments import parse_instruments
from bot.venues.kraken_market import KrakenMarketData
from bot.venues.messages import decode_message

FEES = FeeSchedule(
    maker_bps=Decimal(40),
    taker_bps=Decimal(80),
    source_url="https://x.example",
    retrieved_on="2026-12-24",
)
PAIRS = (
    '{"channel":"instrument","type":"snapshot","data":{"assets":[],"pairs":[{"symbol":"BTC/USD",'
    '"base":"BTC","quote":"USD","status":"online","price_increment":0.1,"qty_increment":1e-08,'
    '"qty_min":0.00005,"cost_min":0.5}]}}'
)


class WallClock:
    def now_ns(self) -> int:
        return time.time_ns()


def trades(*numbers: int) -> list[dict[str, Any]]:
    common = {"symbol": "BTC/USD", "side": "buy", "price": 100000.1, "qty": 0.5}
    return [
        common | {"ord_type": "market", "trade_id": n, "timestamp": "2026-12-25T00:00:00.000001Z"}
        for n in numbers
    ]


def test_silence_and_a_lost_connection_lead_to_a_new_subscription(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(feed, "SILENCE_SECONDS", 0.3)
    monkeypatch.setattr(feed, "RETRY_SECONDS", (0.05,))
    subscriptions: list[list[str]] = []

    async def server(socket: ServerConnection) -> None:
        number = len(subscriptions)
        subscriptions.append([])

        async def send(message: dict[str, Any]) -> None:
            await socket.send(json.dumps(message))

        await send({"channel": "status", "type": "update", "data": [{"system": "online"}]})
        while len(subscriptions[number]) < 2:
            request = json.loads(await socket.recv())
            if request["method"] == "subscribe":
                channel = request["params"]["channel"]
                subscriptions[number].append(channel)
                result = {"channel": channel, "symbol": "BTC/USD", "snapshot": True}
                await send({"method": "subscribe", "result": result, "success": True})
        # Each new snapshot reaches back to the last trade and adds one that was missed.
        snapshot = trades(*range(1, 2 + number))
        await send({"channel": "trade", "type": "snapshot", "data": snapshot})
        if number == 0:
            await socket.wait_closed()  # silent, until the client gives up
        elif number == 1:
            await socket.close()
        else:
            while True:
                await send({"channel": "heartbeat"})
                await asyncio.sleep(0.05)

    async def run() -> tuple[list[FeedState], list[str], int]:
        states: list[FeedState] = []
        ids: list[str] = []
        async with serve(server, "127.0.0.1", 0) as local, asyncio.timeout(20):
            port = local.sockets[0].getsockname()[1]
            data = KrakenMarketData(WallClock(), SeededRngFactory(1), f"ws://127.0.0.1:{port}")
            await data.connect(parse_instruments(decode_message(PAIRS), ["BTC/USD"], FEES, 0))
            async for event in data.events():
                if isinstance(event, FeedStatusEvent):
                    states.append(event.state)
                elif isinstance(event, TradeEvent):
                    ids.append(event.venue_trade_id)
                if len(ids) == 2:
                    break
            await asyncio.sleep(0.6)  # heartbeats alone keep the third connection open
            await data.close()
        return states, ids, data.reconnects

    states, ids, reconnects = asyncio.run(run())
    healthy = FeedState.HEALTHY
    assert states == [healthy, FeedState.STALE, healthy, FeedState.DISCONNECTED, healthy]
    assert subscriptions == [["ticker", "trade"]] * 3
    assert ids == ["2", "3"]  # each missed trade once, and none twice
    assert reconnects == 2
