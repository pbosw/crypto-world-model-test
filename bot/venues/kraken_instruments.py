"""The trading rules of the pairs at Kraken."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from websockets.asyncio.client import connect

from bot.types.instruments import (
    AssetClass,
    CalendarId,
    FeeSchedule,
    InstrumentSpec,
    InstrumentStatus,
)
from bot.venues.messages import (
    MAX_MESSAGE_BYTES,
    MalformedMessage,
    decode_message,
    number,
    rows,
    text,
)

PUBLIC_URL = "wss://ws.kraken.com/v2"
_STATUS = {
    "online": InstrumentStatus.ACTIVE,
    "reduce_only": InstrumentStatus.REDUCE_ONLY,
    "delisted": InstrumentStatus.DELISTED,
}


def instrument_id_for(symbol: str) -> str:
    return f"{symbol.replace('/', '-')}.SPOT.KRAKEN"


def parse_instruments(
    message: dict[str, Any], symbols: Sequence[str], fees: FeeSchedule, now_ns: int
) -> tuple[InstrumentSpec, ...]:
    data = message.get("data")
    if not isinstance(data, dict):
        raise MalformedMessage("instrument data is not an object")
    pairs = {p.get("symbol"): p for p in rows(data.get("pairs"), "pairs")}
    unknown = [s for s in symbols if s not in pairs]
    if unknown:
        raise ValueError(f"Kraken does not list {', '.join(unknown)}")
    return tuple(
        InstrumentSpec(
            instrument_id=instrument_id_for(symbol),
            asset_class=AssetClass.SPOT,
            venue="KRAKEN",
            venue_symbol=symbol,
            base_asset=text(pairs[symbol], "base"),
            quote_asset=text(pairs[symbol], "quote"),
            price_increment=number(pairs[symbol], "price_increment"),
            quantity_increment=number(pairs[symbol], "qty_increment"),
            min_quantity=number(pairs[symbol], "qty_min"),
            min_notional=number(pairs[symbol], "cost_min"),
            fees=fees,
            calendar=CalendarId.CRYPTO_24_7,
            status=_STATUS.get(text(pairs[symbol], "status"), InstrumentStatus.HALTED),
            valid_from=now_ns,
        )
        for symbol in symbols
    )


async def fetch_kraken_instruments(
    symbols: Sequence[str], fees: FeeSchedule, now_ns: int, *, url: str = PUBLIC_URL
) -> tuple[InstrumentSpec, ...]:
    async with asyncio.timeout(30), connect(url, max_size=MAX_MESSAGE_BYTES) as socket:
        await socket.send('{"method":"subscribe","params":{"channel":"instrument"}}')
        async for raw in socket:
            message = decode_message(raw)
            if message.get("success") is False:
                raise ConnectionError(f"Kraken refused: {message.get('error')}")
            if message.get("channel") == "instrument" and message.get("type") == "snapshot":
                return parse_instruments(message, symbols, fees, now_ns)
    raise ConnectionError("Kraken closed the connection before sending instruments")
