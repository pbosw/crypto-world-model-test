"""The perps: the last forecast of `lab perps`, what came of all of them, and the prices of now."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx

from lab.perp_book import ACCOUNTS, URL, is_perp, read, worth

from .jobs import Refused


def prices() -> dict[str, list[float]] | None:
    """What each perp costs now at Coinbase, and its change in 24 hours. The page works without."""
    try:
        rows = httpx.get(f"{URL}products", params={"product_type": "FUTURE"}, timeout=5)
        rows.raise_for_status()
        return {
            r["future_product_details"]["contract_root_unit"].removeprefix("1000"): [
                float(r["price"]),
                float(r["price_percentage_change_24h"] or 0) / 100,
            ]
            for r in rows.json()["products"]
            if is_perp(r) and float(r["price"] or 0) > 0
        }
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
        return None


def forecasts(path: Path, now: Mapping[str, list[float]] | None) -> dict[str, Any] | None:
    """wanted: for each coin its share, below zero for a short, and how its price moved since.
    worth: what $1,000 became at each forecast, after costs and funding."""
    try:
        book = read(path)
        if not book:
            return None
        new, now = book[-1], now or {}
        moved = {n: now[n][0] / p.price - 1 for n, p in new.perps.items() if n in now}
        each = {
            a: sorted(new.wanted[a].items(), key=lambda x: (-abs(x[1]), x[0])) for a in ACCOUNTS
        }
        made = [f.made.timestamp() for f in book]
        return {
            "made": made[-1],
            "wanted": {a: [[n, s, moved.get(n)] for n, s in each[a]] for a in ACCOUNTS},
            "worth": {
                a: [[t, 1000 * float(v)] for t, v in zip(made, worth(book, a), strict=True)]
                for a in ACCOUNTS
            },
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise Refused(f"the forecasts could not be read: {error}") from error
