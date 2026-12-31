"""Tier 1 tests for the SQLite schemas."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pytest

from bot.types.kernel import IncidentKind, Severity
from bot.types.orders import OrderEventKind, OrderState
from bot.types.portfolio import LedgerAccount, LedgerTxnKind
from bot.types.risk import KillCommand, KillTrigger

SQL = Path(__file__).resolve().parents[1] / "sql"
SHA = "a" * 64
UID = "00000000-0000-4000-8000-000000000001"


def open_db(name: str) -> sqlite3.Connection:
    db = sqlite3.connect(":memory:", isolation_level=None)
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript((SQL / name).read_text(encoding="utf-8"))
    return db


def core_with_fill() -> sqlite3.Connection:
    db = open_db("core_0001.sql")
    db.execute(
        "INSERT INTO runs VALUES ('r1','PAPER_SIM','paper-main','abc','{}',?,1,7,0,0,NULL,NULL)",
        (SHA,),
    )
    db.execute(
        "INSERT INTO orders VALUES (?,'r1','s','BTC-USD.SPOT.KRAKEN','BUY','STRATEGY','FILLED',"
        "'1','1','100',NULL,'{}','',0,1)",
        (UID,),
    )
    db.execute(
        "INSERT INTO fills VALUES ('KRAKEN','f1',?,'BTC-USD.SPOT.KRAKEN','BUY','100','1','TAKER',"
        "'USD','0.8',1,1)",
        (UID,),
    )
    return db


@pytest.mark.parametrize(
    ("name", "enums"),
    [
        (
            "core_0001.sql",
            [
                OrderState,
                OrderEventKind,
                LedgerAccount,
                LedgerTxnKind,
                IncidentKind,
                Severity,
                KillCommand,
                KillTrigger,
            ],
        ),
    ],
)
def test_schema_lists_every_contract_enum_value(name: str, enums: list[type]) -> None:
    text = (SQL / name).read_text(encoding="utf-8")
    # The same word can be in the list of another column, so one list must hold them all.
    lists = [set(re.findall(r"'(\w+)'", x)) for x in re.findall(r"\bIN \(([^)]*)\)", text)]
    for enum in enums:
        assert any({m.value for m in enum} <= x for x in lists), enum.__name__  # type: ignore[attr-defined]


def test_live_mode_cannot_be_stored() -> None:
    db = open_db("core_0001.sql")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            "INSERT INTO runs VALUES ('r1','LIVE','a','abc','{}',?,1,7,0,0,NULL,NULL)", (SHA,)
        )


def test_history_is_append_only_and_fills_are_unique() -> None:
    db = core_with_fill()
    for statement in (
        "UPDATE fills SET price = '1'",
        "DELETE FROM fills",
        "DELETE FROM orders",
        "INSERT INTO fills SELECT * FROM fills",
        "UPDATE orders SET state = 'LOST'",
    ):
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(statement)
    db.execute("UPDATE orders SET reason = 'ok'")
