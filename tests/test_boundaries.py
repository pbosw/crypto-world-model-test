"""What the parts of the bot may use, and that nothing in it is random. It reads the source only."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# What each part of the bot may import of the others. "bot" is every module beside the folders.
PARTS: dict[str, set[str]] = {
    "types": set(),
    "kernel": {"types"},
    "storage": {"types", "kernel"},
    "venues": {"types"},
    "live": {"types", "kernel", "storage"},
    "bot": {"types", "kernel", "storage", "venues", "live", "bot"},
}
BANNED_IMPORTS = {"lab", "models", "orjson", "pickle", "dill", "cloudpickle"}
# The kernel gives the same result every time, so nothing from outside may reach it.
OUTSIDE = {"asyncio", "httpx", "io", "os", "pathlib", "polars", "socket", "sqlite3", "subprocess",
           "threading", "time", "urllib", "websockets"}  # fmt: skip
CLOCK_FILE = "bot/live/system_clock.py"
BANNED_CALLS = {
    "time.time",
    "time.time_ns",
    "datetime.now",
    "datetime.utcnow",
    "datetime.datetime.now",
    "datetime.datetime.utcnow",
    "date.today",
    "datetime.date.today",
    "uuid.uuid1",
    "uuid.uuid4",
    "os.urandom",
    "numpy.random.seed",
    "np.random.seed",
}


def sources() -> Iterator[tuple[str, Path]]:
    for path in sorted((ROOT / "bot").rglob("*.py")):
        folder = path.relative_to(ROOT / "bot").parts[0]
        yield folder if (ROOT / "bot" / folder).is_dir() else "bot", path


def part_of(module: str) -> str:
    """The part that bot.x.y belongs to."""
    name = [*module.split("."), ""][1]
    return name if name in PARTS else "bot"


def dotted(node: ast.expr) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def problems(part: str, relative: str, text: str) -> list[str]:
    found: list[str] = []

    def add(node: ast.stmt | ast.expr, what: str) -> None:
        found.append(f"{relative}:{node.lineno} {what}")

    for node in ast.walk(ast.parse(text)):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                add(node, "write the whole name: from bot. ...")
            names = [node.module or ""]
            if node.module == "bot":
                names = [f"bot.{alias.name}" for alias in node.names]
        for name in names:
            assert isinstance(node, ast.Import | ast.ImportFrom)
            top = name.split(".")[0]
            if top == "bot" and part_of(name) not in PARTS[part] | {part}:
                add(node, f"{part} must not import {name}")
            if top in BANNED_IMPORTS or (part == "kernel" and top in OUTSIDE):
                add(node, f"{name} is banned in {part}")
        if isinstance(node, ast.Call) and relative != CLOCK_FILE:
            call = dotted(node.func)
            unseeded = call.startswith("random.") and (call != "random.Random" or not node.args)
            if call in BANNED_CALLS or unseeded:
                add(node, f"{call} is banned; inject Clock or RNG")
    return found


def test_source_tree_follows_the_rules() -> None:
    found: list[str] = []
    seen = set()
    for part, path in sources():
        assert part in PARTS, f"add {part} to PARTS"
        seen.add(part)
        found += problems(part, str(path.relative_to(ROOT)), path.read_text(encoding="utf-8"))
    assert seen == PARTS.keys()
    assert found == []
