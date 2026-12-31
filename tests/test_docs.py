"""A document is read by hand and goes out of date without a sound. So there are few, and what they
say about the code is checked here."""

import re
import shlex
import subprocess

import pytest

from bot.cli import parser as sq
from lab import cli
from lab.plug import MODELS, load
from worldmodel.__main__ import parser as worldmodel

ROOT = MODELS.parent
# With the most characters that each may have. What an agent always reads must be short. README.md
# is the overview for a person who is new here (the owner, 2026-12-30). Before you add one: can a
# test, a type, tried.toml or a docstring say it?
DOCUMENTS = {"README.md": 27000, "AGENTS.md": 500, "phone/coins/README.md": 500}


def tracked() -> list[str]:
    git = ["git", "ls-files", "--cached", "--others", "--exclude-standard"]
    found = subprocess.run(git, cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [name for name in found.splitlines() if (ROOT / name).exists()]


def commands() -> list[str]:
    found = []
    for name in ("README.md", "AGENTS.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        found += re.findall(r"uv run ([^#`\n]+)", text)
    return [re.sub(r"\[.*?\]", "", c).strip() for c in found]


def test_there_are_few_documents_and_they_are_short() -> None:
    found = {name: len((ROOT / name).read_text()) for name in tracked() if name.endswith(".md")}
    assert found.keys() == DOCUMENTS.keys()
    assert {n: size for n, size in found.items() if size > DOCUMENTS[n]} == {}


@pytest.mark.parametrize("command", commands())
def test_every_command_in_a_document_works(command: str) -> None:
    words = shlex.split(command)
    if words[:3] == ["python", "-m", "lab"]:
        args = cli.parser().parse_args(words[3:])
        models = getattr(args, "models", None) or [getattr(args, "model", None)]
        for model in filter(None, models):
            load(model)
    elif words[:3] == ["python", "-m", "worldmodel"]:
        worldmodel().parse_args(words[3:])
    elif words[0] == "sq":
        args = sq().parse_args(words[1:])
        assert getattr(args, "config", None) is None or (ROOT / args.config).exists()
    elif words[0] == "pytest":
        assert words[1:] == ["-rx", "-k", "known_defect"]
        tests = [n for n in tracked() if "/test_" in n and "known_defect" in (ROOT / n).read_text()]
        assert tests
    else:
        assert words == ["python", "-m", "phone"]


def test_every_file_that_is_named_exists() -> None:
    lost = []
    for name in tracked():
        if not name.endswith((".md", ".py", ".toml", ".sh")):
            continue
        text = (ROOT / name).read_text(encoding="utf-8")
        named = re.findall(
            r"(?<![\w./-])((?:bot|lab|worldmodel|models|config|phone|tests|tools)/[\w/.-]+\.\w+)",
            text,
        )
        named += re.findall(r"(?<!:)\b[A-Z_]+\.md\b", text)  # commit:FILE.md is one from Git
        lost += [f"{name}: {n}" for n in set(named) if not (ROOT / n).exists()]
    assert lost == []
