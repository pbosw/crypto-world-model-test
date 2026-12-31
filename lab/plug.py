"""The plug. A model is one file in models/ with one class that says how much of each coin it wants.

class MyModel(Model):
    days = 20                      # a setting: change it with  lab run my_model:days=50

    def train(self, past): ...     # optional: learn from everything up to now
    def decide(self, today):       # every day: the share of the account for each coin
        return {"BTC": 0.3}        # a coin that is not named is sold; the rest is cash
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .features import FeatureTable

type Floats = NDArray[np.float64]
KEEP = float("nan")  # leave this coin as it is today, without trading
MODELS = Path(__file__).resolve().parents[1] / "models"


@dataclass(frozen=True)
class Past:
    """Everything that was known at the close of one day. The last row is that day.

    An unknown price is NaN, never zero. Later days are not in here, so a model cannot see them."""

    day: date
    names: tuple[str, ...]  # one for each column
    close: Floats  # days x coins, in dollars
    usd: Floats  # days x coins, the dollars traded that day
    coins: tuple[str, ...]  # with a price today, the most traded first
    held: Mapping[str, float]  # the share of the account in each coin now
    cost: float  # the part of a small trade that is lost
    table: FeatureTable
    ohl: Floats | None = None  # days x coins x 3: open, high and low
    # The dollars traded on a normal day where we trade, for each of the coins above.
    usual: Mapping[str, float] = field(default_factory=dict[str, float])
    push: float = 0.0  # lost on top of cost by an order as large as that; less if smaller
    worth: float = 0.0  # the account now, in dollars
    # days x coins: had a price that day where we trade. For a choice made on an earlier day.
    here: NDArray[np.bool_] | None = None

    def closes(self, coin: str, days: int) -> Floats | None:
        """The last closes, oldest first. None if one of them is unknown."""
        if coin not in self.names or len(self.close) < days:
            return None
        found = self.close[-days:, self.names.index(coin)]
        return found if np.isfinite(found).all() else None

    def cost_of(self, coin: str, share: float) -> float:
        """The part that is lost of one order for this share of the account. Without any trading
        there is no price that such an order would get."""
        usual = self.usual.get(coin, 0.0)
        if usual <= 0:
            return math.inf if self.push else self.cost
        return self.cost + self.push * math.sqrt(share * self.worth / usual)

    def features(self) -> Floats:
        """days x coins x features (lab/features.py). NaN where a coin was too small or too new."""
        return self.table.until(len(self.close))


class Model:
    """The settings of a model are its class attributes."""

    _quick: ClassVar[
        Mapping[str, Any]
    ] = {}  # settings for a short training, where only its inputs matter
    _threads = 1  # that its training uses, so that not too many are trained at the same time
    _card = False  # its training uses the graphics card, if there is one

    def __init__(self, **settings: Any) -> None:
        for name, value in settings.items():
            if name not in self.defaults():
                known = ", ".join(self.defaults()) or "none"
                raise ValueError(f"{type(self).__name__} has no setting {name!r}. It has: {known}")
            kind = type(self.defaults()[name])
            if kind is bool:
                value = str(value).lower() in ("1", "true", "yes")
            setattr(self, name, kind(value))

    @classmethod
    def defaults(cls) -> dict[str, Any]:
        found: dict[str, Any] = {}
        for part in reversed(cls.__mro__):
            for name, value in vars(part).items():
                if not name.startswith("_") and isinstance(value, bool | int | float | str):
                    found[name] = value
        return found

    def settings(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.defaults()}

    def train(self, past: Past) -> None:
        """Called before the first day and again every few months, each time on a new model."""

    def decide(self, today: Past) -> Mapping[str, float]:
        raise NotImplementedError


def available(folder: Path = MODELS) -> tuple[str, ...]:
    return tuple(sorted(p.stem for p in folder.glob("*.py") if not p.name.startswith("_")))


def _module(name: str, path: Path) -> ModuleType:
    """Once for each content of the file: a trained model can only be copied while its class is the
    one that is loaded."""
    source, full = path.read_bytes(), f"models_{name}"
    before = sys.modules.get(full)
    if before is not None and vars(before).get("_loaded") == (str(path), source):
        return before
    spec = importlib.util.spec_from_file_location(full, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module  # so that a trained model can come from another process
    try:
        spec.loader.exec_module(module)
    except (ImportError, OSError) as error:
        raise ValueError(f"models/{name}.py cannot start: {error}.") from error
    vars(module)["_loaded"] = (str(path), source)
    return module


def about(text: str, folder: Path = MODELS) -> str:
    """What the file of a model says about it."""
    load(text, folder)  # refuses what is not there
    source = (folder / f"{text.partition(':')[0]}.py").read_text(encoding="utf-8")
    return ast.get_docstring(ast.parse(source)) or ""


def load(text: str, folder: Path = MODELS) -> tuple[type[Model], dict[str, Any]]:
    """Reads  name  or  name:setting=value,setting=value . Returns the class and its settings."""
    name, _, rest = text.partition(":")
    if name not in available(folder):
        raise ValueError(f"there is no models/{name}.py. There is: {', '.join(available(folder))}")
    module = _module(name, folder / f"{name}.py")
    found = [
        c
        for c in vars(module).values()
        if isinstance(c, type) and issubclass(c, Model) and c.__module__ == module.__name__
    ]
    if len(found) != 1:
        raise ValueError(f"models/{name}.py must hold exactly one model, not {len(found)}")
    settings: dict[str, Any] = {}
    for part in filter(None, rest.split(",")):
        key, equals, value = part.partition("=")
        if not equals:
            raise ValueError(f"write settings as {name}:setting=value, not {part!r}")
        settings[key.strip()] = value.strip()
    return found[0], found[0](**settings).settings()
