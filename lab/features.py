"""Ready-made inputs for models that learn: 16 numbers for each coin and day, from daily prices."""

from __future__ import annotations

import numpy as np

from .plug import Floats

WINDOW = 29  # closes that one row needs
SMALLEST_GROUP = 5  # a place among fewer coins says little
_RANKED = (
    "ret_7", "ret_14", "ret_28", "vol_28", "from_high_28", "dollars_28", "volume_ratio",
    "ret_1", "from_average_20", "illiquidity_28", "beta_28", "alpha_28",
)  # fmt: skip
# rank_ is the place among the coins of that day, from -0.5 (lowest) to 0.5 (highest).
# The other four describe the whole market, except vol_28, which is the coin's own.
NAMES = (*(f"rank_{n}" for n in _RANKED), "btc_ret_28", "btc_vol_28", "rising_share", "vol_28")


def places(values: Floats) -> Floats:
    """Equal values share the middle of their places."""
    ordered = np.sort(values)
    left = np.searchsorted(ordered, values, side="left")
    right = np.searchsorted(ordered, values, side="right")
    return np.asarray((left + right - 1) / 2 / (len(values) - 1) - 0.5, dtype=np.float64)


def one_day(close: Floats, usd: Floats, btc: int) -> Floats:
    """The features of the newest of 29 days, for every coin."""
    found = np.full((close.shape[1], len(NAMES)), np.nan)
    known = np.isfinite(close).all(axis=0) & (np.nan_to_num(usd) > 0).all(axis=0)
    good = np.flatnonzero(known)
    c, d = close[:, good], usd[:, good]
    moves = np.diff(np.log(c), axis=0)
    moving = moves.std(axis=0) > 0
    good, c, d, moves = good[moving], c[:, moving], d[:, moving], moves[:, moving]
    if len(good) < SMALLEST_GROUP or btc not in good:
        return found
    row = int(np.flatnonzero(good == btc)[0])
    volume, market = d / c, moves[:, row]
    apart = market - market.mean()
    total = moves.sum(axis=0)
    beta = apart @ moves / (apart @ apart)
    volatility = moves.std(axis=0, ddof=1) * np.sqrt(365)
    raw = {
        "ret_1": moves[-1],
        "ret_7": np.log(c[-1] / c[-8]),
        "ret_14": np.log(c[-1] / c[-15]),
        "ret_28": np.log(c[-1] / c[0]),
        "vol_28": volatility,
        "from_high_28": np.log(c[-1] / c[1:].max(axis=0)),
        "from_average_20": np.log(c[-1] / c[-20:].mean(axis=0)),
        "dollars_28": np.median(d[1:], axis=0),
        "volume_ratio": volume[-1] / volume[1:].mean(axis=0),
        "illiquidity_28": (np.abs(moves) / d[1:]).mean(axis=0),
        "beta_28": beta,
        "alpha_28": total - beta * market.sum(),
    }
    same = (raw["ret_28"][row], volatility[row], float((raw["ret_28"] > 0).mean()))
    columns = [places(raw[n]) for n in _RANKED] + [np.full(len(good), v) for v in same]
    found[good] = np.stack([*columns, volatility], axis=1)
    return found


class FeatureTable:
    """Works out each day once. It reads the prices that the replay has shown so far."""

    def __init__(self, close: Floats, usd: Floats, names: tuple[str, ...]) -> None:
        self._close, self._usd = close, usd
        self._btc = names.index("BTC") if "BTC" in names else -1
        self._done = WINDOW - 1
        self._found: Floats | None = None  # large, so only for a model that asks

    def again(self, row: int) -> None:
        """The prices from this row on have changed."""
        self._done = max(min(self._done, row), WINDOW - 1)

    def until(self, days: int) -> Floats:
        if self._found is None:
            self._found = np.full((*self._close.shape, len(NAMES)), np.nan)
        for row in range(self._done, days):
            window = slice(row + 1 - WINDOW, row + 1)
            self._found[row] = one_day(self._close[window], self._usd[window], self._btc)
        self._done = max(self._done, days)
        shown = self._found[:days].view()
        shown.flags.writeable = False
        return shown
