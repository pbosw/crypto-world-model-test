"""The only place that reads system time."""

import time


def monotonic_ns() -> int:
    """For measuring intervals only. It never jumps when the clock is set."""
    return time.monotonic_ns()


class SystemClock:
    def __init__(self, floor_ns: int = 0) -> None:
        """Never returns less than floor_ns, the time of the last journal input."""
        self._last_ns = floor_ns

    def now_ns(self) -> int:
        """If system time moves back, count up by one until it catches up."""
        self._last_ns = max(time.time_ns(), self._last_ns + 1)
        return self._last_ns
