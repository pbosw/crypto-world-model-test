"""Buys one coin once and leaves it alone. Every model must beat this."""

from lab import KEEP, Model


class Hold(Model):
    coin = "BTC"
    share = 1.0

    def decide(self, today):
        return {self.coin: KEEP if self.coin in today.held else self.share}
