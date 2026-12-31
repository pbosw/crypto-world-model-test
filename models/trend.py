"""In a coin while its close is above its own average, otherwise in cash.

Detzel and others (2021), equation 9, for 5, 10, 20, 50 or 100 days. Do not search for others."""

from lab import KEEP, Model


class Trend(Model):
    coin = "BTC"
    days = 50
    share = 1.0

    def decide(self, today):
        closes = today.closes(self.coin, self.days)
        if closes is None:
            return {self.coin: KEEP}
        if closes[-1] <= closes.mean():
            return {}
        return {self.coin: KEEP if self.coin in today.held else self.share}
