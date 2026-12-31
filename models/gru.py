"""A GRU that learns how much of each coin to hold, from what is left after costs.

Until 2026-12-28 this model forecast the return of 7 days, and lost to Bitcoin (attempts 9, 12 and
15): it did not learn which coins rise, bought tiny coins, and paid most of its money in costs. Now:

- it learns positions instead of forecasts, on the Sharpe ratio of the whole account after costs;
- ten small networks learn apart, and their average counts, so one lucky start does not;
- it also learns from Kraken's prices since 2013, so it has seen more than one rise and fall;
- it chooses from the 20 most traded coins, and in each it holds less when that coin swings more;
- it invests only as far as Bitcoin is above its averages of 50, 100 and 200 days;
- half of the account does not follow the network but the trend rule of Bitcoin, because the two
  go wrong at different times.

Version 1 had no such half (gru:trend=0,band=0.2). It was chosen on trades until 2023-12-31, and
2024 to 2026 was opened once for it. The half and the wider band were also chosen on trades until
2023, and tested once on 2016 to 2019, with Kraken's prices. 2024 to 2026 was known by then, so it
proves less for them. gru:network=0 is the same without the network: it shows what the network
adds."""

from lab.positions import Positions


class Gru(Positions):
    pass
