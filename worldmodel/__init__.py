"""The world model of arXiv 2612.41421 for crypto: 44 coins, a decision every 15 minutes.

It learns in four steps, each frozen before the next:

1. encoder.py: a network turns 15 minutes of one-second candles into 144 numbers.
2. forecaster.py: a transformer forecasts the numbers of the next 15 minutes. This is the world.
3. head.py: a ridge makes a first guess of the gain from the forecast and the last view.
4. head.py: a small network makes positions of that, long and short, taught on what is left after
   costs (the Sharpe ratio).

candles.py reads the prices, views.py runs them through the encoder, market.py says which coins
there are, what they earned and what trading them costs, and score.py puts it all together.

It needs a graphics card and 100 GB of candles, so it is not one of the daily models of lab/: the
lab, the paper bot and the phone app cannot run it. What was measured: `lab tried 44`."""
