"""World model for crypto, based on arXiv 2612.41421. It trades 44 coins every 15 minutes.

It is trained in four steps. Each step is frozen before the next one starts:

1. encoder.py: turns 15 minutes of one-second candles into 144 numbers.
2. forecaster.py: a transformer that predicts those numbers for the next 15 minutes.
3. head.py: a ridge regression that predicts returns from the forecast and the last view.
4. head.py: a small network that turns this into long and short positions, trained on the Sharpe
   ratio after costs.

candles.py loads the prices, views.py runs them through the encoder, market.py has the coins,
returns and costs, and score.py runs everything.

This is separate from the daily models in lab/ and needs a GPU. `lab tried 44` lists earlier
results."""
