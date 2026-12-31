# Crypto world model test

This is an unfinished experiment. Do not expect it to work or to make money.

I am testing whether a trading model made for US stocks can also work for crypto. The model comes from the paper
[Learning to Trade Efficiently with Financial World Models](https://arxiv.org/abs/2612.41421). The authors published
[their code on GitHub](https://github.com/fin-ai-lab/learning_to_trade_efficiently). I used it to check my own version, and
then changed that version for crypto.

A world model learns to predict what the market does next. A second, smaller model then uses those predictions to trade.

## Results so far

The scores below are Sharpe ratios: the profit compared with the risk, per year. Below 0 is a loss, and higher is better.
They include estimated costs. For the world model, these include a fee of 0.02% for each purchase or sale.

| Model | January to June 2022 | July to December 2022 |
|---|---|---|
| World model | 2.73 | 2.97 |
| Simple rule that follows the Bitcoin trend | -2.14 | -2.57 |

These scores look good, but they are probably too high:

- I chose the settings by testing dozens of versions on 2022, the same year as the scores.
- An earlier version scored 4.00 on the second half of 2022, but -0.07 on January to September 2023. The simple rule scored
  1.76 there. I have not tested the current version on 2023.
- The model loses money if the fee is 0.05%. It then scores -0.79 and -1.63.
- One part of the model, the encoder, was trained on prices up to June 2022. So it had already seen the first test period.
- The costs are estimates. I used spot prices, although the model trades perpetual futures. I measured the gap between buying
  and selling prices in early 2023, not in 2022. I also ignored that a large order moves the price.

## How the model works

Every 15 minutes, the model decides how much to hold of each of 44 coins. It can bet on a rise or a fall. It uses Bitcoin to
cancel out moves of the whole market.

The model has four parts. Each part is trained before the next one starts:

1. **Encoder** (`worldmodel/encoder.py`): summarizes 15 minutes of prices and volumes in 144 numbers.
2. **World model** (`worldmodel/forecaster.py`): predicts the summary of the next 15 minutes.
3. **First guess** (`worldmodel/head.py`): estimates the profit of each coin over the next 4 hours.
4. **Trading model** (also in `worldmodel/head.py`): decides how much to hold. It learns from the profit after costs.

## What I changed for crypto

| In the paper | In this version |
|---|---|
| Buys and sells everything again every 15 minutes | Keeps its positions and only pays for changes, because fees are too high |
| Stops when the stock market closes | Trades day and night |
| Uses a market index to cancel out market moves | Uses Bitcoin |
| Reads the best buying and selling prices | Reads how much was bought and sold, because I did not have those prices |
| Trades thousands of stocks | Trades the 44 most traded coins of each quarter, including coins that crashed later |

## What I tried

These changes led to the current version, in this order. Two scores are for the first and second half of 2022.

| Change | Score |
|---|---|
| Copied the paper closely, with 4 coins in June 2023 | 4.4 without fees, -13.1 with a 0.01% fee |
| Kept positions instead of trading everything again | At best 0.1 to 1.1 with a 0.01% fee, April to June 2023 |
| Used 44 coins and three years of data | No single score. Predictions stayed useful for 4 to 8 hours, not 15 minutes |
| Trained the trading model for longer | 4.00 on the second half of 2022, then -0.07 on 2023 |
| Told the trading model how large costs are compared with price moves | 1.83 and 0.77 |
| Trained every part on up to 100 coins since 2019 | -1.45 and -0.78 |
| Used those extra coins and years for the world model only | 2.21 and 2.77 |
| Averaged 8 training runs instead of 3 | 2.73 and 2.97 |

These changes did not help:

| Change | Score with it | Score without it |
|---|---|---|
| Trained the trading model twice as long | -0.77 and 1.44 | 2.21 and 2.77 |
| Added slower information, such as price moves over longer periods | 0.00 and 2.88 | 2.21 and 2.77 |
| Trained the trading model on 2019 and 2020 too | -0.90 and 0.11 | 2.21 and 2.77 |
| Trained the trading model on up to 100 coins | 2.81 and 1.01 | 2.21 and 2.77 |
| Told the trading model that fees are higher than they are | 1.29 and 0.10 | 1.83 and 0.77 |

Luck alone can change the score of half a year by about 2.8. Small differences in these tables mean little. The file
`tried.toml` has more details.

## The encoders

The score depends strongly on which encoder the model uses. I trained two:

| | B1 | B2 |
|---|---|---|
| Coins it learned from | The 44 traded coins | 161 coins |
| Period it learned from | January 2021 to June 2022 | January 2019 to June 2022 |
| Training steps | 250,000 | 250,000 |
| Score of the whole model | 2.73 and 2.97 | 1.45 and -1.69 |

I do not know why B2 scores lower. The cause may be the extra coins, the older data, less training for each coin, or luck.
I started training a third encoder, B3, to find out if B1 was a lucky result. It is half finished.

The trained encoders are not in this repo. You need to train your own, so your scores will be different.

## What still needs to be done

1. Finish B3 and compare it with B1.
2. Train an encoder on data up to December 2021, to test the first half of 2022 fairly.
3. Skip small trades to save costs. On 2022 this would have scored 3.74 and 3.70, but I also got the idea from 2022.
4. Add what is missing from the paper:
   - The paper averages three world models with three trading models each. This version has one world model and eight
     trading models.
   - The paper's best version also uses a second model, which predicts profits directly. I only tested that with 4 coins,
     and it lost money.
5. Test the final version on January to September 2023. Keep October to December 2023 for one last test.

## How to run it

You need:

- [uv](https://docs.astral.sh/uv/), which installs Python and everything else
- an NVIDIA graphics card with about 10 GB of memory
- about 25 GB of free disk space, plus room for your data
- Linux, or WSL on Windows
- your own price data

Put your data in `var/worldmodel/`:

- **Prices:** one file for each coin and month, such as `candles/BTC/2021-01.parquet`. Each row is one second.
- **Funding payments:** one file, `funding.json`. For each coin, it lists the time of each payment and the rate,
  such as `{"ADA": [[1579449600, 0.0001]]}`. The time is in seconds since 1970.

The Parquet files need these columns:

| Column | Meaning |
|---|---|
| `k` | Seconds since the start of the month |
| `o`, `h`, `l`, `c` | Open, high, low and close price |
| `v`, `q` | Volume in coins, and in dollars |
| `n` | Number of trades |
| `b` | Volume bought, in coins |

The list of coins for each quarter is in `worldmodel/coins.json`. Bitcoin must be included.

Then run these commands in this order:

```
uv sync                                  # install
uv run python -m worldmodel encoder B1   # train an encoder, about 2.5 hours on an RTX 3080
uv run python -m worldmodel views B1     # run the prices through the encoder, about 3 hours
uv run python -m worldmodel score        # train the other parts and show the scores for 2022
```

I have only used this with my own data, so you may run into problems.

## Data credit

The prices behind the world model's results come from [Binance Vision](https://data.binance.vision/), under the
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license and
[Binance's own terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md). I turned them into
scores and averages. The price files are not in this repo. Binance has no part in this project and does not endorse it.

## Other code in this repo

The rest of the code is older and separate from the world model. It tests simpler models that trade once a day:

- `models/` has the simpler models.
- `lab/` tests them on past prices.
- `bot/` runs them on live prices with fake money.
- `phone/` is a web app that shows the results. Start it with `uv run python -m phone`, then open
  [http://127.0.0.1:8770](http://127.0.0.1:8770) on the same computer.

To try a test, run `uv run python -m lab run ridge`. It uses random prices, so you need no data.
