# Crypto world model test

> **This is an unfinished test, not a working product.** Do not expect it to work or to make money. It is a personal
> experiment, shared as it is, and nothing here is financial advice.

This project tests trading models on years of crypto prices, and lets one of them trade live prices with fake money.
It never trades real money.

It began with a paper about stocks, **"Learning to Trade Efficiently with Financial World Models"**:
[the paper](https://arxiv.org/abs/2612.41421) and
[its code on GitHub](https://github.com/fin-ai-lab/learning_to_trade_efficiently). We first rebuilt that model as closely as
we could, checked our numbers against the authors' code, and then adapted it to crypto. The code here is our own.

## The most important things

- **The best model is the world model** in `worldmodel/`. It first learns to forecast the market, and only then to trade 44
  coins, every 15 minutes, long and short. In 2022 it had a Sharpe ratio of **2.73 and 2.97** (first and second half),
  when the simpler models all lost.
- **It is promising, not proven.** Its settings were chosen on 2022 too, and it was never scored on other days. An earlier
  version was, on January to September 2023, and failed: -0.07, when simply following the trend had 1.76.
- **It hangs on its encoder**, the network that reads the prices. With encoder `B1` it has the scores above, with `B2`
  1.45 and -1.69. Nobody knows yet why. See [the encoders](#the-encoders).
- **It hangs on low costs.** With a fee of 0.05% for each side of a trade, not 0.02%, it loses.
- **It does not trade yet.** The paper bot runs the simpler daily models. The best of those is `gru`.
- **What comes next:** trade less often, find out if `B1` was a lucky find, and then test on 2023.

Contents: [Parts](#the-parts) · [Start](#start) · [How a model is tested](#how-a-model-is-tested) ·
[Daily models](#the-daily-models) · [World model](#the-world-model) · [Scores](#its-scores) ·
[Encoders](#the-encoders) · [Crypto](#what-had-to-change-for-crypto) · [Changes](#the-changes-that-led-to-these-scores) ·
[Plans](#changes-that-are-planned) · [Improve it](#if-you-want-to-improve-it) ·
[Not done](#what-the-paper-has-and-this-does-not) · [Where to look](#where-to-look)

## The parts

```
prices ──> lab/ + models/ ──> backtests, attempts.jsonl ──┐
                │                                         ├──> phone/ (shows both, and starts them)
                └─ once a day: what to hold ──> bot/ ─────┘
                                                (live prices, fake money)
```

| Folder or file | What it does |
|---|---|
| `lab/` | Replays years of daily prices and shows what a model would have earned after costs. Settings: `lab.toml` |
| `models/` | One file for each daily trading model |
| `worldmodel/` | The world model: 44 coins, a decision every 15 minutes. It stands alone. `encoders/` has two trained encoders |
| `bot/` | The paper bot, the command `sq`: live prices, simulated orders, bookkeeping, recovery after a crash |
| `phone/` | A web app that starts backtests and the bot, and shows their results |
| `config/` | Settings of the bot. `base.toml` holds the limits, `model.toml` a model of the lab, `perps.toml` the perps |
| `deploy/` | Services: one forecast for perps a day, and the paper bot for perps |
| `sql/`, `tools/` | The tables of the bot's ledger, and a maker of test data |
| `tests/` | All tests. `tests/replay/` holds recorded runs that must stay exactly the same |
| `tried.toml` | Every idea and study that was measured, with its scores |
| `attempts.jsonl` | Every backtest on real prices, chained so that none can be removed unseen |
| `var/` | Prices, accounts and reports. Not in Git |

*Perps* are futures without an end date. They can be sold short, and holders pay or receive *funding* every few hours.

**The lab** has one job for each file:

| File | What it does |
|---|---|
| `lab/plug.py`, `lab/forecast.py` | What a model has to look like |
| `lab/data.py`, `lab/features.py` | Daily prices, and ready-made inputs |
| `lab/view.py` | What a model may see on a day. No later day ever reaches it |
| `lab/account.py`, `lab/engine.py` | The money of a test, and the replay: train, trade, train again |
| `lab/bench.py`, `lab/score.py`, `lab/stats.py`, `lab/report.py` | Run a test, judge it, write the report |
| `lab/attempts.py`, `lab/tried.py`, `lab/lock.py` | Remember what was tried, and keep the newest years locked |
| `lab/future.py` | Checks if a model sees the future |
| `lab/positions.py` | The network of `gru` and `gru_calm` |
| `lab/today.py` | What a model wants to hold now, for the paper bot |
| `lab/perps.py`, `lab/perp_book.py` | One forecast a day for perps, without orders, scored later |
| `lab/crew.py`, `lab/keep.py`, `lab/live.py` | Train at the same time, keep trained models, show progress |
| `lab/cli.py` | The commands |

**The bot** is built around a kernel that makes every decision about money. The same inputs always give the same result,
so a run can be replayed from its journal.

| Folder | What it does |
|---|---|
| `bot/kernel/` | Strategies, sizes, risk limits, orders, accounts and the simulated exchange. Reads no clock, file or network |
| `bot/live/` | The running process around it: feeds, missing minutes, control commands |
| `bot/venues/` | Kraken, Binance.US and Coinbase: live prices, trading rules and history |
| `bot/storage/` | The ledger, the journal, prices and backups |
| `bot/types/` | What the parts tell each other |
| `bot/*.py` | The commands, importing prices, alerts and reports |

The lab, the bot and the world model share no code. The bot runs the lab as another program once a day, so a mistake in
a model cannot stop it.

## Start

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). A graphics card is optional: it only trains faster.

```
uv sync                                    # install
uv run python -m lab list                  # the models
uv run python -m lab list gru              # how one of them works, and its settings
uv run python -m lab run ridge             # backtest on random prices: needs no data
uv run python -m lab tried 44              # what was measured before, by word
uv run python -m lab log                   # every backtest on real prices
uv run python -m lab check ridge           # look for mistakes in a model
```

Real prices are not in Git. These commands download them; older prices of Kraken, which the networks also learn from,
come from its free archive with `sq build-daily`.

```
uv run sq import-binance --mode BACKTEST       # global Binance: what models learn from
uv run sq import-binance-us --mode BACKTEST    # Binance.US: what they trade at
uv run python -m lab run ridge --real          # backtest on real prices, kept in the log for good
```

The world model needs a graphics card of 10 GB, and 100 GB on the disk for its candles. The steps in order:

```
uv run python -m worldmodel download       # one-second candles and funding
uv run python -m worldmodel encoder MINE   # only for one of your own: 2.5 hours on an RTX 3080
uv run python -m worldmodel views B1       # every 15 minutes through the encoder: 3 hours
uv run python -m worldmodel score          # teach the rest, and score it on 2022
```

What a step made is kept in `var/worldmodel/`, under a name that changes with the code that made it. So after you change the
forecaster, `score` teaches it again, and after a change of how views are made it asks for new views. Old files stay: 8 GB
for each version of the forecaster. Delete them when you like. The trained
[encoders](#the-encoders) `B1` and `B2` come with the code. One that you teach yourself will score differently.

The bot, the app and the tests:

```
uv run sq run --config config/model.toml --model trend    # the paper bot
uv run python -m phone                     # the app, at http://127.0.0.1:8770
uv run python -m lab perps score           # what came of the daily forecasts for perps
uv run pytest -rx -k known_defect          # the defects that are known and still open
```

## How a model is tested

This is about the daily models of the lab. A model sees the prices up to today and says which share of the account each
coin gets. It learns on at least two years, trades for 91 days, learns again, and so on. It only buys: no borrowing and
no shorts.

- **Costs.** Each trade loses 0.2%, and a large order in a small coin loses more.
- **Three accounts.** Each test also runs with double costs, and with every trade a day late.
- **Dead coins count.** Coins that failed later are in the data.
- **Few looks.** Every backtest on real prices is counted, because the best of many can be the best by luck.
- **Locked years.** Days after 2023-12-31 are for the last test of a finished model. An agent may not open them.

Results below are mostly **Sharpe ratios**: the gain for each unit of risk, for a year. 0 is nothing earned, and higher
is better. An idea *passes* only if its worst random start beats the best start of the old model in every period.
A good backtest does not promise a future gain.

## The daily models

| Model | What it does |
|---|---|
| `hold` | Buys Bitcoin once. Every model must beat it |
| `trend` | Holds Bitcoin while it is above its average of 50 days |
| `ridge` | The simplest model that learns. The tests use it |
| `gru` | Ten small networks learn how much of each coin to hold |
| `gru_calm` | `gru` with less Bitcoin while Bitcoin swings a lot |

`gru` is the best daily model, and the one that the world model has to beat. A GRU is a small network that reads days in
order and remembers what matters. It learns directly on the Sharpe ratio of the whole account after costs. Around it are
fixed rules: only the 20 most traded coins, less of a coin that swings more, less of everything while Bitcoin is below
its averages, and half of the account in the trend of Bitcoin.

On real prices `gru` turned $1,000 into $25,719 with a worst fall of 46% (attempt 19 in `lab log`). Its rules were chosen
on days until 2023, so most of that period flatters it. On 2024 to 2026 alone $1,000 became $1,877, worst fall 29%.

Fifteen ideas to improve `gru` were scored, such as more coins, more inputs, an LSTM and hourly swings. Only one was
kept: less Bitcoin while it swings a lot, which became `gru_calm`. For perps, `lab perps` writes down every day what `gru`
would hold, before anyone knows how it ends.

## The world model

A usual trading network learns straight from gains and losses, which are mostly noise. The paper "Learning to Trade
Efficiently with Financial World Models" ([arXiv 2612.41421](https://arxiv.org/abs/2612.41421)) first teaches a network
to forecast what the market does next, without any gain, cost or position. Only then does a small network learn what to
hold, from those forecasts.

`worldmodel/` is that model for 44 crypto perps, long and short, with a decision every 15 minutes. It is the version that
scored best here. It learns in four steps, and each is frozen before the next:

| Step | File | What it does |
|---|---|---|
| 1. Encoder | `worldmodel/encoder.py` | Turns 15 minutes of one-second candles into 144 numbers. It learns by giving the same answer for two copies of a view whose time is bent differently (LeJEPA) |
| 2. World | `worldmodel/forecaster.py` | A transformer that forecasts the next 15 minutes of a coin, as the encoder would see them, from today and the two days before |
| 3. Ridge | `worldmodel/head.py` | A linear first guess of the gain over the next 4 hours |
| 4. Head | `worldmodel/head.py` | A small network makes positions of it, taught on the Sharpe ratio after spread, fee and funding |

`worldmodel/candles.py` reads the prices, `worldmodel/views.py` runs them through the encoder, `worldmodel/market.py` holds
the coins, gains and costs, and `worldmodel/score.py` runs all of it on 2022.

**What it reads.** The encoder sees 8 numbers for each second: close, average price, high, low, volume bought, volume sold,
total volume and number of trades. The ridge and the head see the forecast of the next view and the encoder's numbers of
the last one, 64 each. The head also sees the spread and swing of the coin, the time of day, and what trading costs now.

**It is research, not a bot.** It needs live one-second data and short positions, so the lab, the paper bot and the phone app
cannot run it. The paper bot uses the daily models above.

### Its scores

Sharpe ratios for 2022, after spread, funding and a fee for each side of a trade. The forecaster, the ridge and the head
learned only from days before each half.

| | First half | Second half |
|---|---|---|
| **World model, fee 0.02%** | **2.73** | **2.97** |
| World model, fee 0.01% | 3.90 | 4.52 |
| World model, fee 0.05% | -0.79 | -1.63 |
| `trend`, with its usual costs | -2.14 | -2.57 |
| `gru` | -1.56 | -2.38 |
| `gru_calm` | -1.36 | -2.24 |

**Read this before you trust them.** These numbers are almost too good, for five reasons:

- **2022 chose the settings.** Dozens of versions were scored on it and the best was kept, so luck is part of the score.
- **The first half is not clean.** The encoder learned from January 2021 to June 2022, so it had already seen the days of
  the first half. It saw prices and volumes, never gains. How much this helped was not measured. The second half does not
  have this problem.
- **An earlier version failed on other days.** From January to September 2023 it scored -0.07 with a fee of 0.02%, when
  `trend` had 1.76, `gru` 1.15 and `gru_calm` 1.11. The version above came later and was never scored on 2023.
- **It hangs on one encoder.** With another one the same model scored 1.45 and -1.69, see below.
- **The costs are partly a guess.** Prices are those of Binance's spot market, not of the perps themselves. Spreads were
  measured on Bybit from January to March 2023 and used for 2021 and 2022 too, with 0.03% for a coin without them. That an
  order moves the price is not counted.

### The encoders

The encoder turns 15 minutes of prices into numbers, and everything after it sees only those. Three were taught:

| | `B1` | `B2` | `B3` |
|---|---|---|---|
| Learned from | The 44 traded coins, January 2021 to June 2022 | 161 coins, January 2019 to June 2022 | The same as `B1`, with another random start |
| Data | 790 months of a coin | 2,668 months of a coin | 790 months of a coin |
| Training steps | 250,000: finished | 250,000: finished | 125,000 of 250,000: stopped halfway |
| Mistake in its own lesson | 0.0011 | 0.0014 | Not finished |
| **Score of the model, 2022** | **2.73 and 2.97** | **1.45 and -1.69** | Never scored |
| Where it is | `worldmodel/encoders/B1.pt` | `worldmodel/encoders/B2.pt` | Not in this repository |

- **`B1` is the one to beat.** Over the whole year it scored 3.45 higher than `B2`, with a standard error of 1.20. That is
  probably more than luck, but the settings were chosen with `B1`, which flatters it.
- **Why `B2` is worse is not known.** It can be the coins that trade little, the older years, about 3.4 times fewer lessons
  for each month of a coin, or only the random start. The positions that come out of the two are not much alike.
- **`B3` was meant to find that out:** if it is as good as `B1`, then `B1` was not a lucky find.
- **To use `B1`:** `uv run python -m worldmodel views B1`, then `uv run python -m worldmodel score`. It should come near 2.73
  and 2.97, which also shows that your setup works. For `B2`: `views B2`, then `score --encoder B2`.
- **To teach one:** `uv run python -m worldmodel encoder NAME` follows the recipe of `B1`. `B2`
  learned in the same way, from more coins and years.

An encoder has 2 million weights, 8 MB. Its file has 27 MB, because the network that only helps it learn is in it too.

### What had to change for crypto

| In the paper: stocks | Here: crypto |
|---|---|
| The exchange opens and closes | A day has 24 hours, and positions run on over midnight |
| Hedged with a fund that follows the market | Hedged with Bitcoin, which is then not traded for itself |
| Shares of $5 and more | Prices are scaled to about $50, or a coin of $0.30 would vanish in a formula of the encoder |
| Quotes with bid and ask | There were none for 44 coins, so volume bought and sold took their place |
| Thousands of stocks | The 44 most traded coins of each quarter, as known at the time, also those that crashed later, such as LUNA |
| Costs are a part of the spread | The spread of each coin, a fee, the funding of perps, and the costs of the hedge |
| In and out in every window | A position stays, and only its change is paid. How fast it moves is learned |

### The changes that led to these scores

In the order in which they were made. All scores are Sharpe ratios after spread and fee.

| Change | Result | Kept? |
|---|---|---|
| 0. Close copy of the paper: 4 coins and Bitcoin as hedge, June 2023 | 4.4 before fees, -13.1 with 0.01%. The signal is real but worth about 0.002% a side | The start |
| 1. Positions last, and only changes are paid | At best 0.5, 1.1 and 0.1 in three months with 0.01% | Yes |
| 2. 44 coins and three years, not 4 coins and half a year | The signal now lasts 4 to 8 hours, not 15 minutes | Yes |
| 3. The head is taught with a higher fee (0.05%) than the 0.01% it was judged on | From at most 0.8 to at most 2.2, with 0.01% | Yes |
| 4. Each day is cut into windows in two ways, and three random starts are averaged | About 1.1 becomes 2.4 | Yes |
| 5. More training, four cuts, and the real spread of each coin | 4.00 on the second half of 2022, **but -0.07 on 2023** | No: too good on the days that chose it |
| 6. From here on both halves of 2022 judge, not one | The same kind of model has -0.01 and 3.34 | Yes |
| 7. Costs are told in units of the market's swing, which fell by two thirds from 2021 to 2023 | 1.83 and 0.77 | Yes, but later it made no real difference |
| 8. All learn from up to 100 coins since 2019 | -1.45 and -0.78 | Only for the world |
| 9. The ridge and the head learn only from the 44 traded coins since 2021 | 2.21 and 2.77 | **Yes: the largest step** |
| 10. Eight random starts, not three | 2.73 and 2.97 | Yes: this is the version in `worldmodel/` |

**The version that failed on 2023, and the best one.** Step 5 was tested on January to September 2023. By quarter it scored
-1.46, -1.15 and 5.27. The best version came later, and differs in this:

| | Failed on 2023 (step 5) | Best (step 10) |
|---|---|---|
| The forecaster learns from | The 44 coins since 2021 | Up to 100 coins since 2019 |
| Training steps of the forecaster | 1,000 | 2,000 |
| Training steps of the head | 4,000 | 2,000 |
| Ways to cut a day into windows | 4 | 2 |
| Random starts, averaged | 3 | 8 |
| The head is told costs | As a plain fee | In units of the market's swing |
| Settings chosen on | The second half of 2022 | Both halves of 2022 |

The encoder, the inputs, the 44 traded coins, the spreads and the fee in training (0.05%) are the same, and both heads
learn from the 44 coins since 2021. What mattered, as the average of both halves of 2022:

- **Shorter training of the head** did most of these: 2.49 with 2,000 steps, 0.34 with 4,000.
- **Eight starts, not three,** did a little: from 2.49 to 2.85.
- **Costs in units of the swing** did nothing that can be told from luck: 2.85 with, 2.77 without.
- **More coins and years for the forecaster** were never tested on their own.

What else was tried, with the scores of the two halves of 2022. None of it is in the best version:

| Idea | Scores | Without the idea |
|---|---|---|
| The head is told higher fees than it pays | 1.29 and 0.10 | 1.83 and 0.77 (step 7) |
| Slow inputs beside the views, such as funding and longer moves | -1.40 and -0.50 | -1.45 and -0.78 (step 8) |
| The same slow inputs, with costs told as a plain fee | 0.27 and 0.49 | -1.45 and -0.78 (step 8) |
| The slow inputs again, now on step 9 | 0.00 and 2.88 | 2.21 and 2.77 (step 9) |
| Costs told as a plain fee, three starts | 1.61 and 1.58 | 2.21 and 2.77 (step 9) |
| The head trains for 4,000 steps, not 2,000 | -0.77 and 1.44 | 2.21 and 2.77 (step 9) |
| The head also learns from 2019 and 2020 | -0.90 and 0.11 | 2.21 and 2.77 (step 9) |
| The head learns from up to 100 coins, not 44 | 2.81 and 1.01 | 2.21 and 2.77 (step 9) |
| Costs told as a plain fee, eight starts | 2.97 and 2.57 | 2.73 and 2.97 (step 10) |
| Another encoder, from 161 coins since 2019 | 1.45 and -1.69 | 2.73 and 2.97 (step 10) |

These were tried only on the second half of 2022, before step 6, unless it says otherwise:

- **Length of the head's training:** 500, 1,000, 2,000 and 4,000 steps. Longer looked better there (3.34 with 2,000, 4.00
  with 4,000), which is why step 5 took 4,000. On both halves it turned out worse.
- **The head is taught with a fee of 0.10%, not 0.05%:** 2.69 in place of 3.53, and with 4,000 steps 3.16 in place of 4.00.
- **The head sees the forecast alone:** 0.95, and 0.64 with the last view beside it. Both after only 500 steps.
- **Length of the forecaster's training:** 300, 1,000 and 3,000 steps forecast 15.1%, 16.0% and 15.6% of the next view.
- **No head, only the ridge and a simple rule for holding:** at best 0.4 with a fee of 0.01%.
- **Learning again until December 2022 before the test on 2023,** not only until June: -0.07 in place of -1.48.
- **At most so much in one coin,** a look back at both halves: worse in the first.

### Changes that are planned

None of these has been scored on new days.

1. **Trade only when it matters.** Costs take about 60% of the gain, much of it for small changes. A look back at 2022
   says: change a position only when it is more than twice the usual size away from its target. That gives 3.74 and 3.70, and
   with a fee of 0.05% 1.01 and -0.11 in place of -0.79 and -1.63. The same 2022 suggested it, so it is an idea, not a result.
2. **Find out if the encoder was lucky.** Teach a third one with the same recipe and another random start:
   `python -m worldmodel encoder B3 --seed 1`. It was stopped halfway. If it scores above 1 on average, the first
   was no lucky find; if not, average several encoders.
3. **Score the first half fairly**, with an encoder that learned only until December 2021.
4. **Finish the paper**, see below.
5. **Then test on 2023.** January to September was opened once, October to December is closed for one last test.

### If you want to improve it

- **First score it as it is**, with `B1`. That is your own starting point.
- **Change one thing**, and look at both halves with eight starts.
- **Know how large luck is.** By luck alone the score of one half can be off by about 2.8, and of the whole year by about 2
  (two standard errors). Two versions on the same days can be told apart sooner, by the difference of their daily gains:
  `score` in `worldmodel/score.py` gives the positions, and `earned` in `worldmodel/market.py` the gain of each day.
- **Every try makes the best one luckier.** Write each down in `tried.toml`, also the bad ones.
- **Leave October to December 2023 closed**, until one version is chosen for the last test.

### What the paper has and this does not

The paper tests three kinds of forecasts on stocks. Its Sharpe ratios after costs, on easily traded stocks from 2015 to
2024 (its table 2): the world model alone 8.55, a model that ranks the gains 6.81, both side by side 9.61.

| In the paper | Here |
|---|---|
| Three forecasters with three heads each, averaged | One forecaster with eight heads. Three times three was **never scored** |
| A second model that learns to rank the gains (*Frozen Return*) | Scored on 4 coins only (-14.3 with a fee of 0.01%), never on 44 |
| Both kinds of features side by side: the best version of the paper | The same: -13.2 on 4 coins, never scored on 44 |
| Everything taught at once on the Sharpe ratio, to compare | -24.5 on 4 coins. Not made for 44 |
| The head sees the forecast alone | Ours also sees the last view. The forecast alone was not scored in the final setup |
| Days cut in 10 ways for the head | 2 ways; 4 were tried |
| Five years to learn from | The encoder learned from 18 months, the head from 12 to 18 |
| Settings chosen on one year, then tested on ten others | Settings chosen on 2022. Only a part of 2023 was opened, for an earlier version |
| Positions below a smallest size are left out | Looked back on 2022: worse in five of six cases, so not used |
| How noisy each lesson is, and how much computing it needs | Only measured on daily prices: at the end of the training the forecast lesson was about as noisy as the Sharpe ratio |

What is missing here has to be written: this repository has no code for it.

### The daily world model, which was dropped

Before this one there was a small version for the lab: daily prices, 17 inputs of our own, a GRU in place of the
transformer, and no encoder. It scored 1.45 and 1.64 (2016 to 2019, 2019 to 2023), and `gru` 1.45 and 1.63. So it was as
good as the simpler model and not better. Six variants of it, such as one with hourly candles, were no better either.
`lab tried world` has all scores.

## Where to look

| You want to | Look at |
|---|---|
| Know if an idea was tried | `lab tried` with a word, or `tried.toml` |
| Compare with the paper | [Its code](https://github.com/fin-ai-lab/learning_to_trade_efficiently) |
| Add a model | One new file in `models/`. `models/trend.py` is the shortest example |
| Change the world model | `worldmodel/head.py` for what to hold, `worldmodel/forecaster.py` for the forecast |
| Change a daily model | Make a new one: the tests fail if a frozen setting of an old one changes |
| Understand a file | The text at its top |
