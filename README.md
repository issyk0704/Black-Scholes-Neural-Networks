# Black-Scholes & Neural Networks

[![CI](https://github.com/issyk0704/Black-Scholes-Neural-Networks/actions/workflows/ci.yml/badge.svg)](https://github.com/issyk0704/Black-Scholes-Neural-Networks/actions/workflows/ci.yml)

A desktop app and Python package for pricing options on index futures, FX, metals, Treasuries
and stocks, using Black-Scholes-family models and neural networks trained on real option chains.
It tests whether a network can price options more accurately than Black-Scholes.

Originally my final-year project; rebuilt in 2026 with corrected models, current data, futures and
FX markets, and a new interface.

![Option chain tab](docs/screenshots/chain.png)

## What it does

| Tab | |
|---|---|
| **Pricer** | Price and all five Greeks for any contract, updating as you type, under Black-Scholes-Merton (stocks, ETFs), Black-76 (futures) or Garman-Kohlhagen (FX). Loading a market fills in the price, the 13-week T-bill rate, the carry (dividend yield, or the foreign rate implied from FX futures) and 30-day historical volatility, and picks the right model. Includes an implied-volatility solver and charts of price and Greeks against spot or volatility. |
| **Market** | Price or yield history with 50/200-day moving averages, 30/60-day realised volatility against the matching implied-vol index (VXN, VIX, VXD, GVZ, MOVE), and the distribution of daily moves. Yields are measured in basis points. |
| **Option chain** | Fetches every listed expiry from Yahoo Finance (an ETF proxy for futures and FX markets). Each contract is shown with its bid/ask, implied vol, the Black-Scholes price and the neural-network price, and network prices that land inside the bid-ask spread are highlighted. The chart shows the market's volatility smile against the network's. Every fetch is saved as a dated snapshot, so the training set grows over time. |
| **Moves & gamma** | Implied moves for every expiry (ATM straddle and one-standard-deviation range) and dealer gamma levels (net gamma, gamma flip, call wall, put wall) for SPX, NDX and RUT index options, their ETFs (SPY, QQQ, IWM, DIA) or any stock, with every level converted to the futures we trade (ES, NQ, RTY, YM). |
| **Neural network** | Trains on any set of saved snapshots, reports test-set accuracy against two Black-Scholes benchmarks, plots errors by asset class, moneyness and expiry, and saves or loads models. |

## Markets

The watchlist is defined in [`src/bsnn/instruments.py`](src/bsnn/instruments.py). Adding a market means adding one line there.

Yahoo Finance has prices for futures, FX and yields but **no option chains** for them. For training
data, each market uses the options of a listed ETF that tracks it (its "options proxy"). For index
futures the proxy's smile is almost the same as the real one (SPY and ES track the same index). For
bonds it is only indicative, because TLT and ZB have different durations.

| Market | Price data | Pricing model | Options proxy |
|---|---|---|---|
| NQ, ES, YM, RTY | NQ=F, ES=F, YM=F, RTY=F | Black-76 | QQQ, SPY, DIA, IWM |
| GC / XAUUSD, SI / XAGUSD | GC=F, SI=F (Yahoo has no spot metals feed) | Black-76 | GLD, SLV |
| ZB, ZT, ZN | ZB=F, ZT=F, ZN=F | Black-76 | TLT, SHY*, IEF |
| US02Y, US10Y, US30Y | FRED DGS2, ^TNX, ^TYX | (yields, not option underlyings) | SHY*, IEF, TLT |
| DXY | DX-Y.NYB (index, no DX futures) | Black-76 | UUP* |
| EU, GU | EURUSD=X, GBPUSD=X; foreign rate from 6E=F, 6B=F | Garman-Kohlhagen | FXE*, FXB* |

\* Thin proxies, with only a few expiries and strikes. Their results should be treated with caution.

US02Y comes from the Federal Reserve's FRED database instead of Yahoo. Yahoo's only 2-year
series (2YY=F) barely trades and shows stale prints that look like 30 bp daily moves. FRED's
figure is official but published one business day late.

### Implied moves and gamma levels

![Moves & gamma tab](docs/screenshots/levels.png)

**Implied move** is the size of move the options market is pricing, not its direction. It is
read straight from the quotes for each expiry:

- **Straddle:** the at-the-money call plus put, roughly the expected absolute move.
- **One-standard-deviation (1σ) move:** spot × ATM implied vol × √(time). Price should stay inside
  this range about 68% of the time if returns were normally distributed. The straddle is about 0.8 of it.
- **One-day move:** the nearest expiry's ATM implied vol ÷ √252.

**Gamma levels** estimate how much dealers must buy or sell per 1% move to stay hedged, adding up
gamma × open interest across every strike. They rest on the common assumption that dealers hold the
calls customers sell and the puts customers buy, which isn't always true, so treat them as a guide:

- **Net gamma:** positive means dealers sell rallies and buy dips, damping moves. Negative means they
  chase moves, amplifying them.
- **Gamma flip:** the price at which net gamma changes sign.
- **Call wall / put wall:** the strikes with the most call or put gamma, which often act as resistance
  or support.

For NQ, ES and RTY the tab offers the cash-index options (NDX, SPX, RUT) as well as the ETFs. These
are where most index gamma sits, and they are European-style, which suits the models. Levels are
converted to futures points using the futures/underlying price ratio on the snapshot day. Open
interest is only published during and after the US session, so fetch chains after 14:30 UK.

### Posting the levels to Discord

`bsnn-levels` turns the newest saved snapshots from before today into one Discord card per market.
The gamma levels add up the index and ETF options of the same day: **NQ from NDX + QQQ, ES from
SPX + SPY, YM from DIA** (Yahoo's Dow index options are too thin). SPX alone holds about 90% of
S&P 500 options notional, so ES levels from SPY by itself missed most of the positioning. The index
chain is restated in the ETF's prices (strikes × ETF/index, with the contract size scaled the
other way so each contract keeps its dollar gamma), then the levels convert to futures at the
futures/ETF ratio. Each card has three columns, **today**, **this week** (to Friday) and **this
month** (to its last weekday). Each column is a **price ladder**: its mood (🟢 **calm**: positive
gamma, moves tend to snap back; 🔴 **fast**: negative gamma, moves tend to run), then every price
top to bottom, as on the chart, each saying what it is, with **◀ PRICE NOW** marked:

```
**28,119**  Outer high · rarely reached
**28,087**  Expected high
**28,018**  Ceiling · may stall here (busy strike)
**27,964**  ◀ PRICE NOW
**27,812**  Floor · may bounce here (busy strike)
**27,810**  Outer low · rarely reached
```

All prices are futures points (the card names the contract, e.g. "In NQ Dec 26 prices"); the ETF's
own levels stay in the record but off the card, being in a different unit. A "💡 How to read" box
ends the last card. The ladder holds:

- the **ceiling** (call wall), **pivot** (gamma flip) and **floor** (put wall), from **only the
  options expiring by the end of that column**: the positioning dealers must hedge before that
  candle closes; longer-dated options belong to the later columns. Ceiling and floor are always
  above and below price; the pivot can sit anywhere (with none within ±15%, the column says the
  whole area is fast or calm);
- on today's column during US hours, the **busiest 0DTE strikes** by volume;
- the **expected** range (the at-the-money straddle, √(2/π) ≈ 0.8 of one standard deviation: the
  average size of the move) and the **outer** range (one standard deviation) to the column's end,
  around the current futures price. Our record from 13 Oct to 12 Nov found the NY session's range
  was only about 55-60% of the outer one, hence the expected range first. The move uses the expiry that spans the horizon: its total implied variance (ATM vol² × time,
  weekends included) shared equally among its sessions, of which the column takes its own. When
  the column ends on that expiry, this is exactly the move the expiry prices (a Monday expiry
  priced on Friday includes the weekend); DIA, which has no daily expiries, gives Monday a fifth
  of Friday's weekly move.

When two columns end on the same day (today and this week on a Friday) they share one. Gamma
levels describe the size and character of the moves dealers' hedging encourages, not their
direction: read them alongside the higher-timeframe bias, not as signals.

Every level is measured at the **current futures price** when the card is made (converted to the
ETF at the snapshot's ratio): the walls are the most gamma above and below where price is now, not
where it closed. During US hours (09:45-20:00 New York) the card reads the live chains outright,
so prices, vols and open interest are all current, and today's 1σ is the move still priced to the
close. Before the open, quotes are blank, so it uses the last snapshot's prices and vols with this
morning's open interest (published overnight, so it includes the previous session's full trading);
if the morning's figures aren't out yet, it keeps the snapshot's. The posting day follows the
clock: before the 16:00 close it's today, after it the next weekday.

**Checks before posting.** A card is only posted if it passes rules that hold whatever the market
does (`levels_checks.py`): it's for the day being posted, from a snapshot at most four days old,
with every chain its market should have, measured at the current futures price, with call walls
above that price and put walls below it, and a 1σ of a sane size that widens from day to week to
month. A market that fails is left out with the reasons, the others are posted, and the run fails,
so a problem shows as a red run rather than a wrong card.

**A morning card, then a new card before each macro.** The 09:15 post starts the day. Scheduled
updates at **10:45, 12:45 and 14:45 New York** (before the 10:50 macro, the 13:30 NY PM session and the 14:50 macro)
are each **a new message** headed "update at HH:MM New York / HH:MM UK", with its own copy box, so
every update shows in the channel; last week's or month's scorecard stays on the morning card only.
There is no 09:45 update: it came half an hour after the morning card and read the thin quotes just after
the open (dropped 17 Nov 2026). A manual post covers a big move at the open.
A manual post **edits the newest card in place** ("as of HH:MM …"). The updates read the live chains, so the levels move with price, and they add the **busiest 0DTE
strikes** to today's ladder (open interest only changes overnight, so volume is the one same-day
view of positioning).

**On TradingView.** Each card is followed by a small **copy message**: a code box with one line per market (`NQ Z26 2026-11-16 09:45 | D F ceiling pivot floor expected-low expected-high outer-low outer-high | W … | M …`, prices to the nearest quarter point) for the TradingViewIndicators `Options-Levels` script, which also reads the card text itself. A new card (the morning card, each update) gets a new copy message right under it; an edited card (manual posts) edits its copy message too (stored as `<day>-copy` in `levels_messages.json`). 0DTE posts have none.

**Which futures contract.** NQ, ES, YM and RTY levels are priced in the contract TradingView's
continuous chart (NQ1!, ES1!, YM1!) shows, so the card and the chart agree: the front quarterly
contract until the **Tuesday of its expiry week**, then the next one, from that CME day's 18:00 New
York open (`contracts.py`; Market Lab's Options page uses the same rule). Until 13 Dec 2026 the card
followed Yahoo's open interest per contract, which ran a day or more stale in the roll week, and
fell back to Yahoo's continuous NQ=F (it stays on the old contract until expiry). NQ Mar trades about
1% (275+ points) above Dec, so either would shift every level against the chart. Each snapshot records the contract
its futures price came from; when the card's contract differs (a switch since the snapshot), the
futures/ETF ratio is rescaled by the two contracts' prices now. If either price can't be fetched the
market is left out rather than posted in the wrong contract's prices. Each card is scored against
the bars of the contract it was posted in, carried on in that contract's prices once it has expired. `--new-message` posts a separate card instead (later edits update that one). 0DTE
updates are always separate messages.

**Scorecards.** Every card scores the finished morning cards against the New York cash session
(09:30-16:00) and saves them to `data/levels_scores.csv` (Yahoo keeps only about 60 days of
5-minute bars): did the ceiling hold, did the floor hold, did the close land inside the expected
range, each set against chance (how often a level that far away holds anyway, 2·Φ(d/σ) − 1).
**The week's first card** (Monday's, or Tuesday's after a Monday holiday) ends with last week's scorecard and **the month's first card** with last month's,
plus how the week's or month's own levels did and a running verdict since 13 Oct. NQ, ES and YM
move together, so the verdict counts three markets on one day as about one test.

**A record of every post.** Each post appends one JSON line to `data/levels/<day>.jsonl` with
every level (in the ETF's prices and in futures points), the 1σ range and the inputs behind them.
The cloud workflow commits it to the data repository, building the history for scoring how often
walls hold and closes land inside the range.

```powershell
.\.venv\Scripts\bsnn-levels.exe                        # print the message as JSON; nothing is sent
$env:DISCORD_WEBHOOK_URL = "<your webhook URL>"        # the channel's webhook (keep it secret)
.\.venv\Scripts\bsnn-levels.exe --post                 # post, or update today's card if there is one
.\.venv\Scripts\bsnn-levels.exe --post --new-message   # post a separate card
.\.venv\Scripts\bsnn-levels.exe --post --source index  # state the levels in NDX/SPX prices instead
```

To post from the cloud at any time (no laptop needed), start the data repository's workflow:

```powershell
& "C:\Program Files\GitHub CLI\gh.exe" workflow run levels.yml -R issyk0704/bsnn-data -f post_now=true
& "C:\Program Files\GitHub CLI\gh.exe" workflow run levels.yml -R issyk0704/bsnn-data -f post_now=true -f new_message=true
```

`bsnn-levels --zero-dte --post` reads live chains instead and posts **0DTE** levels by hand (they
are no longer scheduled): gamma from today's expiry only (or the nearest one, for markets with no
expiry today), the implied move to the close, and the busiest strikes by volume. These levels move with price and time left, but they rest on
the morning's open interest: positions opened today, and whether volume was buying or selling,
can't be seen in free data.

In the cloud, a workflow in the private data repository posts the day, week and month levels
each weekday at **09:15** New York time and updates them at 10:45, 12:45 and 14:45. It reads the webhook URL from a GitHub Actions secret.
GitHub's own schedules can start hours late, so a free [cron-job.org](https://cron-job.org) account
starts the workflows on time through GitHub's API (09:15 card; 10:45, 12:45 and 14:45 updates;
16:30 collection); `.\scripts\register-cron-jobs.ps1` creates those jobs, brings an existing job's times in line
with the script, and deletes the retired 0DTE ones.

The **Moves & gamma** tab has the same 0DTE view ("Gamma from: 0DTE"), a volume-by-strike chart,
and a 15-minute auto-refresh during US hours.

### Daily data collection

Option quotes on Yahoo are only live during US trading hours (14:30–21:00 UK). `bsnn-collect`
saves a snapshot of every proxy's chain and of the SPX, NDX and RUT index chains. The app also
refuses to save a chain fetched outside those hours. It runs from 09:45 to 20:00 New York (after the
close, quotes hold their closing values until 20:00; the cloud job runs at 16:30 so each snapshot
covers the whole session) and skips any chain
where fewer than a quarter of the contracts have a live quote, which catches holidays and stale data
(Yahoo blanks the quotes then). Thin proxies such as UUP quote only about half their contracts on a normal day;
the unquoted ones are dropped when the training set is built.
To run it every weekday at 19:30 UK, from the repository root in PowerShell:

```powershell
.\scripts\register-daily-collection.ps1                               # create the scheduled task
Get-Content .\data\collect.log -Tail 20                               # check what it collected
Unregister-ScheduledTask -TaskName "BSNN daily option snapshots"      # remove it again
```

**Collecting without the laptop.** The same collector can run on GitHub's servers each weekday
using GitHub Actions' free tier, in a separate private repository: Yahoo's terms don't allow
republishing its data, so it shouldn't go in this public one. Clone that repository to
`data\options\cloud` and the app picks its snapshots up automatically; a snapshot collected both
there and on the laptop is counted once. Fetch the latest with
`git -C .\data\options\cloud pull`.

The laptop task runs while you're logged on (a locked screen is fine), on battery or mains, and the app
doesn't need to be open. It doesn't wake a sleeping laptop: if the laptop is asleep at 19:30, the
task runs when it wakes, and saves only if the US market is still open (before about 20:55 UK). Collected snapshots are gzipped (about 2 MB a day) and kept out of git; only the
bundled seed snapshots (plain `.csv`) are committed.

<p>
  <img src="docs/screenshots/pricer.png" width="49%" alt="Pricer tab">
  <img src="docs/screenshots/model.png" width="49%" alt="Neural network tab">
</p>

## Results

Every number below is on contracts the model never saw. "Inside bid-ask" is the share of prices that
land between the bid and the ask. With SPX options in the test set, dollar errors are dominated by a
few contracts priced in the hundreds, so the median % error and the inside-bid-ask share compare the
models more fairly.

### The next day, five asset classes (21 Oct 2026)

476,324 quoted contracts from 168 snapshots on 14 days (May 2024 to 20 Oct 2026): the 15 collected
underlyings (SPX, NDX, RUT and the ETF proxies for indexes, metals, bonds and FX) plus the earlier
stock and ETF chains. Trained on every snapshot up to 19 Oct (370,926 contracts), tested on all 40,347
contracts from 20 Oct. The test and the rule for the asset-class input (on by default only if it
lowers the overall error and is no worse in most asset classes) were fixed before the runs.

| Model | MAE ($) | RMSE ($) | Median abs error | Inside bid-ask |
|---|---:|---:|---:|---:|
| **Neural net: smile, ATM vol, asset class** | **11.37** | 55.00 | **4.0%** | **30.1%** |
| Neural net: smile, ATM vol | 12.27 | **54.28** | 5.0% | 23.3% |
| Black-Scholes, ATM implied vol | 19.15 | 65.05 | 9.6% | 13.1% |
| Black-Scholes, 30-day historical vol | 35.60 | 99.04 | 28.7% | 7.4% |

**By asset class** (median abs error / inside bid-ask):

| Asset class | Test contracts | Net, asset class | Net | Black-Scholes, ATM vol |
|---|---:|---|---|---|
| Equity index | 34,403 | **4.6% / 24.6%** | 5.2% / 21.1% | 11.7% / 9.1% |
| Metals | 4,222 | **1.8% / 62.8%** | 4.1% / 32.9% | 3.1% / 38.8% |
| Rates | 1,687 | **2.4% / 60.2%** | 4.8% / 44.2% | 6.0% / 30.1% |
| FX | 35 | **3.5% / 77.1%** | 5.5% / 65.7% | 14.7% / 54.3% |

- **Telling the network the asset class pays off once the data spans several classes.** Without it, a
  net trained mostly on equity indexes (402,000 of the 476,000 contracts) gave metals the equity
  smile's shape and lost to Black-Scholes there. With it, metals went from 4.1% to 1.8% median error,
  and every class improved. It is now on by default (`--no-asset-class` turns it off). The largest
  errors grew slightly (RMSE 55.00 against 54.28, from big SPX contracts).
- FX has only 35 test contracts (UUP, FXE and FXB have thin chains), too few to read much into.
- Both runs used seed 42 and all 300 epochs (validation loss flat for the last ~50).

### The first test (6 Oct 2026)

There were 25,915 quoted contracts across SPY, QQQ, AAPL and NVDA from snapshots taken on
7 May 2024, 14 Jan 2025 and 5 Oct 2026.

**Out of time: trained on 2024/2025, tested on all 13,531 contracts from 5 Oct 2026**

| Model | MAE ($) | RMSE ($) | Median abs error | Inside bid-ask |
|---|---:|---:|---:|---:|
| **Neural net: smile, ATM vol** | **1.61** | **6.55** | **3.6%** | **29.8%** |
| Neural net: smile, historical vol | 5.09 | 9.74 | 20.8% | 16.4% |
| Neural net: direct price, ATM vol | 10.11 | 15.73 | 74.5% | 2.9% |
| Neural net: direct price, historical vol | 6.94 | 12.04 | 31.8% | 6.3% |
| Black-Scholes, 30-day historical vol | 6.97 | 12.96 | 31.2% | 12.0% |
| Black-Scholes, ATM implied vol | 2.89 | 7.75 | 7.1% | 18.2% |

**Same days: 20% of expiries held out at random (4,794 test contracts)**

| Model | MAE ($) | RMSE ($) | Median abs error | Inside bid-ask |
|---|---:|---:|---:|---:|
| **Neural net: smile, ATM vol** | **0.66** | 3.33 | **1.9%** | **34.0%** |
| Neural net: smile, historical vol | 1.35 | 3.75 | 8.4% | 20.9% |
| Neural net: direct price, ATM vol | 0.95 | 3.33 | 3.8% | 18.9% |
| Neural net: direct price, historical vol | 1.07 | **3.19** | 5.3% | 16.9% |
| Black-Scholes, 30-day historical vol | 2.31 | 4.95 | 14.9% | 14.1% |
| Black-Scholes, ATM implied vol | 1.61 | 4.36 | 7.3% | 18.3% |

What this shows:

- **Black-Scholes with one volatility per expiry misses the smile.** Out-of-the-money puts trade at
  higher implied vols than at-the-money options. Learning that shape roughly halves the error
  against Black-Scholes using the same ATM vol, both on the same days and on a later date.
- **Networks that predict prices directly don't carry over to new market conditions.** They beat
  Black-Scholes on the days they were trained on, but in October 2026 SPY's historical vol (9.6%)
  was lower than in any training snapshot. With nothing similar to learn from, they did no better
  than Black-Scholes, or worse. Predicting the smile *relative to* a vol level avoids this.
- **Historical vol is a weak input on its own.** Options price in expected volatility, not past
  volatility, which is why every model using the expiry's ATM implied vol does better.

All numbers come from a single run with seed 42 (`bsnn-train --split date` and `bsnn-train`, adding
`--kind` and `--hist-vol` for the other rows; there was no asset-class input then). With other seeds, the network's figures and the
expiries chosen for the random split will change.

## How the models work

**Data.** Each snapshot is a full option chain from Yahoo Finance, saved with the inputs that applied
when it was taken: the share price, the 13-week T-bill yield, the trailing 12-month dividend yield and
30-day historical volatility. A contract is used only if it has a two-sided quote, a bid-ask spread
under 50% of the mid, a spot/strike ratio between 0.7 and 1.3, and between 1 and 730 days to expiry.
The model is trained to match the bid/ask mid.

**Implied volatility** is solved from each mid using the snapshot's own rate and dividend yield.
Yahoo's `impliedVolatility` column isn't used, because it assumes zero rates and dividends, which
pushes call vols up and put vols down by several points.

**Smile model (default).** For each contract, the network predicts log(implied vol / reference vol)
from the strike's distance from spot (as a ratio and scaled by vol and time), the time to expiry and
the option type. The reference is either the at-the-money implied vol of the same expiry or 30-day
historical vol. Black-Scholes then converts the predicted vol into a price. Because only the
*shape* of the smile is learned, the model keeps working when the overall level of volatility changes.

**Direct price model.** The network maps scale-free features (log moneyness, time, rate, dividend yield,
historical vol, option type, and optionally ATM vol) straight to price / strike. It fits the days it
was trained on, but its inputs barely vary within a snapshot. On a new day with lower volatility than
anything it has seen, it has to extrapolate and does badly. It's kept as a baseline.

**Network.** 3 × 64 SiLU layers with input normalisation built into the model, Adam, mean-squared error,
learning-rate halving on plateaus, and early stopping on a validation set of held-out expiries.
Train/test splits never put one expiry in both sets.

## Getting started

Python 3.10 or later.

```bash
git clone https://github.com/issyk0704/Black-Scholes-Neural-Networks.git
cd Black-Scholes-Neural-Networks
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

bsnn                            # launch the app (or: python -m bsnn)
```

To get going:

1. **Neural network** tab: press **Train** (about 15 minutes on a laptop CPU with the October 2026 data;
   tick fewer snapshots for a quicker run), then **Save current model**.
   The newest saved model loads automatically the next time you start the app.
2. **Option chain** tab: pick a ticker and press **Fetch live chain** to price today's quotes.
   Each fetch is saved to `data/options/` and becomes available for training.

Training from the command line, for repeatable experiments:

```bash
bsnn-train                              # smile model, ATM vol, random-expiry split
bsnn-train --split date --save          # train on older snapshots, test on the newest; keep the model
bsnn-train --kind price --hist-vol      # the direct-price baseline
bsnn-train --no-asset-class             # without each contract's asset class (on by default)
bsnn-train --help
```

With snapshots from more than one asset class, `bsnn-train` also prints the results for each class.
The asset-class input is on by default since 21 Oct 2026 (see Results). On the equity-only data of
6 Oct it had made results slightly worse (average error $1.87 against $1.61).

Run the tests with `pytest`. The GUI tests need a display, or `QT_QPA_PLATFORM=offscreen`.

## Project layout

```
src/bsnn/
  instruments.py   the watchlist: price source, pricing model and options proxy per market
  pricing.py       Black-Scholes-Merton, Black-76, Garman-Kohlhagen; Greeks, implied vol (vectorised NumPy)
  market_data.py   Yahoo Finance and FRED downloads, CSV cache, rates, dividends, realised vol
  features.py      option snapshots -> modelling dataset
  analytics.py     implied moves and dealer gamma levels
  model.py         smile and direct-price networks, splits, evaluation, save/load
  train_cli.py     bsnn-train
  collect_cli.py   bsnn-collect
  gui/             PyQt6 app: one module per tab, plus shared workers and plotting
data/
  stock/           2-year daily price history per ticker
  options/         option-chain snapshots: bundled seed set (.csv) and collected (.csv.gz, not in git)
tests/             pytest suite, including GUI tests via pytest-qt
scripts/           daily-collection scheduler, cron-job.org setup, and the README screenshot generator
```

## Limitations

- The neural-network models are European, but US equity and ETF options are American. Quotes whose mid
  breaks European no-arbitrage bounds (usually deep in-the-money puts with early-exercise value)
  are dropped.
- The bundled data is eight snapshots taken on three days. Results will be more reliable once more days
  are fetched, and the "newest snapshot date" split is the test to trust.
- The share price for the 2024/2025 snapshots was recovered from put-call parity, because the exact
  fetch time wasn't recorded. It agrees with that day's close to within 0.3%.
- Futures, FX and Treasury options are learned from ETF proxies, not from the contracts themselves.
  Training on real CME options (ES, NQ, ZN, 6E, …) needs a paid data feed such as Interactive Brokers
  or Databento.
- Yahoo's continuous futures prices (NQ=F etc.) aren't back-adjusted, so the jump between contracts
  on quarterly roll days counts as a real move and briefly lifts realised volatility.
- The DXY price is the index itself, standing in for DX futures.
- Yahoo Finance data is unofficial and can be delayed or incomplete. This is a research and learning
  tool, not trading advice.

## License

MIT. See [LICENSE](LICENSE).
