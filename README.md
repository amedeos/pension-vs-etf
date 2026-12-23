# pension-vs-etf

Is it better for an Italian employee to pay 5,300 euros a year into a negotiated pension fund,
or into an ETF savings plan on MSCI World or MSCI ACWI? This repository holds the code that
answers that question for Fon.Te., comparto Dinamico, with Monte Carlo simulations of 30 years
built on the market history from 2001 to today.

**Status:** the government bond ladders ([Bond ladders](#bond-ladders)), the monthly history of
the fund's new composition ([Composition history](#composition-history)) and the simulation of
the two savings plans ([Accumulation simulation](#accumulation-simulation)) work. Paying out the
savings is planned (see [Plan](#plan)).

## Questions

- With the same net cost for the worker, which plan is worth more after 10, 20 and 30 years:
  Fon.Te. Dinamico with the composition of its new mandates (call for managers of July 2025),
  or an all-equity ETF on MSCI World or MSCI ACWI? How likely is each, for a gross salary (RAL)
  from 30,000 to 150,000 euros a year?
- If the ETF overtakes the fund, after how many years?
- Italian taxes on both sides: the deduction of the contributions and the employer's
  contribution, the yearly tax on the fund's result, the stamp duty on the ETF, and the taxes
  due when the savings are paid out (26% on the ETF's gains, 15% to 9% on the fund's deducted
  contributions). Results in nominal and real terms.
- Later: how the savings are paid out (annuity, the 50% limit on a lump sum, early
  redemptions), the severance pay (TFR), and the old benchmark of the comparto.

## Data

The data are **not** in this repository. They come from a private archive of market data,
`market-historical-data`, which this code reads locally and never changes:

- daily MSCI index levels in USD, EUR and local currency;
- the month-end quota values of the negotiated pension funds, Fon.Te. included;
- government bond yields and interest rates from the ECB, the Deutsche Bundesbank, the Banca
  d'Italia and the Federal Reserve Board, and the euro reference rates of the ECB;
- consumer prices from Eurostat (HICP) and ISTAT (FOI).

Point the code to the archive's `data/` folder with `--data-dir` or with the environment
variable `MARKET_DATA_DIR`. The default is `../market-historical-data/data`, a clone of the
archive next to this one. Every series file has the header `date,level`, ISO dates in
ascending order and one value per line.

[`config/series.csv`](config/series.csv) lists every series the models use: an id, the path
inside the archive, the source, and whether the source's terms allow publishing what is
derived from it (`open`) or not (`personal`).

## Results and what may be published

This repository is public, while most of its inputs are licensed for personal use only.

- Everything the code writes goes to `output/`, which git ignores.
- A result becomes public only when it is copied to [`results/`](results/) and committed, one
  deliberate step for each file.
- Never publish data, or anything from which index levels, returns or quota values could be
  rebuilt: daily or monthly series, tables of yearly returns of an index or of a fund, the
  anchored daily series of a comparto. Summary figures and charts of the simulated portfolios
  are the kind of result meant for `results/`, after checking the terms of every source behind
  them.
- The quota values of Concreto never leave the archive: its legal notes forbid any
  reproduction.
- The history charts (`10_history_growth.png`, `11_history_annual.png`) show the levels and the
  yearly returns of the MSCI indexes: they stay in `output/`.

Every CSV in `output/`, and every `settings.json`, writes its numbers in plain decimal notation,
with the shortest digits that read back to the same value (`0.00002`, not `2e-05`; `30000`, not
`30000.0`); missing values in a CSV are empty. The archive may use exponents for tiny values (Python `repr`), which the reader
accepts.

## Sources and their terms

Cite the source of every published result.

| Source | Use in `config/series.csv` | Terms |
| --- | --- | --- |
| MSCI index levels | `personal` | MSCI Inc.; personal, non-commercial research. The [index terms](https://www.msci.com/legal/index-terms) forbid reproduction or redistribution without MSCI's written consent. |
| Pension fund quota values | `personal` | From the public pages of each fund, for personal use. |
| COVIP lists of returns | `open` | Creative Commons Attribution 4.0; cite COVIP ([open data](https://www.covip.it/open-data)). |
| ECB statistics | `open` | Free reuse; cite the ECB and mark modified data ([copyright](https://www.ecb.europa.eu/services/disclaimer/html/index.en.html)). Third-party series in the ECB's datasets, such as the Euribor (EMMI, Refinitiv) and equity indices, are `personal`. |
| Deutsche Bundesbank | `open` | "Source: Deutsche Bundesbank", without changing the data ([terms of use](https://www.bundesbank.de/en/homepage/user-information/terms-of-use-642972)). |
| Banca d'Italia | `personal` | Personal use only; no copies to other websites or systems ([copyright](https://www.bancaditalia.it/footer/copyright/index.html)). |
| Federal Reserve Board (H.15) | `open` | Public domain; cite the Board ([website policies](https://www.federalreserve.gov/disclaimer.htm)). |
| Eurostat | `open` | Reuse with the source; mark modified data ([copyright notice](https://ec.europa.eu/eurostat/help/copyright-notice)). |
| ISTAT | `open` | Creative Commons Attribution 4.0 ([legal notes](https://www.istat.it/note-legali/)). |

The rules of the fund, its benchmarks and its taxation come from the public documents of
Fon.Te. on [fondofonte.it](https://www.fondofonte.it): the Nota informativa, the Documento
sulla politica di investimento, the Documento sul regime fiscale, the yearly financial
statements and the call for tenders of July 2025 for the new mandates.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). The code runs on Python 3.11 or later; the
repository is developed and tested on Python 3.15, which `.python-version` asks uv to use.

```sh
uv sync                                   # create .venv with numpy, pandas and matplotlib
uv run pension-vs-etf check               # is every configured series in the archive?
uv run pension-vs-etf --data-dir /path/to/market-historical-data/data check
uv run pension-vs-etf bonds               # bond ladder indexes in output/bonds/, yearly returns
uv run pension-vs-etf history             # monthly history of the composition in output/history/
uv run pension-vs-etf simulate            # Monte Carlo simulation in output/simulation/
uv run pension-vs-etf simulate --variant credit-as-government --block 24 --paths 20000
uv run pension-vs-etf simulate --paths 1000000 --workers 6   # one million paths on six cores
uv run pension-vs-etf sensitivity --paths 100000   # the same with other assumptions
uv run pension-vs-etf export --paths 1000000       # the results in one JSON for a web page
uv run pytest                             # offline tests
uv run ruff check .                       # lint (line length 100)
```

## Layout

```
config/series.csv          the series the models use, with their source and terms
config/simulation.toml     contributions, taxes, costs and settings of the simulation
src/pension_vs_etf/
  archive.py               finds the archive, reads `date,level` files, checks the series
  bonds.py                 returns of constant-maturity government bond ladders and the hedge
  composition.py           monthly history of the fund's new composition and of the ETF indexes
  contributions.py         yearly cash flows of both plans at the same net cost
  simulation.py            the Monte Carlo simulation and its tables
  charts.py                the charts of a simulation, of the history and of the sensitivity
  export.py                the results as one JSON document for an interactive web page
  output.py                CSV and JSON files with numbers in plain decimal notation
  cli.py                   the `pension-vs-etf` command
tests/                     offline tests on invented values
results/                   published results, each one committed on purpose
output/                    everything the code writes (ignored by git)
```

## Bond ladders

`pension-vs-etf bonds` writes a daily index (100 on the first date) of three ladders to
`output/bonds/` and prints their calendar-year returns:

| Ladder | Curve | From |
| --- | --- | --- |
| `euro_government` | ECB spot curve of all euro area governments (Svensson parameters); before it, an equal mix of a Bund ladder (Bundesbank) and a BTP ladder (Banca d'Italia) | 1997-08-07, ECB curve from 2004-09-06 |
| `us_treasuries` | US Treasury constant maturity par yields, in US dollars | 1993-10-01 |
| `us_treasuries_hedged_eur` | the same, hedged into euros | 1997-08-07 |

How the returns are computed:

- A ladder holds par bonds of 2, 5, 10 and 20 years in fixed weights and buys them again on
  every date: 25%, 30%, 25% and 20% for the euro (a modified duration of about 6.6), 40%, 30%,
  20% and 10% for the US (about 5.1, nearer the duration of the US Treasury index; with 6.6 the
  ladder gained too much when rates fell, as in 2008). Both sets are provisional: module 2
  calibrates them on each benchmark index.
- Each bond is priced exactly, not with duration and convexity. It is bought at par on one date
  and valued on the next at a maturity shorter by the elapsed time, on the new curve. The return
  holds the carry, the change of the curve and the roll-down, and the same code works for daily
  and monthly dates.
- Each curve keeps its own convention: the ECB spot rates are continuously compounded and price
  bonds with annual coupons; the Bundesbank and BTP yields assume annual coupons; the Treasury
  yields semiannual ones. Par yields between two stored maturities are interpolated linearly.
- Before 2004-09 the euro ladder is an equal mix of a Bund and a BTP ladder. Checked against the
  ladder on the ECB curve from 2004-09 on, the mix stayed within 0.65 points a year up to 2012,
  and no other share of Bund came closer over 2004-2026.
- The hedge adds the difference between the euro and the dollar short rates over each period,
  with government rates of the same maturity on both sides: 3 months (the ECB AAA curve and the
  Treasury bill), and 1 year (Bund and Treasury) before 2004-09. A real hedge follows interbank
  rates, so this is an approximation: in 2008 the Euribor against the Treasury bill would have
  added about 0.75 points more.
- Against the first prototype, which ignored the roll-down and priced with duration and
  convexity, euro area government bonds earn about 0.6 points a year more (2000-2025), and the
  hedged Treasuries about the same on average, with 2008 down from +19% to +17%.

Limits: no bond index is stored in the archive, so the ladders are not validated yet; module 2
will compare the benchmark built from them with the returns that Fon.Te. publishes. A fixed
ladder does not follow the changing duration of a real index, and the equal mix of Bund and BTP
before 2004 is only a stand-in for the euro area.

## Composition history

`pension-vs-etf history` writes the monthly returns from 2001-01 to 2026-11 (`[history]` in
`config/simulation.toml`) to `output/history/monthly.csv` and prints their calendar-year
returns. Two charts go to `output/history/charts/`: the growth of 100 euros, with the falls from
each peak, of the composition (gross of the fund's tax and costs), MSCI World, MSCI ACWI and
prices (`10_history_growth.png`), and their calendar-year returns (`11_history_annual.png`). Monthly returns compare the last values of two consecutive months. The fund holds the
composition of the benchmark in the call for managers of July 2025, rebalanced every month:

| Component | Weight | Built from | Taxed as government bonds |
| --- | --- | --- | --- |
| ICE BofA Euro Government (EG00) | 13.5% | the euro government ladder | yes |
| ICE BofA Global ex-Euro Government, hedged (N0Q1) | 10% | the hedged US Treasury ladder (no other curve in the archive) | yes |
| ICE BofA Euro Inflation-Linked Government (EG0I) | 5% | a euro ladder of 2-20 years, plus euro area inflation minus 2% a year | yes |
| ICE BofA US EM External Sovereign, hedged (DGOV) | 2.5% | hedged Treasuries plus 0.40 times the excess return of MSCI Emerging Markets in dollars | yes |
| ICE BofA US Corporate, hedged (C0A0) | 7.5% | hedged Treasuries plus 0.25 times the excess return of MSCI North America in local currency | no |
| ICE BofA Euro Corporate (ER00) | 5% | a euro ladder of 2-10 years plus 0.12 times the excess return of MSCI Europe in local currency | no |
| ICE BofA Global High Yield, hedged (HW00) | 1.5% | euro cash plus 0.45 times the excess return of MSCI North America in local currency | no |
| MSCI North America, in euros and in local currency | 11% + 11% | the MSCI indexes, net total return; the local-currency sleeve hedged into euros (plus the hedge carry) | no |
| MSCI Europe, in local currency | 18.5% | the MSCI index, net total return, with no hedge carry (see below) | no |
| MSCI Emerging Markets and MSCI Pacific, in euros | 8.5% + 6% | the MSCI indexes, net total return | no |

The ETFs follow MSCI World and MSCI ACWI, net total return in euros. Excess returns are over the
short rates of the bond hedge, and inflation is the euro area HICP. The sleeves in local
currency are held hedged into euros: North America earns the difference between the euro and the
dollar short rates on top of its local return, like the hedged bonds; Europe gets none, because
the archive has no short rates for the pound, the Swiss franc and the Nordic currencies (about
half of the index).

Limits: credit, high yield, emerging market debt and inflation-linked bonds (21.5%) have no
data of their own; their proxies are rough and too mild in a crisis such as 2008. The variant
`--variant credit-as-government` replaces them with the euro government ladder, taxed as
government bonds, to measure how much they matter. The history starts in 2001 because MSCI Europe and North America in local
currency start at the end of 2000. The composition is that of the call's traditional mandates
("Bilanciato azionario attivo", up to three of about 180 million euros each). The call also offers
one "Bilanciato Multicomparto" mandate, with about 110 million euros of the Dinamico in listed
stand-ins for private markets (hedged MSCI World, infrastructure, high yield, cash), and the fund
holds some alternative funds directly: neither is modelled. The call lets the board change the
terms of the mandates when they are signed. The mandates in force were extended to 31 March 2027
(Documento sulla politica di investimento, 17 November 2026), so this is a possible composition,
not one in force.

## Accumulation simulation

`pension-vs-etf simulate` compares the two plans at the **same net cost for the worker**, for
every RAL of `config/simulation.toml`:

- The fund receives 5,300 euros a year: the employer pays 1.55% of the RAL (the share of the
  commerce contract, as given by the user: check your own contract), the worker the rest,
  which is deducted from taxable income. The ETF receives the worker's share minus the income
  tax that the deduction saves. Taxable income is the RAL minus 9.19% of social security
  contributions, taxed at the 2026 national rates (23% up to 28,000 euros, 33% up to 50,000,
  43% above), without regional or municipal surcharges and without tax credits. The RAL and the
  contribution stay constant; the severance pay (TFR) is left out on both sides.
- Both plans receive one twelfth of their yearly amount at the start of every month.
- The fund pays 0.17% a year on its assets and a fee of 22 euros a year out of the
  contributions. At the end of every year it pays 20% on its result, with government bonds
  taxed on 62.5% of what they actually earned (12.5% in effect), as in the fund's 2025
  accounts. The tax is symmetric: a loss gives a tax credit,
  as in the fund's accounts.
- An ETF pays a TER of 0.15% a year and, at the end of every year, a stamp duty of 0.2% of its
  value.
- Net if paid out, at the end of every year: the ETF pays 26% on its gains, which the stamp
  duty paid does not reduce (it is not a deductible cost); the fund pays 15%, minus 0.3 points
  for every year of membership after the fifteenth (at least 9%), on the deducted contributions
  (never on more than the fund is worth), since its returns were taxed every year. This assumes
  a pension benefit; early redemptions and the 50% limit on a lump sum are not modelled.
- Paths: 10,000 paths of 30 years by default, each made of blocks of 12 consecutive months
  drawn from the history with wrap-around (a circular block bootstrap), with a fixed seed. Every
  path draws whole months, so the fund, both ETFs and inflation always move as they did
  together. Real values divide by the euro area prices of the same path.
- Batches and cores: the paths are drawn in batches of 10,000 (`batch_paths`, `--batch`), each
  with its own random stream spawned from the seed, on all the cores available to the process
  (`--workers`; in a container, its CPU quota). Workers start with forkserver (spawn on
  Windows), never with fork. A result depends on the seed, the number of paths and the batch
  size, not on the number of cores. Memory: about 0.3 GB per core at the default batch, plus
  about 2.4 GB per million paths in the main process for the year-end values (values, yearly
  tax and stamp duty paid). One million paths take 15 to 30 seconds on six cores, depending on
  the load of the machine, about 10 seconds more for the charts, and 4.6 GB in all (measured in
  December 2026); ten million would need about 32 GB. When memory runs out, the system usually stops the main process, the
  largest one; its workers then stop by themselves within a second.

It writes to
`output/simulation/<variant>-block<months>-paths<paths>-batch<batch>-seed<seed>-<tag>/` (or
`<variant>-deterministic-<tag>/`). The tag holds the TER of the ETFs in percent and a
fingerprint of the parameters and of the monthly returns the paths are drawn from, for example
`ter0.15-1a2b3c4d`: a run with another cost, tax or RAL, or after a revision of the archive,
never overwrites this one, while the same run on another number of cores gives the same folder.
A change of the code is not part of the tag. The folder holds the settings of the run (`settings.json`), the yearly flows of
every RAL
(`flows.csv`), the percentiles of every plan, measure and year in nominal and real terms
(`percentiles.csv`), the share of the paths in which the fund is ahead of each ETF year by year
(`fund_ahead.csv`), the year in which each ETF overtakes the fund for good (`overtaking.csv`, 0
when it never does), and the charts below, and it prints the time and the peak memory of the
main process and of the largest worker. Options: `--paths`, `--batch`, `--workers`, `--block`,
`--seed`, `--variant` (`credit-as-government`, or `fund-ter` for the whole 0.27% TER without
the fixed fee), `--deterministic` for one path at the average return of every series, as a
check, and `--no-charts`.

Every rate in the parameters file is a fraction: 0.15% is `0.0015`. A yearly cost of 3% or more,
or a tax rate above 1, is refused.

The charts, in `charts/` (net if paid out unless stated; values in euros of today divide by the
prices of the same path); the note at the bottom gives the costs of the run:

| File | What it shows |
| --- | --- |
| `01_decision_matrix.png` | share of the paths in which the fund is ahead, by RAL and every fifth year, against each ETF |
| `02_exit_taxes.png` | the same against MSCI World, before and after the taxes when paid out |
| `03_final_values.png` | value after 30 years in euros of today, by RAL: median, mean, 25-75% and 5-95% of each plan |
| `04_advantage_over_time.png` | the fund's value divided by the ETF's (MSCI World), year by year: median, 25-75% and 10-90% |
| `05_overtaking.png` | share of the paths in which the ETF has overtaken the fund for good, year by year, and in which it never does |
| `06_who_pays.png` | where the mean nominal value after 30 years comes from, at three RALs: the worker's net cost, the income tax saved, the employer, market gains net of costs, the yearly tax or stamp duty, the tax when paid out |
| `07_risk_return.png` | median against the worst 5% after 30 years, in euros of today |
| `08_values_over_time.png` | value year by year in euros of today, by RAL: median and 10-90% |
| `09_lead_by_year.png` | share of the paths in which the fund is ahead, year by year, by RAL |

`pension-vs-etf sensitivity` runs the simulation five times with the same paths, seed and
batches: the base run, blocks of 6 and of 24 months, credit as government bonds, and the whole
TER. It writes the share of the paths in which the fund is ahead after 30 years, net if paid
out, to `output/sensitivity/paths<paths>-batch<batch>-seed<seed>-<tag>/sensitivity.csv`, with
the settings in `settings.json` beside it, and charts it for three RALs
(`12_sensitivity.png`). Then it runs the base simulation again without five years of the history
at a time (2001-2005, 2006-2010 and so on; the months of a last year that is not whole always
stay) and writes the same table to `history_periods.csv`, charted in `13_history_periods.png`.
Options: `--paths`, `--batch`, `--workers`, `--seed` and `--no-charts`.

`pension-vs-etf export` runs the first five of these simulations and writes their results to
`output/export/paths<paths>-batch<batch>-seed<seed>-<tag>/results.json`, for an interactive web
page. The fund receives the same amount at every RAL, and the value of an ETF is proportional to
its contribution, so the file holds the fund and 1 euro a year in each ETF: a page can compute
any RAL and any employer's share from it, not only those of the table, as long as 300 to 5,300
euros a year go into the ETF: the shares of the paths stop there. Parameters outside that range
are refused. It holds:

| Key | What it holds |
| --- | --- |
| `settings` | the parameters of the runs and the first and last month of the history |
| `components` | the weights of the composition, and which components are taxed as government bonds or built as proxies |
| `flows` | the yearly flows of every RAL of the table |
| `fund_ahead` | by ETF, measure (gross, net) and year: the share of the paths in which the fund is ahead of an ETF that receives each of `etf_contributions` a year (300 to 5,300 euros, every 50) |
| `percentiles_net_real` | the percentiles listed in `settings`, by year, net if paid out, in euros of today |
| `means_nominal` | market gains, yearly tax or stamp duty, tax when paid out and net value after 30 years, on average |
| `sensitivity_last_year_net` | the shares of `fund_ahead` after 30 years, net, in every variant |

It holds aggregates of the simulated paths only, never monthly or yearly returns, index levels or
quota values. Options: `--paths`, `--batch`, `--workers` and `--seed`.

Why blocks of 12 months: the gap between the ETF and the fund tends to last, and shorter blocks
break it, which favours the fund. At a RAL of 30,000 euros the fund is ahead of MSCI World after
30 years, net, in 66.6% of the paths with blocks of 6 months, 64.3% with 12 and 61.6% with 24.

Limits: 26 years of history are resampled, so the future is assumed to look like 2001-2026. This
matters far more than the length of the blocks: at a RAL of 30,000 euros the same share is 24.9%
without 2001-2005 and 87.6% without 2021-2025 (72.0% and 99.0% at 60,000 euros). The other
limits: the rough proxies above; a fixed RAL and contribution; no tax brackets other than the
national ones.

## Plan

1. **Bonds** (done, see [Bond ladders](#bond-ladders)): daily returns of constant-maturity
   government bond ladders from yields, and the hedge of the US ones into euros.
2. **Composition history** (done, see [Composition history](#composition-history)): monthly
   returns of the new composition of the Dinamico and of the ETF indexes, from 2001.
3. **Accumulation** (done, see [Accumulation simulation](#accumulation-simulation)): Monte
   Carlo simulation of both plans over 30 years, at the same net cost.
4. **Paying out:** annuity and lump sum, the 50% limit, early redemptions, the TFR.
5. **Later:** the old benchmark of the comparto and a daily series anchored to its official
   month-end values; summary tables and charts for `results/`.

## Licence

The [MIT licence](LICENSE) covers the code only. It does not cover any data, nor results
derived from data whose terms do not allow it.
