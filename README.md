# pension-vs-etf

Is it better for an Italian resident to pay 5,300 euros a year into a negotiated pension fund,
or into an ETF savings plan on MSCI World or MSCI ACWI? This repository holds the code that
answers that question for Fon.Te., comparto Dinamico, with simulations from 2000 to today.

**Status:** the archive reader, the list of series and the government bond ladders
([Bond ladders](#bond-ladders)) work; the other models are planned (see [Plan](#plan)).

## Questions

- Rebuild the benchmark of Fon.Te. Dinamico, net of the fund's tax: the current one, in force
  from November 2019, and the one of the new mandates tendered in July 2025, expected from
  December 2026.
- Build a daily series of the comparto, anchored to its official month-end quota values.
- Simulate 5,300 euros a year from 2000, with Italian taxes on both sides:
  - the pension fund: the deduction of the contributions from taxable income, the 20% tax on
    the fund's yearly result (12.5% on government bonds), the 15% tax on the benefit that falls
    to 9% after 35 years of membership, and the fund's costs;
  - the ETF plan: its TER, the 26% tax on capital gains and the 0.2% stamp duty a year;
  - results in nominal and real terms.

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
uv run pytest                             # offline tests
uv run ruff check .                       # lint (line length 100)
```

## Layout

```
config/series.csv          the series the models use, with their source and terms
src/pension_vs_etf/
  archive.py               finds the archive, reads `date,level` files, checks the series
  bonds.py                 returns of constant-maturity government bond ladders and the hedge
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

## Plan

1. **Bonds** (done, see [Bond ladders](#bond-ladders)): daily returns of constant-maturity
   government bond ladders from yields, and the hedge of the US ones into euros.
2. **Benchmarks:** the current and the new benchmark of Fon.Te. Dinamico from these blocks and
   the MSCI indexes, gross and net of the fund's tax, compared with the returns that the fund
   publishes.
3. **Fund model:** the comparto as its benchmark after tax and costs, calibrated on the
   month-end quota values since 2008.
4. **Daily series:** a daily proxy anchored to every official month-end value, available only
   in `output/`.
5. **Accumulation:** the savings plans of [Questions](#questions), with the tax rules of each
   year.
6. **Report:** summary tables and charts for `results/`.

## Licence

The [MIT licence](LICENSE) covers the code only. It does not cover any data, nor results
derived from data whose terms do not allow it.
