# pension-vs-etf

Is it better for an Italian resident to pay 5,300 euros a year into a negotiated pension fund,
or into an ETF savings plan on MSCI World or MSCI ACWI? This repository holds the code that
answers that question for Fon.Te., comparto Dinamico, with simulations from 2000 to today.

**Status:** scaffold. The archive reader, the list of series and the `check` command work; the
models are planned (see [Plan](#plan)).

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
uv run pytest                             # offline tests
uv run ruff check .                       # lint (line length 100)
```

## Layout

```
config/series.csv          the series the models use, with their source and terms
src/pension_vs_etf/
  archive.py               finds the archive, reads `date,level` files, checks the series
  cli.py                   the `pension-vs-etf` command
tests/                     offline tests on invented values
results/                   published results, each one committed on purpose
output/                    everything the code writes (ignored by git)
```

## Plan

1. **Bonds:** monthly and daily returns of constant-maturity bond ladders from yields: euro
   area government bonds from the ECB curve (Bund and BTP before 2004), US Treasuries from the
   Federal Reserve, hedged into euros with the difference of the short rates.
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
