# AGENTS.md

Guidance for AI coding agents, and for people, working in this repository.
`CLAUDE.md` is a symbolic link to this file: edit `AGENTS.md` only.

## Purpose

This repository compares an Italian negotiated pension fund, Fon.Te. comparto Dinamico, with
ETF savings plans on MSCI World and MSCI ACWI, for a saver resident in Italy. It builds the
monthly history of the fund's new composition from 2001 and draws random paths of 30 years from
it (a Monte Carlo simulation), in which 5,300 euros a year go into the fund and the same net
cost goes into an ETF, with the Italian taxes on both sides. The code is public; the data come
from the private archive `market-historical-data`, read locally. `README.md` explains
the questions, the data, the publishing rules and the plan.

## Commands

```sh
uv sync                                   # install the environment
uv run pytest                             # offline tests
uv run ruff check .                       # lint (line length 100)
uv run pension-vs-etf check               # is every configured series in the archive?
uv run pension-vs-etf --data-dir <archive>/data check
uv run pension-vs-etf bonds               # bond ladder indexes in output/bonds/
uv run pension-vs-etf history             # monthly history of the composition
uv run pension-vs-etf simulate            # Monte Carlo simulation (`--help` for the options)
uv run pension-vs-etf sensitivity         # the simulation with other assumptions
uv run pension-vs-etf export              # the results in one JSON file for a web page
```

## Code map

- `src/pension_vs_etf/archive.py`: finds the archive (`--data-dir`, `MARKET_DATA_DIR`, or
  `../market-historical-data/data`), reads `date,level` files into pandas Series and checks the
  configured series.
- `src/pension_vs_etf/bonds.py`: exact repricing of par bonds on spot curves (Svensson) and
  par yield curves, constant-maturity ladders, the currency hedge, and the three ladders of the
  models (euro area governments, US Treasuries, US Treasuries hedged into euros).
- `src/pension_vs_etf/composition.py`: monthly returns of the components of the fund's new
  composition (MSCI indexes, bond ladders, rough proxies for credit), the fund, MSCI World and
  ACWI in euros, and inflation.
- `src/pension_vs_etf/contributions.py`: yearly cash flows of the fund and of the ETF at the
  same net cost for the worker (employer's share, income tax saved by the deduction).
- `src/pension_vs_etf/simulation.py`: parameters from `config/simulation.toml`, the circular
  block bootstrap drawn in batches on several processes, the two plans (costs, taxes, net value
  if paid out, yearly tax and stamp duty paid) and the tables. A batch must stay a module-level
  function of plain arguments, so that worker processes (started with forkserver, or spawn on
  Windows, never fork) can run it.
- `src/pension_vs_etf/charts.py`: the numbered charts of a simulation (01-09), of the history
  (10-11) and of the sensitivity runs (12, and 13 for the periods of the history), with
  matplotlib only.
- `src/pension_vs_etf/export.py`: the results as one JSON document for a web page, aggregates
  only (rule 2): shares of the paths on a grid of contributions to the ETF, percentiles, means.
- `src/pension_vs_etf/output.py`: `write_csv` and `write_json`, which every file goes through, so
  that numbers never use an exponent.
- `src/pension_vs_etf/cli.py`: the `pension-vs-etf` command, one sub-command per task.
- `config/series.csv`: hand-maintained list of the series the models use, with their path in
  the archive, their source and their use (`open` or `personal`).
- `config/simulation.toml`: contributions, income tax brackets, costs, taxes, the RAL grid and
  the settings of the simulation.
- `results/`: published results, each committed on purpose. `output/`: everything the code
  writes, ignored by git.

## Rules

1. **Language.** Every text in the repository is written in clear English at B2/C1 level:
   code, comments, docstrings, messages, documentation and commit messages.
2. **Public code, private data.** This repository is public. Never commit data files, never
   copy files from the archive, and never commit anything from which index levels, returns or
   quota values could be rebuilt: daily or monthly series, tables of yearly returns of an index
   or a fund, the anchored daily series of a comparto. The code writes to `output/` only. A
   result goes to `results/` only when the user asks for that file, after checking the terms of
   its sources in `README.md`. The quota values of Concreto never leave the archive.
3. **The archive is read-only.** Never write to `market-historical-data` from here, and never
   download data in this repository. New data are added to the archive, under its own rules.
4. **No personal paths.** Never hard-code the location of the archive or any path of the
   user's machine. Use `--data-dir`, `MARKET_DATA_DIR` or the relative default.
5. **Tests stay offline** and use invented values only, never values copied from the archive.
   Run `uv run pytest` and `uv run ruff check .` before declaring a change done.
6. **Dependencies.** numpy, pandas and matplotlib at run time; pytest and ruff for
   development. Ask before adding another one.
7. **Git.** Do not commit or push unless the user asks. Pushing publishes: make sure that
   rule 2 holds for every file first. Work on a feature branch; `main` only gets pull request
   merges.
8. **Commit attribution.** Commits are authored with the git identity configured in the
   repository. When an AI agent wrote or changed the content, end the commit message with this
   trailer, without any model name or version:

   ```
   Co-Authored-By: Claude <noreply@anthropic.com>
   ```
