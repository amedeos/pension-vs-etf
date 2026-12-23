"""One JSON document with the results of the simulation, for an interactive web page.

It holds aggregates of the simulated paths only: shares of the paths, percentiles and means. It
never holds monthly or yearly returns, index levels or quota values, so it may be published
under the rules in "Results and what may be published" of the README.

The value of an ETF plan is proportional to its yearly contribution, and the fund receives the
same amount at every RAL. So everything here is given for the fund and for 1 euro a year in an
ETF, and a page can compute any RAL and any employer's share from it. The share of the paths in
which the fund is ahead is not proportional: it is stored on a grid of yearly contributions to
the ETF (`etf_contributions`), to be interpolated and not extended.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from pension_vs_etf import composition, contributions, simulation

# Yearly contributions to the ETF, in euros. The last one is the whole contribution to the fund.
ETF_CONTRIBUTIONS = np.arange(300.0, 5300.0 + 1, 50.0)
SHARE_DIGITS = 5  # at least: see `share_digits`
EURO_DIGITS = 0
PER_EURO_DIGITS = 4


def rounded(values, digits: int) -> list[float]:
    return [round(float(value), digits) for value in values]


def check_grid(parameters: simulation.Parameters) -> None:
    """Refuse parameters outside the grid, where a page could only guess the shares."""
    first, last = ETF_CONTRIBUTIONS[0], ETF_CONTRIBUTIONS[-1]
    if parameters.rules.contribution > last:
        raise ValueError(f"the grid of contributions to the ETF ends at {last:,.0f} euros, below "
                         "the contribution to the fund")
    lowest = min(contributions.flows(ral, parameters.rules).etf for ral in parameters.ral)
    if lowest < first:
        raise ValueError(f"the grid of contributions to the ETF starts at {first:,.0f} euros, "
                         f"above the {lowest:,.0f} euros of a RAL in the parameters")


def share_digits(result: simulation.Result) -> int:
    """Enough digits that a share of the paths below 1 is never written as 1, nor one above 0
    as 0: the smallest step is one path."""
    return max(SHARE_DIGITS, len(str(len(result.prices) - 1)))


def fund_ahead(result: simulation.Result, etf: str, measure: str, year: int,
               amounts: np.ndarray = ETF_CONTRIBUTIONS) -> np.ndarray:
    """Share of the paths in which, after `year` years, the fund is worth more than an ETF that
    receives each of `amounts` a year."""
    # The fund is ahead when its value for every euro a year in the ETF is above the amount.
    break_even = np.sort(result.fund[measure][:, year - 1]
                         / result.etf_per_euro[etf][measure][:, year - 1])
    return 1 - np.searchsorted(break_even, amounts, side="right") / len(break_even)


def fund_ahead_by_year(result: simulation.Result) -> dict:
    """The shares of `fund_ahead`, by ETF and measure: one list per year."""
    digits = share_digits(result)
    return {etf: {measure: [rounded(fund_ahead(result, etf, measure, int(year)), digits)
                            for year in result.years]
                  for measure in simulation.MEASURES}
            for etf in simulation.ETFS}


def percentiles(result: simulation.Result) -> dict:
    """Percentiles by year, those of the parameters, of the fund, in euros, and of each ETF, for
    1 euro a year: net if paid out, in euros of today."""
    chosen = result.parameters.percentiles
    tables = simulation.plan_percentiles(result, chosen, ("net",), ("real",))
    return {plan: {f"p{p}": rounded(row, EURO_DIGITS if plan == "fund" else PER_EURO_DIGITS)
                   for p, row in zip(chosen, table, strict=True)}
            for (plan, _, _), table in tables.items()}


def means(result: simulation.Result) -> dict:
    """Where the mean nominal value after the last year comes from, besides the contributions:
    in euros for the fund, for 1 euro a year for each ETF."""
    # These parts of the fund are the same at every RAL; those of an ETF scale with `etf`.
    one_euro = replace(result.flows[0], etf=1.0)
    parts = ("gains", "yearly_tax", "exit_tax", "net")
    document = {}
    for etf in simulation.ETFS:
        split = simulation.who_pays(result, one_euro, etf)
        document["fund"] = {part: round(float(split["fund"][part]), EURO_DIGITS)
                            for part in parts}
        document[f"etf_{etf}"] = {part: round(float(split[etf][part]), PER_EURO_DIGITS)
                                  for part in parts}
    return document


def last_year(result: simulation.Result) -> dict:
    """The shares of `fund_ahead` after the last year, net if paid out, by ETF."""
    return {etf: rounded(fund_ahead(result, etf, "net", len(result.years)), share_digits(result))
            for etf in simulation.ETFS}


def components() -> list[dict]:
    """The composition of the fund: public weights and how each component is built."""
    return [{"name": c.name, "weight": c.weight, "description": c.description,
             "government": c.government, "proxy": c.name in composition.PROXIES}
            for c in composition.COMPONENTS]


def document(result: simulation.Result) -> dict:
    """The results of the base run."""
    flows = simulation.flows_table(result)
    # Cents for the amounts; `marginal_rate` is a fraction and stays as it is.
    flows = flows.round({column: 2 for column in flows.columns if column != "marginal_rate"})
    return {
        "components": components(),
        "flows": flows.to_dict(orient="records"),
        "etf_contributions": rounded(ETF_CONTRIBUTIONS, 0),
        "fund_ahead": fund_ahead_by_year(result),
        "percentiles_net_real": percentiles(result),
        "means_nominal": means(result),
    }
