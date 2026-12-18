"""Monte Carlo simulation of 30 years of savings: Fon.Te. Dinamico against ETFs on MSCI World
and MSCI ACWI, at the same net cost for the worker.

Every path draws whole rows of the monthly history (`composition.history`) in circular blocks,
so the fund, both ETFs and inflation always move together, as they did in the same months. Each
month the plans receive their contribution at the start and earn that month's return:

- the fund pays a management cost on its assets and a fixed membership fee out of the
  contributions, and at the end of every year a tax on its result: 20% on the result of
  non-government assets, 20% on 62.5% of the result of government bonds. The tax is symmetric: a
  loss gives a tax credit, as in the fund's accounts;
- an ETF pays its TER and, at the end of every year, a stamp duty on its value.

At the end of every year each plan also has a value net of the tax due if it were paid out:
26% on the gains of an ETF, which the stamp duty paid does not reduce; for the fund, the tax on
the benefit (15%, minus 0.3 points for every year of membership after the fifteenth, at least
9%) on the deducted contributions, since its returns are taxed every year, and never on more
than the fund is worth. Real values divide by the euro area prices of the same path.

The ETF plans are computed for 1 euro a year and scaled by the contribution of each RAL: their
value, and their net value, are proportional to it.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from pension_vs_etf import contributions

DEFAULT_PARAMETERS = Path("config", "simulation.toml")
ETFS = ("world", "acwi")
MEASURES = ("gross", "net")


@dataclass(frozen=True)
class Fund:
    management_cost: float = 0.0017
    membership_fee: float = 22.0
    tax_rate: float = 0.20
    government_taxable_share: float = 0.625
    benefit_tax_max: float = 0.15
    benefit_tax_min: float = 0.09
    benefit_tax_step: float = 0.003
    benefit_tax_after: int = 15

    def benefit_tax(self, years: np.ndarray) -> np.ndarray:
        """Tax rate on the benefit after `years` of membership."""
        reduction = self.benefit_tax_step * np.maximum(np.asarray(years) - self.benefit_tax_after,
                                                       0)
        return np.maximum(self.benefit_tax_max - reduction, self.benefit_tax_min)


@dataclass(frozen=True)
class Etf:
    ter: dict[str, float] = field(default_factory=lambda: {"world": 0.002, "acwi": 0.002})
    stamp_duty: float = 0.002
    gains_tax: float = 0.26


@dataclass(frozen=True)
class Parameters:
    rules: contributions.Rules = contributions.Rules()
    ral: tuple[float, ...] = (30_000.0, 40_000.0, 50_000.0, 60_000.0, 80_000.0, 100_000.0,
                              120_000.0, 150_000.0)
    fund: Fund = Fund()
    etf: Etf = Etf()
    history_start: str = "2001-01"
    history_end: str = "2026-11"
    years: int = 30
    paths: int = 10_000
    block_months: int = 12
    seed: int = 20261218
    percentiles: tuple[int, ...] = (5, 10, 25, 50, 75, 90, 95)
    fund_ter_management_cost: float = 0.0027


def check(parameters: Parameters) -> Parameters:
    """Refuse settings that cannot give a result."""
    for name in ("years", "paths", "block_months"):
        if getattr(parameters, name) < 1:
            raise ValueError(f"{name} must be at least 1")
    if not parameters.ral:
        raise ValueError("the RAL grid is empty")
    return parameters


def load_parameters(path: Path = DEFAULT_PARAMETERS) -> Parameters:
    with open(path, "rb") as file:
        data = tomllib.load(file)
    try:
        return check(_parameters(data))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path}: missing or invalid parameter: {exc}") from exc


def _parameters(data: dict) -> Parameters:
    c, tax, fund, etf = data["contributions"], data["income_tax"], data["fund"], data["etf"]
    brackets = tuple((float(limit), float(rate)) for limit, rate in tax["brackets"])
    rules = contributions.Rules(
        contribution=float(c["annual"]), employer_rate=float(c["employer_rate"]),
        social_security_rate=float(c["social_security_rate"]),
        brackets=brackets + ((float("inf"), float(tax["top_rate"])),))
    simulation = data["simulation"]
    return Parameters(
        rules=rules,
        ral=tuple(float(ral) for ral in c["ral"]),
        fund=Fund(**{key: (int(value) if key == "benefit_tax_after" else float(value))
                     for key, value in fund.items()}),
        etf=Etf(ter={name: float(etf[f"ter_{name}"]) for name in ETFS},
                stamp_duty=float(etf["stamp_duty"]), gains_tax=float(etf["gains_tax"])),
        history_start=data["history"]["start"], history_end=data["history"]["end"],
        years=int(simulation["years"]), paths=int(simulation["paths"]),
        block_months=int(simulation["block_months"]), seed=int(simulation["seed"]),
        percentiles=tuple(int(p) for p in simulation["percentiles"]),
        fund_ter_management_cost=float(data["variants"]["fund_ter_management_cost"]))


def with_fund_ter(parameters: Parameters) -> Parameters:
    """The variant that charges the whole TER on the assets and no membership fee."""
    fund = replace(parameters.fund, management_cost=parameters.fund_ter_management_cost,
                   membership_fee=0.0)
    return replace(parameters, fund=fund)


# --- paths --------------------------------------------------------------------------------------


def block_indices(rows: int, paths: int, months: int, block: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Row numbers of `paths` paths of `months` months, made of blocks of consecutive rows that
    wrap around the end of the history (a circular block bootstrap)."""
    if rows < 1 or block < 1:
        raise ValueError("the history and the blocks must have at least one month")
    blocks = -(-months // block)
    starts = rng.integers(0, rows, size=(paths, blocks))
    rows_of_blocks = (starts[:, :, None] + np.arange(block)[None, None, :]) % rows
    return rows_of_blocks.reshape(paths, blocks * block)[:, :months]


def bootstrap(history: pd.DataFrame, paths: int, months: int, block: int,
              rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Every column of the history on the same resampled months."""
    rows = block_indices(len(history), paths, months, block, rng)
    return {column: history[column].to_numpy()[rows] for column in history.columns}


def constant(history: pd.DataFrame, months: int) -> dict[str, np.ndarray]:
    """One path where every column earns its geometric mean every month, for checks. The
    government part keeps its average share of the fund's return."""
    growth = (1 + history).prod() ** (1 / len(history)) - 1
    path = {column: np.full((1, months), growth[column]) for column in history.columns}
    share = history["government"].mean() / history["fund"].mean()
    path["government"] = path["fund"] * share
    return path


# --- the plans ----------------------------------------------------------------------------------


def fund_plan(fund_returns: np.ndarray, government_returns: np.ndarray, contribution: float,
              fund: Fund, government_share: float) -> dict[str, np.ndarray]:
    """Year-end values of the fund, before and after the tax on the benefit: arrays of shape
    (paths, years)."""
    paths, months = fund_returns.shape
    years = months // 12
    invested = (contribution - fund.membership_fee) / 12
    # As in the fund's accounts (2025 financial statements), the government part of the result
    # is what the government bonds actually earned, not their share of the assets.
    government_rate = fund.tax_rate * fund.government_taxable_share
    value = np.zeros(paths)
    gross = np.empty((paths, years))
    result_government, result_other = np.zeros(paths), np.zeros(paths)
    for month in range(years * 12):
        value += invested
        earned = value * fund_returns[:, month]
        from_government = value * government_returns[:, month]
        cost = value * fund.management_cost / 12
        value += earned - cost
        result_government += from_government - cost * government_share
        result_other += earned - from_government - cost * (1 - government_share)
        if month % 12 == 11:
            value -= fund.tax_rate * result_other + government_rate * result_government
            gross[:, month // 12] = value
            result_government[:] = 0.0
            result_other[:] = 0.0
    years_of_membership = np.arange(1, years + 1)
    deducted = contribution * years_of_membership
    # The tax falls on the deducted contributions, but never on more than the fund is worth.
    net = gross - fund.benefit_tax(years_of_membership) * np.minimum(gross, deducted)
    return {"gross": gross, "net": net}


def etf_plan(returns: np.ndarray, ter: float, etf: Etf) -> dict[str, np.ndarray]:
    """Year-end values of an ETF plan of 1 euro a year, before and after the tax on the gains."""
    paths, months = returns.shape
    years = months // 12
    value, duty_paid = np.zeros(paths), np.zeros(paths)
    gross, duty = np.empty((paths, years)), np.empty((paths, years))
    for month in range(years * 12):
        value = (value + 1 / 12) * (1 + returns[:, month] - ter / 12)
        if month % 12 == 11:
            stamp = etf.stamp_duty * value
            value -= stamp
            duty_paid += stamp
            gross[:, month // 12] = value
            duty[:, month // 12] = duty_paid
    paid = np.arange(1, years + 1)
    # The stamp duty lowers the value but not the taxable gain: it is not a deductible cost.
    net = gross - etf.gains_tax * np.maximum(gross + duty - paid, 0.0)
    return {"gross": gross, "net": net}


def price_level(inflation: np.ndarray) -> np.ndarray:
    """Year-end price level of every path (1 at the start)."""
    paths, months = inflation.shape
    return np.cumprod(1 + inflation, axis=1)[:, 11::12][:, : months // 12]


@dataclass
class Result:
    parameters: Parameters
    flows: list[contributions.Flows]
    fund: dict[str, np.ndarray]
    etf_per_euro: dict[str, dict[str, np.ndarray]]
    prices: np.ndarray

    @property
    def years(self) -> np.ndarray:
        return np.arange(1, self.prices.shape[1] + 1)

    def etf(self, name: str, measure: str, flows: contributions.Flows) -> np.ndarray:
        return flows.etf * self.etf_per_euro[name][measure]


def run(history: pd.DataFrame, parameters: Parameters, government_share: float, *,
        deterministic: bool = False) -> Result:
    months = parameters.years * 12
    if deterministic:
        paths = constant(history, months)
    else:
        rng = np.random.default_rng(parameters.seed)
        paths = bootstrap(history, parameters.paths, months, parameters.block_months, rng)
    flows = [contributions.flows(ral, parameters.rules) for ral in parameters.ral]
    return Result(
        parameters=parameters,
        flows=flows,
        fund=fund_plan(paths["fund"], paths["government"], parameters.rules.contribution,
                       parameters.fund, government_share),
        etf_per_euro={name: etf_plan(paths[name], parameters.etf.ter[name], parameters.etf)
                      for name in ETFS},
        prices=price_level(paths["inflation"]),
    )


# --- summaries ----------------------------------------------------------------------------------


def percentile_table(result: Result) -> pd.DataFrame:
    """Percentiles of every plan, RAL, measure and year, in nominal and real terms."""
    columns = [f"p{p}" for p in result.parameters.percentiles]
    rows = []
    for flows in result.flows:
        for measure in MEASURES:
            plans = {"fund": result.fund[measure]}
            plans.update({f"etf_{name}": result.etf(name, measure, flows) for name in ETFS})
            for plan, values in plans.items():
                for terms, scaled in (("nominal", values), ("real", values / result.prices)):
                    quantiles = np.percentile(scaled, result.parameters.percentiles, axis=0)
                    for year, row in zip(result.years, quantiles.T, strict=True):
                        rows.append([flows.ral, plan, measure, terms, year, *row])
    return pd.DataFrame(rows, columns=["ral", "plan", "measure", "terms", "year", *columns])


def lead_table(result: Result) -> pd.DataFrame:
    """Share of the paths in which the fund is worth more than each ETF, year by year. The
    comparison is the same in real terms, since both divide by the same prices."""
    rows = []
    for flows in result.flows:
        for name in ETFS:
            for measure in MEASURES:
                ahead = (result.fund[measure] > result.etf(name, measure, flows)).mean(axis=0)
                rows += [[flows.ral, name, measure, year, share]
                         for year, share in zip(result.years, ahead, strict=True)]
    return pd.DataFrame(rows, columns=["ral", "etf", "measure", "year", "fund_ahead"])


def overtaking_years(fund: np.ndarray, etf: np.ndarray) -> np.ndarray:
    """For every path, the first year from which the ETF stays ahead of the fund to the end of
    the horizon, or 0 when the fund is still ahead in the last year."""
    behind = etf > fund
    stays = np.flip(np.logical_and.accumulate(np.flip(behind, axis=1), axis=1), axis=1)
    first = stays.argmax(axis=1) + 1
    return np.where(stays[:, -1], first, 0)


def overtaking_table(result: Result) -> pd.DataFrame:
    """Distribution of the year in which each ETF overtakes the fund for good (0: never)."""
    rows = []
    for flows in result.flows:
        for name in ETFS:
            for measure in MEASURES:
                years = overtaking_years(result.fund[measure], result.etf(name, measure, flows))
                values, counts = np.unique(years, return_counts=True)
                rows += [[flows.ral, name, measure, int(year), count / len(years)]
                         for year, count in zip(values, counts, strict=True)]
    return pd.DataFrame(rows, columns=["ral", "etf", "measure", "year", "share"])


def flows_table(result: Result) -> pd.DataFrame:
    return pd.DataFrame([{
        "ral": f.ral, "taxable": f.taxable, "marginal_rate": f.marginal_rate,
        "employer": f.employer, "worker": f.worker, "tax_saving": f.saving, "fund": f.fund,
        "etf": f.etf} for f in result.flows])


def summary(result: Result, measure: str = "net", horizons: tuple[int, ...] = (10, 20, 30),
            ) -> pd.DataFrame:
    """Median values in thousands of euros (nominal) and the probability that the fund leads,
    for every RAL, at a few horizons."""
    rows = []
    for flows in result.flows:
        row: dict[str, float] = {"ral": flows.ral, "etf_per_year": flows.etf}
        for year in horizons:
            if year > len(result.years):
                continue
            column = year - 1
            row[f"fund_{year}y"] = np.median(result.fund[measure][:, column]) / 1000
            for name in ETFS:
                etf = result.etf(name, measure, flows)
                row[f"{name}_{year}y"] = np.median(etf[:, column]) / 1000
                row[f"P(fund>{name})_{year}y"] = (result.fund[measure][:, column]
                                                  > etf[:, column]).mean()
        rows.append(row)
    return pd.DataFrame(rows)


# --- charts -------------------------------------------------------------------------------------


def write_charts(result: Result, folder: Path) -> list[Path]:
    """Two PNG charts: the net real values of every RAL, and the probability that the fund
    leads, year by year."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    years = result.years
    columns = 4
    rows = -(-len(result.flows) // columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.2 * rows), sharex=True,
                                squeeze=False)
    for axis, flows in zip(axes.flat, result.flows, strict=False):
        plans = {"Fon.Te. Dinamico": result.fund["net"],
                 "ETF MSCI World": result.etf("world", "net", flows),
                 "ETF MSCI ACWI": result.etf("acwi", "net", flows)}
        for (label, values), style in zip(plans.items(), ("-", "-", "--"), strict=True):
            real = values / result.prices / 1000
            low, median, high = np.percentile(real, [10, 50, 90], axis=0)
            line, = axis.plot(years, median, style, label=label)
            if style == "-":
                axis.fill_between(years, low, high, color=line.get_color(), alpha=0.15)
        axis.set_title(f"RAL {flows.ral:,.0f}: ETF {flows.etf:,.0f} a year", fontsize=9)
        axis.grid(alpha=0.3)
    for axis in axes.flat[len(result.flows):]:
        axis.set_visible(False)
    axes.flat[0].legend(fontsize=8)
    figure.supylabel("thousands of euros of today, net if paid out (median, 10-90%)")
    figure.supxlabel("years")
    figure.tight_layout()
    amounts = folder / "amounts.png"
    figure.savefig(amounts, dpi=120)
    plt.close(figure)

    figure, axes = plt.subplots(1, len(ETFS), figsize=(11, 4), sharey=True)
    for axis, name in zip(axes, ETFS, strict=True):
        for flows in result.flows:
            ahead = (result.fund["net"] > result.etf(name, "net", flows)).mean(axis=0)
            axis.plot(years, 100 * ahead, label=f"RAL {flows.ral / 1000:.0f}k")
        axis.set_title(f"Fon.Te. ahead of the ETF on MSCI {name.upper()} (net if paid out)",
                       fontsize=10)
        axis.set_xlabel("years")
        axis.set_ylim(0, 100)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("share of the paths, %")
    axes[-1].legend(fontsize=8)
    figure.tight_layout()
    probability = folder / "probability.png"
    figure.savefig(probability, dpi=120)
    plt.close(figure)
    return [amounts, probability]
