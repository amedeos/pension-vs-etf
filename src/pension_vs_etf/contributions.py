"""Yearly cash flows of the two savings plans, at the same net cost for the worker.

The pension fund receives a fixed yearly contribution (5,300 euros, the deductible limit): the
employer pays a share of the gross salary (RAL), the worker pays the rest and deducts it from
taxable income. The ETF plan receives what the fund costs the worker after that deduction: the
worker's share minus the income tax it saves. The employer's share only exists in the fund.

The income tax is simplified on purpose: the taxable income is the RAL minus the employee's
social security contributions, taxed with the national brackets only (no regional or municipal
surcharges, no tax credits). The saving of a deduction is computed exactly, also when it crosses
a bracket.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Rules:
    """The contribution and income tax rules of the comparison."""

    contribution: float = 5300.0  # yearly contribution to the fund, employer's share included
    employer_rate: float = 0.0155  # employer's share, as a fraction of the RAL
    social_security_rate: float = 0.0919  # employee's social security contributions
    # Upper limits and rates of the income tax brackets; the last one has no limit.
    brackets: tuple[tuple[float, float], ...] = ((28_000.0, 0.23), (50_000.0, 0.33),
                                                 (math.inf, 0.43))

    def __post_init__(self) -> None:
        limits = [limit for limit, _ in self.brackets]
        if not self.brackets or limits != sorted(limits) or limits[-1] != math.inf:
            raise ValueError("the brackets must be sorted and the last one must have no limit")
        if not all(math.isfinite(limit) for limit in limits[:-1]):
            raise ValueError("only the last bracket may have no limit: its rate is top_rate")


@dataclass(frozen=True)
class Flows:
    """The yearly flows of one RAL."""

    ral: float
    taxable: float  # taxable income before the deduction
    marginal_rate: float  # income tax rate of the last euro of taxable income
    employer: float  # the employer's contribution to the fund
    worker: float  # the worker's contribution to the fund, deducted from taxable income
    saving: float  # income tax saved by the deduction
    etf: float  # what goes into the ETF: the worker's net cost of the fund

    @property
    def fund(self) -> float:
        return self.employer + self.worker


def income_tax(taxable: float, brackets: Sequence[tuple[float, float]]) -> float:
    """Income tax of a taxable income, with the national brackets only."""
    tax, lower = 0.0, 0.0
    for limit, rate in brackets:
        if taxable <= lower:
            break
        tax += (min(taxable, limit) - lower) * rate
        lower = limit
    return tax


def marginal_rate(taxable: float, brackets: Sequence[tuple[float, float]]) -> float:
    return next(rate for limit, rate in brackets if taxable <= limit)


def flows(ral: float, rules: Rules = Rules()) -> Flows:
    """The flows of both plans for a constant RAL."""
    employer = rules.employer_rate * ral
    worker = rules.contribution - employer
    if worker < 0:
        raise ValueError(f"with a RAL of {ral:,.0f} the employer alone pays more than "
                         f"{rules.contribution:,.0f} a year")
    taxable = ral * (1 - rules.social_security_rate)
    saving = (income_tax(taxable, rules.brackets)
              - income_tax(max(taxable - worker, 0.0), rules.brackets))
    return Flows(ral=ral, taxable=taxable, marginal_rate=marginal_rate(taxable, rules.brackets),
                 employer=employer, worker=worker, saving=saving, etf=worker - saving)
