"""Offline tests of the contribution flows."""

import math

import pytest

from pension_vs_etf import contributions

BRACKETS = contributions.Rules().brackets


def test_income_tax_follows_the_brackets():
    assert contributions.income_tax(20_000, BRACKETS) == pytest.approx(4_600)
    assert contributions.income_tax(40_000, BRACKETS) == pytest.approx(6_440 + 3_960)
    assert contributions.income_tax(60_000, BRACKETS) == pytest.approx(6_440 + 7_260 + 4_300)
    assert contributions.income_tax(0, BRACKETS) == 0


@pytest.mark.parametrize("ral, employer, worker, saving, etf, rate", [
    (40_000, 620.0, 4_680.0, 1_544.4, 3_135.6, 0.33),
    (150_000, 2_325.0, 2_975.0, 1_279.25, 1_695.75, 0.43),
    (30_000, 465.0, 4_835.0, 1_112.05, 3_722.95, 0.23),
])
def test_flows_at_the_same_net_cost(ral, employer, worker, saving, etf, rate):
    result = contributions.flows(ral)
    assert (result.employer, result.worker) == pytest.approx((employer, worker))
    assert result.saving == pytest.approx(saving)
    assert result.etf == pytest.approx(etf)
    assert result.marginal_rate == rate
    assert result.fund == pytest.approx(5_300)


def test_a_deduction_across_two_brackets_saves_at_both_rates():
    # Taxable income 30,000 and a deduction of 4,000: 2,000 at 33% and 2,000 at 23%.
    rules = contributions.Rules(employer_rate=0.0, social_security_rate=0.0, contribution=4_000)
    assert contributions.flows(30_000, rules).saving == pytest.approx(2_000 * 0.33 + 2_000 * 0.23)


def test_the_employer_cannot_pay_more_than_the_contribution():
    with pytest.raises(ValueError, match="employer alone"):
        contributions.flows(400_000)


def test_the_brackets_must_end_without_a_limit():
    with pytest.raises(ValueError):
        contributions.Rules(brackets=((28_000.0, 0.23), (50_000.0, 0.33)))
    assert contributions.Rules().brackets[-1][0] == math.inf
