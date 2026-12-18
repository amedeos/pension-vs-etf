"""Offline tests of the Monte Carlo simulation. Every value here is invented."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pension_vs_etf import cli, simulation
from tests.fakes import invented_archive

REPOSITORY_PARAMETERS = Path(__file__).resolve().parents[1] / "config" / "simulation.toml"
FREE = simulation.Fund(management_cost=0.0, membership_fee=0.0, tax_rate=0.0)
FREE_ETF = simulation.Etf(ter={"world": 0.0, "acwi": 0.0}, stamp_duty=0.0, gains_tax=0.0)


def annuity(rate: float, months: int) -> float:
    """Value of 1/12 paid at the start of every month for `months` months."""
    return (1 + rate) * ((1 + rate) ** months - 1) / rate / 12


# --- paths --------------------------------------------------------------------------------------


def test_blocks_are_consecutive_rows_that_wrap_around():
    rows = simulation.block_indices(5, paths=200, months=12, block=4,
                                    rng=np.random.default_rng(1))
    assert rows.shape == (200, 12)
    steps = (rows[:, 1:] - rows[:, :-1]) % 5
    inside = np.ones(11, dtype=bool)
    inside[[3, 7]] = False  # the first month of the second and third blocks
    assert (steps[:, inside] == 1).all()  # (0 - 4) % 5 == 1: a block wraps from row 4 to 0
    assert ((rows[:, :3] == 4) & (rows[:, 1:4] == 0)).any()


def test_the_same_seed_gives_the_same_paths_and_rows_stay_together():
    history = pd.DataFrame({"a": np.arange(10.0), "b": 10 * np.arange(10.0)})
    first = simulation.bootstrap(history, 50, 24, 6, np.random.default_rng(7))
    second = simulation.bootstrap(history, 50, 24, 6, np.random.default_rng(7))
    assert (first["a"] == second["a"]).all()
    assert (first["b"] == 10 * first["a"]).all()


# --- the plans ----------------------------------------------------------------------------------


def test_an_etf_without_costs_grows_as_an_annuity_and_pays_tax_on_gains():
    returns = np.full((1, 36), 0.005)
    plan = simulation.etf_plan(returns, 0.0, replace(FREE_ETF, gains_tax=0.26))
    assert plan["gross"][0, 2] == pytest.approx(annuity(0.005, 36))
    assert plan["net"][0, 2] == pytest.approx(plan["gross"][0, 2]
                                              - 0.26 * (plan["gross"][0, 2] - 3))


def test_an_etf_pays_its_stamp_duty_and_no_tax_on_a_loss():
    plan = simulation.etf_plan(np.zeros((1, 12)), 0.0, replace(FREE_ETF, stamp_duty=0.002))
    assert plan["gross"][0, 0] == pytest.approx(0.998)
    losing = simulation.etf_plan(np.full((1, 12), -0.01), 0.0, replace(FREE_ETF, gains_tax=0.26))
    assert losing["net"][0, 0] == losing["gross"][0, 0]


def test_the_stamp_duty_does_not_lower_the_taxable_gain():
    plan = simulation.etf_plan(np.full((1, 12), 0.005), 0.0,
                               replace(FREE_ETF, stamp_duty=0.002, gains_tax=0.26))
    before_duty = annuity(0.005, 12)
    assert plan["gross"][0, 0] == pytest.approx(0.998 * before_duty)
    assert plan["net"][0, 0] == pytest.approx(0.998 * before_duty - 0.26 * (before_duty - 1))


def test_a_fund_without_costs_or_tax_grows_as_an_annuity():
    returns = np.full((1, 24), 0.004)
    plan = simulation.fund_plan(returns, np.zeros((1, 24)), 1200.0, replace(
        FREE, benefit_tax_max=0.0, benefit_tax_min=0.0), government_share=0.3)
    assert plan["gross"][0].tolist() == pytest.approx([1200 * annuity(0.004, 12),
                                                       1200 * annuity(0.004, 24)])


@pytest.mark.parametrize("monthly", [0.01, -0.01])
def test_the_fund_tax_is_symmetric(monthly):
    returns = np.full((1, 12), monthly)
    untaxed = simulation.fund_plan(returns, np.zeros((1, 12)), 1200.0, FREE, 0.3)["gross"][0, 0]
    taxed = simulation.fund_plan(returns, np.zeros((1, 12)), 1200.0, replace(FREE, tax_rate=0.2),
                                 0.3)["gross"][0, 0]
    assert taxed == pytest.approx(untaxed - 0.2 * (untaxed - 1200))
    assert (taxed > untaxed) == (monthly < 0)


def test_government_bonds_are_taxed_on_62_5_percent_of_their_result():
    returns = np.full((1, 12), 0.01)
    fund = replace(FREE, tax_rate=0.2)
    untaxed = simulation.fund_plan(returns, returns, 1200.0, FREE, 0.3)["gross"][0, 0]
    taxed = simulation.fund_plan(returns, returns, 1200.0, fund, 0.3)["gross"][0, 0]
    assert taxed == pytest.approx(untaxed - 0.125 * (untaxed - 1200))


def test_the_tax_on_the_benefit_falls_after_15_years():
    rates = simulation.Fund().benefit_tax(np.array([10, 15, 16, 20, 30, 35, 40]))
    assert rates.tolist() == pytest.approx([0.15, 0.15, 0.147, 0.135, 0.105, 0.09, 0.09])
    plan = simulation.fund_plan(np.zeros((1, 360)), np.zeros((1, 360)), 5300.0,
                                replace(FREE, benefit_tax_max=0.15, benefit_tax_min=0.09), 0.3)
    assert plan["net"][0, -1] == pytest.approx(plan["gross"][0, -1] - 0.105 * 5300 * 30)


def test_the_tax_on_the_benefit_never_exceeds_what_the_fund_is_worth():
    losing = simulation.fund_plan(np.full((1, 12), -0.05), np.zeros((1, 12)), 1200.0,
                                  replace(FREE, benefit_tax_max=0.15), 0.3)
    assert losing["gross"][0, 0] < 1200
    assert losing["net"][0, 0] == pytest.approx(0.85 * losing["gross"][0, 0])


def test_the_price_level_compounds_inflation():
    assert simulation.price_level(np.full((1, 24), 0.01))[0].tolist() == pytest.approx(
        [1.01 ** 12, 1.01 ** 24])


def test_overtaking_is_the_first_year_the_etf_stays_ahead():
    fund = np.array([[5.0, 5.0, 5.0, 5.0]] * 3)
    etf = np.array([[6.0, 4.0, 6.0, 7.0],   # ahead for good from year 3
                    [4.0, 4.0, 4.0, 6.0],   # from year 4
                    [6.0, 6.0, 6.0, 4.0]])  # behind in the last year: never
    assert simulation.overtaking_years(fund, etf).tolist() == [3, 4, 0]


# --- parameters, run and command ----------------------------------------------------------------


def test_the_repository_parameters_load():
    parameters = simulation.load_parameters(REPOSITORY_PARAMETERS)
    assert parameters.rules.contribution == 5300
    assert parameters.rules.brackets[-1] == (float("inf"), 0.43)
    assert parameters.ral[-1] == 150_000
    assert simulation.with_fund_ter(parameters).fund.membership_fee == 0


def test_parameters_that_cannot_give_a_result_are_refused(tmp_path):
    with pytest.raises(ValueError, match="paths"):
        simulation.check(replace(simulation.Parameters(), paths=0))
    broken = tmp_path / "broken.toml"
    broken.write_text(REPOSITORY_PARAMETERS.read_text().replace("[variants]", "[other]"))
    with pytest.raises(ValueError, match="missing or invalid parameter"):
        simulation.load_parameters(broken)


def test_a_deterministic_run_uses_the_geometric_means():
    months = pd.date_range("2001-01-31", periods=24, freq="ME")
    history = pd.DataFrame({"fund": 0.004, "government": 0.001, "world": 0.005, "acwi": 0.005,
                            "inflation": 0.002}, index=months)
    parameters = replace(simulation.Parameters(), years=2, ral=(40_000.0,))
    result = simulation.run(history, parameters, 0.31, deterministic=True)
    assert result.prices[0].tolist() == pytest.approx([1.002 ** 12, 1.002 ** 24])
    expected = simulation.etf_plan(np.full((1, 24), 0.005), 0.002, simulation.Etf())
    assert result.etf_per_euro["world"]["gross"] == pytest.approx(expected["gross"])
    assert result.fund["gross"].shape == (1, 2)


def small_parameters(tmp_path):
    text = REPOSITORY_PARAMETERS.read_text()
    for old, new in (('end = "2026-11"', 'end = "2001-12"'), ("years = 30", "years = 2"),
                     ("paths = 10000", "paths = 20"), ("block_months = 12", "block_months = 3")):
        assert old in text
        text = text.replace(old, new)
    path = tmp_path / "simulation.toml"
    path.write_text(text)
    return path


def test_the_commands_run_on_an_invented_archive(tmp_path, capsys):
    root, config = invented_archive(tmp_path)
    parameters = small_parameters(tmp_path)
    common = ["--data-dir", str(root), "--config", str(config)]
    output = tmp_path / "out"
    assert cli.main([*common, "history", "--parameters", str(parameters),
                     "--output", str(output)]) == 0
    assert (output / "history" / "monthly.csv").exists()
    assert cli.main([*common, "simulate", "--parameters", str(parameters), "--output",
                     str(output), "--variant", "credit-as-government"]) == 0
    folder = output / "simulation" / "credit-as-government-block3"
    for name in ("flows.csv", "percentiles.csv", "fund_ahead.csv", "overtaking.csv",
                 "amounts.png", "probability.png"):
        assert (folder / name).exists(), name
    shares = pd.read_csv(folder / "overtaking.csv").groupby(["ral", "etf", "measure"])["share"]
    assert shares.sum().to_numpy() == pytest.approx(1.0)
    assert "probability that the fund is ahead" in capsys.readouterr().out
    for variant in ("base", "fund-ter"):
        assert cli.main([*common, "simulate", "--parameters", str(parameters), "--output",
                         str(output), "--deterministic", "--no-charts",
                         "--variant", variant]) == 0
        assert (output / "simulation" / f"{variant}-deterministic" / "flows.csv").exists()
    assert cli.main([*common, "simulate", "--parameters", str(parameters), "--output",
                     str(output), "--paths", "0"]) == 2
    assert "paths must be at least 1" in capsys.readouterr().err
