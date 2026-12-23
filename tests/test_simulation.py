"""Offline tests of the Monte Carlo simulation. Every value here is invented."""

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pension_vs_etf import cli, composition, simulation
from tests.fakes import invented_archive
from tests.test_output import EXPONENT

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
    plan = simulation.etf_plan(np.zeros((1, 24)), 0.0, replace(FREE_ETF, stamp_duty=0.002))
    assert plan["gross"][0, 0] == pytest.approx(0.998)
    assert plan["duty"][0].tolist() == pytest.approx([0.002, 0.002 + 0.002 * (0.998 + 1)])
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
    tax = simulation.fund_plan(returns, np.zeros((1, 12)), 1200.0, replace(FREE, tax_rate=0.2),
                               0.3)["tax"][0, 0]
    assert tax == pytest.approx(untaxed - taxed)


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
    assert parameters.etf == simulation.Etf()  # the defaults in the code match the file
    assert simulation.with_fund_ter(parameters).fund.membership_fee == 0


def test_parameters_written_before_batches_still_load(tmp_path):
    old = tmp_path / "old.toml"
    old.write_text("\n".join(line for line in REPOSITORY_PARAMETERS.read_text().splitlines()
                             if not line.startswith("batch_paths")) + "\n")
    assert simulation.load_parameters(old).batch_paths == simulation.Parameters.batch_paths


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_the_cpu_quota_is_found_in_nested_cgroups_v2(tmp_path):
    write(tmp_path / "a" / "b" / "cpu.max", "max 100000\n")
    write(tmp_path / "a" / "cpu.max", "300000 100000\n")
    assert simulation.cgroup_cpu_limit("0::/a/b\n", tmp_path) == 3.0
    assert simulation.cgroup_cpu_limit("0::/\n", tmp_path) is None


def test_the_cpu_quota_is_found_in_cgroups_v1(tmp_path):
    folder = tmp_path / "cpu,cpuacct" / "docker" / "x"
    write(folder / "cpu.cfs_quota_us", "250000\n")
    write(folder / "cpu.cfs_period_us", "100000\n")
    write(tmp_path / "cpu,cpuacct" / "cpu.cfs_quota_us", "-1\n")
    write(tmp_path / "cpu,cpuacct" / "cpu.cfs_period_us", "100000\n")
    text = "12:memory:/docker/x\n4:cpu,cpuacct:/docker/x\n"
    assert simulation.cgroup_cpu_limit(text, tmp_path) == 2.5


def test_workers_never_fork():
    assert simulation.worker_context().get_start_method() in ("forkserver", "spawn")


def test_parameters_that_cannot_give_a_result_are_refused(tmp_path):
    with pytest.raises(ValueError, match="paths"):
        simulation.check(replace(simulation.Parameters(), paths=0))
    broken = tmp_path / "broken.toml"
    broken.write_text(REPOSITORY_PARAMETERS.read_text().replace("[variants]", "[other]"))
    with pytest.raises(ValueError, match="missing or invalid parameter"):
        simulation.load_parameters(broken)


@pytest.mark.parametrize("old, new, name", [
    ("ter_world = 0.0015", "ter_world = 0.15", "ter_world"),  # 0.15% written as a percentage
    ("ter_acwi = 0.0015", "ter_acwi = -0.0015", "ter_acwi"),
    ("stamp_duty = 0.002 ", "stamp_duty = 0.2 ", "stamp_duty"),
    ("management_cost = 0.0017", "management_cost = nan", "management_cost"),
    ("fund_ter_management_cost = 0.0027", "fund_ter_management_cost = 0.27",
     "fund_ter_management_cost"),
    ("benefit_tax_step = 0.003", "benefit_tax_step = 0.3", "benefit_tax_step"),
    ("gains_tax = 0.26", "gains_tax = 26", "gains_tax"),
    ("employer_rate = 0.0155", "employer_rate = 1.55", "employer_rate"),
    ("[50000, 0.33]", "[50000, 33]", "income tax brackets"),
])
def test_rates_that_are_not_fractions_are_refused(tmp_path, old, new, name):
    text = REPOSITORY_PARAMETERS.read_text()
    assert text.count(old) == 1
    path = tmp_path / "simulation.toml"
    path.write_text(text.replace(old, new))
    with pytest.raises(ValueError, match=f"{name} is .* must be a fraction"):
        simulation.load_parameters(path)


def test_free_plans_and_full_shares_are_accepted():
    parameters = replace(simulation.Parameters(), etf=FREE_ETF,
                         fund=replace(FREE, government_taxable_share=1.0))
    assert simulation.check(parameters) is parameters


def test_a_bracket_without_a_limit_is_refused_unless_it_is_the_last(tmp_path):
    path = tmp_path / "simulation.toml"
    path.write_text(REPOSITORY_PARAMETERS.read_text().replace("[50000, 0.33]", "[inf, 0.33]"))
    with pytest.raises(ValueError, match="only the last bracket"):
        simulation.load_parameters(path)


def test_the_history_months_may_be_toml_dates(tmp_path):
    path = tmp_path / "simulation.toml"
    path.write_text(REPOSITORY_PARAMETERS.read_text().replace('start = "2001-01"',
                                                              "start = 2001-01-01"))
    assert simulation.load_parameters(path) == simulation.load_parameters(REPOSITORY_PARAMETERS)


def tag(run=None, workers=1, data=None, **changes):
    """The tag of a run with the default parameters, invented returns and some changes."""
    parameters = replace(simulation.Parameters(), **changes)
    return cli.run_tag(cli.run_settings(run or {"variant": "base", "deterministic": False},
                                        parameters, workers,
                                        small_history() if data is None else data))


def test_the_folder_of_a_run_tells_its_parameters_apart():
    assert tag().startswith("ter0.15-") and tag() == tag(workers=6)
    other_ters = {"world": 0.0012, "acwi": 0.002}
    assert tag(etf=simulation.Etf(ter=other_ters)).startswith("ter0.12-0.2-")
    changes = [{}, {"etf": simulation.Etf(stamp_duty=0.001)},
               {"fund": simulation.Fund(management_cost=0.002)}, {"ral": (30_000.0,)},
               {"rules": replace(simulation.Parameters().rules, employer_rate=0.02)},
               {"years": 20}, {"paths": 20}, {"seed": 1}]
    assert len({tag(**change) for change in changes}) == len(changes)
    one = {"variant": "base", "deterministic": True}
    assert tag(one) == tag(one, paths=20, batch_paths=7, block_months=3, seed=1) != tag()
    assert tag(one) != tag(one, years=20)


def test_the_folder_of_a_run_tells_its_data_apart():
    revised = small_history()
    revised.iloc[3, 0] += 0.0001
    assert tag(data=revised) != tag()
    assert tag(data=small_history().iloc[1:]) != tag()
    assert tag(data=small_history() * (1 + 1e-14)) == tag()  # rounding is not a revision


def test_batches_cover_every_path_once():
    assert simulation.batch_sizes(10, 3) == [3, 3, 3, 1]
    assert simulation.batch_sizes(9, 3) == [3, 3, 3]
    assert simulation.batch_sizes(2, 5) == [2]
    assert simulation.available_cores() >= 1
    with pytest.raises(ValueError, match="batch_paths"):
        simulation.check(replace(simulation.Parameters(), batch_paths=0))
    with pytest.raises(ValueError, match="more than once"):
        simulation.check(replace(simulation.Parameters(), ral=(30_000.0, 40_000.0, 30_000.0)))


def small_history():
    months = pd.date_range("2001-01-31", periods=24, freq="ME")
    rng = np.random.default_rng(3)
    return pd.DataFrame({column: rng.normal(0.004, 0.03, len(months))
                         for column in ("fund", "government", "world", "acwi", "inflation")},
                        index=months)


def test_process_exists_tells_a_live_process_from_a_finished_one():
    import subprocess
    import sys

    finished = subprocess.run([sys.executable, "-c", "pass"], check=True)
    assert simulation.process_exists(os.getpid())
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    assert not simulation.process_exists(child.pid)
    assert finished.returncode == 0
    assert simulation.peak_memory() > 0


def test_the_cores_do_not_change_the_result():
    parameters = replace(simulation.Parameters(), years=2, paths=11, batch_paths=3,
                         ral=(40_000.0,))
    one = simulation.run(small_history(), parameters, 0.31, workers=1)
    two = simulation.run(small_history(), parameters, 0.31, workers=2)
    assert np.array_equal(one.fund["net"], two.fund["net"])
    assert np.array_equal(one.etf_per_euro["acwi"]["gross"], two.etf_per_euro["acwi"]["gross"])
    assert np.array_equal(one.prices, two.prices)
    assert one.fund["gross"].shape == (11, 2)


def test_scaled_percentiles_equal_the_percentiles_of_each_ral():
    parameters = replace(simulation.Parameters(), years=2, paths=50, batch_paths=20)
    result = simulation.run(small_history(), parameters, 0.31)
    table = simulation.percentile_table(result).set_index(["ral", "plan", "measure", "terms",
                                                           "year"]).sort_index()
    flows = result.flows[-1]
    direct = np.percentile(result.etf("world", "net", flows) / result.prices,
                           parameters.percentiles, axis=0)
    scaled = table.loc[(flows.ral, "etf_world", "net", "real")].to_numpy().T
    assert np.allclose(scaled, direct, rtol=1e-12)


def test_the_parts_of_the_savings_add_up_to_the_mean_net_value():
    parameters = replace(simulation.Parameters(), years=2, paths=40, batch_paths=40)
    result = simulation.run(small_history(), parameters, 0.31)
    for flows in result.flows:
        parts = simulation.who_pays(result, flows)
        fund, etf = parts["fund"], parts["world"]
        assert sum(value for key, value in fund.items() if key != "net") == pytest.approx(
            result.fund["net"][:, -1].mean(), rel=1e-12)
        assert sum(value for key, value in etf.items() if key != "net") == pytest.approx(
            result.etf("world", "net", flows)[:, -1].mean(), rel=1e-12)
        assert fund["you"] + fund["state"] + fund["employer"] == pytest.approx(
            2 * parameters.rules.contribution)
        assert etf["you"] == fund["you"] == pytest.approx(2 * flows.etf)
        assert etf["yearly_tax"] < 0 and etf["exit_tax"] <= 0 and fund["exit_tax"] <= 0
    first = simulation.who_pays(result, result.flows[0], "acwi", year=1)
    assert first["acwi"]["net"] == pytest.approx(
        result.etf("acwi", "net", result.flows[0])[:, 0].mean())


def test_a_deterministic_run_uses_the_geometric_means():
    months = pd.date_range("2001-01-31", periods=24, freq="ME")
    history = pd.DataFrame({"fund": 0.004, "government": 0.001, "world": 0.005, "acwi": 0.005,
                            "inflation": 0.002}, index=months)
    parameters = replace(simulation.Parameters(), years=2, ral=(40_000.0,))
    result = simulation.run(history, parameters, 0.31, deterministic=True)
    assert result.prices[0].tolist() == pytest.approx([1.002 ** 12, 1.002 ** 24])
    expected = simulation.etf_plan(np.full((1, 24), 0.005), 0.0015, simulation.Etf())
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


def only_folder(parent: Path, name: str) -> Path:
    """The only folder of a run whose name starts with `name`, whatever its fingerprint."""
    found = list(parent.glob(f"{name}-ter*"))
    assert len(found) == 1, found
    return found[0]


def test_the_commands_run_on_an_invented_archive(tmp_path, capsys):
    root, config = invented_archive(tmp_path)
    parameters = small_parameters(tmp_path)
    common = ["--data-dir", str(root), "--config", str(config)]
    output = tmp_path / "out"
    assert cli.main([*common, "history", "--parameters", str(parameters),
                     "--output", str(output)]) == 0
    assert (output / "history" / "monthly.csv").exists()
    assert cli.main([*common, "simulate", "--parameters", str(parameters), "--output",
                     str(output), "--variant", "credit-as-government", "--workers", "2",
                     "--batch", "7"]) == 0
    folder = only_folder(output / "simulation",
                         "credit-as-government-block3-paths20-batch7-seed20261218")
    for name in ("flows.csv", "percentiles.csv", "fund_ahead.csv", "overtaking.csv",
                 "settings.json"):
        assert (folder / name).exists(), name
    assert sorted(path.name for path in (folder / "charts").iterdir()) == [
        "01_decision_matrix.png", "02_exit_taxes.png", "03_final_values.png",
        "04_advantage_over_time.png", "05_overtaking.png", "06_who_pays.png",
        "07_risk_return.png", "08_values_over_time.png", "09_lead_by_year.png"]
    assert sorted(path.name for path in (output / "history" / "charts").iterdir()) == [
        "10_history_growth.png", "11_history_annual.png"]
    settings = json.loads((folder / "settings.json").read_text(), parse_constant=pytest.fail)
    assert settings["rules"]["top_rate"] == 0.43
    assert settings["batch_paths"] == 7
    shares = pd.read_csv(folder / "overtaking.csv").groupby(["ral", "etf", "measure"])["share"]
    assert shares.sum().to_numpy() == pytest.approx(1.0)
    assert "probability that the fund is ahead" in capsys.readouterr().out
    for variant in ("base", "fund-ter"):
        assert cli.main([*common, "simulate", "--parameters", str(parameters), "--output",
                         str(output), "--deterministic", "--no-charts",
                         "--variant", variant]) == 0
        assert (only_folder(output / "simulation", f"{variant}-deterministic")
                / "flows.csv").exists()
    assert cli.main([*common, "simulate", "--parameters", str(parameters), "--output",
                     str(output), "--deterministic"]) == 0
    deterministic = only_folder(output / "simulation", "base-deterministic")
    assert (deterministic / "charts" / "01_decision_matrix.png").exists()
    assert cli.main([*common, "sensitivity", "--parameters", str(parameters), "--output",
                     str(output), "--workers", "1"]) == 0
    folder = only_folder(output / "sensitivity", "paths20-batch20-seed20261218")
    settings = json.loads((folder / "settings.json").read_text(), parse_constant=pytest.fail)
    assert settings["etf"]["ter"] == {"world": 0.0015, "acwi": 0.0015}
    assert [run["label"] for run in settings["runs"]] == [
        label for label, _, _ in cli.SENSITIVITY]
    assert settings["runs"][1]["block_months"] == 6
    frame = pd.read_csv(folder / "sensitivity.csv")
    assert list(dict.fromkeys(frame["variant"])) == [label for label, _, _ in cli.SENSITIVITY]
    assert frame["block_months"].tolist()[:3] == [3, 3, 3]
    assert set(frame.loc[frame.variant == "blocks of 24 months", "block_months"]) == {24}
    assert len(frame) == len(cli.SENSITIVITY) * 2 * len(simulation.load_parameters(parameters).ral)
    assert (folder / "12_sensitivity.png").exists()
    # Fourteen months of history: no five years to leave out.
    assert settings["without_years"] == []
    assert not (folder / "history_periods.csv").exists()
    base = pd.read_csv(deterministic / "flows.csv")
    assert len(base) == len(frame["ral"].unique())
    for path in output.rglob("*.csv"):
        assert not EXPONENT.search(path.read_text()), path
    numbers = []  # only the numbers: a fingerprint may hold "2e6"
    for path in output.rglob("settings.json"):
        json.loads(path.read_text(), parse_float=numbers.append)
    assert numbers and not any(EXPONENT.search(number) for number in numbers)
    assert cli.main([*common, "simulate", "--parameters", str(parameters), "--output",
                     str(output), "--paths", "0"]) == 2
    assert "paths must be at least 1" in capsys.readouterr().err
    assert cli.main([*common, "simulate", "--parameters", str(parameters), "--output",
                     str(output), "--workers", "0"]) == 2
    assert "workers must be at least 1" in capsys.readouterr().err


def test_the_sensitivity_command_leaves_out_five_years_at_a_time(tmp_path, monkeypatch, capsys):
    root, config = invented_archive(tmp_path, end="2011-04-29")
    parameters = tmp_path / "parameters.toml"
    parameters.write_text(REPOSITORY_PARAMETERS.read_text()
                          .replace('end = "2026-11"', 'end = "2011-03"'))
    drawn = []
    run = simulation.run
    monkeypatch.setattr(simulation, "run", lambda history, *args, **options: (
        drawn.append(history.index), run(history, *args, **options))[1])
    output = tmp_path / "output"
    assert cli.main(["--data-dir", str(root), "--config", str(config), "sensitivity",
                     "--parameters", str(parameters), "--output", str(output), "--paths", "20",
                     "--workers", "1"]) == 0
    folder = only_folder(output / "sensitivity", "paths20-batch10000-seed20261218")
    assert json.loads((folder / "settings.json").read_text())["without_years"] == [
        [2001, 2005], [2006, 2010]]
    frame = pd.read_csv(folder / "history_periods.csv")
    assert list(dict.fromkeys(frame["variant"])) == [
        "base", "without 2001-2005", "without 2006-2010"]
    assert set(frame["block_months"]) == {12}
    assert (folder / "13_history_periods.png").exists()
    # Every variant draws from the 123 months; the last two runs lack 60 months each.
    assert [len(index) for index in drawn] == [123] * len(cli.SENSITIVITY) + [63, 63]
    assert not {2001, 2005} & set(drawn[-2].year) and not {2006, 2010} & set(drawn[-1].year)
    assert "without five years of the history" in capsys.readouterr().out


def test_the_variants_are_saved_before_the_periods_of_the_history(tmp_path, monkeypatch):
    root, config = invented_archive(tmp_path, end="2011-04-29")
    parameters = tmp_path / "parameters.toml"
    parameters.write_text(REPOSITORY_PARAMETERS.read_text()
                          .replace('end = "2026-11"', 'end = "2011-03"'))

    def stopped(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(composition, "without_years", stopped)
    output = tmp_path / "output"
    with pytest.raises(KeyboardInterrupt):
        cli.main(["--data-dir", str(root), "--config", str(config), "sensitivity", "--parameters",
                  str(parameters), "--output", str(output), "--paths", "20", "--workers", "1"])
    folder = only_folder(output / "sensitivity", "paths20-batch10000-seed20261218")
    assert sorted(path.name for path in folder.iterdir()) == [
        "12_sensitivity.png", "sensitivity.csv", "settings.json"]
