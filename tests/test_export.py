"""Offline tests of the results written for a web page. Every value here is invented."""

import json
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pension_vs_etf import cli, contributions, export, output, simulation
from tests.fakes import invented_archive
from tests.test_output import EXPONENT
from tests.test_simulation import REPOSITORY_PARAMETERS

KEYS = {"settings", "components", "flows", "etf_contributions", "fund_ahead",
        "percentiles_net_real", "means_nominal", "sensitivity_last_year_net"}


@pytest.fixture(scope="module")
def result() -> simulation.Result:
    """20,000 paths drawn from an invented history of normal returns."""
    rng = np.random.default_rng(3)
    market = rng.normal(0.006, 0.04, 240)
    history = pd.DataFrame({
        "fund": 0.55 * market + 0.001, "government": np.full(240, 0.0008),
        "world": market, "acwi": 0.98 * market + rng.normal(0, 0.004, 240),
        "inflation": np.full(240, 0.0015)})
    parameters = replace(simulation.load_parameters(REPOSITORY_PARAMETERS), paths=20_000)
    return simulation.run(history, parameters, 0.31)


def interpolated(curve: list[float], amount: float) -> float:
    return float(np.interp(amount, export.ETF_CONTRIBUTIONS, curve))


def test_the_shares_are_exact_on_the_grid(result):
    amounts = export.ETF_CONTRIBUTIONS[[0, 40, 100]]
    shares = export.fund_ahead(result, "world", "net", 30)[[0, 40, 100]]
    for amount, share in zip(amounts, shares, strict=True):
        etf = amount * result.etf_per_euro["world"]["net"][:, 29]
        assert share == pytest.approx((result.fund["net"][:, 29] > etf).mean())


def test_a_tie_does_not_count_as_ahead():
    parameters = simulation.load_parameters(REPOSITORY_PARAMETERS)
    ones = np.ones((4, 1))
    tied = simulation.Result(parameters=parameters, flows=[], prices=ones,
                             fund={"net": 1000 * ones}, etf_per_euro={"world": {"net": ones}})
    assert export.fund_ahead(tied, "world", "net", 1, np.array([950.0, 1000.0])).tolist() == [1, 0]


@pytest.mark.parametrize("paths", [250_000, 1_000_000, 1_500_000])
def test_a_share_is_never_rounded_to_a_certainty(paths):
    # The fund is ahead in every path but one, then in one path only.
    ones = np.ones((paths, 1))
    fund = 1000 * ones
    fund[0] = 1
    other = 1 + 999 * (fund == 1)
    parameters = simulation.load_parameters(REPOSITORY_PARAMETERS)
    result = simulation.Result(
        parameters=parameters, flows=[], prices=ones, fund=dict.fromkeys(simulation.MEASURES, fund),
        etf_per_euro={etf: dict.fromkeys(simulation.MEASURES, ones) for etf in simulation.ETFS})
    assert max(export.fund_ahead_by_year(result)["world"]["net"][0]) < 1
    assert max(export.last_year(result)["acwi"]) < 1
    rare = replace(result, fund=dict.fromkeys(simulation.MEASURES, other))
    assert export.fund_ahead_by_year(rare)["world"]["net"][0][0] > 0


def test_the_curves_reproduce_the_table_of_every_ral(result):
    curves = export.fund_ahead_by_year(result)
    amounts = {flows.ral: flows.etf for flows in result.flows}
    table = simulation.lead_table(result)
    assert len(table) == 8 * 2 * 2 * 30
    errors = [abs(interpolated(curves[row.etf][row.measure][row.year - 1], amounts[row.ral])
                  - row.fund_ahead) for row in table.itertuples()]
    # 20,000 paths leave noise between two points of the grid; more paths leave less.
    assert max(errors) < 0.004


def test_the_curves_hold_for_a_ral_and_an_employer_outside_the_table(result):
    rules = replace(result.parameters.rules, employer_rate=0.0)
    flows = contributions.flows(33_000, rules)
    exact = (result.fund["net"][:, 19] > result.etf("acwi", "net", flows)[:, 19]).mean()
    curve = export.fund_ahead_by_year(result)["acwi"]["net"][19]
    assert interpolated(curve, flows.etf) == pytest.approx(exact, abs=0.004)


def test_percentiles_and_means_scale_with_the_contribution(result):
    flows = result.flows[2]
    document = export.document(result)
    table = simulation.percentile_table(result)
    row = table[(table.ral == flows.ral) & (table.measure == "net") & (table.terms == "real")
                & (table.year == 30)].set_index("plan")
    percentiles = document["percentiles_net_real"]
    assert percentiles["fund"]["p50"][29] == pytest.approx(row.p50["fund"], abs=0.51)
    assert flows.etf * percentiles["etf_world"]["p90"][29] == pytest.approx(
        row.p90["etf_world"], abs=0.5)
    split = simulation.who_pays(result, flows, "acwi")
    means = document["means_nominal"]
    for part in ("gains", "yearly_tax", "exit_tax", "net"):
        assert means["fund"][part] == pytest.approx(split["fund"][part], abs=0.51)
        assert flows.etf * means["etf_acwi"][part] == pytest.approx(split["acwi"][part], abs=0.5)
    # The parts and the 30 yearly contributions add up to the net value.
    etf = means["etf_world"]
    assert 30 + etf["gains"] + etf["yearly_tax"] + etf["exit_tax"] == pytest.approx(
        etf["net"], abs=0.001)


def test_the_tax_rate_is_not_rounded_like_an_amount(result):
    brackets = ((28_000.0, 0.2473), (50_000.0, 0.3473), (float("inf"), 0.4473))
    rules = replace(result.parameters.rules, brackets=brackets)
    other = replace(result, flows=[contributions.flows(ral, rules) for ral in (30_000, 40_000)])
    rows = export.document(other)["flows"]
    assert [row["marginal_rate"] for row in rows] == [0.2473, 0.3473]
    assert rows[0]["tax_saving"] == round(other.flows[0].saving, 2)


def test_the_means_do_not_depend_on_the_first_ral(result):
    # Here the employer pays the whole contribution, so nothing goes into the ETF.
    rules = replace(result.parameters.rules, employer_rate=0.265)
    flows = contributions.flows(20_000, rules)
    assert flows.etf == 0
    assert export.means(replace(result, flows=[flows])) == export.means(result)


def test_the_percentiles_are_those_of_the_settings(result):
    parameters = replace(result.parameters, percentiles=(1, 50, 99))
    tables = export.percentiles(replace(result, parameters=parameters))
    assert {tuple(table) for table in tables.values()} == {("p1", "p50", "p99")}
    assert tables["fund"]["p50"] == export.percentiles(result)["fund"]["p50"]


def test_flat_lists_take_one_line_and_never_use_an_exponent():
    value = {"a": [0.00001, 2.0, 3], "b": [[1, 2], [0.5]], "c": [{"d": [1]}], "e": []}
    text = output.json_text(value, flat_lists=True)
    assert '"a": [0.00001, 2, 3]' in text and "[1, 2]" in text
    assert json.loads(text) == value


def lengths(value) -> set[int]:
    """The length of every list in a JSON value."""
    if isinstance(value, dict):
        return set().union(*map(lengths, value.values())) if value else set()
    if isinstance(value, list):
        return {len(value)}.union(*map(lengths, value))
    return set()


def test_the_command_writes_aggregates_only(tmp_path, capsys):
    root, config = invented_archive(tmp_path)
    parameters = tmp_path / "parameters.toml"
    parameters.write_text(REPOSITORY_PARAMETERS.read_text()
                          .replace('end = "2026-11"', 'end = "2002-02"'))
    out = tmp_path / "output"
    assert cli.main(["--data-dir", str(root), "--config", str(config), "export", "--parameters",
                     str(parameters), "--output", str(out), "--paths", "20", "--workers", "1"]) == 0
    (path,) = (out / "export").glob("*/results.json")
    assert path.parent.name.startswith("paths20-batch10000-seed20261218-ter0.15-")
    text = path.read_text()
    assert not EXPONENT.search(text)
    document = json.loads(text)
    assert set(document) == KEYS
    assert "workers" not in document["settings"]
    assert document["settings"]["history"] == ["2001-01", "2002-02"]
    assert [run["label"] for run in document["sensitivity_last_year_net"]] == [
        label for label, _, _ in cli.SENSITIVITY]
    # Lists: the grid (101), the years (30), the components (12), the RALs (8), the percentiles
    # (7), the variants (5), and pairs. Never one value for each of the 14 months of history.
    assert lengths(document) == {101, 30, 12, 8, 7, 5, 2}
    assert sum(c["weight"] for c in document["components"]) == pytest.approx(1)
    assert str(path) in capsys.readouterr().out


def test_a_contribution_above_the_grid_is_refused(tmp_path, capsys):
    root, config = invented_archive(tmp_path)
    parameters = tmp_path / "parameters.toml"
    parameters.write_text(REPOSITORY_PARAMETERS.read_text()
                          .replace("annual = 5300.0", "annual = 6000.0"))
    assert cli.main(["--data-dir", str(root), "--config", str(config), "export", "--parameters",
                     str(parameters), "--output", str(tmp_path / "output")]) == 2
    assert "the grid of contributions" in capsys.readouterr().err


def test_a_payment_to_the_etf_below_the_grid_is_refused(tmp_path, capsys):
    root, config = invented_archive(tmp_path)
    parameters = tmp_path / "parameters.toml"
    text = REPOSITORY_PARAMETERS.read_text().replace("annual = 5300.0", "annual = 1000.0")
    parameters.write_text(re.sub(r"(?m)^ral = .*$", "ral = [30000, 40000]", text))
    out = tmp_path / "output"
    assert cli.main(["--data-dir", str(root), "--config", str(config), "export", "--parameters",
                     str(parameters), "--output", str(out)]) == 2
    # 412 euros a year go into the ETF with the first RAL, 255 with the second one.
    assert "starts at 300 euros, above the 255 euros" in capsys.readouterr().err
    assert not out.exists()
