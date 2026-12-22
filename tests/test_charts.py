"""Offline tests of the charts. Every value here is invented."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pension_vs_etf import charts, simulation
from tests.test_simulation import small_history


@pytest.fixture(scope="module")
def result():
    parameters = replace(simulation.Parameters(), years=7, paths=30, batch_paths=30,
                         ral=(30_000.0, 45_000.0, 60_000.0, 90_000.0, 150_000.0))
    return simulation.run(small_history(), parameters, 0.31)


def test_horizons_are_every_fifth_year_and_the_last():
    assert charts.horizons(30) == [5, 10, 15, 20, 25, 30]
    assert charts.horizons(7) == [5, 7]
    assert charts.horizons(2) == [2]


@pytest.mark.parametrize("value, text", [(100.0, "100"), (99.96, ">99.9"), (99.6, "99.6"),
                                         (0.0, "0"), (0.04, "<0.1"), (65.24, "65.2")])
def test_shares_show_0_or_100_only_when_they_are(value, text):
    assert charts.share_text(value) == text


def test_chosen_salaries_fall_back_to_the_first_middle_and_last():
    assert charts._pick([30_000.0, 60_000.0, 90_000.0], (30_000.0, 60_000.0)) == [30_000.0,
                                                                                  60_000.0]
    assert charts._pick([35_000.0, 45_000.0, 55_000.0, 65_000.0], (30_000.0,)) == [
        35_000.0, 55_000.0, 65_000.0]


def test_every_simulation_chart_is_written(result, tmp_path):
    lead = simulation.lead_table(result)
    overtaking = simulation.overtaking_table(result)
    text = charts.subtitle(result, "base", ("2001-01", "2002-12"))
    paths = charts.simulation_charts(result, lead, overtaking, tmp_path / "charts", text)
    assert [path.name for path in paths] == sorted(path.name for path in paths)
    assert len(paths) == 9
    for path in paths:
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", path


def test_the_history_and_sensitivity_charts_are_written(tmp_path):
    history = small_history()
    paths = charts.history_charts(history, tmp_path)
    assert [path.name for path in paths] == ["10_history_growth.png", "11_history_annual.png"]
    frame = pd.DataFrame([{"variant": variant, "block_months": 12, "ral": ral, "etf": etf,
                           "fund_ahead": 0.5}
                          for variant in ("base", "blocks of 6 months")
                          for ral in (40_000.0, 50_000.0) for etf in simulation.ETFS])
    path = charts.sensitivity(frame, tmp_path / "12_sensitivity.png", "invented")
    assert path.read_bytes()[:4] == b"\x89PNG"


def test_the_chart_percentiles_are_the_net_real_ones(result):
    every = simulation.plan_percentiles(result, charts.PERCENTILES)
    some = charts.net_real_percentiles(result)
    assert sorted(some) == ["etf_acwi", "etf_world", "fund"]
    for plan, values in some.items():
        assert np.array_equal(values, every[plan, "net", "real"])


def test_the_footnote_tells_a_deterministic_run_from_a_random_one(result):
    history = ("2001-01", "2002-12")
    assert charts.subtitle(result, "base", history).startswith("30 paths of 7 years in blocks")
    one = charts.subtitle(result, "base", history, deterministic=True)
    assert one.startswith("One path of 7 years at the average return") and "seed" not in one


def test_the_footnote_gives_the_costs(result):
    text = charts.subtitle(result, "base", ("2001-01", "2002-12"))
    assert ("Yearly costs: ETFs 0.15%, plus a stamp duty of 0.2%; fund 0.17% and 22 euros."
            in text)
    parameters = replace(simulation.with_fund_ter(result.parameters),
                         etf=simulation.Etf(ter={"world": 0.0012, "acwi": 0.002}))
    assert charts.costs_text(parameters) == (
        "Yearly costs: ETF MSCI World 0.12%, ETF MSCI ACWI 0.2%, plus a stamp duty of 0.2%; "
        "fund 0.27%.")
