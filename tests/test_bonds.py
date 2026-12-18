"""Offline tests of the bond ladders. Every curve and rate here is invented."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pension_vs_etf import archive, bonds, cli

REPOSITORY_CONFIG = Path(__file__).resolve().parents[1] / "config" / "series.csv"


def flat_svensson(dates, level=3.0, beta1=0.0):
    return pd.DataFrame({"beta0": level, "beta1": beta1, "beta2": 0.0, "beta3": 0.0,
                         "tau1": 2.0, "tau2": 5.0}, index=pd.DatetimeIndex(dates))


def par_curve(dates, rows):
    """rows: one {maturity: yield in percent} per date."""
    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates))


# --- building blocks ----------------------------------------------------------------------------


def test_payment_times_lists_every_coupon():
    assert list(bonds.payment_times(2, 2)) == [0.5, 1.0, 1.5, 2.0]
    with pytest.raises(ValueError):
        bonds.payment_times(2.25, 1)


def test_interpolate_is_linear_inside_and_flat_outside():
    maturities = np.array([1.0, 2.0, 5.0])
    values = np.array([[1.0, 2.0, 5.0]] * 4)
    result = bonds.interpolate(maturities, values, np.array([0.5, 1.5, 2.0, 7.0]))
    assert np.allclose(result, [1.0, 1.5, 2.0, 5.0])


def test_svensson_short_and_long_end():
    params = flat_svensson(["2020-01-02"], level=3.0, beta1=-1.0)
    rates = bonds.svensson(params, np.array([1e-9, 1e9]))
    assert rates[0] == pytest.approx([0.02, 0.03], abs=1e-9)


# --- one bond -----------------------------------------------------------------------------------


def test_a_flat_spot_curve_earns_its_rate():
    dates = ["2020-01-01", "2020-01-02", "2020-01-06"]
    returns = bonds.SpotCurve(flat_svensson(dates)).bond_returns(10)
    elapsed = np.array([1, 4]) / 365
    assert math.isnan(returns.iloc[0])
    assert returns.iloc[1:].to_numpy() == pytest.approx(np.expm1(0.03 * elapsed), abs=1e-12)


@pytest.mark.parametrize("frequency", [1, 2])
def test_a_flat_par_curve_earns_its_yield(frequency):
    dates = ["2020-01-01", "2020-01-02", "2020-02-03"]
    curve = par_curve(dates, [{1.0: 4.0, 10.0: 4.0, 30.0: 4.0}] * 3)
    returns = bonds.ParCurve(curve, frequency).bond_returns(10)
    elapsed = np.array([1, 32]) / 365
    expected = (1 + 0.04 / frequency) ** (frequency * elapsed) - 1
    assert returns.iloc[1:].to_numpy() == pytest.approx(expected, abs=1e-12)


def test_a_parallel_shift_costs_about_the_modified_duration():
    y, dy, years, elapsed = 0.04, 0.0001, 10, 1 / 365
    curve = par_curve(["2020-01-01", "2020-01-02"],
                      [{1.0: 100 * y, 30.0: 100 * y}, {1.0: 100 * (y + dy), 30.0: 100 * (y + dy)}])
    result = bonds.ParCurve(curve, 1).bond_returns(years).iloc[1]
    duration = (1 - (1 + y) ** -years) / y  # modified duration of an annual par bond
    convexity = duration * (duration + 1)  # the rough convexity of the old prototype
    approximation = (1 + y) ** elapsed - 1 - duration * dy + 0.5 * convexity * dy * dy
    assert result == pytest.approx(approximation, abs=1e-6)
    assert result < 0


def test_a_rising_curve_rolls_down():
    dates = ["2020-01-31", "2020-02-29"]
    static = {9.0: 3.5, 10.0: 4.0}
    returns = bonds.ParCurve(par_curve(dates, [static, static]), 1).bond_returns(10)
    carry = 1.04 ** (29 / 365) - 1
    assert 0.002 < returns.iloc[1] - carry < 0.005


def test_dates_too_far_apart_are_refused():
    curve = par_curve(["2020-01-01", "2020-08-01"], [{10.0: 4.0}] * 2)
    with pytest.raises(ValueError, match="coupon"):
        bonds.ParCurve(curve, 2).bond_returns(10)


# --- ladders, hedge and splice ------------------------------------------------------------------


def test_a_ladder_is_the_weighted_sum_of_its_bonds():
    dates = ["2020-01-01", "2020-01-02", "2020-01-03"]
    curve = bonds.ParCurve(par_curve(dates, [{2.0: 1.0, 10.0: 3.0}, {2.0: 1.1, 10.0: 3.2},
                                             {2.0: 1.0, 10.0: 3.1}]), 1)
    ladder = bonds.ladder_returns(curve, {2.0: 0.4, 10.0: 0.6})
    expected = 0.4 * curve.bond_returns(2) + 0.6 * curve.bond_returns(10)
    pd.testing.assert_series_equal(ladder.iloc[1:], expected.iloc[1:], check_names=False)
    assert math.isnan(ladder.iloc[0])
    with pytest.raises(ValueError, match="add up to 1"):
        bonds.ladder_returns(curve, {2.0: 0.5, 10.0: 0.6})


def test_the_hedge_uses_the_rates_known_at_the_start_of_each_period():
    index = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03"])
    home = pd.Series([4.0, 5.0], index=pd.DatetimeIndex(["2019-12-31", "2020-01-02"]))
    foreign = pd.Series([1.0], index=pd.DatetimeIndex(["2019-12-31"]))
    carry = bonds.hedge_carry(index, home, foreign)
    assert carry.iloc[1:].to_numpy() == pytest.approx([0.03 / 365, 0.04 / 365])


def test_the_hedge_ignores_rates_older_than_ten_days():
    index = pd.DatetimeIndex(["2020-01-20", "2020-01-21", "2020-01-22"])
    home = pd.Series([4.0], index=pd.DatetimeIndex(["2020-01-08"]))
    foreign = pd.Series([1.0, 1.0], index=pd.DatetimeIndex(["2020-01-08", "2020-01-21"]))
    carry = bonds.hedge_carry(index, home, foreign)
    assert carry.iloc[1:].isna().all()  # the euro rate is 12 days old on 2020-01-20


def test_splice_takes_the_fallback_until_the_primary_starts():
    dates = pd.date_range("2020-01-01", periods=5)
    fallback = pd.Series([np.nan, 0.1, 0.1, 0.1, 0.1], index=dates)
    primary = pd.Series([np.nan, 0.2, 0.2], index=dates[2:])
    spliced = bonds.splice(primary, fallback)
    assert list(spliced.index) == list(dates)
    assert spliced.iloc[1:].tolist() == [0.1, 0.1, 0.2, 0.2]


def test_levels_start_on_the_date_before_the_first_return():
    dates = pd.date_range("2020-01-01", periods=4)
    returns = pd.Series([np.nan, np.nan, 0.1, 0.0], index=dates, name="x")
    levels = bonds.to_levels(bonds.from_first_return(returns))
    assert list(levels.index) == list(dates[1:])
    assert levels.tolist() == pytest.approx([100.0, 110.0, 110.0])
    with pytest.raises(ValueError, match="x: missing return on 2020-01-03"):
        bonds.from_first_return(pd.Series([np.nan, 0.1, np.nan, 0.1], index=dates, name="x"))


def test_calendar_year_returns_compound_each_year():
    dates = pd.DatetimeIndex(["2020-12-30", "2020-12-31", "2021-01-04", "2021-01-05"])
    returns = pd.Series([np.nan, 0.1, 0.1, 0.1], index=dates, name="x")
    years = bonds.calendar_year_returns(returns)
    assert years.loc[2020] == pytest.approx(0.1)
    assert years.loc[2021] == pytest.approx(1.1 ** 2 - 1)


def write_series(path, days, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("date,level\n" + "".join(f"{d:%Y-%m-%d},{value}\n" for d in days))


def test_a_gap_drops_the_older_dates_and_warns_after_1997(tmp_path, caplog):
    root = tmp_path / "data"
    days = pd.bdate_range("2001-01-01", "2001-03-30").append(pd.bdate_range("2001-06-01",
                                                                             "2001-06-29"))
    write_series(root / "a.csv", days, 1.0)
    write_series(root / "b.csv", days, 2.0)
    specs = {name: archive.SeriesSpec(name, f"{name}.csv", "Test", "open", "invented")
             for name in ("a", "b")}
    frame = bonds._frame(specs, root, {1.0: "a", 2.0: "b"})
    assert frame.index[0] == pd.Timestamp("2001-06-01")
    assert "a, b: no shared values from 2001-03-30 to 2001-06-01" in caplog.text


# --- configuration and command ------------------------------------------------------------------


def test_every_series_of_the_ladders_is_configured():
    assert set(bonds.SERIES_USED) <= set(archive.load_specs(REPOSITORY_CONFIG))


def invented_archive(tmp_path):
    """Flat invented curves for every series the ladders read; the ECB curve starts later."""
    root = tmp_path / "data"
    dates = pd.bdate_range("2004-06-01", "2004-12-31")
    ecb_dates = dates[dates >= "2004-09-06"]
    values = {"beta0": 3.0, "beta1": 0.0, "beta2": 0.0, "beta3": 0.0, "tau1": 2.0, "tau2": 5.0}
    rows = []
    for series_id in bonds.SERIES_USED:
        if series_id.startswith("ecb_"):
            days, value = ecb_dates, values.get(series_id.rsplit("_", 1)[-1], 2.0)
        else:
            days, value = dates, 1.0 if series_id == "ust_3m" else 3.0
        write_series(root / "x" / f"{series_id}.csv", days, value)
        rows.append(f"{series_id},x/{series_id}.csv,Test,open,invented")
    config = tmp_path / "series.csv"
    config.write_text("id,path,source,use,description\n" + "\n".join(rows) + "\n")
    return root, config


def test_cli_bonds_writes_an_index_for_every_ladder(tmp_path, capsys):
    root, config = invented_archive(tmp_path)
    output = tmp_path / "out"
    assert cli.main(["--data-dir", str(root), "--config", str(config), "bonds",
                     "--output", str(output)]) == 0
    levels = {name: archive.read_series(output / "bonds" / f"{name}.csv")
              for name in bonds.LADDERS}
    assert levels["euro_government"].index[0] == pd.Timestamp("2004-06-01")
    assert levels["euro_government"].is_monotonic_increasing
    # Euro rates (3% and then 2%) above the dollar bill rate (1%) make the hedge earn.
    assert levels["us_treasuries_hedged_eur"].iloc[-1] > levels["us_treasuries"].iloc[-1]
    assert "2004" in capsys.readouterr().out
