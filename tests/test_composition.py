"""Offline tests of the monthly history of the composition. Every value here is invented."""

import pandas as pd
import pytest

from pension_vs_etf import archive, bonds, composition
from tests.fakes import invented_archive


def test_the_weights_follow_the_call_for_managers():
    assert sum(composition.WEIGHTS.values()) == pytest.approx(1.0)
    share = composition.GOVERNMENT_SHARE
    assert share == pytest.approx(0.31)
    assert sum(composition.WEIGHTS[name] for name in composition.PROXIES) == pytest.approx(0.215)


def test_monthly_returns_use_the_last_value_of_each_month():
    days = pd.DatetimeIndex(["2020-12-30", "2020-12-31", "2021-01-15", "2021-01-29",
                             "2021-02-26"])
    levels = pd.Series([99.0, 100.0, 104.0, 110.0, 99.0], index=days, name="x")
    ends = composition.month_ends("2021-01", "2021-02")
    returns = composition.monthly_returns(levels, ends)
    assert list(returns.index) == [pd.Timestamp("2021-01-31"), pd.Timestamp("2021-02-28")]
    assert returns.tolist() == pytest.approx([0.10, -0.10])


def test_a_month_cut_short_is_refused():
    days = pd.DatetimeIndex(["2021-01-29", "2021-02-05"])
    levels = pd.Series([100.0, 101.0], index=days, name="cut")
    with pytest.raises(ValueError, match="cut: the last value of 2021-02 is on 2021-02-05"):
        composition.monthly_returns(levels, composition.month_ends("2021-02", "2021-02"))


def test_the_last_week_of_a_month_cannot_be_missing():
    ends = composition.month_ends("2026-11", "2026-11")
    friday = pd.Series([100.0, 101.0], index=pd.DatetimeIndex(["2026-10-30", "2026-11-27"]),
                       name="x")
    assert composition.monthly_returns(friday, ends).tolist() == pytest.approx([0.01])
    early = pd.Series([100.0, 101.0], index=pd.DatetimeIndex(["2026-10-30", "2026-11-23"]),
                      name="x")
    with pytest.raises(ValueError, match="x: the last value of 2026-11 is on 2026-11-23"):
        composition.monthly_returns(early, ends)


def test_a_stale_rate_is_refused():
    rates = pd.Series([3.0], index=pd.DatetimeIndex(["2021-01-10"]), name="stale")
    with pytest.raises(ValueError, match="stale: no rate"):
        composition.monthly_carry(rates, composition.month_ends("2021-02", "2021-02"))


def test_monthly_carry_uses_the_rate_known_at_the_previous_month_end():
    rates = pd.Series([3.65, 7.30], index=pd.DatetimeIndex(["2020-12-28", "2021-01-31"]))
    carry = composition.monthly_carry(rates, composition.month_ends("2021-01", "2021-02"))
    assert carry.tolist() == pytest.approx([0.0365 * 31 / 365, 0.073 * 28 / 365])


def test_history_weighs_the_components_and_can_replace_the_proxies():
    months = pd.date_range("2021-01-31", periods=2, freq="ME")
    components = pd.DataFrame({name: 0.01 for name in composition.WEIGHTS}, index=months)
    components["EG00"] = 0.02
    for column, value in (("world", 0.03), ("acwi", 0.04), ("inflation", 0.001)):
        components[column] = value
    base = composition.history(components)
    assert base["fund"].iloc[0] == pytest.approx(0.01 + 0.135 * 0.01)
    assert base["government"].iloc[0] == pytest.approx(0.135 * 0.02 + 0.175 * 0.01)
    replaced = composition.history(components, credit_as_government=True)
    assert replaced["fund"].iloc[0] == pytest.approx(0.01 + (0.135 + 0.215) * 0.01)
    # In the variant the proxies hold government bonds, so they are taxed as such.
    assert replaced["government"].iloc[0] == pytest.approx((0.135 + 0.215) * 0.02 + 0.10 * 0.01)
    assert composition.government_share(True) == pytest.approx(0.45)
    assert list(base.columns) == composition.COLUMNS


def test_component_returns_from_an_invented_archive(tmp_path):
    root, config = invented_archive(tmp_path)
    specs = archive.load_specs(config)
    table = composition.component_returns(specs, root, "2001-01", "2001-12")
    assert len(table) == 12
    assert not table.isna().any().any()
    assert table["inflation"].iloc[0] == pytest.approx(0.002)
    with pytest.raises(ValueError, match="no rate|no monthly value"):
        composition.component_returns(specs, root, "2001-01", "2003-06")


def test_north_america_in_local_currency_earns_the_hedge_carry(tmp_path):
    root, config = invented_archive(tmp_path)  # euro bills at 2%, dollar bills at 1%
    specs = archive.load_specs(config)
    table = composition.component_returns(specs, root, "2001-01", "2001-02")
    local = composition.monthly_returns(archive.load(specs[composition.MSCI["NA_LOC"]], root),
                                        composition.month_ends("2001-01", "2001-02"))
    carry = (table["NA_LOC"] - local).to_numpy()
    assert carry == pytest.approx([0.01 * 31 / 365, 0.01 * 28 / 365])


def test_a_series_that_stopped_mid_month_is_refused(tmp_path):
    root, config = invented_archive(tmp_path)
    path = root / "x" / "msci_world_netr_eur.csv"
    header, *lines = path.read_text().splitlines()
    path.write_text("\n".join([header, *(line for line in lines if line < "2001-12-06")]) + "\n")
    with pytest.raises(ValueError, match="msci_world_netr_eur: the last value of 2001-12"):
        composition.component_returns(archive.load_specs(config), root, "2001-01", "2001-12")


def test_a_euro_rate_updated_earlier_than_the_treasuries_only_shortens_the_hedge(tmp_path):
    root, config = invented_archive(tmp_path)  # every series to 2002-03-29
    path = root / "x" / "ecb_yield_curve_aaa_3m.csv"
    header, *lines = path.read_text().splitlines()
    path.write_text("\n".join([header, *(line for line in lines if line < "2002-02-16")]) + "\n")
    specs = archive.load_specs(config)
    hedged = bonds.us_treasuries_hedged(specs, root)
    # The last period starts on 2002-02-25, 10 days after the last euro rate, and ends a day later.
    assert hedged.index[-1] == pd.Timestamp("2002-02-26")
    assert not hedged.iloc[1:].isna().any()
    table = composition.component_returns(specs, root, "2001-01", "2002-01")
    assert len(table) == 13


def test_bad_histories_are_refused(tmp_path):
    root, config = invented_archive(tmp_path)
    specs = archive.load_specs(config)
    with pytest.raises(ValueError, match="before it starts"):
        composition.component_returns(specs, root, "2001-06", "2001-01")
    del specs["msci_emerging_markets_netr_usd"]
    with pytest.raises(ValueError, match="msci_emerging_markets_netr_usd"):
        composition.component_returns(specs, root, "2001-01", "2001-12")


@pytest.mark.parametrize(("start", "end", "expected"), [
    # The last year is not whole, so its months are never left out.
    ("2001-01", "2026-11", [(2001, 2005), (2006, 2010), (2011, 2015), (2016, 2020), (2021, 2025)]),
    # Neither is the first one here, and 2011 alone is not a whole period.
    ("2000-07", "2011-12", [(2001, 2005), (2006, 2010)]),
    ("2001-01", "2010-12", [(2001, 2005), (2006, 2010)]),
    ("2001-01", "2010-11", []),
    ("2001-01", "2002-02", [])])
def test_the_whole_periods_of_a_history(start, end, expected):
    assert composition.whole_periods(composition.month_ends(start, end)[1:]) == expected


def test_a_history_without_some_years_keeps_every_other_month():
    index = composition.month_ends("2001-01", "2011-03")[1:]
    components = pd.DataFrame({"world": range(len(index))}, index=index)
    kept = composition.without_years(components, 2006, 2010)
    assert kept["world"].tolist() == [*range(60), 120, 121, 122]
    assert composition.without_years(components, 2001, 2005)["world"].tolist() == [*range(60, 123)]
